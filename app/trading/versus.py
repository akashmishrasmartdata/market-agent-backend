"""
AI-enhanced vs traditional algo trading (the outside review's Phase 9): what each AI layer of the trader adds to the
same strategies' rules, measured on the same bars, after charges.

The arms, each the one before plus one layer (one strategy set, one period, the same signals):

  traditional   the strategy's rules with its own stop, target and holding time, a fixed risk per trade, every signal
                its rules and the market filter allow (what a plain algo does): plan.adaptive, manage and
                with_stock_trend off.
  plan          + the trade plan (plan.py): each trade's own reward to risk and holding time from the setup and the
                market, the trade checked against its plan at every bar (early exits, tighter stops, targets moved),
                and a stock in its own trend traded against the market at smaller size.
  learning      + the learner and the bandit as live uses them: a setup that reliably lost is skipped, a weak one gets
                a smaller size (learning.py), and each strategy's size in each market regime (allocation.py). Walked
                day by day: each day is decided from the trades of the days before it only, then learnt from.
  meta          + the trade-outcome model (meta.py, on the ML server): a trade under its break-even win chance is
                skipped (close to it: 0.75 size). Re-trained every META_EVERY sessions on the earlier trades and used
                only while it beats the base rate on trades it did not learn from, as live.
  models        (an experiment that hands in the direction models' answers, walked forward: BtConfig.p_dir) the plan
                with the models' chance for the trade's direction, and a signal they give 45% or less refused.

Each layer is judged against the arm before it, day by day (the same sessions; a day without trades counts 0):
the average change in a day's result after charges with its 90% range (days resampled), and for a layer that only
skips or sizes trades, against chance: the same share of each day's trades skipped (and the same sizes) at random,
PLACEBO_DRAWS times. A filter that keeps the trades that do better beats most of its placebos; one that only trades
less saves charges and does not. "helps": the range above zero (and better than 90% of the placebos); "hurts": the
range below zero; "fewer_trades": better, but no better than random skips of as many trades (it only trades less);
else "unclear". A layer that changes the trades themselves (the plan, the models) has no such placebo: when its days
are better but its trades are not clearly better on average than the arm before's (the change a trade, its 90% range
over resampled days: per_trade()), it too is "fewer_trades".

What is left out, and why: the LLM (a cautious morning outlook halves sizes) has no past mornings to read; news
shocks and events have no past headlines here; and every arm takes all its signals, without the live trader's free
slots and best-signal choice (the slots cut every arm alike). The live record answers what the past cannot:
live_filters() follows every signal the live and replayed traders refused, by the check that refused it (their
shadow outcomes), against the trades they took.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import allocation, lab, learning, plan as planner, store
from . import strategy as strategies
from .meta import MetaModel, features as meta_features
from .plan import PlanSettings

logger = logging.getLogger("trading.versus")

IST = timezone(timedelta(hours=5, minutes=30))
CAPITAL = 1_000_000
ARMS = ("traditional", "plan", "learning", "meta", "models")
ARM_TEXT = {
    "traditional": "Traditional: the rules with their own stop, target and time",
    "plan": "+ trade plan (own reward to risk, holding time, managed every bar)",
    "learning": "+ learner and bandit (skip setups that reliably lost, smaller sizes)",
    "meta": "+ trade-outcome model (skip trades under break-even)",
    "models": "+ direction models (their chance in the plan, refuse ≤ 45%)",
}
LAYERS = (("plan", "traditional"), ("learning", "plan"), ("meta", "learning"), ("models", "plan"))
FILTERS = {"learning", "meta"}  # layers that only skip or size the trades of the arm before them
PLACEBO_DRAWS = 400
DAY_DRAWS = 2000
META_EVERY = 10  # sessions between the trade-outcome model's re-trainings in a walk
MIN_DAYS = 20  # sessions before a layer is judged
MIN_SHADOWS = 20  # refused signals of one check before the live record says anything about it
AI_STAGES = {"learning": "the learner or the trade-outcome model", "models": "the direction models", "plan": "the trade plan"}
STAGE_TEXT = {"regime": "the market filter", "risk": "the risk checks", "levels": "reward to risk", "strategy": "an unvalidated strategy",
              "settings": "the settings", "data": "no data", "intelligence": "a mandatory market intelligence engine", **AI_STAGES}


class VersusError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def day_of(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), IST).date().isoformat()


def arm_plan(arm: str, base: Optional[dict] = None) -> dict:
    """The backtest plan dict (lab.run_on) of an arm: the agent's own plan settings, or all of them off."""
    p = dict(base or {})
    st: PlanSettings = p.get("settings") or PlanSettings()
    if arm == "traditional":
        st = st.model_copy(update={"adaptive": False, "manage": False, "with_stock_trend": False})
    else:
        st = st.model_copy(update={"adaptive": True, "manage": True, "with_stock_trend": True})
    p["settings"] = st
    p.pop("p_dir", None)
    p.pop("models_confirm", None)
    return p


def sample_of(t: dict) -> dict:
    """A walked trade as the learner reads a live one (source live: the walk is what live trading would have learnt)."""
    s = store.sample_of(t, "live")
    s.update({"strategy": t.get("strategy"), "timeframe": t.get("timeframe"), "symbol": str(t.get("symbol") or "").removesuffix(".NS"),
              "models": {"prob_up": t["prob_up"]} if t.get("prob_up") is not None else None, "saved_at": float(t.get("exit_time") or 0)})
    s.pop("path", None)
    return s


# --- the walks ------------------------------------------------------------------------------------------------------------


def _by_day(trades: Sequence[dict]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = defaultdict(list)
    for i, t in enumerate(trades):
        out[day_of(t["entry_time"])].append(i)
    return dict(sorted(out.items()))


def walk_learning(trades: Sequence[dict]) -> List[Tuple[float, Optional[str]]]:
    """(size factor, why) of each trade (0 = skipped) from the learner and the bandit as live would have had them:
    built from the trades of the days before it only."""
    out: List[Tuple[float, Optional[str]]] = [(1.0, None)] * len(trades)
    learner = learning.Learner([])
    seen: List[dict] = []
    for _, idx in _by_day(trades).items():
        alloc = allocation.compute([{"r": s["r"], "strategy": s["strategy"], "regime": s.get("regime"), "source": "live"} for s in seen]) if seen else {}
        for i in idx:
            t = trades[i]
            cand = sample_of(t)
            est = learner.estimate(cand)
            if est["verdict"] == "avoid":
                out[i] = (0.0, est["why"])
                continue
            f, why = float(est["size_factor"]), (est["why"] if est["size_factor"] < 1 else None)
            af, an = allocation.factor(alloc, t.get("strategy") or "?", t.get("regime") or "uncertain")
            if an:
                f, why = f * af, "; ".join(x for x in (why, an) if x)
            out[i] = (f, why)
        for i in idx:
            s = sample_of(trades[i])
            learner.add(s)
            seen.append(s)
    return out


class _Mem:
    """An in-memory cache for a walk's own trade-outcome model (never the live one's)."""

    def __init__(self) -> None:
        self.d: dict = {}

    async def get(self, key: str):
        return self.d.get(key)

    async def put(self, key: str, value) -> None:
        self.d[key] = value


async def walk_meta(trades: Sequence[dict], ml, every: int = META_EVERY) -> Tuple[List[Optional[float]], List[dict]]:
    """Each trade's win chance from a trade-outcome model trained on the trades of the earlier sessions (every `every`
    sessions), None while it does not beat the base rate out of sample (live does not use it then). And each training's
    state."""
    probs: List[Optional[float]] = [None] * len(trades)
    states: List[dict] = []
    days = _by_day(trades)
    keys = list(days)
    # A simulation's own model, in memory, never used to trade: it takes over as the live one did before MODEL_AUTO_PROMOTE
    # (an owner's approval cannot be replayed), so the comparison still measures what the layer adds.
    mm = MetaModel(ml, _Mem(), auto_promote=True)
    for b in range(0, len(keys), every):
        block = keys[b:b + every]
        prior = [sample_of(trades[i]) for k in keys[:b] for i in days[k]]
        if not prior:
            continue
        st = await mm.check(prior)
        states.append({"from": block[0], "trades": len(prior), "useful": bool(st.get("useful")), "state": st.get("state"), "note": st.get("note")})
        if not st.get("useful") or not st.get("model_id"):
            continue
        idx = [i for k in block for i in days[k]]
        for c in range(0, len(idx), 500):
            part = idx[c:c + 500]
            res = await ml.outcome_score(st["model_id"], [meta_features(sample_of(trades[i])) for i in part])
            for i, p in zip(part, res.get("probs") or []):
                probs[i] = float(p) if p is not None else None
    return probs, states


def meta_factors(trades: Sequence[dict], probs: Sequence[Optional[float]], base: Sequence[Tuple[float, Optional[str]]]) -> List[Tuple[float, Optional[str]]]:
    """The trade-outcome model's decision as decide() makes it, on top of `base` (the learning arm's factors)."""
    out = []
    for t, p, (f, why) in zip(trades, probs, base):
        if f <= 0 or p is None:
            out.append((f, why))
            continue
        be = planner.break_even(float(t.get("rr") or 0), float(t.get("cost_r") or 0))
        if p < be:
            out.append((0.0, f"trade-outcome model: {p:.0%}, under break-even {be:.0%}"))
        elif p < be + 0.05:
            out.append((f * 0.75, f"trade-outcome model: {p:.0%}, close to break-even {be:.0%}"))
        else:
            out.append((f, why))
    return out


# --- the scores -----------------------------------------------------------------------------------------------------------


def daily(trades: Sequence[dict], fs: Optional[Sequence[float]] = None) -> Dict[str, float]:
    out: Dict[str, float] = defaultdict(float)
    for i, t in enumerate(trades):
        f = 1.0 if fs is None else float(fs[i])
        if f > 0:
            out[day_of(t["entry_time"])] += float(t.get("net") or 0) * f
    return dict(out)


def score(trades: Sequence[dict], fs: Optional[Sequence[float]], days: Sequence[str], capital: float = CAPITAL) -> dict:
    """An arm's results after charges: trades, net ₹, average R per unit of risk taken (a 0.5× trade counts half), its 90%
    range, win rate, profit factor, the deepest drawdown and the daily Sharpe ratio (√250)."""
    f = np.ones(len(trades)) if fs is None else np.asarray(fs, float)
    keep = f > 0
    r = np.asarray([float(t.get("r") or 0) for t in trades], float)
    net = np.asarray([float(t.get("net") or 0) for t in trades], float) * f
    n = int(keep.sum())
    out: dict = {"trades": n, "skipped": int(len(trades) - n), "net": round(float(net.sum()), 2),
                 "return_pct": round(float(net.sum()) / capital * 100, 2)}
    if not n:
        return out | {"avg_r": None, "ci90": [None, None], "win_rate": None, "profit_factor": None, "max_drawdown": 0.0, "sharpe": None}
    w, rk = f[keep], r[keep]
    out["avg_r"] = round(float((rk * w).sum() / w.sum()), 4)
    out["ci90"] = _weighted_ci(rk, w)
    out["win_rate"] = round(float((rk > 0).mean()), 4)
    gains, losses = float(net[keep & (net > 0)].sum()), float(-net[keep & (net < 0)].sum())
    out["profit_factor"] = round(gains / losses, 3) if losses > 0 else None
    by = daily(trades, f)
    series = np.asarray([by.get(d, 0.0) for d in days], float)
    eq = np.cumsum(series)
    dd = float(np.max(np.maximum.accumulate(np.r_[0.0, eq])[1:] - eq)) if len(eq) else 0.0
    out["max_drawdown"] = round(dd, 2)
    out["max_drawdown_pct"] = round(dd / capital * 100, 2)
    sd = float(series.std(ddof=1)) if len(series) > 1 else 0.0
    out["sharpe"] = round(float(series.mean()) / sd * math.sqrt(250), 2) if sd > 0 else None
    out["worst_day"] = round(float(series.min()), 2) if len(series) else None
    return out


def _weighted_ci(r: np.ndarray, w: np.ndarray, seed: int = 7) -> List[Optional[float]]:
    """The 90% range of a weighted average R: trades resampled (1,000 draws) up to 5,000 trades, the normal
    approximation past that (then as good, and without the memory)."""
    n = len(r)
    if n < 5:
        return [None, None]
    m = float((r * w).sum() / w.sum())
    if n > 5000:
        se = math.sqrt(float((w * w * (r - m) ** 2).sum())) / float(w.sum())
        return [round(m - 1.645 * se, 4), round(m + 1.645 * se, 4)]
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, size=(1000, n))
    means = (r[pick] * w[pick]).sum(axis=1) / w[pick].sum(axis=1)
    return [round(float(np.percentile(means, 5)), 4), round(float(np.percentile(means, 95)), 4)]


def paired(base: Dict[str, float], arm: Dict[str, float], days: Sequence[str], seed: int = 7) -> dict:
    """The arm minus the base, day by day: the average change in a day's result (₹) with its 90% range (days resampled),
    the share of resamples above zero, and the total."""
    d = np.asarray([arm.get(x, 0.0) - base.get(x, 0.0) for x in days], float)
    if not len(d):
        return {"days": 0, "mean_day": None, "ci90": [None, None], "p_better": None, "total": 0.0}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(DAY_DRAWS, len(d)))].mean(axis=1)
    return {"days": len(d), "mean_day": round(float(d.mean()), 2), "ci90": [round(float(np.percentile(means, 5)), 2), round(float(np.percentile(means, 95)), 2)],
            "p_better": round(float((means > 0).mean()), 3), "total": round(float(d.sum()), 2), "days_better": int((d > 0).sum()), "days_worse": int((d < 0).sum())}


def per_trade(base: Sequence[dict], arm: Sequence[dict], days: Sequence[str], seed: int = 7) -> dict:
    """The arm's average R a trade minus the base's, with its 90% range, the days resampled (the same days for both): a
    change that only drops trades at random stays near zero, one that keeps the better ones does not."""
    ix = {d: i for i, d in enumerate(days)}
    n = len(days)
    sb, nb, sa, na = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for trades, s_, n_ in ((base, sb, nb), (arm, sa, na)):
        for t in trades:
            i = ix.get(day_of(t["entry_time"]))
            if i is not None and t.get("r") is not None:
                s_[i] += float(t["r"])
                n_[i] += 1
    if not nb.sum() or not na.sum():
        return {"avg_r": [None, None], "diff": None, "ci90": [None, None]}
    mb, ma = sb.sum() / nb.sum(), sa.sum() / na.sum()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n, size=(DAY_DRAWS, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sa[draws].sum(1) / na[draws].sum(1) - sb[draws].sum(1) / nb[draws].sum(1)
    d = d[np.isfinite(d)]
    return {"avg_r": [round(float(mb), 4), round(float(ma), 4)], "diff": round(float(ma - mb), 4),
            "ci90": [round(float(np.percentile(d, 5)), 4), round(float(np.percentile(d, 95)), 4)] if len(d) else [None, None]}


def placebo(trades: Sequence[dict], base_fs: Sequence[float], fs: Sequence[float], draws: int = PLACEBO_DRAWS, seed: int = 11) -> dict:
    """The layer against chance: within each day, the layer's factors handed to that day's trades at random (the same
    number skipped and the same sizes, the base arm's own skips kept). The share of draws that did at least as well."""
    base_fs, fs = np.asarray(base_fs, float), np.asarray(fs, float)
    net = np.asarray([float(t.get("net") or 0) for t in trades], float)
    actual = float((net * fs).sum())
    groups = [np.asarray([i for i in idx if base_fs[i] > 0]) for idx in _by_day(trades).values()]
    groups = [g for g in groups if len(g) > 1]
    rel = [fs[g] / base_fs[g] for g in groups]  # the layer's own part of each size
    rng = np.random.default_rng(seed)
    in_group = np.zeros(len(trades), bool)
    for g in groups:
        in_group[g] = True
    rest = float((net * fs)[~in_group].sum())
    better = 0
    totals = []
    for _ in range(draws):
        tot = rest
        for g, r in zip(groups, rel):
            tot += float((net[g] * base_fs[g] * rng.permutation(r)).sum())
        totals.append(tot)
        better += tot >= actual
    tt = np.asarray(totals)
    return {"draws": draws, "actual": round(actual, 2), "placebo_mean": round(float(tt.mean()), 2) if len(tt) else None,
            "share_at_least_as_good": round(better / draws, 3) if draws else None}


def _signed_rupees(x: float) -> str:
    return ("+" if x > 0 else "−" if x < 0 else "") + f"₹{abs(x):,.0f}"


def verdict(p: dict, plc: Optional[dict] = None, min_days: int = MIN_DAYS) -> Tuple[str, str]:
    if not p.get("days") or p["days"] < min_days:
        return "too_early", f"{p.get('days') or 0} sessions: at least {min_days} are needed"
    lo, hi = p["ci90"]
    chance = plc.get("share_at_least_as_good") if plc else None
    span = f"{_signed_rupees(p['mean_day'])} a day (90% range {_signed_rupees(lo)} to {_signed_rupees(hi)})"
    if lo is not None and lo > 0 and (chance is None or chance <= 0.1):
        return "helps", f"better by {span}" + (f"; random skips of the same trades did as well only {chance:.0%} of the time" if chance is not None else "")
    if hi is not None and hi < 0:
        return "hurts", f"worse by {span}"
    if lo is not None and lo > 0:
        return "fewer_trades", (f"better by {span}, but skipping the same share of trades at random did as well {chance:.0%} of the time: "
                                "it gains by trading less (charges), not by choosing better trades")
    return "unclear", f"{span}: the range includes zero"


def skipped_vs_kept(trades: Sequence[dict], base_fs: Sequence[float], fs: Sequence[float]) -> dict:
    """The trades a filter skipped against those it kept (average R after charges)."""
    sk = [float(t.get("r") or 0) for t, b, f in zip(trades, base_fs, fs) if b > 0 and f <= 0]
    kp = [float(t.get("r") or 0) for t, b, f in zip(trades, base_fs, fs) if b > 0 and f > 0]
    return {"skipped": len(sk), "skipped_avg_r": round(float(np.mean(sk)), 4) if sk else None,
            "kept": len(kp), "kept_avg_r": round(float(np.mean(kp)), 4) if kp else None,
            "resized": int(sum(1 for b, f in zip(base_fs, fs) if b > 0 and 0 < f < b))}


# --- the comparison -------------------------------------------------------------------------------------------------------


async def compare(market, sds: Dict[str, strategies.StrategyDef], symbols: Optional[List[str]] = None, days: Optional[int] = None,
                  base_plan: Optional[dict] = None, ml=None, p_dir: Optional[Callable[[str, int, str], Optional[float]]] = None,
                  progress: Optional[Callable[[str, float], None]] = None) -> dict:
    """Every arm on the same bars: each strategy backtested as traditional and with the plan (and with the models when
    `p_dir` is given), then the learner, the bandit and (with `ml`) the trade-outcome model walked over the plan's trades."""
    t0 = time.time()
    got = await backtest_arms(market, sds, symbols, days, base_plan, p_dir, progress)
    return await judge(got, ml=ml, progress=progress, t0=t0)


async def backtest_arms(market, sds: Dict[str, strategies.StrategyDef], symbols: Optional[List[str]] = None, days: Optional[int] = None,
                        base_plan: Optional[dict] = None, p_dir: Optional[Callable[[str, int, str], Optional[float]]] = None,
                        progress: Optional[Callable[[str, float], None]] = None) -> dict:
    """The backtested arms' trades (without their paths): {"arms": {traditional, plan, models}, "strategies", "problems",
    "models": whether the models were handed in}. Several of these (strategies apart) can be judged together."""
    arms: Dict[str, List[dict]] = {a: [] for a in ("traditional", "plan", "models")}
    per: Dict[str, dict] = {}
    problems: List[str] = []
    intraday = {k: sd for k, sd in sds.items() if not sd.swing and not sd.live_only}
    if not intraday:
        raise VersusError("no intraday strategy that past bars can test (swing strategies and ones that read live-only facts are left out)")
    for n_, (sid, sd) in enumerate(intraday.items()):
        if progress:
            progress(f"backtesting {sd.name}", n_ / max(1, len(intraday)) * 0.8)
        d = days or lab.DEFAULT_DAYS[sd.timeframe]
        frames, mk, lots, probs = await lab.frames_for(market, sd, symbols or lab.DEFAULT_SYMBOLS, d)
        problems += [f"{sd.name}: {x}" for x in probs[:3]]
        if not frames:
            continue
        runs = [("traditional", arm_plan("traditional", base_plan)), ("plan", arm_plan("plan", base_plan))]
        if p_dir is not None:
            runs.append(("models", arm_plan("plan", base_plan) | {"p_dir": p_dir, "models_confirm": True}))
        for arm, pl in runs:
            res = await asyncio.to_thread(lab.run_on, sd, frames, mk, lots, CAPITAL, pl)
            for t in res.get("_trades") or []:
                t.pop("path", None)
                t.update({"strategy": sid, "strategy_name": sd.name, "timeframe": sd.timeframe})
                if t.get("p_dir") is not None:
                    t["prob_up"] = t["p_dir"] if t["side"] == "long" else 1 - t["p_dir"]
                arms[arm].append(t)
        per[sid] = {"name": sd.name, "timeframe": sd.timeframe}
    return {"arms": arms, "strategies": per, "problems": problems, "models": p_dir is not None}


def merge(parts: Sequence[dict]) -> dict:
    """backtest_arms() results of different strategies as one."""
    out = {"arms": {a: [] for a in ("traditional", "plan", "models")}, "strategies": {}, "problems": [], "models": all(p.get("models") for p in parts) if parts else False}
    for p in parts:
        for a, ts in p["arms"].items():
            out["arms"][a] += ts
        out["strategies"].update(p["strategies"])
        out["problems"] += p["problems"]
    return out


def _rupees(x: float) -> str:
    return ("−" if x < 0 else "") + f"₹{abs(x):,.0f}"


def _reason(why: str) -> str:
    """The learner's reason for a skip, without its numbers: "trades with strategy = Momentum"."""
    m = re.search(r"trades with (.+?) averaged", why)
    return (m.group(1) if m else why.split(":")[0])[:80]


def _meta_note(states: Sequence[dict]) -> str:
    """Why the trade-outcome model has no arm of its own: it never acted in the walk, as live would not use it either."""
    errors = [m for m in states if m.get("state") == "error"]
    if not states:
        return "the trade-outcome model (too few earlier sessions to train on)"
    if len(errors) == len(states):
        return f"the trade-outcome model (it could not be trained: {str(errors[-1].get('note') or '')[:160]})"
    return (f"the trade-outcome model: it never beat the base rate out of sample in {len(states)} trainings, so it never acted "
            "(live does not use it then either)")


async def judge(got: dict, ml=None, progress: Optional[Callable[[str, float], None]] = None, t0: Optional[float] = None) -> dict:
    """The layers walked over the backtested arms and each judged against the arm before it."""
    t0 = t0 or time.time()
    arms, per, problems = got["arms"], got["strategies"], list(got["problems"])
    with_models = bool(got.get("models"))
    for a in arms.values():
        a.sort(key=lambda t: (t["entry_time"], t["strategy"], t["symbol"]))
    all_days = sorted({day_of(t["entry_time"]) for a in arms.values() for t in a})
    if progress:
        progress("walking the learner and the bandit day by day", 0.85)
    plan_tr = arms["plan"]
    learn = walk_learning(plan_tr)
    fs = {"traditional": [1.0] * len(arms["traditional"]), "plan": [1.0] * len(plan_tr), "learning": [f for f, _ in learn]}
    capital = CAPITAL * max(1, len(per))  # every strategy is backtested on its own capital
    meta_states: List[dict] = []
    if ml is not None and plan_tr:
        if progress:
            progress("training the trade-outcome model walk-forward", 0.9)
        try:
            probs, meta_states = await walk_meta(plan_tr, ml)
            if any(m["useful"] for m in meta_states):
                fs["meta"] = [f for f, _ in meta_factors(plan_tr, probs, learn)]
        except Exception as exc:  # noqa: BLE001 - the other layers stand without it
            problems.append(f"trade-outcome model: {str(exc)[:200]}")
    meta_note = _meta_note(meta_states) if ml is not None and "meta" not in fs else None
    trades_of = {"traditional": arms["traditional"], "plan": plan_tr, "learning": plan_tr, "meta": plan_tr, "models": arms["models"]}
    if with_models:
        fs["models"] = [1.0] * len(arms["models"])
    out_arms, dailies = {}, {}
    for a in ARMS:
        if a not in fs:
            continue
        out_arms[a] = {"label": ARM_TEXT[a], **score(trades_of[a], fs[a], all_days, capital)}
        dailies[a] = daily(trades_of[a], fs[a])
    layers = []
    for a, b in LAYERS:
        if a not in fs or b not in fs:
            continue
        p = paired(dailies[b], dailies[a], all_days)
        plc = placebo(plan_tr, fs[b], fs[a]) if a in FILTERS else None
        v, why = verdict(p, plc)
        pt = per_trade(trades_of[b], trades_of[a], all_days) if a not in FILTERS else None
        if v == "helps" and pt is not None and not (pt["ci90"][0] is not None and pt["ci90"][0] > 0):
            # It changes which trades are taken (no placebo can pair them): better days with trades not clearly better on
            # average come from taking fewer of them, which a random cut of as many trades would also do.
            ra, rb = pt["avg_r"][1], pt["avg_r"][0]
            v, why = "fewer_trades", (why + f"; but its trades average {ra:+.2f}R against {rb:+.2f}R ({out_arms[a]['trades']:,} trades against "
                                            f"{out_arms[b]['trades']:,}; the change a trade {pt['ci90'][0]:+.2f}R to {pt['ci90'][1]:+.2f}R): "
                                            "it gains by taking fewer trades, not better ones")
        row = {"layer": a, "against": b, "label": ARM_TEXT[a], "paired": p, "placebo": plc, "verdict": v, "why": why,
               "avg_r": [out_arms[b].get("avg_r"), out_arms[a].get("avg_r")]}
        if a in FILTERS:
            row["filter"] = skipped_vs_kept(plan_tr, fs[b], fs[a])
        else:
            row["per_trade"] = pt
        layers.append(row)
    top = "meta" if "meta" in fs else "learning"
    p = paired(dailies["traditional"], dailies[top], all_days)
    v, why = verdict(p)
    if v == "helps" and not any(x["verdict"] == "helps" for x in layers):
        v, why = "fewer_trades", why + "; but no layer beat its own test: the gain is from trading less, not from choosing or managing trades better"
    still_loses = (out_arms[top].get("net") or 0) < 0
    if still_loses:
        why += (f". It still loses money: {_rupees(out_arms[top]['net'])} after charges ({out_arms[top]['avg_r']:+.2f}R a trade) against "
                f"{_rupees(out_arms['traditional']['net'])} for the traditional rules: it loses less, it does not make money")
    overall = {"against": "traditional", "arm": top, "paired": p, "verdict": v, "why": why, "still_loses": still_loses}
    by_strategy = []
    for sid, info in per.items():
        row = {"strategy": sid, **info}
        for a in ("traditional", "plan", top):
            idx = [i for i, t in enumerate(trades_of[a]) if t["strategy"] == sid]
            row[a] = score([trades_of[a][i] for i in idx], [fs[a][i] for i in idx], all_days)  # its own capital
        by_strategy.append(row)
    by_strategy.sort(key=lambda r: -(r[top].get("net") or 0))
    reasons = defaultdict(int)
    for f, why in learn:
        if f <= 0 and why:
            reasons[_reason(why)] += 1
    return {"at": time.time(), "seconds": round(time.time() - t0, 1), "sessions": len(all_days),
            "period": [all_days[0], all_days[-1]] if all_days else None, "strategies": len(per), "arms": out_arms, "layers": layers, "overall": overall,
            "by_strategy": by_strategy, "meta_trainings": meta_states, "skip_reasons": dict(sorted(reasons.items(), key=lambda x: -x[1])[:8]),
            "problems": problems[:20], "left_out": ["the LLM's morning outlook (no past mornings to read)", "news shocks and events (no past headlines here)",
                                                     "the free slots and best-signal choice (every arm takes all its signals)"]
            + ([] if with_models else ["the direction models (each stock's models trained every morning: run as a separate experiment)"])
            + ([] if ml is not None else ["the trade-outcome model (needs the ML server)"]) + ([meta_note] if meta_note else [])}


# --- the live record ------------------------------------------------------------------------------------------------------


def _mean_ci(x: Sequence[float], seed: int = 7) -> Tuple[Optional[float], List[Optional[float]]]:
    a = np.asarray(x, float)
    if not len(a):
        return None, [None, None]
    if len(a) < 5:
        return round(float(a.mean()), 4), [None, None]
    rng = np.random.default_rng(seed)
    m = a[rng.integers(0, len(a), size=(DAY_DRAWS, len(a)))].mean(axis=1)
    return round(float(a.mean()), 4), [round(float(np.percentile(m, 5)), 4), round(float(np.percentile(m, 95)), 4)]


def live_filters(samples: Sequence[dict]) -> dict:
    """The live and replayed traders' own record: every signal a check refused, followed to its outcome at its own stop,
    target and time (shadow samples, after estimated charges), by the check that refused it, against the trades taken.
    A check that saves money refuses signals that do worse than the ones taken; an AI check that refuses signals as good
    as the taken ones only trades less."""
    taken = [float(s["r"]) for s in samples if s.get("source") in ("live", "replay") and s.get("r") is not None]
    t_avg, t_ci = _mean_ci(taken)
    by: Dict[str, List[float]] = defaultdict(list)
    for s in samples:
        if s.get("source") == "shadow" and s.get("rejected_at") and s.get("r") is not None:
            by[str(s["rejected_at"])].append(float(s["r"]))
    rows = []
    rng = np.random.default_rng(5)
    for stage, rs in sorted(by.items(), key=lambda x: -len(x[1])):
        avg, ci = _mean_ci(rs)
        row = {"stage": stage, "label": STAGE_TEXT.get(stage, stage), "ai": stage in AI_STAGES, "refused": len(rs), "avg_r": avg, "ci90": ci,
               "share_losing": round(sum(x < 0 for x in rs) / len(rs), 3)}
        if len(rs) >= MIN_SHADOWS and len(taken) >= MIN_SHADOWS:
            a, b = np.asarray(taken), np.asarray(rs)
            diffs = a[rng.integers(0, len(a), size=(DAY_DRAWS, len(a)))].mean(axis=1) - b[rng.integers(0, len(b), size=(DAY_DRAWS, len(b)))].mean(axis=1)
            lo, hi = float(np.percentile(diffs, 5)), float(np.percentile(diffs, 95))
            row["taken_minus_refused"] = [round(lo, 4), round(hi, 4)]
            row["verdict"] = "saves" if lo > 0 else "costs" if hi < 0 else "unclear"
        else:
            row["verdict"] = "too_early"
        rows.append(row)
    return {"taken": len(taken), "taken_avg_r": t_avg, "taken_ci90": t_ci, "checks": rows, "min": MIN_SHADOWS}


# --- the comparison as a background job -----------------------------------------------------------------------------------

LAST_KEY = "versus:last"
RUNS_KEY = "versus:runs"
DEFAULT_DAYS = 120  # calendar days of bars for every strategy (about 80 sessions: the learner needs weeks to say anything)


class Comparisons:
    """One comparison at a time, outside the market's busy hours (it backtests every strategy twice), its result kept."""

    def __init__(self, services, cache, clock: Callable[[], float] = time.time) -> None:
        self.services = services
        self.cache = cache
        self.clock = clock
        self.task: Optional[asyncio.Task] = None
        self.status: dict = {"state": "idle"}

    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    async def start(self, strategy_ids: Optional[List[str]], symbols: Optional[List[str]], days: Optional[int], trade_outcome: bool = True,
                    base_plan: Optional[dict] = None, default_ids: Optional[List[str]] = None) -> dict:
        from .pipelines import quiet_hours

        if self.running():
            raise VersusError("a comparison is already running", 409)
        if quiet_hours(self.clock()):
            raise VersusError("it backtests every strategy twice: run it after 15:45 or before 08:45 IST, or at the weekend, so the live "
                              "traders keep the server", 409)
        ids = list(dict.fromkeys(strategy_ids or default_ids or strategies.DEFAULT_INTRADAY))
        rows = await store.load_strategies(ids)
        sds: Dict[str, strategies.StrategyDef] = {}
        skipped = []
        for sid in ids:
            row = rows.get(sid)
            if row is None:
                skipped.append(f"{sid}: not found")
                continue
            sd = strategies.parse(row.definition)
            if sd.swing or sd.live_only:
                skipped.append(f"{sd.name}: {'a swing strategy' if sd.swing else 'reads live-only facts'}")
                continue
            sds[sid] = sd
        if not sds:
            raise VersusError("none of these strategies can be tested on past intraday bars" + (f" ({'; '.join(skipped[:4])})" if skipped else ""))
        d = int(days or DEFAULT_DAYS)
        self.status = {"state": "running", "started_at": self.clock(), "progress": 0.0, "step": "loading bars", "strategies": len(sds),
                       "days": d, "symbols": symbols or lab.DEFAULT_SYMBOLS, "skipped": skipped}
        ml = self.services.ml if trade_outcome else None

        def prog(what: str, x: float) -> None:
            self.status.update({"step": what, "progress": round(x, 3)})

        async def run() -> None:
            try:
                res = await compare(self.services.market, sds, symbols, d, base_plan, ml=ml, progress=prog)
                res["request"] = {"strategies": list(sds), "symbols": symbols or lab.DEFAULT_SYMBOLS, "days": d, "trade_outcome": trade_outcome,
                                  "skipped": skipped}
                await self.cache.put(LAST_KEY, store.clean(res))
                runs = await self.cache.get(RUNS_KEY) or []
                runs = (runs + [{"at": res["at"], "sessions": res["sessions"], "period": res["period"], "strategies": res["strategies"],
                                 "overall": {k: res["overall"][k] for k in ("verdict", "why")},
                                 "layers": [{"layer": x["layer"], "verdict": x["verdict"]} for x in res["layers"]]}])[-10:]
                await self.cache.put(RUNS_KEY, store.clean(runs))
                self.status = {"state": "done", "finished_at": self.clock(), "seconds": res["seconds"]}
            except asyncio.CancelledError:
                self.status = {"state": "cancelled", "finished_at": self.clock()}
                raise
            except Exception as exc:  # noqa: BLE001 - said on the page
                logger.exception("the AI-vs-traditional comparison failed")
                self.status = {"state": "failed", "finished_at": self.clock(), "error": str(exc)[:300]}

        self.task = asyncio.create_task(run(), name="ai-vs-traditional")
        return self.status

    async def view(self) -> dict:
        return {"status": self.status, "last": await self.cache.get(LAST_KEY), "runs": await self.cache.get(RUNS_KEY) or [],
                "live": live_filters(await store.samples()), "arms": ARM_TEXT}

    async def stop(self) -> None:
        if self.running():
            self.task.cancel()
