"""
Research on the intelligence engines: does an engine help, and do the patterns it finds lead anywhere? Studies only:
nothing here changes a strategy, a mode or a trade. An engine is made CONFIRMATION or MANDATORY by the owner, after a
study says it helps.

Feature contribution (contribution): one strategy's backtest trades (net of charges and slippage), split by whether
each engine agreed with the trade's direction at its signal bar (what MANDATORY would have required). The difference
in average R between agreeing and disagreeing trades is tested with sessions resampled together (a session's trades
move together), in both halves of the test period apart, with the Benjamini-Hochberg correction across the engines.
The ablation re-runs the whole backtest with each engine MANDATORY (exact: a skipped trade frees its symbol for a later
signal, as live).

Pattern performance (pattern_study): every event an engine reports (a candle pattern, a sweep, a breakout and its
retest, a change of character, an order block or fair value gap retest, a chart pattern's confirmation) followed by the
same fixed trade: in at the next bar's open, stop 1 ATR, target TARGET_ATR ATR, out at HORIZON bars or the session's
end, charges and slippage deducted. Compared with the same trade from random bars of the same symbols and sessions,
first part of the period (in sample) and last part (out of sample) apart, Benjamini-Hochberg across all events.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..research import stats as S
from ..trading.indicators import IST_OFFSET, Frame
from . import candlestick, chart_patterns, fair_value_gap, liquidity, price_action, smart_money, stop_check
from .base import MANDATORY
from .registry import MODULES, PER_BAR, agree, features

logger = logging.getLogger("intelligence")

MIN_TRADES = 30  # each side of a split, before a verdict
Q = 0.10  # false discovery rate
TARGET_ATR, HORIZON = 2.0, 12
COST_BPS = 8.0  # per side: about 3 bps slippage + 5 bps intraday charges (round trip 16 bps, as the backtests' equity intraday)


def _day(t) -> int:
    return int((int(t) + IST_OFFSET) // 86400)


def _halves(days: np.ndarray) -> np.ndarray:
    """True for the first half of the sessions (by date)."""
    u = np.unique(days)
    if len(u) < 2:
        return np.ones(len(days), bool)
    return days <= u[len(u) // 2 - 1]


def _stat(r: np.ndarray, days: np.ndarray) -> dict:
    if not len(r):
        return {"n": 0, "avg_r": None, "win_rate": None, "total_r": 0.0}
    return {"n": int(len(r)), "avg_r": round(float(r.mean()), 4), "win_rate": round(float((r > 0).mean()), 3), "total_r": round(float(r.sum()), 2),
            "sessions": int(len(np.unique(days)))}


# --- feature contribution -----------------------------------------------------------------------------------------------


def _at(sd, frames: Dict[str, Frame], trades: List[dict]):
    """For each trade: its frame, the intel frame and bar the engines were read at (the signal bar's last finished bar
    of intelligence_tf)."""
    pos: Dict[str, Dict[int, int]] = {s: {int(t): k for k, t in enumerate(f.t)} for s, f in frames.items()}
    out = []
    for t in trades:
        f = frames.get(t["symbol"])
        i = pos.get(t["symbol"], {}).get(int(t["signal_time"]))
        if f is None or i is None:
            out.append(None)
            continue
        g, idx = sd._intel_frame(f)
        j = int(idx[i]) if len(idx) else -1
        out.append((t["symbol"], f, i, g, j))
    return out


def contribution(sd, frames: Dict[str, Frame], trades: List[dict], exact: Optional[Dict[str, dict]] = None, base: Optional[dict] = None) -> dict:
    """Each engine's contribution to this strategy's trades (see the module text). exact: engine -> the backtest
    re-run with it MANDATORY (its score), base: the strategy's own score."""
    where = _at(sd, frames, trades)
    keep = [k for k, w in enumerate(where) if w is not None and w[4] >= 0]
    tr = [trades[k] for k in keep]
    ws = [where[k] for k in keep]
    r = np.array([float(t["r"]) for t in tr])
    days = np.array([_day(t["entry_time"]) for t in tr])
    first = _halves(days)
    agree_cache: Dict[tuple, Dict[str, np.ndarray]] = {}
    known_cache: Dict[tuple, Dict[str, np.ndarray]] = {}
    engines = [k for k in PER_BAR if MODULES[k].rule is not None]
    rows = []
    for k in engines:
        ag = np.zeros(len(tr), bool)
        kn = np.zeros(len(tr), bool)
        for n, (sym, f, i, g, j) in enumerate(ws):
            side = tr[n]["side"]
            ck = (sym, side)
            if ck not in agree_cache:
                agree_cache[ck] = agree(g, side, engines)
            if sym not in known_cache:
                known_cache[sym] = {e: sd.intel_known(f, e) for e in engines}
            ag[n] = bool(agree_cache[ck][k][j])
            kn[n] = bool(known_cache[sym][k][i])
        yes, no = ag & kn, ~ag & kn
        d = S.diff_bootstrap(r[yes], days[yes], r[no], days[no])
        rev = S.diff_bootstrap(r[no], days[no], r[yes], days[yes])
        h = []
        for part in (first, ~first):
            a, b = r[yes & part], r[no & part]
            h.append(round(float(a.mean() - b.mean()), 4) if len(a) and len(b) else None)
        row = {"engine": k, "label": MODULES[k].label, "quality": MODULES[k].quality, "agree": _stat(r[yes], days[yes]), "disagree": _stat(r[no], days[no]),
               "unknown": int((~kn).sum()), "diff_r": None if d["diff"] is None else round(d["diff"], 4),
               "ci90": [None if x is None else round(x, 4) for x in d["ci"]], "p": d["p"], "p_hurts": rev["p"], "halves": h}
        if MODULES[k].level_check is not None:
            row["note"] = ("on the bars its condition only says the zones are known; its real test (a zone before the target) needs the "
                           "trade's own levels: read the mandatory backtest")
        if exact and k in exact:
            row["mandatory_backtest"] = exact[k]
        rows.append(row)
    adj = S.bh([x["p"] for x in rows], Q)
    adj_h = S.bh([x["p_hurts"] for x in rows], Q)
    for n, row in enumerate(rows):
        row["q"], row["q_hurts"] = round(float(adj["q"][n]), 4), round(float(adj_h["q"][n]), 4)
        h = row["halves"]
        if row["agree"]["n"] < MIN_TRADES or row["disagree"]["n"] < MIN_TRADES:
            row["verdict"], row["why"] = "too_few", f"needs {MIN_TRADES} trades each way (has {row['agree']['n']} / {row['disagree']['n']})"
        elif row["q"] <= Q and all(x is not None and x > 0 for x in h):
            row["verdict"], row["why"] = "helps", "agreeing trades did better, in both halves of the period, after the correction for testing every engine"
        elif row["q_hurts"] <= Q and all(x is not None and x < 0 for x in h):
            row["verdict"], row["why"] = "hurts", "agreeing trades did worse, in both halves, after the correction"
        else:
            row["verdict"], row["why"] = "no_evidence", "no difference that holds in both halves and survives the correction"
    rows.sort(key=lambda x: (x["verdict"] != "helps", x["q"]))
    return {"trades": len(tr), "skipped": len(trades) - len(tr), "sessions": int(len(np.unique(days))) if len(days) else 0, "base": base,
            "engines": rows, "features": _feature_links(ws, tr, r, first), "stop_placement": stop_placement(tr, r, days),
            "method": "net R per trade; agree = the engine's MANDATORY condition held for the trade's side at its signal; difference tested with "
                      "sessions resampled together (90% range), in each half of the period, Benjamini-Hochberg at q = 0.10 across engines; "
                      "the mandatory backtest is the whole test re-run with that engine mandatory",
            "note": "a study, not a setting: the owner chooses an engine's mode. A verdict of helps on one period is a reason for a forward "
                    "paper test, not for real money."}


def stop_placement(tr: List[dict], r: np.ndarray, days: np.ndarray) -> dict:
    """The trades by where their stop sat against the structure (stop_check, recorded with each backtest trade): did
    stops inside the structure do worse than stops at it? Descriptive plus one bootstrap test; the stop is never moved."""
    v = np.array([((t.get("stop_check") or {}).get("verdict") or "unknown") for t in tr])
    by = {k: _stat(r[v == k], days[v == k]) for k in stop_check.VERDICTS}
    inside, at = v == "inside_structure", v == "at_structure"
    out = {"by_verdict": by, "diff_inside_minus_at_r": None, "ci90": [None, None], "p_worse": None}
    if inside.sum() >= MIN_TRADES and at.sum() >= MIN_TRADES:
        d = S.diff_bootstrap(r[at], days[at], r[inside], days[inside])  # at minus inside: > 0 = inside did worse
        out.update({"diff_inside_minus_at_r": None if d["diff"] is None else round(-d["diff"], 4),
                    "ci90": [None if x is None else round(-x, 4) for x in reversed(d["ci"])], "p_worse": d["p"]})
        out["verdict"] = "inside_worse" if d["p"] is not None and d["p"] <= 0.05 else "no_evidence"
    else:
        out["verdict"] = "too_few"
    out["note"] = ("where the stop sat against the last confirmed swing (stop_check): report only, nothing is moved; a difference is a "
                   "reason to study the stop rule, not to change stops automatically")
    return out


def _feature_links(ws, tr, r, first) -> List[dict]:
    """Each engine number's rank correlation with the trade's R, in each half (descriptive: not a test)."""
    if len(tr) < MIN_TRADES:
        return []
    rows: Dict[str, List[Optional[float]]] = {}
    for n, (sym, f, i, g, j) in enumerate(ws):
        for k, v in features(g, j).items():
            rows.setdefault(k, [None] * len(tr))[n] = v
    out = []
    for k, vals in rows.items():
        x = np.array([np.nan if v is None else v for v in vals], float)
        res = {"feature": k, "known": int(np.isfinite(x).sum())}
        for name, part in (("first_half", first), ("second_half", ~first)):
            m = part & np.isfinite(x)
            if m.sum() < 20 or np.nanstd(x[m]) == 0:
                res[name] = None
                continue
            xr = np.argsort(np.argsort(x[m]))
            rr = np.argsort(np.argsort(r[m]))
            res[name] = round(float(np.corrcoef(xr, rr)[0, 1]), 3)
        if res.get("first_half") is not None and res.get("second_half") is not None:
            res["same_sign"] = (res["first_half"] > 0) == (res["second_half"] > 0)
            out.append(res)
    out.sort(key=lambda x: -min(abs(x["first_half"]), abs(x["second_half"])) if x["same_sign"] else 0)
    return out[:30]


def with_mandatory(sd, engine: str):
    """A copy of the strategy with this engine MANDATORY (for the ablation; never saved)."""
    from ..trading.strategy import StrategyDef

    from .registry import _STUDY

    d = sd.model_dump(mode="json")
    d["intelligence"] = {**(d.get("intelligence") or {}), engine: MANDATORY}
    token = _STUDY.set(True)
    try:
        return StrategyDef(**d)
    finally:
        _STUDY.reset(token)


# --- pattern performance -------------------------------------------------------------------------------------------------


def events() -> List[Tuple[str, str, int, str, dict, str]]:
    """(event, engine, side, indicator, params, output) for every event studied."""
    out = []
    for k in candlestick.BULLISH:
        out.append((k.upper(), "candlestick_patterns", 1, k, {}, "signal"))
    for k in candlestick.BEARISH:
        out.append((k.upper(), "candlestick_patterns", -1, k, {}, "signal"))
    for k in price_action.BULL_EVENTS:
        out.append(("PA_" + k.upper(), "price_action", 1, "price_action", price_action.PARAMS, k))
    for k in price_action.BEAR_EVENTS:
        out.append(("PA_" + k.upper(), "price_action", -1, "price_action", price_action.PARAMS, k))
    for name, (ind, p, o) in smart_money.EVENTS.items():
        out.append((name, "market_structure", 1 if name.endswith("UP") else -1, ind, p, o))
    out += [("MSS_UP", "smart_money_concepts", 1, "smc", smart_money.P_SMC, "mss_up"), ("MSS_DOWN", "smart_money_concepts", -1, "smc", smart_money.P_SMC, "mss_down"),
            ("ORDER_BLOCK_RETEST_BULL", "smart_money_concepts", 1, "smc_blocks", smart_money.P_BLK, "bull_retest"),
            ("ORDER_BLOCK_RETEST_BEAR", "smart_money_concepts", -1, "smc_blocks", smart_money.P_BLK, "bear_retest"),
            ("BREAKER_RETEST_BULL", "smart_money_concepts", 1, "smc_blocks", smart_money.P_BLK, "bull_breaker_retest"),
            ("BREAKER_RETEST_BEAR", "smart_money_concepts", -1, "smc_blocks", smart_money.P_BLK, "bear_breaker_retest"),
            ("FVG_RETEST_BULL", "fair_value_gap", 1, "fvg_zones", fair_value_gap.PARAMS, "bull_retest"),
            ("FVG_RETEST_BEAR", "fair_value_gap", -1, "fvg_zones", fair_value_gap.PARAMS, "bear_retest"),
            ("SSL_SWEEP", "liquidity", 1, "liquidity", liquidity.PARAMS, "ssl_swept"), ("BSL_SWEEP", "liquidity", -1, "liquidity", liquidity.PARAMS, "bsl_swept"),
            ("EQL_SWEEP", "liquidity", 1, "liquidity", liquidity.PARAMS, "eql_swept"), ("EQH_SWEEP", "liquidity", -1, "liquidity", liquidity.PARAMS, "eqh_swept")]
    for name, spec in chart_patterns.CONFIRMS.items():
        out.append((name, "chart_patterns", spec[3], "@chart", {}, name))
    return out


def _event_bars(f: Frame, ind: str, params: dict, out: str) -> np.ndarray:
    if ind == "@chart":  # a chart pattern's confirmation bar (its life is tracked; only the confirming bar is the event)
        tr = chart_patterns.track(f, out)
        return (tr["status"] == chart_patterns.CONFIRMED) & (tr["bar"] == np.arange(f.n))
    return np.nan_to_num(f.get(ind, params, out)) > 0


def outcome(f: Frame, i: int, side: int, target_atr: float = TARGET_ATR, horizon: int = HORIZON, cost_bps: float = COST_BPS) -> Optional[float]:
    """R of the fixed trade after the event at bar i (stop 1 ATR at the event, target target_atr ATR, in at the next
    open, out at `horizon` bars or the session's last bar; a bar that touches both: the stop). None: no trade (the
    event is a session's last bar, or no ATR yet)."""
    a = f.get("atr", {"period": 14})[i]
    e = i + 1
    if e >= f.n or not np.isfinite(a) or a <= 0 or f.day[e] != f.day[i]:
        return None
    entry = float(f.open[e])
    stop, target = entry - side * a, entry + side * target_atr * a
    end = e + horizon - 1
    j = e
    exit_px = None
    while j < f.n and j <= end and f.day[j] == f.day[e]:
        hit_stop = f.low[j] <= stop if side > 0 else f.high[j] >= stop
        hit_tgt = f.high[j] >= target if side > 0 else f.low[j] <= target
        if hit_stop:
            exit_px = stop
            break
        if hit_tgt:
            exit_px = target
            break
        j += 1
    if exit_px is None:
        j = min(j, f.n) - 1
        exit_px = float(f.close[j])
    cost = 2 * cost_bps / 1e4 * entry
    return (side * (exit_px - entry) - cost) / a


def pattern_study(frames: Dict[str, Frame], start_ts: int = 0, target_atr: float = TARGET_ATR, horizon: int = HORIZON, cost_bps: float = COST_BPS,
                  seed: int = 7, progress: Optional[Callable[[float], None]] = None) -> dict:
    rng = np.random.default_rng(seed)
    evs = events()
    res: Dict[str, dict] = {}
    rand: Dict[int, Tuple[List[float], List[int]]] = {1: ([], []), -1: ([], [])}
    all_days: List[int] = []
    for n_f, (sym, f) in enumerate(frames.items()):
        ok = (f.t >= start_ts) & (np.arange(f.n) >= 140)  # the engines' warm-up and the test period
        all_days += [int(d) for d in np.unique(f.day[ok])]
        for name, mid, side, ind, params, out in evs:
            try:
                hit = _event_bars(f, ind, params, out) & ok
            except Exception as exc:  # noqa: BLE001 - one detector failing is reported, not raised
                logger.warning("pattern study: event=%s symbol=%s error=%s: %s", name, sym, type(exc).__name__, exc)
                continue
            row = res.setdefault(name, {"event": name, "engine": mid, "side": "long" if side > 0 else "short", "r": [], "days": []})
            for i in np.flatnonzero(hit):
                x = outcome(f, int(i), side, target_atr, horizon, cost_bps)
                if x is not None:
                    row["r"].append(x)
                    row["days"].append(int(f.day[i]))
        # The random baseline: the same trade from random bars of this symbol and period, each side.
        cand = np.flatnonzero(ok)
        if len(cand):
            for side in (1, -1):
                for i in rng.choice(cand, size=min(len(cand), 400), replace=False):
                    x = outcome(f, int(i), side, target_atr, horizon, cost_bps)
                    if x is not None:
                        rand[side][0].append(x)
                        rand[side][1].append(int(f.day[i]))
        if progress:
            progress((n_f + 1) / max(1, len(frames)))
    u = np.unique(all_days)
    cut = u[int(len(u) * 0.6) - 1] if len(u) >= 5 else (u[-1] if len(u) else 0)  # first 60% of sessions in sample
    base = {s: (np.array(v[0]), np.array(v[1])) for s, v in rand.items()}
    rows = []
    for name, row in res.items():
        r, d = np.array(row.pop("r"), float), np.array(row.pop("days"), int)
        br, bd = base[1 if row["side"] == "long" else -1]
        vs = S.diff_bootstrap(r, d, br, bd)
        ins, oos = d <= cut, d > cut
        br_oos = br[bd > cut] if (bd > cut).any() else br
        row.update({**_stat(r, d), "random_avg_r": round(float(br.mean()), 4) if len(br) else None, "vs_random": None if vs["diff"] is None else round(vs["diff"], 4),
                    "ci90": [None if x is None else round(x, 4) for x in vs["ci"]], "p": vs["p"],
                    "in_sample": _stat(r[ins], d[ins]), "out_of_sample": _stat(r[oos], d[oos]),
                    "oos_vs_random": round(float(r[oos].mean() - br_oos.mean()), 4) if oos.any() and len(br_oos) else None})
        rows.append(row)
    adj = S.bh([x["p"] for x in rows], Q)
    for n, row in enumerate(rows):
        row["q"] = round(float(adj["q"][n]), 4)
        if row["n"] < MIN_TRADES:
            row["verdict"] = "too_few"
        elif row["q"] <= Q and (row["oos_vs_random"] or 0) > 0 and (row["out_of_sample"]["avg_r"] or 0) > 0:
            row["verdict"] = "edge_candidate"
        elif (row["avg_r"] or 0) > 0 and (row["vs_random"] or 0) > 0:
            row["verdict"] = "not_significant"
        else:
            row["verdict"] = "no_edge"
    rows.sort(key=lambda x: (x["verdict"] != "edge_candidate", x["q"]))
    return {"events": rows, "symbols": len(frames), "sessions": int(len(u)), "in_sample_until_day": int(cut) if len(u) else None,
            "random": {("long" if s > 0 else "short"): _stat(*base[s]) for s in base},
            "trade": {"entry": "next bar's open", "stop_atr": 1.0, "target_atr": target_atr, "horizon_bars": horizon, "cost_bps_per_side": cost_bps,
                      "both_touched": "stop first (the conservative reading)", "session_end": "out at the session's last bar"},
            "method": "every event followed by the same fixed trade; compared with that trade from random bars of the same symbols and period "
                      "(sessions resampled together, 90% range); first 60% of sessions in sample, the rest out of sample; Benjamini-Hochberg at "
                      "q = 0.10 across every event",
            "note": "an edge candidate is a reason for a forward paper test of a strategy built on it, not a signal to trade."}


# --- the studies as background jobs -------------------------------------------------------------------------------------

PATTERNS_KEY = "intel:patterns:last"
CONTRIB_PREFIX = "intel:contribution:"


class StudyError(Exception):
    def __init__(self, msg: str, status: int = 400) -> None:
        super().__init__(msg)
        self.status = status


class Studies:
    """One study at a time, outside the market's busy hours (they backtest and read every engine on weeks of bars)."""

    def __init__(self, services, cache, clock: Callable[[], float] = time.time) -> None:
        self.services = services
        self.cache = cache
        self.clock = clock
        self.task: Optional[asyncio.Task] = None
        self.status: dict = {"state": "idle"}

    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def _check(self) -> None:
        from ..trading.pipelines import quiet_hours

        if self.running():
            raise StudyError(f"a study is already running ({self.status.get('kind')})", 409)
        if quiet_hours(self.clock()):
            raise StudyError("studies read every engine on weeks of bars: run them after 15:45 or before 08:45 IST, or at the weekend, so the "
                             "live traders keep the server", 409)

    def _launch(self, kind: str, coro_fn, **info) -> dict:
        self.status = {"state": "running", "kind": kind, "started_at": self.clock(), "progress": 0.0, "step": "loading bars", **info}

        async def run() -> None:
            try:
                await coro_fn()
                self.status = {"state": "done", "kind": kind, "finished_at": self.clock(), **info}
            except asyncio.CancelledError:
                self.status = {"state": "cancelled", "kind": kind, "finished_at": self.clock()}
                raise
            except Exception as exc:  # noqa: BLE001 - said on the page
                logger.exception("intelligence study failed: kind=%s", kind)
                self.status = {"state": "failed", "kind": kind, "finished_at": self.clock(), "error": str(exc)[:300], **info}

        self.task = asyncio.create_task(run(), name=f"intel-{kind}")
        return self.status

    def _prog(self, step: str, x: float) -> None:
        self.status.update({"step": step, "progress": round(x, 3)})

    async def start_contribution(self, sid: str, sd, symbols: Optional[List[str]], days: Optional[int], plan: Optional[dict], exact: bool = True) -> dict:
        from ..trading import lab, store

        self._check()
        if sd.swing or sd.live_only:
            raise StudyError("this strategy cannot be backtested on past intraday bars")
        d = int(days or lab.DEFAULT_DAYS[sd.timeframe])

        async def go() -> None:
            frames, mk, lots, problems = await lab.frames_for(self.services.market, sd, symbols or lab.DEFAULT_SYMBOLS, d)
            if not frames:
                raise StudyError("no bars could be loaded: " + "; ".join(problems[:4]))
            self._prog("backtest", 0.1)
            base = await asyncio.to_thread(lab.run_on, sd, frames, mk, lots, 1_000_000, plan)
            ex: Dict[str, dict] = {}
            if exact:
                eng = [k for k in PER_BAR if MODULES[k].rule is not None and (sd.intelligence or {}).get(k) != MANDATORY]
                for n, k in enumerate(eng):
                    self._prog(f"backtest with {MODULES[k].label} mandatory", 0.1 + 0.8 * n / max(1, len(eng)))
                    r = await asyncio.to_thread(lab.run_on, with_mandatory(sd, k), frames, mk, lots, 1_000_000, plan)
                    ex[k] = _score(r)
            self._prog("contribution", 0.95)
            res = await asyncio.to_thread(contribution, sd, frames, base["_trades"], ex, _score(base))
            res.update({"strategy": sid, "name": sd.name, "at": self.clock(), "days": d, "symbols": sorted(frames), "problems": problems,
                        "modes": dict(sd.intelligence or {})})
            await self.cache.put(CONTRIB_PREFIX + sid, store.clean(res))

        return self._launch("contribution", go, strategy=sid, days=d)

    async def start_patterns(self, symbols: Optional[List[str]], days: Optional[int], timeframe: str = "5m", target_atr: float = TARGET_ATR,
                             horizon: int = HORIZON) -> dict:
        from ..trading import lab, store
        from ..trading.strategy import BUILTINS, StrategyDef

        self._check()
        sd = StrategyDef(**{**BUILTINS["ema-crossover"], "timeframe": timeframe, "instruments": "stocks"})
        d = int(days or lab.DEFAULT_DAYS[timeframe])

        async def go() -> None:
            frames, mk, lots, problems = await lab.frames_for(self.services.market, sd, symbols or lab.DEFAULT_SYMBOLS, d)
            if not frames:
                raise StudyError("no bars could be loaded: " + "; ".join(problems[:4]))
            res = await asyncio.to_thread(pattern_study, frames, int(mk.get("start_ts") or 0), target_atr, horizon, COST_BPS, 7,
                                          lambda x: self._prog("reading events", 0.1 + 0.85 * x))
            res.update({"at": self.clock(), "days": d, "timeframe": timeframe, "symbols_list": sorted(frames), "problems": problems})
            await self.cache.put(PATTERNS_KEY, store.clean(res))

        return self._launch("patterns", go, days=d, timeframe=timeframe)

    async def view(self) -> dict:
        return {"status": self.status, "patterns": await self.cache.get(PATTERNS_KEY),
                "contributions": {k.removeprefix(CONTRIB_PREFIX): {x: v.get(x) for x in ("name", "at", "trades", "sessions")}
                                  for k, v in (await self.cache.prefix(CONTRIB_PREFIX)).items() if isinstance(v, dict)}}

    async def stop(self) -> None:
        if self.running():
            self.task.cancel()


def _score(res: dict) -> dict:
    t = res.get("_trades") or []
    r = np.array([float(x["r"]) for x in t]) if t else np.zeros(0)
    return {"trades": len(t), "avg_r": round(float(r.mean()), 4) if len(r) else None, "total_r": round(float(r.sum()), 2) if len(r) else 0.0,
            "win_rate": round(float((r > 0).mean()), 3) if len(r) else None, "verdict": res.get("verdict"),
            "net": round(float(sum(float(x.get("net") or 0) for x in t)), 2)}
