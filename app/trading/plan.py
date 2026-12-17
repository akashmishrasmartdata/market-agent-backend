"""
The trade plan. For every trade the agent chooses its own reward to risk (1:1, 1:2, 1:3 or more) and how long to hold
it from the setup's quality, the market and its own record; then, while the trade is open, it checks the trade against
that plan every minute and acts before the stop when the plan is not working (or lets a working trade run further).

Pure functions: the engine hands them numbers and gets back decisions with their reasons in words, so every change to
a trade is recorded and can be explained. Nothing here can make a trade riskier than the risk engine allows: a target
under the least reward to risk still has to pass its expected-value check (risk.py), and a stop only ever tightens.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field

STEP = 0.5  # targets are chosen in half-R steps
REACH = 1.2  # a target is "within reach" up to 1.2 typical moves in the time available (roughly a one-in-four chance of touching it)
HOLD_ROOM = 3.0  # held about three times the time a typical move takes to get there (better than even odds of touching it)


class PlanSettings(BaseModel):
    adaptive: bool = Field(default=True, description="Choose each trade's reward to risk (1:1 to 1:4) and holding time from the setup, the market and the record")
    manage: bool = Field(default=True, description="Check open trades against their plan every minute: exit early when it is not working, move the stop up, let a working trade run")
    with_stock_trend: bool = Field(default=True, description="Short a stock in its own clear downtrend even in a rising market (and buy a strong stock in a falling one), at smaller size")
    max_target_r: float = Field(default=4.0, ge=1, le=8, description="The farthest target a plan may set or extend to, in R")
    breakeven_at_r: float = Field(default=1.0, ge=0.5, le=5, description="Move the stop to break-even once the trade has been this many R in profit")
    select_best: bool = Field(default=True, description="When good signals outnumber the free slots, take the ones with the best expected result, not the first to come")
    patience: bool = Field(default=True, description="With only a slot or two left, a so-so signal waits one scan for something better before it takes one (a strong one is taken at once)")
    wait_minutes: int = Field(default=10, ge=1, le=60, description="How long a good signal without a free slot stays in line (at most two of its bars)")


STRONG_EV = 0.3  # expected R after charges at which a signal is taken at once, without waiting for a better one
PATIENT_SLOTS = 2  # patience applies when this few slots are left (with more, a so-so trade blocks little)
SOURCE_WEIGHT = {"live": 1.0, "replay": 0.7, "shadow": 0.5, "backtest": 0.3}  # as the learner weighs them
MIN_W = 6.0  # weighted trades before a record says anything
PRIOR_W = 10.0  # a strategy's own record is pulled toward all trades in its direction with this many trades' weight
GRID = np.linspace(0.05, 0.95, 181)


def _fmt_r(x: float) -> str:
    return f"{x:+.2f}R"


def _k(x: float) -> str:
    return f"1:{x:g}"


def _down(x: float) -> float:
    return math.floor(x / STEP + 1e-9) * STEP


def _near(x: float) -> float:
    return round(x / STEP) * STEP


# --- win chance at any target ------------------------------------------------------------------------------------------


def hit_prob(p1: float, k: float) -> float:
    """The chance of reaching +k R before −1 R when a 1:1 trade wins with probability p1 (a random walk with drift:
    the drift that gives p1 at 1:1 gives this at 1:k; no edge gives 1 / (1 + k))."""
    p1 = min(max(float(p1), 0.02), 0.98)
    th = math.log(p1 / (1 - p1))
    if abs(th) < 1e-6:
        return 1 / (1 + k)
    return (1 - math.exp(-th)) / (1 - math.exp(-th * (k + 1)))


def p1_from(p: float, k: float) -> float:
    """The 1:1 win chance that gives a chance p at 1:k (the inverse of hit_prob, by bisection)."""
    lo, hi = 0.02, 0.98
    for _ in range(40):
        mid = (lo + hi) / 2
        if hit_prob(mid, k) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _hit_grid(k: float) -> np.ndarray:
    """hit_prob over GRID (the 1:1 win chances tried) for a target of k R."""
    th = np.log(GRID / (1 - GRID))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (1 - np.exp(-th)) / (1 - np.exp(-th * (k + 1)))
    return np.clip(np.where(np.abs(th) < 1e-9, 1 / (1 + k), out), 1e-4, 1 - 1e-4)


class RecordBook:
    """Closed trades (live, replays, signals not taken followed to their outcome, backtests; weighted as the learner
    weighs them), summed by strategy, direction and target, so a win chance is a quick fit at every decision."""

    def __init__(self, samples: Iterable[dict]) -> None:
        self.own: Dict[Tuple[str, str], Dict[float, List[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
        self.pool: Dict[str, Dict[float, List[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
        self.n: Counter = Counter()
        self.wins: Counter = Counter()
        self.w: Counter = Counter()
        self.pool_n: Counter = Counter()
        self.pool_w: Counter = Counter()
        self.mfe: Dict[Tuple[str, str], List[float]] = defaultdict(list)
        self._fits: Dict[tuple, Optional[dict]] = {}
        for s in samples:
            y, rr, side = s.get("label_target_first"), s.get("rr"), s.get("side")
            if y not in (0, 1) or not rr or float(rr) <= 0 or side not in ("long", "short"):
                continue
            w = SOURCE_WEIGHT.get(s.get("source") or "live", 1.0)
            k = round(float(rr) * 4) / 4 or 0.25
            key = (s.get("strategy"), side)
            self.own[key][k][0 if y else 1] += w
            self.pool[side][k][0 if y else 1] += w
            self.n[key] += 1
            self.wins[key] += int(y)
            self.w[key] += w
            self.pool_n[side] += 1
            self.pool_w[side] += w
            if s.get("mfe_r") is not None and s.get("source") in (None, "live", "replay", "backtest"):
                self.mfe[key].append(float(s["mfe_r"]))

    @staticmethod
    def _fit(buckets: Dict[float, List[float]]) -> float:
        ll = np.zeros_like(GRID)
        for k, (w1, w0) in buckets.items():
            h = _hit_grid(k)
            ll += w1 * np.log(h) + w0 * np.log(1 - h)
        return float(GRID[int(np.argmax(ll))])

    def edge(self, strategy: str, side: str) -> Optional[dict]:
        """The 1:1 win chance that best explains how often this strategy's trades in this direction reached their own
        target before their stop (a maximum-likelihood fit over trades with different targets), pulled toward all
        trades in that direction while its own record is short; how far its trades usually ran."""
        ck = (strategy, side)
        if ck in self._fits:
            return self._fits[ck]
        w_own, w_pool = round(float(self.w[ck]), 6), round(float(self.pool_w[side]), 6)  # 20 × 0.3 adds up to 5.999…
        out = None
        if w_own >= MIN_W or w_pool >= MIN_W:
            p_own = self._fit(self.own[ck]) if w_own > 0 else None
            p_pool = self._fit(self.pool[side]) if w_pool >= MIN_W else None
            if p_pool is None:
                p1 = p_own
            elif p_own is None:
                p1 = p_pool
            else:
                p1 = (w_own * p_own + PRIOR_W * p_pool) / (w_own + PRIOR_W)
            n = int(self.n[ck])
            if p_pool is None or w_own >= 3 * PRIOR_W:
                text = f"its record ({n} trades)"
            elif n:
                text = f"its record ({n} trades) and all {side} trades ({int(self.pool_n[side])})"
            else:
                text = f"all {side} trades so far ({int(self.pool_n[side])})"
            mfe = self.mfe.get(ck) or []
            out = {"n": n, "w": round(w_own, 1), "p1": round(float(p1), 3), "wins": int(self.wins[ck]), "pool_n": int(self.pool_n[side]),
                   "pool_p1": round(p_pool, 3) if p_pool is not None else None, "text": text,
                   "mfe_p70": round(float(np.percentile(mfe, 70)), 2) if len(mfe) >= 10 else None}
        self._fits[ck] = out
        return out


def record_edge(samples: Iterable[dict], strategy: str, side: str) -> Optional[dict]:
    return RecordBook(samples).edge(strategy, side)


def expected_r(p: float, k: float, cost_r: float) -> float:
    """Expected result of a trade in R after charges: wins k with chance p, loses 1 otherwise."""
    return p * k - (1 - p) - cost_r


def break_even(k: float, cost_r: float) -> float:
    """The win chance at which expected_r is zero: (1 + cost) / (1 + k)."""
    return min(0.99, (1 + max(cost_r or 0.0, 0.0)) / (1 + max(k, 0.01)))


# --- the plan at entry -------------------------------------------------------------------------------------------------


def choose(x: dict, cfg: PlanSettings) -> dict:
    """The target (in R) and holding time (minutes) for one signal, with the reasons.

    x: side, tf (bar minutes), risk (stop distance, price), atr (ATR of the strategy's bars), base_k (the strategy's own
    reward to risk at this entry), target_kind (rr, atr, pct or indicator: an indicator target is a level in the chart,
    such as the middle Bollinger band, and is kept), min_k (the least reward to risk without a win chance: the larger
    of the strategy's and the risk limit's), floor_k (the least with one), base_hold (the strategy's holding time
    within the agent's limit), hold_cap (the agent's limit), minutes_left (to the square-off), adx, rvol, counter_trend,
    market (the regime), tags, with_market (+1 with the market, -1 against it, 0 neither), rs (the stock's change
    against the Nifty in its direction, %), p_dir (the models' chance for this direction), record (record_edge),
    cost_r (charges in R), min_edge (least expected gain in R)."""
    reasons: List[str] = []
    score = 0.0

    def add(pts: float, why: str) -> None:
        nonlocal score
        score += pts
        reasons.append(f"{'+' if pts > 0 else '−'}{abs(pts):g} {why}")

    adx, rvol = x.get("adx"), x.get("rvol")
    trend_trade = not x.get("counter_trend")
    if adx is not None and trend_trade:
        if adx >= 30:
            add(1, f"strong trend (ADX {adx:.0f})")
        elif adx >= 22:
            add(0.5, f"trending (ADX {adx:.0f})")
        elif adx < 18:
            add(-1, f"no clear trend (ADX {adx:.0f}): a nearer target")
    wm = x.get("with_market") or 0
    market = x.get("market") or "uncertain"
    if wm > 0:
        add(0.5, f"with the {market} market")
        if set(x.get("tags") or []) & {"strong", "momentum"}:
            add(0.5, "the market is moving strongly that way")
    elif wm < 0:
        add(-1, f"against the {market} market")
    if market == "volatile":
        add(-0.5, "volatile market: profits are taken sooner")
    if "quiet" in (x.get("tags") or []):
        add(-0.5, "quiet market: smaller moves")
    if rvol is not None:
        if rvol >= 2:
            add(0.5, f"heavy volume ({rvol:.1f}× usual)")
        elif rvol < 1:
            add(-0.5, f"light volume ({rvol:.1f}× usual)")
    rs = x.get("rs")
    if rs is not None:
        if rs >= 1:
            add(0.5, f"{'stronger' if x['side'] == 'long' else 'weaker'} than the Nifty by {abs(rs):.1f}%")
        elif rs <= -1:
            add(-0.5, f"the stock is moving against its trade versus the Nifty ({rs:+.1f}%)")
    p_dir = x.get("p_dir")
    if p_dir is not None:
        if p_dir >= 0.62:
            add(0.5, f"the models give this direction {p_dir:.0%}")
        elif p_dir <= 0.45:
            add(-0.5, f"the models give this direction only {p_dir:.0%}")
    rec = x.get("record")
    if rec:
        said = f"{rec['wins']} of {rec['n']} of its trades reached their target first" if rec.get("n", 0) >= 5 else f"the record of {rec.get('text', 'past trades')}"
        if rec["p1"] >= 0.58:
            add(0.5, f"a good record: {said}")
        elif rec["p1"] <= 0.45:
            add(-0.5, f"a poor record: {said}")

    grade = "A" if score >= 2 else "B" if score >= 0.5 else "C" if score > -1 else "D"
    base_k, kind = float(x["base_k"]), x.get("target_kind", "rr")
    min_k, floor_k, max_k = float(x.get("min_k") or 0), float(x.get("floor_k") or 1.0), float(cfg.max_target_r)
    tf, risk, atr = max(1, int(x["tf"])), float(x["risk"]), float(x.get("atr") or 0)
    hold_cap = max(1, int(min(x["hold_cap"], max(1, x["minutes_left"] - 5))))
    base_hold = max(1, min(int(x["base_hold"]), hold_cap))
    notes: List[str] = []

    # How far the price usually travels in the time available (trending prices travel further than a random walk).
    pace = 1.0
    if trend_trade and adx is not None and adx >= 25 and wm >= 0:
        pace = 1.25
    if "quiet" in (x.get("tags") or []):
        pace *= 0.8
    per_bar = pace * atr / risk if risk > 0 and atr > 0 else None  # R the price typically moves in one bar
    reach = REACH * per_bar * math.sqrt(hold_cap / tf) if per_bar else None

    if kind == "indicator":
        k = base_k
        notes.append(f"target kept at the chart level ({_k(round(k, 2))})")
    else:
        k = _near(base_k * (1 + 0.25 * score))
        k = min(max(k, floor_k), max_k)
        if k != base_k:
            notes.append(f"setup grade {grade} ({score:+g}): target {_k(k)} instead of the strategy's {_k(round(base_k, 2))}")
        else:
            notes.append(f"setup grade {grade} ({score:+g}): the strategy's {_k(k)} target")
        if rec and rec.get("mfe_p70") is not None and rec["mfe_p70"] < k:
            cut = max(floor_k, _down(rec["mfe_p70"]))
            if cut < k:
                notes.append(f"similar trades rarely ran past {rec['mfe_p70']:.1f}R: target {_k(cut)}")
                k = cut
        if reach is not None and k > reach:
            cut = max(floor_k, _down(reach))
            if cut < k:
                notes.append(f"at this stock's pace about {reach:.1f}R is within reach in {hold_cap} min: target {_k(cut)}")
                k = cut

    # The win chance at a target: from the strategy's record first, else from the models.
    p1, src = (rec["p1"], rec.get("text") or f"its record ({rec['n']} trades)") if rec else (p_dir, "the models") if p_dir is not None else (None, None)
    if rec and p_dir is not None:
        p1, src = (p1 + p_dir) / 2, f"{src} and the models"

    def p_at(kk: float) -> Optional[float]:
        return hit_prob(p1, kk) if p1 is not None else None

    cost_r = float(x.get("cost_r") or 0)
    edge = float(x.get("min_edge") if x.get("min_edge") is not None else 0.1)
    reject = None
    if kind != "indicator":
        if k < min_k - 1e-9:
            if p1 is None:
                notes.append(f"no win chance to justify less than {_k(min_k)}: target {_k(min_k)}")
                k = min_k
            elif expected_r(p_at(k), k, cost_r) < edge:
                better = [float(c) for c in np.arange(k + STEP, min_k + STEP / 2, STEP) if expected_r(p_at(float(c)), float(c), cost_r) >= edge]
                k = better[0] if better else min_k
                notes.append(f"a nearer target does not pay after charges: target {_k(k)}")
        if reach is not None and k > reach + 1e-9 and k <= max(min_k, floor_k) + 1e-9:
            reject = (f"a {_k(k)} target is about {k:g}R away but this stock moves about {reach:.1f}R in the {hold_cap} min it can be held "
                      f"(to {'the square-off' if hold_cap < x['hold_cap'] else 'the holding limit'})")
    p = p_at(k)

    # The holding time: enough for a fair chance of travelling to the target at this stock's pace.
    if per_bar:
        need = (k / per_bar) ** 2 * tf
        hold = int(round(min(max(need * HOLD_ROOM, 2 * tf, 10), hold_cap)))
        if abs(hold - base_hold) >= max(5, tf):
            notes.append(f"held up to {hold} min for a {k:g}R move at its pace (the strategy says {base_hold})")
    else:
        hold = base_hold
    ev = expected_r(p, k, cost_r) if p is not None else None
    return {"target_r": round(k, 2), "hold": hold, "grade": grade, "score": round(score, 2), "reasons": reasons, "notes": notes,
            "base_r": round(base_k, 2), "base_hold": base_hold, "reach_r": round(reach, 2) if reach is not None else None,
            "p_win": round(p, 3) if p is not None else None, "p_source": src, "ev_r": round(ev, 3) if ev is not None else None, "reject": reject}


# --- the trade while it is open -----------------------------------------------------------------------------------------


def bar_view(f, side: str, atr_entry: float, opposite: Optional[bool] = None, at: int = -1) -> dict:
    """A finished bar (the last by default), read in the trade's direction (+1 = on the trade's side, -1 = against it)."""
    sgn = 1 if side == "long" else -1
    j = at if at >= 0 else f.n + at
    c, o = float(f.close[j]), float(f.open[j])
    vwap = f.last("vwap", {}, "vwap", at=j) if f.has_volume else None
    e9, e21 = f.last("ema", {"period": 9}, at=j), f.last("ema", {"period": 21}, at=j)
    adx = f.last("adx", {"period": 14}, "adx", at=j)
    adx_prev = f.last("adx", {"period": 14}, "adx", at=j - 1) if j >= 1 else None
    rvol = f.last("rvol", {"period": 20}, at=j) if f.has_volume else None
    atr = atr_entry or f.last("atr", {"period": 14}, at=j) or 0

    def side_of(a: Optional[float], b: Optional[float]) -> Optional[int]:
        if a is None or b is None or abs(a - b) < 1e-12:
            return None
        return 1 if sgn * (a - b) > 0 else -1

    return {"at": int(f.t[j]), "close": c, "vwap": side_of(c, vwap), "ema": side_of(e9, e21), "ema21": side_of(c, e21),
            "adx": adx, "adx_rising": None if adx is None or adx_prev is None else adx > adx_prev, "rvol": rvol,
            "body_atr": round(sgn * (c - o) / atr, 2) if atr else None, "opposite": opposite}


STRUCTURE = (("vwap", "the VWAP"), ("ema", "the 9 EMA over the 21 EMA"), ("ema21", "the 21 EMA"))


def _structure(b: dict) -> tuple:
    good = [name for k, name in STRUCTURE if b.get(k) == 1]
    bad = [name for k, name in STRUCTURE if b.get(k) == -1]
    return good, bad


def health(s: dict) -> dict:
    """How the trade is doing against its plan, for the screen: strong, on track, slow or at risk, with the reasons."""
    b = s.get("bar") or {}
    good, bad = _structure(b)
    r, mfe, t = s["r"], s["mfe"], s["elapsed"] / max(1.0, s["hold"])
    notes = []
    if good:
        notes.append("holding " + ", ".join(good))
    if bad:
        notes.append("lost " + ", ".join(bad))
    if r >= 1 or (r >= 0.5 and len(good) == 3):
        status = "strong"
    elif len(bad) >= 2 or r <= -0.5:
        status = "at risk"
    elif t >= 0.4 and mfe < 0.5:
        status = "slow"
        notes.append(f"{s['elapsed']:.0f} of {s['hold']:.0f} min gone, best {_fmt_r(mfe)}")
    else:
        status = "on track"
    return {"status": status, "notes": notes, "r": round(r, 2), "target_r": round(s["target_r"], 2), "stop_r": round(s["stop_r"], 2),
            "hold": int(s["hold"]), "elapsed": int(s["elapsed"])}


def review(s: dict, cfg: PlanSettings) -> List[dict]:
    """What to do with an open trade now. s: side, r (now), mfe, mae, elapsed and hold (minutes; hold0 = the plan at
    entry), target_r, stop_r (the stop now, in R: -1 at entry), cut (the time was already cut), tf, minutes_left,
    cost_r, bar (bar_view), market_entry, market_now. Returns actions: exit (code, why), stop (stop_r, why) or hold
    (minutes, why); an exit comes alone."""
    b = s.get("bar") or {}
    side = s["side"]
    r, mfe = float(s["r"]), float(s["mfe"])
    elapsed, hold, hold0 = float(s["elapsed"]), float(s["hold"]), float(s.get("hold0") or s["hold"])
    t = elapsed / max(1.0, hold)
    good, bad = _structure(b)
    fall = "fall" if side == "long" else "rise"
    against_mkt = (side == "long" and s.get("market_now") == "bearish") or (side == "short" and s.get("market_now") == "bullish")
    turned = against_mkt and s.get("market_entry") != s.get("market_now")
    body = b.get("body_atr")
    big_against = body is not None and body <= -1.2 and (b.get("rvol") or 0) >= 1.5
    be = max(0.05, float(s.get("cost_r") or 0))

    def out(code: str, why: str) -> List[dict]:
        return [{"do": "exit", "code": code, "why": why}]

    if b.get("opposite") and r < 1:
        return out("opposite signal", f"the strategy now signals a {fall} on the last bar ({_fmt_r(r)}): the reason for the trade is gone")
    if len(bad) >= 2 and r <= -0.25:
        return out("setup broke", f"the price lost {' and '.join(bad[:2])} ({_fmt_r(r)}): the setup broke before the stop")
    if big_against and r < 0.5:
        return out("big candle against", f"a large candle against the trade ({abs(body):.1f} ATR on {b['rvol']:.1f}× volume) at {_fmt_r(r)}")
    if turned and r <= 0.25:
        return out("market turned", f"the market turned {s['market_now']} since the entry ({s.get('market_entry')}) and the trade is at {_fmt_r(r)}")
    if t >= 0.5 and mfe < 0.5 and r <= 0.1:
        return out("not moving", f"{elapsed:.0f} of the planned {hold:.0f} min gone and it has not moved (best {_fmt_r(mfe)}, now {_fmt_r(r)})")
    if t >= 0.3 and r <= -0.5 and mfe < 0.25 and bad:
        return out("going wrong", f"against it from the start ({_fmt_r(r)} after {elapsed:.0f} min, best {_fmt_r(mfe)}) and it lost {bad[0]}")
    if mfe >= 1.5 and r <= 0.4 * mfe:
        return out("gave back profit", f"it reached {_fmt_r(mfe)} and gave most of it back (now {_fmt_r(r)})")

    acts: List[dict] = []
    stop_r = float(s["stop_r"])
    lock, why = None, None
    if mfe >= 2:
        lock = _down(mfe - 1)
        why = f"{_fmt_r(mfe)} reached: the stop locks {_fmt_r(lock)}"
    if (lock is None or lock < be) and mfe >= cfg.breakeven_at_r:
        lock, why = be, f"{_fmt_r(mfe)} reached: the stop moves to break-even (entry + charges)"
    if (big_against or turned) and r >= 0.5 and (lock is None or lock < be):
        lock, why = be, ("a large candle against the trade" if big_against else f"the market turned {s['market_now']}") + ": the stop moves to break-even"
    if lock is not None and lock > stop_r + 1e-6 and lock < r - 0.1:
        acts.append({"do": "stop", "stop_r": round(lock, 3), "why": why})
    if not s.get("cut") and bad and -0.25 < r < 0.3 and t >= 0.3:
        new = int(math.ceil(min(hold, elapsed + max(2 * float(s.get("tf") or 5), 0.25 * hold0))))
        if new < hold - 2:
            acts.append({"do": "hold", "minutes": new, "cut": True,
                         "why": f"losing steam (lost {bad[0]}, {_fmt_r(r)}): the time is cut from {hold:.0f} to {new} min"})
    return acts


def _strong(s: dict) -> Optional[str]:
    """Why the trade is still strong enough to run further (None = it is not)."""
    b = s.get("bar") or {}
    good, bad = _structure(b)
    against_mkt = (s["side"] == "long" and s.get("market_now") == "bearish") or (s["side"] == "short" and s.get("market_now") == "bullish")
    if len(good) < 2 or bad or against_mkt or (b.get("body_atr") or 0) <= -0.5:
        return None
    adx = b.get("adx")
    if adx is not None and adx < 20 and not b.get("adx_rising"):
        return None
    return "holding " + ", ".join(good) + (f", ADX {adx:.0f}{' and rising' if b.get('adx_rising') else ''}" if adx is not None else "")


def extend_at_target(s: dict, cfg: PlanSettings) -> Optional[dict]:
    """At the target: when the trend is still strong, move the target one R further and lock profit with the stop
    instead of closing (at most twice)."""
    if int(s.get("ext") or 0) >= 2:
        return None
    k = float(s["target_r"])
    if k + 1 > cfg.max_target_r + 1e-9:
        return None
    if s["minutes_left"] < max(2 * float(s.get("tf") or 5), 10):
        return None
    why = _strong(s)
    if not why:
        return None
    lock = max(float(s["stop_r"]), k - 1, max(0.05, float(s.get("cost_r") or 0)))
    hold = float(s["hold"])
    room = s["elapsed"] + max(15.0, 0.5 * float(s.get("hold0") or hold))
    new_hold = int(min(max(hold, room), s["elapsed"] + s["minutes_left"] - 5))
    return {"do": "extend", "target_r": round(k + 1, 2), "stop_r": round(lock, 3), "minutes": new_hold,
            "why": f"at the {_k(round(k, 2))} target the trend is still strong ({why}): target moved to {_k(round(k + 1, 2))}, the stop locks {_fmt_r(lock)}"}


def extend_at_time(s: dict, cfg: PlanSettings) -> Optional[dict]:
    """At the end of the planned time: a working trade gets more time (at most twice), with the stop at break-even."""
    if int(s.get("hold_ext") or 0) >= 2 or float(s["r"]) < 0.5:
        return None
    if s["minutes_left"] < 15:
        return None
    why = _strong(s)
    if not why:
        return None
    hold0 = float(s.get("hold0") or s["hold"])
    more = max(15, int(round(0.5 * hold0)))
    new_hold = int(min(s["elapsed"] + more, s["elapsed"] + s["minutes_left"] - 5))
    lock = max(float(s["stop_r"]), max(0.05, float(s.get("cost_r") or 0)))
    return {"do": "extend", "minutes": new_hold, "stop_r": round(lock, 3) if lock < float(s["r"]) - 0.1 else None,
            "why": f"the planned time is up but it is working ({_fmt_r(float(s['r']))}, {why}): {new_hold - int(s['elapsed'])} more minutes"
                   + (", stop at break-even" if lock < float(s["r"]) - 0.1 and lock > float(s["stop_r"]) else "")}


def summary(plan: Optional[dict]) -> Optional[str]:
    """One line for the entry's log."""
    if not plan:
        return None
    return f"plan: target {_k(plan['target_r'])}, up to {plan['hold']} min (grade {plan['grade']})" + (
        f", win chance {plan['p_win']:.0%} from {plan['p_source']}" if plan.get("p_win") is not None else "")


def counter_market(regime: str, side: str) -> bool:
    return (side == "long" and regime == "bearish") or (side == "short" and regime == "bullish")


def stock_trend_ok(own: str, side: str, rs: Optional[float]) -> bool:
    """A trade against the market's direction is allowed when the stock is in its own clear trend the trade's way and
    has moved at least 0.75% against the Nifty that way."""
    want = "bullish" if side == "long" else "bearish"
    return own == want and rs is not None and rs >= 0.75
