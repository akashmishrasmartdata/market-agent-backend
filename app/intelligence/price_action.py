"""
Price action engine: what the price did, by fixed rules.

- Breakout / breakdown: the first close above the highest high (below the lowest low) of the `lookback` bars before.
- Retest: within `retest_bars` of a breakout, a bar comes back to the broken level (within `tolerance` ATR) and closes
  above it (the mirror after a breakdown).
- False breakout: within `retest_bars` of a breakout, a close back below the broken level (a failed breakout is
  bearish, a failed breakdown bullish). The breakout's invalidation level is that broken level.
- Rejection: a bar of at least half an ATR with a wick of 60% of its range, closing in the other third.
- Pullback: in an uptrend (EMA 20 over EMA 50, close over EMA 50) the close is below the close 3 bars ago, still above
  the EMA 50, and back near the EMA 20: under EMA 20 + 0.25 ATR (a dip far above the EMA 20 is not a pullback yet). The
  mirror in a downtrend (over EMA 20 - 0.25 ATR).
- Consolidation: the last 10 bars span at most 1.5 ATR. Range expansion: a bar's range at least twice the average of the
  10 before. Range compression: the last 5 bars' average range under 60% of the last 20's.
- Inside / outside bars come from the candle patterns.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..trading.indicators import Frame, P, reg, shift
from . import incremental
from .base import AMBIGUOUS, EXACT, C, I, Module, diff, latest, masked, val

LOOKBACK, RETEST_BARS, TOLERANCE = 20, 10, 0.25
PARAMS = {"lookback": LOOKBACK, "retest_bars": RETEST_BARS, "tolerance": TOLERANCE}
BULL_EVENTS = ("breakout", "retest_up", "false_down", "rejection_up", "pullback_up")
BEAR_EVENTS = ("breakdown", "retest_down", "false_up", "rejection_down", "pullback_down")


@reg("price_action", "Price action events", "price",
     [P("lookback", LOOKBACK, 3, 200, "Range of, bars"), P("retest_bars", RETEST_BARS, 1, 50, "Retest within, bars"),
      P("tolerance", TOLERANCE, 0, 3, "Retest within, ATR")],
     outputs=(("breakout", "Breakout: first close above the range high"), ("breakdown", "Breakdown: first close below the range low"),
              ("level_up", "The range high (resistance)"), ("level_down", "The range low (support)"),
              ("retest_up", "Retest of a breakout level, holding"), ("retest_down", "Retest of a breakdown level, holding"),
              ("false_up", "False breakout: closed back under the level (bearish)"), ("false_down", "False breakdown: closed back over the level (bullish)"),
              ("rejection_up", "Bullish rejection (long lower wick)"), ("rejection_down", "Bearish rejection (long upper wick)"),
              ("pullback_up", "Pullback in an uptrend (back within 0.25 ATR over the 20 EMA)"), ("pullback_down", "Pullback in a downtrend (within 0.25 ATR under the 20 EMA)"),
              ("consolidation", "Consolidation (10 bars within 1.5 ATR)"), ("expansion", "Range expansion"), ("compression", "Range compression"),
              ("bias", "Last event's side (+1 bullish, -1 bearish, 0 none) within the retest window"),
              ("breakout_level", "Open breakout's level (its invalidation)"), ("breakdown_level", "Open breakdown's level")),
     description="Breakouts, breakdowns, their retests and failures, rejections, pullbacks, consolidation and range expansion / "
                 "compression, each by a fixed rule on finished bars.", warmup_bars=140)
def _price_action(f: Frame, lookback, retest_bars, tolerance):
    n = f.n
    lb, rb, tol = int(lookback), int(retest_bars), float(tolerance)
    a = f.get("atr", {"period": 14})
    up_lvl = pd.Series(f.high).rolling(lb, min_periods=lb).max().shift(1).to_numpy()
    dn_lvl = pd.Series(f.low).rolling(lb, min_periods=lb).min().shift(1).to_numpy()
    rng = f.high - f.low
    body = np.abs(f.close - f.open)
    up_w = f.high - np.maximum(f.open, f.close)
    lo_w = np.minimum(f.open, f.close) - f.low
    with np.errstate(invalid="ignore", divide="ignore"):
        pos = np.where(rng > 0, (f.close - f.low) / rng, 0.5)
        rej_up = (rng >= 0.5 * a) & (lo_w >= 0.6 * rng) & (pos >= 2 / 3)
        rej_dn = (rng >= 0.5 * a) & (up_w >= 0.6 * rng) & (pos <= 1 / 3)
        span = pd.Series(f.high).rolling(10, min_periods=10).max().to_numpy() - pd.Series(f.low).rolling(10, min_periods=10).min().to_numpy()
        cons = span <= 1.5 * a
        avg10 = shift(pd.Series(rng).rolling(10, min_periods=10).mean().to_numpy())
        expansion = rng >= 2 * avg10
        compression = pd.Series(rng).rolling(5, min_periods=5).mean().to_numpy() < 0.6 * pd.Series(rng).rolling(20, min_periods=20).mean().to_numpy()
        e20, e50 = f.get("ema", {"period": 20}), f.get("ema", {"period": 50})
        c3 = shift(f.close, 3)
        pb_up = (e20 > e50) & (f.close > e50) & (f.close < c3) & (f.close < e20 + 0.25 * a)
        pb_dn = (e20 < e50) & (f.close < e50) & (f.close > c3) & (f.close > e20 - 0.25 * a)
    # The events walk bar by bar on the arrays above (each depends on earlier bars only), continued by a longer frame
    # of the same bars (incremental.py): the arrays of the frame being walked are handed over on the frame.
    key = ("_pa_arrays", lb, rb, tol)
    f.__dict__[key] = (up_lvl, dn_lvl, a, rej_up, rej_dn, pb_up, pb_dn)
    fills = {k: 0.0 for k in ("breakout", "breakdown", "retest_up", "retest_down", "false_up", "false_down", "bias")} | \
        {k: np.nan for k in ("breakout_level", "breakdown_level")}
    try:
        res, _ = incremental.run(f, ("price_action", lb, rb, tol), lambda src, out: _walk(src, out, rb, tol, key), fills)
    finally:
        f.__dict__.pop(key, None)
    o = {k: res[k] for k in ("breakout", "breakdown", "retest_up", "retest_down", "false_up", "false_down", "bias")}
    lvl = {k: res[k] for k in ("breakout_level", "breakdown_level")}
    flags = {**o, "rejection_up": rej_up.astype(float), "rejection_down": rej_dn.astype(float), "pullback_up": pb_up.astype(float),
             "pullback_down": pb_dn.astype(float), "consolidation": cons.astype(float), "expansion": expansion.astype(float),
             "compression": compression.astype(float)}
    # Unknown (not "no event") until the range, the ATR, the 50 EMA and the 20-bar ranges exist.
    known = np.isfinite(up_lvl) & np.isfinite(a) & np.isfinite(e50) & np.isfinite(avg10) & (np.arange(n) >= 20)
    return {**masked(flags, known), **lvl, "level_up": up_lvl, "level_down": dn_lvl}


def _walk(src, o, rb: int, tol: float, key: tuple):
    """The breakouts, retests, failures and the bias bar by bar (a generator: incremental.py)."""
    bo = bd = None  # (level, bar)
    last_side, last_bar = 0, -10 ** 9
    t = 1
    while True:
        up_lvl, dn_lvl, a, rej_up, rej_dn, pb_up, pb_dn = src.f.__dict__[key]
        close, low, high = src.close, src.low, src.high
        while t < src.n:
            c = close[t]
            tol_t = tol * a[t] if np.isfinite(a[t]) else 0.0
            if bo is not None:
                if t - bo[1] > rb:
                    bo = None
                elif c < bo[0]:
                    o["false_up"][t], bo = 1.0, None
                elif low[t] <= bo[0] + tol_t:
                    o["retest_up"][t] = 1.0
            if bd is not None:
                if t - bd[1] > rb:
                    bd = None
                elif c > bd[0]:
                    o["false_down"][t], bd = 1.0, None
                elif high[t] >= bd[0] - tol_t:
                    o["retest_down"][t] = 1.0
            if np.isfinite(up_lvl[t]) and c > up_lvl[t] and not (np.isfinite(up_lvl[t - 1]) and close[t - 1] > up_lvl[t - 1]):
                o["breakout"][t], bo = 1.0, (float(up_lvl[t]), t)
            if np.isfinite(dn_lvl[t]) and c < dn_lvl[t] and not (np.isfinite(dn_lvl[t - 1]) and close[t - 1] < dn_lvl[t - 1]):
                o["breakdown"][t], bd = 1.0, (float(dn_lvl[t]), t)
            if bo is not None:
                o["breakout_level"][t] = bo[0]
            if bd is not None:
                o["breakdown_level"][t] = bd[0]
            bull = o["breakout"][t] or o["retest_up"][t] or o["false_down"][t] or rej_up[t] or pb_up[t]
            bear = o["breakdown"][t] or o["retest_down"][t] or o["false_up"][t] or rej_dn[t] or pb_dn[t]
            if bull and not bear:
                last_side, last_bar = 1, t
            elif bear and not bull:
                last_side, last_bar = -1, t
            elif bull and bear:  # conflicting events on one bar: neutral from here, not one side picked
                last_side, last_bar = 0, t
            o["bias"][t] = last_side if t - last_bar <= rb else 0.0
            t += 1
        yield


EVENTS = {k: ("price_action", PARAMS, k) for k in BULL_EVENTS + BEAR_EVENTS}


def read(f: Frame, i: int) -> dict:
    g = lambda out, d=4: val(f, "price_action", PARAMS, out, i, d)  # noqa: E731
    last, ago = latest(f, i, RETEST_BARS, EVENTS, side=lambda k: 1 if k in BULL_EVENTS else -1)
    bias = g("bias")
    b = lambda x: None if x is None else bool(x)  # noqa: E731
    return {
        "breakout": b(g("breakout")), "breakdown": b(g("breakdown")), "retest": _side(g("retest_up"), g("retest_down")),
        "false_breakout": _side(g("false_down"), g("false_up")), "rejection": _side(g("rejection_up"), g("rejection_down")),
        "pullback": {"BULLISH": "IN_UPTREND", "BEARISH": "IN_DOWNTREND"}.get(_side(g("pullback_up"), g("pullback_down")) or "", None),
        "consolidation": b(g("consolidation")), "range_expansion": b(g("expansion")), "range_compression": b(g("compression")),
        "inside_bar": bool(val(f, "inside_bar", {}, "signal", i)), "outside_bar": bool(val(f, "outside_bar", {}, "signal", i)),
        "resistance": g("level_up", 2), "support": g("level_down", 2),
        "open_breakout": None if g("breakout_level") is None else {"level": g("breakout_level", 2), "invalidation": f"a close below {g('breakout_level', 2)}"},
        "open_breakdown": None if g("breakdown_level") is None else {"level": g("breakdown_level", 2), "invalidation": f"a close above {g('breakdown_level', 2)}"},
        "last_event": None if last is None else {"event": last.upper(), "bars_ago": ago,
                                                  "direction": AMBIGUOUS if last == AMBIGUOUS else "BULLISH" if last in BULL_EVENTS else "BEARISH"},
        "bias": None if bias is None else ("BULLISH" if bias > 0 else "BEARISH" if bias < 0 else None),
    }


def _side(up: Optional[float], down: Optional[float]):
    if up is None or down is None:
        return None
    return AMBIGUOUS if up and down else "BULLISH" if up else "BEARISH" if down else None


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    g = lambda out: val(f, "price_action", PARAMS, out, i)  # noqa: E731
    return {"pa_bias": g("bias"), "pa_breakout": diff(g("breakout"), g("breakdown")), "pa_retest": diff(g("retest_up"), g("retest_down")),
            "pa_false": diff(g("false_down"), g("false_up")), "pa_rejection": diff(g("rejection_up"), g("rejection_down")),
            "pa_consolidation": g("consolidation"), "pa_expansion": g("expansion"), "pa_compression": g("compression")}


def rule(side: str) -> dict:
    return C(I("price_action", "bias", **PARAMS), "gt" if side == "long" else "lt", 0)


MODULE = Module(
    id="price_action", label="Price action", version="1.0", quality=EXACT,
    description="Breakouts, breakdowns, retests, false breakouts, rejections, pullbacks, consolidation, range expansion and compression, "
                "inside and outside bars, each with its level and invalidation.",
    read=read, features=features, rule=rule,
    rule_text={"long": f"the last price-action event in the last {RETEST_BARS} bars was bullish (breakout, retest, failed breakdown, rejection of lows, pullback in an uptrend)",
               "short": f"the last price-action event in the last {RETEST_BARS} bars was bearish"},
    indicators=("price_action", "inside_bar", "outside_bar"), warmup=140,
)
