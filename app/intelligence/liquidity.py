"""
Liquidity engine: where stops are likely to rest, and when the price runs them.

- Buy-side liquidity (BSL): the confirmed swing highs not traded through yet (the nearest above the price);
  sell-side liquidity (SSL): the untaken swing lows (the nearest below). Only the newest SWINGS (12) untaken highs and
  lows are remembered (bounded work per bar): after more than 12 lower highs, a rally through the newest 12 leaves BSL
  unknown even if an older untaken high is above, and sweeps of forgotten levels are not seen.
- Equal highs / lows: two untaken swing highs (lows) within `tolerance` ATR of each other.
- A sweep: a bar trades beyond an untaken swing low and closes back above it (bullish reversal candidate), or beyond an
  untaken swing high and closes back below it (bearish). A close beyond it is a break, not a sweep. Either way the
  level is taken.
- Fixed levels: previous day high / low (prev_day), previous week high / low, the opening range (orb).

A sweep on the chart is a pattern of prices, not proof that institutions executed orders there.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..trading.indicators import Frame, P, _swings, reg
from . import incremental
from .base import EXACT, C, I, Module, masked, val

STRENGTH, TOLERANCE, SWINGS = 3, 0.15, 12
PARAMS = {"strength": STRENGTH, "tolerance": TOLERANCE}
RECENT = 10


def _weeks(f: Frame) -> Dict[str, np.ndarray]:
    """Each bar's previous IST week's high and low (weeks start on Monday; NaN in the frame's first week)."""
    if not f.n:
        return {"pwh": np.zeros(0), "pwl": np.zeros(0)}
    wk = (f.day + 3) // 7  # day 0 (1 Jan 1970) was a Thursday: +3 puts Monday at the start of a week
    new = np.r_[True, wk[1:] != wk[:-1]]
    starts = np.flatnonzero(new)
    run = np.cumsum(new) - 1
    hi, lo = np.fmax.reduceat(f.high, starts), np.fmin.reduceat(f.low, starts)
    return {"pwh": np.r_[np.nan, hi[:-1]][run], "pwl": np.r_[np.nan, lo[:-1]][run]}


def _equal(levels: List[list], tol: float) -> Optional[float]:
    """The most recent pair of levels within tol of each other: their outer price (None: no pair)."""
    for a in range(len(levels) - 1, 0, -1):
        for b in range(a - 1, max(-1, a - 6), -1):
            if abs(levels[a][0] - levels[b][0]) <= tol:
                return max(levels[a][0], levels[b][0]) if levels[a][2] > 0 else min(levels[a][0], levels[b][0])
    return None


@reg("liquidity", "Liquidity: BSL / SSL, equal highs / lows, sweeps, previous week", "structure",
     [P("strength", STRENGTH, 1, 20, "Swing bars each side"), P("tolerance", TOLERANCE, 0.01, 2, "Equal within, in ATR")],
     outputs=(("bsl", "Buy-side liquidity: nearest untaken swing high above"), ("ssl", "Sell-side liquidity: nearest untaken swing low below"),
              ("bsl_dist_atr", "Up to the buy-side level, in ATR"), ("ssl_dist_atr", "Down to the sell-side level, in ATR"),
              ("eqh", "Equal highs waiting (1 = yes)"), ("eqh_level", "Equal highs level"), ("eql", "Equal lows waiting"), ("eql_level", "Equal lows level"),
              ("ssl_swept", "Swept a swing low, closed back above (bullish)"), ("bsl_swept", "Swept a swing high, closed back below (bearish)"),
              ("eql_swept", "Swept equal lows (bullish)"), ("eqh_swept", "Swept equal highs (bearish)"),
              ("since_ssl_sweep", "Bars since a sell-side sweep"), ("since_bsl_sweep", "Bars since a buy-side sweep"),
              ("ambiguous", "Swept both sides on one bar (counted as neither)"),
              ("pwh", "Previous week high"), ("pwl", "Previous week low")),
     overlay=True,
     description="Untaken swing highs (buy-side liquidity) and lows (sell-side), equal highs and lows, and sweeps: a bar that trades "
                 "beyond one and closes back inside. Also the previous week's high and low.", warmup_bars=140)
def _liquidity(f: Frame, strength, tolerance):
    names = ("bsl", "ssl", "bsl_dist_atr", "ssl_dist_atr", "eqh_level", "eql_level", "since_ssl_sweep", "since_bsl_sweep")
    fills = {k: np.nan for k in names} | {k: 0.0 for k in FLAGS}
    o, _ = incremental.run(f, ("liquidity", int(strength), float(tolerance)), lambda src, out: _walk(src, out, int(strength), float(tolerance)), fills)
    o = dict(o)
    known = np.isfinite(f.get("atr", {"period": 14}))
    flags = masked({k: o.pop(k) for k in FLAGS}, known)
    return {**o, **flags, **_weeks(f)}


FLAGS = ("eqh", "eql", "ssl_swept", "bsl_swept", "eql_swept", "eqh_swept", "ambiguous")


def _walk(src: incremental.Src, o: Dict[str, np.ndarray], strength: int, tolerance: float):
    """The levels bar by bar (a generator continued by longer frames of the same bars: incremental.py)."""
    j = 0
    highs: List[list] = []  # [price, bar, +1]
    lows: List[list] = []
    last_ssl = last_bsl = None
    t = 0
    while True:
        f, a = src, src.atr
        sw = src.swings(strength)  # a longer frame only adds swings confirmed later: j still points at the next one
        while t < src.n:
            h, lo, c = f.high[t], f.low[t], f.close[t]
            tol = float(tolerance) * a[t] if np.isfinite(a[t]) else 0.0
            eqh0, eql0 = _equal(highs, tol), _equal(lows, tol)
            # Levels the bar traded beyond (those confirmed before it). A bar that swept both sides is ambiguous: marked so,
            # and a sweep of neither side (the levels are taken all the same).
            ssl_hit = any(lo < x[0] < c for x in lows)
            bsl_hit = any(c < x[0] < h for x in highs)
            if ssl_hit and bsl_hit:
                o["ambiguous"][t] = 1.0
            else:
                if ssl_hit:
                    o["ssl_swept"][t], last_ssl = 1.0, t
                    if eql0 is not None and lo < eql0 < c:
                        o["eql_swept"][t] = 1.0
                if bsl_hit:
                    o["bsl_swept"][t], last_bsl = 1.0, t
                    if eqh0 is not None and h > eqh0 > c:
                        o["eqh_swept"][t] = 1.0
            lows = [x for x in lows if not lo < x[0]]
            highs = [x for x in highs if not h > x[0]]
            while j < len(sw) and sw[j][0] <= t:
                pt = sw[j]
                j += 1
                if pt[3] == 1 and not (f.high[pt[1] + 1:t + 1] > pt[2]).any():
                    highs.append([pt[2], pt[1], 1])
                elif pt[3] == -1 and not (f.low[pt[1] + 1:t + 1] < pt[2]).any():
                    lows.append([pt[2], pt[1], -1])
            highs, lows = highs[-SWINGS:], lows[-SWINGS:]
            up = [x[0] for x in highs if x[0] > c]
            dn = [x[0] for x in lows if x[0] < c]
            if up:
                o["bsl"][t] = min(up)
                if np.isfinite(a[t]) and a[t] > 0:
                    o["bsl_dist_atr"][t] = (min(up) - c) / a[t]
            if dn:
                o["ssl"][t] = max(dn)
                if np.isfinite(a[t]) and a[t] > 0:
                    o["ssl_dist_atr"][t] = (c - max(dn)) / a[t]
            eqh, eql = _equal(highs, tol), _equal(lows, tol)
            if eqh is not None:
                o["eqh"][t], o["eqh_level"][t] = 1.0, eqh
            if eql is not None:
                o["eql"][t], o["eql_level"][t] = 1.0, eql
            if last_ssl is not None:
                o["since_ssl_sweep"][t] = t - last_ssl
            if last_bsl is not None:
                o["since_bsl_sweep"][t] = t - last_bsl
            t += 1
        yield


def read(f: Frame, i: int) -> dict:
    g = lambda out, d=2: val(f, "liquidity", PARAMS, out, i, d)  # noqa: E731
    s_ssl, s_bsl = g("since_ssl_sweep", 0), g("since_bsl_sweep", 0)
    recent = None
    if g("ambiguous"):
        recent = "AMBIGUOUS"
    elif s_ssl is not None and s_ssl <= RECENT and (s_bsl is None or s_ssl < s_bsl):
        recent = "SELL_SIDE"
    elif s_bsl is not None and s_bsl <= RECENT:
        recent = "BUY_SIDE"
    return {
        "buy_side_level": g("bsl"), "sell_side_level": g("ssl"), "buy_side_distance_atr": g("bsl_dist_atr"), "sell_side_distance_atr": g("ssl_dist_atr"),
        "equal_highs": g("eqh_level") if g("eqh") else None, "equal_lows": g("eql_level") if g("eql") else None,
        "recent_sweep": recent, "sweep_bars_ago": s_ssl if recent == "SELL_SIDE" else s_bsl if recent == "BUY_SIDE" else None,
        "levels": {
            "previous_day_high": val(f, "prev_day", {}, "high", i, 2), "previous_day_low": val(f, "prev_day", {}, "low", i, 2),
            "previous_week_high": g("pwh"), "previous_week_low": g("pwl"),
            "opening_range_high": val(f, "orb", {"minutes": 15}, "high", i, 2), "opening_range_low": val(f, "orb", {"minutes": 15}, "low", i, 2),
        },
        "note": "a sweep is a pattern on the chart, not proof of institutional orders",
    }


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    g = lambda out: val(f, "liquidity", PARAMS, out, i)  # noqa: E731
    c = float(f.close[i])
    a = val(f, "atr", {"period": 14}, "value", i)
    pdh, pdl = val(f, "prev_day", {}, "high", i), val(f, "prev_day", {}, "low", i)
    up, dn = g("ssl_swept"), g("bsl_swept")
    return {
        "liq_bsl_dist_atr": g("bsl_dist_atr"), "liq_ssl_dist_atr": g("ssl_dist_atr"), "liq_eqh": g("eqh"), "liq_eql": g("eql"),
        "liq_since_ssl_sweep": g("since_ssl_sweep"), "liq_since_bsl_sweep": g("since_bsl_sweep"),
        "liq_sweep": None if up is None or dn is None else up - dn,
        "liq_pdh_dist_atr": None if pdh is None or not a else (pdh - c) / a, "liq_pdl_dist_atr": None if pdl is None or not a else (c - pdl) / a,
    }


def rule(side: str) -> dict:
    if side == "long":  # stops under a swing low were just run and the price closed back above
        return C(I("liquidity", "since_ssl_sweep", **PARAMS), "lte", RECENT)
    return C(I("liquidity", "since_bsl_sweep", **PARAMS), "lte", RECENT)


MODULE = Module(
    id="liquidity", label="Liquidity", version="1.0", quality=EXACT,
    description="Buy-side and sell-side liquidity (untaken swing highs and lows), equal highs and lows, sweeps, previous day and week "
                "high / low and the opening range. A sweep is a chart pattern, not proof of institutional orders.",
    read=read, features=features, rule=rule,
    rule_text={"long": f"a sell-side sweep (a swing low run and closed back above) in the last {RECENT} bars",
               "short": f"a buy-side sweep (a swing high run and closed back below) in the last {RECENT} bars"},
    indicators=("liquidity", "prev_day", "orb"), warmup=140,
)
