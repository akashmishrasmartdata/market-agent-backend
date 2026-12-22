"""
Support and resistance engine: the last confirmed swing highs and lows clustered into zones. Swings within
`tolerance` ATR of each other are one zone (merged, so one price level is never counted as several independent
confirmations); a zone's strength is how many swings made it. Support is the nearest zone at or under the close,
resistance the nearest at or over it. Dynamic levels (the 20 / 50 EMA and the VWAP) come from the indicators.

Supply and demand zones (a base before a strong departure) are their own engine (supply_demand.py).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..trading.indicators import Frame, P, _swings, reg
from . import incremental
from .base import EXACT, C, I, Module, val

STRENGTH, TOLERANCE, SWINGS, MIN_SWINGS = 5, 0.3, 20, 4
PARAMS = {"strength": STRENGTH, "tolerance": TOLERANCE}
FAR = 99.0  # the "room" output when there is no zone that way


def _clusters(points: List[float], tol: float) -> List[List[float]]:
    """[low, high, touches] of the points merged where neighbours are within tol."""
    if not points:
        return []
    ps = sorted(points)
    out = [[ps[0], ps[0], 1]]
    for p in ps[1:]:
        if p - out[-1][1] <= tol:
            out[-1][1] = p
            out[-1][2] += 1
        else:
            out.append([p, p, 1])
    return out


@reg("sr_zones", "Support and resistance zones (clustered swings)", "levels",
     [P("strength", STRENGTH, 1, 30, "Swing bars each side"), P("tolerance", TOLERANCE, 0.05, 3, "Merge within, ATR")],
     outputs=(("support", "Nearest support zone (top)"), ("support_low", "Its bottom"), ("support_touches", "Its swings"),
              ("resistance", "Nearest resistance zone (bottom)"), ("resistance_high", "Its top"), ("resistance_touches", "Its swings"),
              ("room_up_atr", f"Up to resistance, ATR ({FAR:g} = none)"), ("room_down_atr", f"Down to support, ATR ({FAR:g} = none)"),
              ("in_zone", "The close is inside a zone (1 = yes)")), overlay=True,
     description="The last 20 confirmed swing highs and lows merged into zones (swings within the tolerance are one zone), with the "
                 "nearest support under the price, the nearest resistance over it and the room to each.", warmup_bars=140)
def _sr(f: Frame, strength, tolerance):
    fills = {k: np.nan for k in ("support", "support_low", "support_touches", "resistance", "resistance_high", "resistance_touches")}
    fills |= {"room_up_atr": FAR, "room_down_atr": FAR, "in_zone": 0.0}
    o, _ = incremental.run(f, ("sr_zones", int(strength), float(tolerance)), lambda src, out: _walk(src, out, int(strength), float(tolerance)), fills)
    return dict(o)


def _walk(src: incremental.Src, o: Dict[str, np.ndarray], strength: int, tolerance: float):
    """The zones bar by bar (a generator continued by longer frames of the same bars: incremental.py)."""
    j = 0
    pts: List[float] = []
    zones: List[List[float]] = []
    dirty = False
    last_tol = None
    t = 0
    while True:
        a = src.atr
        sw = src.swings(strength)
        while t < src.n:
            while j < len(sw) and sw[j][0] <= t:
                pts.append(sw[j][2])
                j += 1
                dirty = True
            pts = pts[-SWINGS:]
            if not np.isfinite(a[t]) or a[t] <= 0 or len(pts) < MIN_SWINGS:  # too few swings: not known, not "no level"
                o["room_up_atr"][t] = o["room_down_atr"][t] = o["in_zone"][t] = np.nan
                t += 1
                continue
            tol = float(tolerance) * a[t]
            if dirty or last_tol is None or abs(tol - last_tol) > 0.1 * last_tol:
                zones, dirty, last_tol = _clusters(pts, tol), False, tol
            c = src.close[t]
            below = [z for z in zones if z[0] <= c]
            above = [z for z in zones if z[1] >= c]
            if below:
                z = max(below, key=lambda z: z[1])
                o["support"][t], o["support_low"][t], o["support_touches"][t] = min(z[1], c), z[0], z[2]
                o["room_down_atr"][t] = max(0.0, (c - z[1]) / a[t])
            if above:
                z = min(above, key=lambda z: z[0])
                o["resistance"][t], o["resistance_high"][t], o["resistance_touches"][t] = max(z[0], c), z[1], z[2]
                o["room_up_atr"][t] = max(0.0, (z[0] - c) / a[t])
            o["in_zone"][t] = float(any(z[0] - 0.5 * tol <= c <= z[1] + 0.5 * tol for z in zones))
            t += 1
        yield


def read(f: Frame, i: int) -> dict:
    g = lambda out, d=2: val(f, "sr_zones", PARAMS, out, i, d)  # noqa: E731
    return {
        "support": None if g("support") is None else {"low": g("support_low"), "high": g("support"), "touches": g("support_touches", 0), "room_atr": g("room_down_atr")},
        "resistance": None if g("resistance") is None else {"low": g("resistance"), "high": g("resistance_high"), "touches": g("resistance_touches", 0),
                                                            "room_atr": g("room_up_atr")},
        "in_zone": None if g("in_zone") is None else bool(g("in_zone")),
        "dynamic": {"ema20": val(f, "ema", {"period": 20}, "value", i, 2), "ema50": val(f, "ema", {"period": 50}, "value", i, 2),
                    "vwap": val(f, "vwap", {}, "vwap", i, 2) if f.has_volume else None},
        "merged": "swings within 0.3 ATR are one zone",
    }


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    g = lambda out: val(f, "sr_zones", PARAMS, out, i)  # noqa: E731
    return {"sr_room_up_atr": g("room_up_atr"), "sr_room_down_atr": g("room_down_atr"), "sr_in_zone": g("in_zone"),
            "sr_support_touches": g("support_touches"), "sr_resistance_touches": g("resistance_touches")}


def rule(side: str) -> dict:
    # On the bars: the zones are known (enough swings). The real test needs the trade's levels: level_check.
    return C(I("sr_zones", "room_up_atr" if side == "long" else "room_down_atr", **PARAMS), "gte", 0)


def level_check(f: Frame, i: int, side: str, entry: float, stop: float, target: float) -> Optional[str]:
    """The trade's own levels against the zones: no resistance zone between the entry and the target (a buy), no support
    zone between them (a sell short); unknown zones fail it too."""
    if side == "long":
        lo = val(f, "sr_zones", PARAMS, "resistance", i)
        room = val(f, "sr_zones", PARAMS, "room_up_atr", i)
        if room is None:
            return "support / resistance zones not known yet"
        if lo is not None and room < FAR and entry < lo < target:
            return f"resistance zone at {lo:,.2f} is before the target {target:,.2f}"
    else:
        hi = val(f, "sr_zones", PARAMS, "support", i)
        room = val(f, "sr_zones", PARAMS, "room_down_atr", i)
        if room is None:
            return "support / resistance zones not known yet"
        if hi is not None and room < FAR and target < hi < entry:
            return f"support zone at {hi:,.2f} is before the target {target:,.2f}"
    return None


MODULE = Module(
    id="support_resistance", label="Support and resistance", version="1.0", quality=EXACT,
    description="Swing highs and lows clustered into zones (merged, with their touches), the nearest support and resistance, the room to "
                "each in ATR, and the dynamic levels (EMA 20 / 50, VWAP).",
    read=read, features=features, rule=rule, level_check=level_check,
    rule_text={"long": "no resistance zone between the entry and the target", "short": "no support zone between the entry and the target"},
    indicators=("sr_zones", "ema", "vwap"), warmup=140,
)
