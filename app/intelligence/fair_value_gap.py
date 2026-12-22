"""
Fair value gap engine: three finished bars where the third's low is above the first's high (bullish gap, from the
first's high up to the third's low) or its high below the first's low (bearish). Unlike the single-gap "fvg"
indicator, gaps are kept with their life: the newest KEEP (12) open gaps of each side and the newest 12 inverse gaps (an
older one still open is dropped, bounding the work per bar: its later retests and its inversion are then not seen, and
the counts stop at 12):

    DETECTED -> ACTIVE (unfilled) -> price enters: PARTIAL (fill %, retest count) -> FILLED (traded to its far edge),
    INVALIDATED (a close beyond its far edge) or EXPIRED (older than max_age bars)

An invalidated gap turns into an inverse gap (IFVG) of the other side: a bearish gap the price closed above is support.
A retest is a bar that trades into a gap and closes back outside it on the gap's side (a wick into it).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..trading.indicators import Frame, P, reg
from . import incremental
from .base import AMBIGUOUS, EXACT, ANY, C, I, Module, bar_time, diff, num, val

MIN_ATR, MAX_AGE, KEEP = 0.1, 120, 12
PARAMS = {"min_atr": MIN_ATR, "max_age": MAX_AGE}
OUTS = ("bull", "bear", "active_bull", "active_bear", "near_bull_top", "near_bull_bottom", "near_bull_fill", "near_bull_retests", "near_bull_age",
        "near_bull_size_atr", "near_bear_top", "near_bear_bottom", "near_bear_fill", "near_bear_retests", "near_bear_age", "near_bear_size_atr",
        "bull_retest", "bear_retest", "dist_bull_atr", "dist_bear_atr", "ifvg_bull_top", "ifvg_bull_bottom", "ifvg_bear_top", "ifvg_bear_bottom",
        "ifvg_bull_retest", "ifvg_bear_retest")


COUNTS = ("bull", "bear", "active_bull", "active_bear", "bull_retest", "bear_retest", "ifvg_bull_retest", "ifvg_bear_retest")
FILLS = {k: (0.0 if k in COUNTS else np.nan) for k in OUTS}


def _walk(src: incremental.Src, o: Dict[str, np.ndarray], min_atr: float, max_age: int):
    """The gaps' life bar by bar (a generator: it stops after the frame's last bar and continues with a longer frame
    of the same bars; incremental.py). Writes bar t's outputs only at t; src.state = (open gaps, inverse gaps, ended)."""
    zones: List[dict] = []
    inverse: List[dict] = []
    ended: List[dict] = []
    t = 0
    while True:
        f, a = src, src.atr
        while t < src.n:
            h, lo, c = f.high[t], f.low[t], f.close[t]
            # What happens to the gaps there were before this bar.
            keep: List[dict] = []
            for z in zones:
                top, bot, up = z["top"], z["bottom"], z["dir"] > 0
                entered = lo <= top if up else h >= bot
                if entered:
                    depth = (top - max(lo, bot)) if up else (min(h, top) - bot)
                    z["fill"] = max(z["fill"], min(1.0, depth / (top - bot)) if top > bot else 1.0)
                    if not z["inside"]:
                        z["retests"] += 1
                    if (up and c > top) or (not up and c < bot):
                        o["bull_retest" if up else "bear_retest"][t] = 1.0
                z["inside"] = bool(entered)
                if (up and c < bot) or (not up and c > top):
                    z["status"], z["ended"] = "INVALIDATED", t
                    inverse.append({"dir": -z["dir"], "top": top, "bottom": bot, "born": t, "from": z["born"]})
                elif (up and lo <= bot) or (not up and h >= top):
                    z["status"], z["ended"], z["fill"] = "FILLED", t, 1.0
                elif t - z["born"] > max_age:
                    z["status"], z["ended"] = "EXPIRED", t
                else:
                    z["status"] = "PARTIAL" if z["fill"] > 0 else "ACTIVE"
                    keep.append(z)
                    continue
                ended.append(z)
            zones = keep
            ended = ended[-50:]
            inv_keep: List[dict] = []
            for z in inverse:
                if z["born"] < t:
                    up = z["dir"] > 0
                    if (up and c < z["bottom"]) or (not up and c > z["top"]) or t - z["born"] > max_age:
                        continue
                    if up and lo <= z["top"] and c > z["top"]:
                        o["ifvg_bull_retest"][t] = 1.0
                    if not up and h >= z["bottom"] and c < z["bottom"]:
                        o["ifvg_bear_retest"][t] = 1.0
                inv_keep.append(z)
            inverse = inv_keep[-KEEP:]
            # A new gap at this bar (bars t-2, t-1, t).
            if t >= 2 and np.isfinite(a[t]) and a[t] > 0:
                vol_ratio = None
                if f.has_volume:
                    prev = f.volume[max(0, t - 21):t - 1]
                    vol_ratio = float(f.volume[t - 1] / prev.mean()) if len(prev) and prev.mean() > 0 else None
                disp = abs(f.close[t - 1] - f.open[t - 1]) / a[t]
                if lo - f.high[t - 2] > min_atr * a[t]:
                    o["bull"][t] = 1.0
                    zones.append({"dir": 1, "top": float(lo), "bottom": float(f.high[t - 2]), "born": t, "size_atr": float((lo - f.high[t - 2]) / a[t]),
                                  "fill": 0.0, "retests": 0, "inside": False, "status": "ACTIVE", "displacement_atr": float(disp), "volume_ratio": vol_ratio})
                if f.low[t - 2] - h > min_atr * a[t]:
                    o["bear"][t] = 1.0
                    zones.append({"dir": -1, "top": float(f.low[t - 2]), "bottom": float(h), "born": t, "size_atr": float((f.low[t - 2] - h) / a[t]),
                                  "fill": 0.0, "retests": 0, "inside": False, "status": "ACTIVE", "displacement_atr": float(disp), "volume_ratio": vol_ratio})
                bulls = [z for z in zones if z["dir"] > 0][-KEEP:]
                bears = [z for z in zones if z["dir"] < 0][-KEEP:]
                zones = sorted(bulls + bears, key=lambda z: z["born"])
            # The outputs at this bar.
            bulls = [z for z in zones if z["dir"] > 0 and z["bottom"] <= c]
            bears = [z for z in zones if z["dir"] < 0 and z["top"] >= c]
            o["active_bull"][t] = sum(1 for z in zones if z["dir"] > 0)
            o["active_bear"][t] = sum(1 for z in zones if z["dir"] < 0)
            if bulls:
                z = max(bulls, key=lambda z: z["top"])
                o["near_bull_top"][t], o["near_bull_bottom"][t], o["near_bull_fill"][t] = z["top"], z["bottom"], z["fill"] * 100
                o["near_bull_retests"][t], o["near_bull_age"][t], o["near_bull_size_atr"][t] = z["retests"], t - z["born"], z["size_atr"]
                if np.isfinite(a[t]) and a[t] > 0:
                    o["dist_bull_atr"][t] = (c - z["top"]) / a[t]
            if bears:
                z = min(bears, key=lambda z: z["bottom"])
                o["near_bear_top"][t], o["near_bear_bottom"][t], o["near_bear_fill"][t] = z["top"], z["bottom"], z["fill"] * 100
                o["near_bear_retests"][t], o["near_bear_age"][t], o["near_bear_size_atr"][t] = z["retests"], t - z["born"], z["size_atr"]
                if np.isfinite(a[t]) and a[t] > 0:
                    o["dist_bear_atr"][t] = (z["bottom"] - c) / a[t]
            ib = [z for z in inverse if z["dir"] > 0]
            isb = [z for z in inverse if z["dir"] < 0]
            if ib:
                o["ifvg_bull_top"][t], o["ifvg_bull_bottom"][t] = ib[-1]["top"], ib[-1]["bottom"]
            if isb:
                o["ifvg_bear_top"][t], o["ifvg_bear_bottom"][t] = isb[-1]["top"], isb[-1]["bottom"]
            if not np.isfinite(a[t]):  # no ATR yet: no gap can be judged, so nothing is known (not "no gap")
                for k in COUNTS:
                    o[k][t] = np.nan
            t += 1
        src.state = (zones, inverse, ended)
        yield


def _copy_state(st) -> Tuple[List[dict], List[dict], List[dict]]:
    zones, inverse, ended = st
    return [dict(z) for z in zones], [dict(z) for z in inverse], [dict(z) for z in ended]


def _pass(f: Frame, min_atr: float, max_age: int, stop: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], List[dict], List[dict], List[dict]]:
    """Runs the gaps' life over the bars up to `stop` (default all). Returns the per-bar outputs, the gaps open at the
    last bar run, the inverse gaps open then, and the gaps that ended (filled, invalidated, expired), newest last."""
    o, st = incremental.batch(f, lambda src, out: _walk(src, out, float(min_atr), int(max_age)), FILLS, stop)
    return (o, *_copy_state(st))


@reg("fvg_zones", "Fair value gaps (every gap, with its life)", "structure",
     [P("min_atr", MIN_ATR, 0, 5, "Least gap, in ATR"), P("max_age", MAX_AGE, 5, 2000, "Expires after, bars")],
     outputs=(("bull", "New bullish gap"), ("bear", "New bearish gap"), ("active_bull", "Open bullish gaps"), ("active_bear", "Open bearish gaps"),
              ("near_bull_top", "Nearest bullish gap at or below the price: top"), ("near_bull_bottom", "... bottom"),
              ("near_bull_fill", "... filled, %"), ("near_bull_retests", "... times the price came back into it"), ("near_bull_age", "... age, bars"),
              ("near_bull_size_atr", "... size, in ATR"), ("near_bear_top", "Nearest bearish gap at or above the price: top"), ("near_bear_bottom", "... bottom"),
              ("near_bear_fill", "... filled, %"), ("near_bear_retests", "... retests"), ("near_bear_age", "... age, bars"), ("near_bear_size_atr", "... size, in ATR"),
              ("bull_retest", "Wick into a bullish gap, closed above it (1 = yes)"), ("bear_retest", "Wick into a bearish gap, closed below it"),
              ("dist_bull_atr", "Close above the nearest bullish gap's top, in ATR"), ("dist_bear_atr", "Close below the nearest bearish gap's bottom, in ATR"),
              ("ifvg_bull_top", "Inverse bullish gap (a broken bearish one) top"), ("ifvg_bull_bottom", "... bottom"),
              ("ifvg_bear_top", "Inverse bearish gap (a broken bullish one) top"), ("ifvg_bear_bottom", "... bottom"),
              ("ifvg_bull_retest", "Retest of an inverse bullish gap, holding"), ("ifvg_bear_retest", "Retest of an inverse bearish gap, holding")),
     overlay=True,
     description="Every three-bar imbalance kept with its life: active, partly filled (how much, how many returns), then filled, "
                 "invalidated (a close through it: it becomes an inverse gap of the other side) or expired.", warmup_bars=140)
def _fvg_zones(f: Frame, min_atr, max_age):
    o, st = incremental.run(f, ("fvg_zones", float(min_atr), int(max_age)), lambda src, out: _walk(src, out, float(min_atr), int(max_age)), FILLS)
    if float(min_atr) == MIN_ATR and int(max_age) == MAX_AGE and f.n:  # the last bar's gaps, for zones_at (a copy: the walk goes on)
        zones, inverse, ended = _copy_state(st)
        f.__dict__.setdefault("_fvg_at", {})[f.n - 1] = (zones, inverse, ended[-10:])
    return o


def zones_at(f: Frame, i: int) -> Tuple[List[dict], List[dict], List[dict]]:
    """The open gaps, inverse gaps and recently ended gaps at bar i (cached on the frame for the last bar)."""
    i = i % f.n if f.n else 0
    if i == f.n - 1:
        f.get("fvg_zones", PARAMS)
    cache = f.__dict__.setdefault("_fvg_at", {})
    if i not in cache:
        _, zones, inverse, ended = _pass(f, MIN_ATR, MAX_AGE, stop=i)
        cache.clear()
        cache[i] = (zones, inverse, ended[-10:])
    return cache[i]


def _out(f: Frame, z: dict, i: int) -> dict:
    return {"direction": "BULLISH" if z["dir"] > 0 else "BEARISH", "upper": num(z["top"]), "lower": num(z["bottom"]),
            "gap_points": num(z["top"] - z["bottom"]), "gap_atr": num(z.get("size_atr"), 2), "created_at": bar_time(f, z["born"]),
            "age_bars": i - z["born"], "fill_pct": num(z.get("fill", 0) * 100, 1), "retests": z.get("retests", 0), "status": z.get("status", "ACTIVE"),
            "displacement_atr": num(z.get("displacement_atr"), 2), "volume_ratio": num(z.get("volume_ratio"), 2)}


def read(f: Frame, i: int) -> dict:
    zones, inverse, ended = zones_at(f, i)
    c = float(f.close[i])
    bulls = sorted([z for z in zones if z["dir"] > 0], key=lambda z: -z["top"])
    bears = sorted([z for z in zones if z["dir"] < 0], key=lambda z: z["bottom"])
    below = [z for z in bulls if z["bottom"] <= c]
    above = [z for z in bears if z["top"] >= c]
    return {
        "active_bullish": len(bulls), "active_bearish": len(bears),
        "nearest_bullish_zone": [num(below[0]["bottom"]), num(below[0]["top"])] if below else None,
        "nearest_bearish_zone": [num(above[0]["bottom"]), num(above[0]["top"])] if above else None,
        "zones": [_out(f, z, i) for z in sorted(zones, key=lambda z: -z["born"])],
        "inverse_zones": [{"direction": "BULLISH" if z["dir"] > 0 else "BEARISH", "upper": num(z["top"]), "lower": num(z["bottom"]),
                           "created_at": bar_time(f, z["born"])} for z in reversed(inverse)],
        "recently_ended": [_out(f, z, i) | {"ended_at": bar_time(f, z["ended"])} for z in reversed(ended)],
        "retest": _side(val(f, "fvg_zones", PARAMS, "bull_retest", i), val(f, "fvg_zones", PARAMS, "bear_retest", i)),
    }


def _side(up: Optional[float], down: Optional[float]):
    if up is None or down is None:
        return None
    return AMBIGUOUS if up and down else "BULLISH" if up else "BEARISH" if down else None


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    g = lambda out: val(f, "fvg_zones", PARAMS, out, i)  # noqa: E731
    return {
        "fvg_active_bull": g("active_bull"), "fvg_active_bear": g("active_bear"), "fvg_dist_bull_atr": g("dist_bull_atr"), "fvg_dist_bear_atr": g("dist_bear_atr"),
        "fvg_near_bull_fill": g("near_bull_fill"), "fvg_near_bear_fill": g("near_bear_fill"), "fvg_near_bull_size_atr": g("near_bull_size_atr"),
        "fvg_near_bear_size_atr": g("near_bear_size_atr"), "fvg_retest": diff(g("bull_retest"), g("bear_retest")),
        "fvg_ifvg_retest": diff(g("ifvg_bull_retest"), g("ifvg_bear_retest")),
    }


def rule(side: str) -> dict:
    if side == "long":  # a bullish gap holding under the price (within 1.5 ATR), or a retest of one
        return ANY(C(I("fvg_zones", "bull_retest", **PARAMS), "is"), C(I("fvg_zones", "dist_bull_atr", **PARAMS), "between", low=0, high=1.5))
    return ANY(C(I("fvg_zones", "bear_retest", **PARAMS), "is"), C(I("fvg_zones", "dist_bear_atr", **PARAMS), "between", low=0, high=1.5))


MODULE = Module(
    id="fair_value_gap", label="Fair value gaps", version="1.0", quality=EXACT,
    description="Every three-bar gap with its direction, bounds, size (points and ATR), creation time, fill %, retests and status "
                "(active, partial, filled, invalidated, expired), and inverse gaps.",
    read=read, features=features, rule=rule,
    rule_text={"long": "an open bullish gap within 1.5 ATR under the price, or a bar that wicked into one and closed above it",
               "short": "an open bearish gap within 1.5 ATR above the price, or a bar that wicked into one and closed below it"},
    indicators=("fvg_zones",), warmup=140,
)
