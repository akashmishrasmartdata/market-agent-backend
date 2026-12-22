"""
Chart pattern engine: the registry's swing-based patterns (head and shoulders and its inverse, double top / bottom,
flags, triangles, wedges, rectangles), each read with its life:

    DETECTED (the shape is there, its line not broken) -> CONFIRMED (a close through the line) ->
    RETESTED (back to the line within RETEST bars, holding) / COMPLETED (its measured target reached) /
    INVALIDATED (a close back through the line by more than half an ATR, or beyond its stop level) /
    EXPIRED (EXPIRE bars after the confirmation without any of those)

Only CONFIRMED and RETESTED confirm an entry. The ATR used to judge a confirmation is the one at that bar, frozen.

A forming head and shoulders and a confirmed one are different things: only a confirmation counts as a signal.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..trading.indicators import Frame, P, reg
from . import incremental
from .base import EXACT, C, I, Module, bar_time, masked, num, val

WINDOW, RETEST = 120, 10
LINE = {"strength": 3, "touches": 5, "tolerance": 1.0}
# name -> (indicator, params, confirmation output, direction, line output, target output, stop output, shape test)
CONFIRMS = {
    "HEAD_AND_SHOULDERS": ("head_shoulders", {"strength": 5, "tolerance": 1.0}, "break_down", -1, "neckline", "target", "right_shoulder", ("pattern", 1)),
    "INVERSE_HEAD_AND_SHOULDERS": ("head_shoulders", {"strength": 5, "tolerance": 1.0}, "break_up", 1, "neckline", "target", "right_shoulder", ("pattern", -1)),
    "DOUBLE_TOP": ("double_top_bottom", {"strength": 5, "tolerance": 0.3}, "double_top", -1, None, None, None, None),
    "DOUBLE_BOTTOM": ("double_top_bottom", {"strength": 5, "tolerance": 0.3}, "double_bottom", 1, None, None, None, None),
    "BULL_FLAG": ("flag", {"pole": 5.0, "pole_bars": 8, "flag_bars": 15}, "breakout_up", 1, "flag_high", "target", "flag_low", ("pattern", 1)),
    "BEAR_FLAG": ("flag", {"pole": 5.0, "pole_bars": 8, "flag_bars": 15}, "breakout_down", -1, "flag_low", "target", "flag_high", ("pattern", -1)),
    "TRIANGLE_BREAKOUT_UP": ("triangle", LINE, "breakout_up", 1, "upper", None, "lower", ("type", None)),
    "TRIANGLE_BREAKOUT_DOWN": ("triangle", LINE, "breakout_down", -1, "lower", None, "upper", ("type", None)),
    "WEDGE_BREAKOUT_UP": ("wedge", LINE, "breakout_up", 1, "upper", None, "lower", ("type", None)),
    "WEDGE_BREAKOUT_DOWN": ("wedge", LINE, "breakout_down", -1, "lower", None, "upper", ("type", None)),
    "RECTANGLE_BREAKOUT_UP": ("rectangle", LINE, "breakout_up", 1, "upper", None, "lower", ("active", None)),
    "RECTANGLE_BREAKOUT_DOWN": ("rectangle", LINE, "breakout_down", -1, "lower", None, "upper", ("active", None)),
}
TRIANGLES = {1: "ASCENDING_TRIANGLE", 2: "DESCENDING_TRIANGLE", 3: "SYMMETRICAL_TRIANGLE"}
WEDGES = {1: "RISING_WEDGE", -1: "FALLING_WEDGE"}


EXPIRE = 30  # bars a confirmation stays a fresh entry confirmation without reaching its target
NONE, DETECTED, CONFIRMED, RETESTED, COMPLETED, INVALIDATED, EXPIRED = range(7)
STATUS = {DETECTED: "DETECTED", CONFIRMED: "CONFIRMED", RETESTED: "RETESTED", COMPLETED: "COMPLETED", INVALIDATED: "INVALIDATED", EXPIRED: "EXPIRED"}
ACTIVE = (CONFIRMED, RETESTED)  # the only states that confirm an entry


TRACK_FILLS = {"status": 0.0, "bar": np.nan, "line": np.nan, "target": np.nan, "stop": np.nan, "since": np.nan}


def track(f: Frame, name: str) -> Dict[str, np.ndarray]:
    """One pattern's life at every bar, from that bar and the bars before it: status, the confirmation's bar, its line,
    target and stop, and the ATR frozen at the confirmation (a later bar's ATR never re-judges an earlier event)."""
    cache = f.__dict__.setdefault("_chart_tracks", {})
    if name not in cache:
        res, _ = incremental.run(f, ("chart_track", name), lambda src, out: _walk(src, out, name), TRACK_FILLS)
        cache[name] = dict(res)
    return cache[name]


def _walk(src: incremental.Src, res: Dict[str, np.ndarray], name: str):
    """The pattern's life bar by bar (a generator continued by longer frames of the same bars: incremental.py)."""
    ind, params, out, d, line, target, stop, shape = CONFIRMS[name]
    cur = None
    t = 0
    while True:
        f = src.f
        conf = f.get(ind, params, out)
        a = src.atr
        ln = f.get(ind, params, line) if line else None
        tg = f.get(ind, params, target) if target else None
        sp = f.get(ind, params, stop) if stop else None
        sh = f.get(ind, params, shape[0]) if shape else None
        while t < src.n:
            if np.isfinite(conf[t]) and conf[t] > 0 and np.isfinite(a[t]):
                lvl = ln[t] if ln is not None and np.isfinite(ln[t]) else src.close[t]
                cur = {"b": t, "lvl": float(lvl), "tgt": float(tg[t]) if tg is not None and np.isfinite(tg[t]) else None,
                       "stp": float(sp[t]) if sp is not None and np.isfinite(sp[t]) else None, "atr": float(a[t]), "st": CONFIRMED, "at": t}
            elif cur is not None and cur["st"] in ACTIVE:
                c, b, lvl, atr_b = src.close[t], cur["b"], cur["lvl"], cur["atr"]
                if (d > 0 and c < lvl - 0.5 * atr_b) or (d < 0 and c > lvl + 0.5 * atr_b) or (
                        cur["stp"] is not None and ((d > 0 and c < cur["stp"]) or (d < 0 and c > cur["stp"]))):
                    cur["st"], cur["at"] = INVALIDATED, t
                elif cur["tgt"] is not None and ((d > 0 and src.high[t] >= cur["tgt"]) or (d < 0 and src.low[t] <= cur["tgt"])):
                    cur["st"], cur["at"] = COMPLETED, t
                elif t - b > EXPIRE:
                    cur["st"], cur["at"] = EXPIRED, t
                elif t - b <= RETEST and ((d > 0 and src.low[t] <= lvl + 0.25 * atr_b and c > lvl) or (d < 0 and src.high[t] >= lvl - 0.25 * atr_b and c < lvl)):
                    if cur["st"] == CONFIRMED:
                        cur["at"] = t
                    cur["st"] = RETESTED
            if cur is not None:
                res["status"][t], res["bar"][t], res["line"][t], res["since"][t] = cur["st"], cur["b"], cur["lvl"], cur["at"]
                res["target"][t] = np.nan if cur["tgt"] is None else cur["tgt"]
                res["stop"][t] = np.nan if cur["stp"] is None else cur["stp"]
            elif sh is not None and np.isfinite(sh[t]) and sh[t] != 0 and (shape[1] is None or sh[t] == shape[1]):
                res["status"][t] = DETECTED
            t += 1
        yield


@reg("chart_bias", "Chart patterns: the side of the active confirmations", "structure", [P("bars", EXPIRE, 1, 200, "Fresh for, bars")],
     outputs=(("bias", "Active confirmed patterns: +1 all bullish, -1 all bearish, 0 none or both"), ("active_bull", "Active bullish confirmations"),
              ("active_bear", "Active bearish confirmations")),
     description="Only patterns confirmed (a close through their line) and still valid count: not yet invalidated (a close back through "
                 "the line by half an ATR at confirmation, or beyond its stop), completed (target reached) or expired (older than "
                 "N bars). A pattern only forming counts for nothing.", warmup_bars=140)
def _chart_bias(f: Frame, bars):
    n = f.n
    bull, bear = np.zeros(n), np.zeros(n)
    for name, (ind, params, out, d, *_rest) in CONFIRMS.items():
        tr = track(f, name)
        fresh = np.isin(tr["status"], ACTIVE) & (np.arange(n) - np.nan_to_num(tr["bar"], nan=-1e9) <= int(bars))
        (bull if d > 0 else bear)[fresh] += 1
    bias = np.where((bull > 0) & (bear == 0), 1.0, np.where((bear > 0) & (bull == 0), -1.0, 0.0))
    known = np.isfinite(f.get("atr", {"period": 14})) & (np.arange(n) >= 139)
    return masked({"bias": bias, "active_bull": bull, "active_bear": bear}, known)


def _life(f: Frame, i: int, name: str) -> Optional[dict]:
    tr = track(f, name)
    st = int(tr["status"][i])
    ind, params, out, d, line, *_ = CONFIRMS[name]
    if st == NONE:
        return None
    if st == DETECTED:
        kind = name
        s_ = val(f, ind, params, CONFIRMS[name][7][0], i)
        if ind == "triangle":
            kind = TRIANGLES.get(int(s_ or 0), "TRIANGLE")
        elif ind == "wedge":
            kind = WEDGES.get(int(s_ or 0), "WEDGE")
        elif ind == "rectangle":
            kind = "RECTANGLE"
        if kind != name and name.endswith("_DOWN"):
            return None  # one entry for the shape, not one per side
        return {"pattern": kind.replace("_BREAKOUT_UP", ""), "status": "DETECTED", "direction": None if ind in ("triangle", "rectangle") else ("BULLISH" if d > 0 else "BEARISH"),
                "line": val(f, ind, params, line, i, 2) if line else None, "confirms_entry": False}
    b = int(tr["bar"][i])
    return {"pattern": name, "status": STATUS[st], "direction": "BULLISH" if d > 0 else "BEARISH", "confirmed_at": bar_time(f, b), "bars_ago": i - b,
            "line": num(tr["line"][i]), "target": num(tr["target"][i]), "stop": num(tr["stop"][i]), "status_since": bar_time(f, int(tr["since"][i])),
            "confirms_entry": st in ACTIVE and i - b <= EXPIRE}


def read(f: Frame, i: int) -> dict:
    found: List[dict] = [x for x in (_life(f, i, k) for k in CONFIRMS) if x]
    order = {"RETESTED": 0, "CONFIRMED": 1, "COMPLETED": 2, "DETECTED": 3, "INVALIDATED": 4, "EXPIRED": 5}
    found.sort(key=lambda x: (order.get(x["status"], 9), x.get("bars_ago") or 0))
    best = found[0] if found else None
    bias = val(f, "chart_bias", {"bars": EXPIRE}, "bias", i)
    return {"pattern": best["pattern"] if best else None, "status": best["status"] if best else None, "patterns": found[:8],
            "bias": None if bias is None else ("BULLISH" if bias > 0 else "BEARISH" if bias < 0 else "NEUTRAL"),
            "note": "only confirmed or retested patterns confirm an entry; detected, completed, invalidated and expired ones do not"}


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    p = {"bars": EXPIRE}
    return {"cp_bias": val(f, "chart_bias", p, "bias", i), "cp_active_bull": val(f, "chart_bias", p, "active_bull", i),
            "cp_active_bear": val(f, "chart_bias", p, "active_bear", i),
            "cp_hs": val(f, "head_shoulders", {"strength": 5, "tolerance": 1.0}, "pattern", i), "cp_flag": val(f, "flag", {"pole": 5.0, "pole_bars": 8, "flag_bars": 15}, "pattern", i),
            "cp_triangle": val(f, "triangle", LINE, "type", i), "cp_wedge": val(f, "wedge", LINE, "type", i)}


def rule(side: str) -> dict:
    return C(I("chart_bias", "bias", bars=EXPIRE), "gt" if side == "long" else "lt", 0)


MODULE = Module(
    id="chart_patterns", label="Chart patterns", version="1.0", quality=EXACT,
    description="Head and shoulders (and inverse), double tops and bottoms, bull and bear flags, ascending / descending / symmetrical "
                "triangles, rising and falling wedges and rectangles, each with its status: detected, confirmed, retested, completed or invalidated.",
    read=read, features=features, rule=rule,
    rule_text={"long": f"a bullish chart pattern confirmed in the last {EXPIRE} bars is still valid (not invalidated, completed or expired) and no bearish one is",
               "short": f"a bearish chart pattern confirmed in the last {EXPIRE} bars is still valid and no bullish one is"},
    indicators=("chart_bias", "head_shoulders", "double_top_bottom", "flag", "triangle", "wedge", "rectangle"), warmup=140,
)
