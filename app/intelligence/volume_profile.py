"""
Volume profile engine: volume at price from the bars, its point of control (POC, the busiest price), value area (the
`value_area` % of the volume around the POC: VAH to VAL), high-volume nodes (HVN, prices the market accepted) and
low-volume nodes (LVN, prices it moved through fast).

Modes: the current session's developing profile, the previous session's, the previous week's, and (in the snapshot) a
fixed range of the last N bars. Bars carry no volume-at-price: each bar's volume is spread evenly over its range, so
every number here is APPROXIMATE; exact profiles need trade-by-trade data. An index has no volume of its own: its
frame is the futures contract's (the trader watches the futures).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..trading.indicators import Frame, Param, P, reg
from . import incremental
from .base import APPROXIMATE, C, I, Module, num, val

VALUE_AREA = 70
MODES = ("session", "previous", "week")


def _bins(base: float) -> float:
    return max(base * 0.001, 0.05)


def _add(hist: np.ndarray, lo_b: int, hi_b: int, v: float) -> None:
    hist[lo_b:hi_b + 1] += v / max(1, hi_b - lo_b + 1)


def profile(high: np.ndarray, low: np.ndarray, vol: np.ndarray, value_area: float = VALUE_AREA) -> Optional[dict]:
    """The profile of these bars: poc, vah, val, hvn [prices], lvn [prices], bins [(price, volume)]."""
    ok = np.isfinite(high) & np.isfinite(low) & np.isfinite(vol)
    if not ok.any() or np.nansum(vol[ok]) <= 0:
        return None
    hi_, lo_, v_ = high[ok], low[ok], vol[ok]
    base = float(lo_.min())
    width = _bins(base)
    nb = int(math.floor((float(hi_.max()) - base) / width)) + 1
    if nb > 5000:  # a very wide range: coarser bins
        width = (float(hi_.max()) - base) / 4999
        nb = 5000
    hist = np.zeros(nb)
    lb = np.floor((lo_ - base) / width).astype(int)
    hb = np.minimum(np.floor((hi_ - base) / width).astype(int), nb - 1)
    for a, b, v in zip(lb, hb, v_):
        _add(hist, a, b, float(v))
    return _summary(hist, base, width, value_area, bins=True)


def _value_area(hist: np.ndarray, top: int, need: float) -> tuple:
    """Grows the value area from the POC one bin at a time toward the busier neighbour (ties go up), as the session
    profile always did, until it holds `need` of the volume."""
    h = hist.tolist()
    lo_k = hi_k = top
    acc = h[top]
    last = len(h) - 1
    while acc < need and (lo_k > 0 or hi_k < last):
        up = h[hi_k + 1] if hi_k < last else -1.0
        dn = h[lo_k - 1] if lo_k > 0 else -1.0
        if up >= dn:
            hi_k += 1
            acc += up if up > 0 else 0.0
        else:
            lo_k -= 1
            acc += dn if dn > 0 else 0.0
    return lo_k, hi_k


def _summary(hist: np.ndarray, base: float, width: float, value_area: float, bins: bool = False) -> dict:
    total = float(hist.sum())
    top = int(np.argmax(hist))
    lo_k, hi_k = _value_area(hist, top, total * value_area / 100)
    hvn, lvn = _nodes(hist)
    price = lambda k: base + (k + 0.5) * width  # noqa: E731
    out = {"poc": price(top), "vah": base + (hi_k + 1) * width, "val": base + lo_k * width, "hvn": [price(k) for k in hvn], "lvn": [price(k) for k in lvn],
           "width": width}
    if bins:
        out["bins"] = [(round(price(k), 2), round(float(v), 1)) for k, v in enumerate(hist) if v > 0]
    return out


def _nodes(hist: np.ndarray) -> Tuple[List[int], List[int]]:
    """Local peaks of the smoothed profile well above its average (HVN) and local troughs well below it (LVN)."""
    n = len(hist)
    if n < 5:
        return [], []
    p = np.empty(n + 2)
    p[0] = p[-1] = 0.0
    p[1:-1] = hist
    s = (p[:-2] + p[1:-1] + p[2:]) / 3  # the same as a centred 3-bin average with zeros beyond the ends
    pos = s > 0
    m = float(s[pos].mean()) if pos.any() else 0.0
    mid, left, right = s[1:-1], s[:-2], s[2:]
    peak = np.flatnonzero((mid >= left) & (mid > right) & (mid >= 1.3 * m)) + 1
    trough = np.flatnonzero((mid <= left) & (mid < right) & (mid <= 0.5 * m)) + 1
    return peak.tolist(), trough.tolist()


def _nearest(levels: List[float], c: float) -> float:
    return min(levels, key=lambda x: abs(x - c)) if levels else np.nan


@reg("vp", "Volume profile: POC, VAH, VAL, HVN, LVN", "volume",
     [Param("mode", "session", 0, 0, "Profile of", MODES), P("value_area", VALUE_AREA, 50, 95, "Value area, %")],
     outputs=(("poc", "Point of control"), ("vah", "Value area high"), ("val", "Value area low"), ("hvn", "Nearest high-volume node"),
              ("lvn", "Nearest low-volume node"), ("position", "Close vs the value area (+1 above VAH, -1 below VAL, 0 inside)"),
              ("poc_dist_atr", "Close above the POC, in ATR")), overlay=True, needs_volume=True,
     description="Volume at price, estimated from the bars (each bar's volume spread over its range): the busiest price (POC), the "
                 "value area around it (VAH-VAL), and the high- and low-volume nodes. Of the session so far, the previous session, "
                 "or the previous week.")
def _vp(f: Frame, mode, value_area):
    n = f.n
    fills = {k: np.nan for k in ("poc", "vah", "val", "hvn", "lvn", "position", "poc_dist_atr")}
    if not n or not f.has_volume:
        return {k: np.full(n, np.nan) for k in fills}
    walk = _session_walk if mode == "session" else _period_walk
    o, _ = incremental.run(f, ("vp", str(mode), float(value_area)), lambda src, out: walk(src, out, str(mode), float(value_area)), fills)
    return dict(o)


def _session_walk(src: incremental.Src, o: Dict[str, np.ndarray], mode: str, va: float):
    """The developing session's profile bar by bar (a generator continued by longer frames: incremental.py)."""
    hist = np.zeros(0)
    base = width = 0.0
    i = 0
    while True:
        f, a = src, src.atr
        start = src.f.day_starts()
        while i < src.n:
            if i == 0 or start[i] == i:
                base = float(f.open[i]) * 0.97
                width = _bins(float(f.open[i]))
                hist = np.zeros(max(64, int(0.06 * f.open[i] / width) + 1))
            lb, hb = int(math.floor((f.low[i] - base) / width)), int(math.floor((f.high[i] - base) / width))
            if lb < 0 or hb >= len(hist):  # moved beyond the prepared range: widen it
                pad_lo, pad_hi = max(0, -lb) + 16, max(0, hb - len(hist) + 1) + 16
                hist = np.r_[np.zeros(pad_lo), hist, np.zeros(pad_hi)]
                base -= pad_lo * width
                lb, hb = lb + pad_lo, hb + pad_lo
            if np.isfinite(f.volume[i]) and f.volume[i] > 0:
                _add(hist, lb, hb, float(f.volume[i]))
            if hist.sum() > 0:
                nz = np.flatnonzero(hist)
                s = _summary(hist[nz[0]:nz[-1] + 1], base + nz[0] * width, width, va)
                _put(o, i, s, f.close[i], a[i])
            i += 1
        yield


def _period_walk(src: incremental.Src, o: Dict[str, np.ndarray], mode: str, va: float):
    """The previous session's (or week's) profile: one for each period, from the finished bars of the period before it
    (a generator continued by longer frames: incremental.py)."""
    prev = None
    p0 = 0
    i = 0
    while True:
        f, a = src, src.atr
        key = src.f.day if mode == "previous" else (src.f.day + 3) // 7
        while i < src.n:
            if i > 0 and key[i] != key[i - 1]:  # a new period: the one before it is finished
                prev = profile(f.high[p0:i], f.low[p0:i], f.volume[p0:i], va)
                p0 = i
            if prev is not None:
                _put(o, i, prev, f.close[i], a[i])
            i += 1
        yield


def _put(o: Dict[str, np.ndarray], i: int, s: dict, c: float, a: float) -> None:
    o["poc"][i], o["vah"][i], o["val"][i] = s["poc"], s["vah"], s["val"]
    o["hvn"][i], o["lvn"][i] = _nearest(s["hvn"], c), _nearest(s["lvn"], c)
    o["position"][i] = 1.0 if c > s["vah"] else -1.0 if c < s["val"] else 0.0
    if np.isfinite(a) and a > 0:
        o["poc_dist_atr"][i] = (c - s["poc"]) / a


def _mode(f: Frame, i: int, mode: str) -> Optional[dict]:
    p = {"mode": mode, "value_area": VALUE_AREA}
    poc = val(f, "vp", p, "poc", i, 2)
    if poc is None:
        return None
    pos = val(f, "vp", p, "position", i)
    return {"poc": poc, "vah": val(f, "vp", p, "vah", i, 2), "val": val(f, "vp", p, "val", i, 2), "nearest_hvn": val(f, "vp", p, "hvn", i, 2),
            "nearest_lvn": val(f, "vp", p, "lvn", i, 2), "position": None if pos is None else ("ABOVE_VALUE" if pos > 0 else "BELOW_VALUE" if pos < 0 else "IN_VALUE"),
            "poc_distance_atr": val(f, "vp", p, "poc_dist_atr", i, 2)}


def read(f: Frame, i: int, fixed_bars: int = 75) -> dict:
    if not f.has_volume:
        return {"quality": "UNAVAILABLE", "why": "no volume in these bars"}
    lo = max(0, i - fixed_bars + 1)
    fixed = profile(f.high[lo:i + 1], f.low[lo:i + 1], f.volume[lo:i + 1])
    cur = _mode(f, i, "session") or {}
    return {
        "poc": cur.get("poc"), "vah": cur.get("vah"), "val": cur.get("val"), "position": cur.get("position"),
        "developing": cur or None, "previous_session": _mode(f, i, "previous"), "previous_week": _mode(f, i, "week"),
        "fixed_range": None if fixed is None else {"bars": i - lo + 1, "poc": num(fixed["poc"]), "vah": num(fixed["vah"]), "val": num(fixed["val"]),
                                                   "hvn": [num(x) for x in fixed["hvn"][:6]], "lvn": [num(x) for x in fixed["lvn"][:6]]},
        "quality": APPROXIMATE, "why": "estimated from OHLCV bars: each bar's volume spread over its range (exact profiles need trade data)",
    }


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    if not f.has_volume:
        return {k: None for k in ("vp_position", "vp_poc_dist_atr", "vp_prev_position", "vp_prev_poc_dist_atr", "vp_week_position")}
    s, pv, wk = {"mode": "session", "value_area": VALUE_AREA}, {"mode": "previous", "value_area": VALUE_AREA}, {"mode": "week", "value_area": VALUE_AREA}
    return {"vp_position": val(f, "vp", s, "position", i), "vp_poc_dist_atr": val(f, "vp", s, "poc_dist_atr", i),
            "vp_prev_position": val(f, "vp", pv, "position", i), "vp_prev_poc_dist_atr": val(f, "vp", pv, "poc_dist_atr", i),
            "vp_week_position": val(f, "vp", wk, "position", i)}


def rule(side: str) -> dict:
    # Accepted above (below) the previous session's busiest price.
    return C("close", "gt" if side == "long" else "lt", I("vp", "poc", mode="previous", value_area=VALUE_AREA))


MODULE = Module(
    id="volume_profile", label="Volume profile", version="1.0", quality=APPROXIMATE,
    description="POC, value area (VAH / VAL), HVN and LVN of the developing session, the previous session, the previous week and a fixed "
                "range. Estimated from OHLCV bars (index: its futures' volume), so marked approximate.",
    read=read, features=features, rule=rule,
    rule_text={"long": "the close is above the previous session's point of control", "short": "the close is below the previous session's point of control"},
    indicators=("vp",), warmup=20, warmup_sessions=1, needs_volume=True,
    # Approximate (from OHLCV bars, not from traded prices and sizes): context, confirmation or research only until real-data
    # research shows it helps out of sample. Its condition above is studied, never enforced.
    mandatory_allowed=False,
    not_mandatory="it is estimated from OHLCV bars, not from the trades themselves, and no real-data study has shown it helps out of "
                  "sample: context, confirmation or research only (its condition is still studied)",
)
