"""
The market intelligence snapshot: every engine's view of one instrument, in one object.

Built from 1-minute bars: each longer timeframe (3, 5, 10, 15, 30 minutes, 1 hour, the day) is made from them and read
at its last *finished* bar, so a 15-minute feature changes only when a 15-minute bar has closed (Frame.higher). The
detailed engines run on the chosen timeframe; structure and regime on every one. No LLM is involved: every value is
computed by the engines' rules, with its timeframe, time, status (available, warming up, unavailable, error), data
quality and freshness. Unknown is reported as unknown (None), never as neutral.

The bars are checked first (order, finite prices, high / low consistent); bars that fail are not read at all. The
bar-based part is cached per instrument, timeframes, last finished bar, data revision, volume source and engine
versions; the live options part is not cached here (the caller caches it by its own time and attaches it).
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..trading.indicators import DAY_MINUTES, Frame
from . import candles, order_flow, warmup
from .base import APPROXIMATE, EXACT, LIVE_ONLY, UNAVAILABLE, bar_time, num
from .registry import AVAILABLE, ERROR, MODULES, PER_BAR, features as feature_values, status as engine_status

TFS = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "1d": DAY_MINUTES}
DEFAULT_TF = "5m"
ENGINE_VERSION = "|".join(f"{k}:{m.version}" for k, m in MODULES.items())
_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
CACHE_SIZE, CACHE_TTL = 600, 120.0
STALE_AFTER_S = 180  # beyond the bar's own length: a last finished bar older than this (market open) is stale

# The snapshot's sections, in the spec's names.
SECTIONS = {"smart_money_concepts": "smc", "fair_value_gap": "fvg", "liquidity": "liquidity", "volume_profile": "volume_profile",
            "price_action": "price_action", "candlestick_patterns": "candlestick", "chart_patterns": "chart_pattern",
            "support_resistance": "support_resistance", "supply_demand": "supply_demand", "order_flow": "order_flow"}


def validate(f: Frame) -> List[str]:
    """What is wrong with these bars (empty: nothing). Any problem here stops the snapshot: bad bars are not read."""
    if not f.n:
        return ["no bars"]
    out = []
    if np.any(np.diff(f.t) <= 0):
        out.append("bar times are not in strictly increasing order")
    px = np.vstack([f.open, f.high, f.low, f.close])
    if not np.isfinite(px).all():
        out.append(f"{int((~np.isfinite(px)).any(axis=0).sum())} bar(s) with a missing price")
    elif (px <= 0).any():
        out.append("a price at or under zero")
    else:
        bad = (f.high < np.maximum(f.open, f.close) - 1e-9) | (f.low > np.minimum(f.open, f.close) + 1e-9) | (f.high < f.low)
        if bad.any():
            out.append(f"{int(bad.sum())} bar(s) whose high / low do not contain the open and close")
    if f.has_volume and (np.nan_to_num(f.volume) < 0).any():
        out.append("negative volume")
    return out


def frames(base: Frame, tfs: Sequence[str], charts: Optional[Dict[str, Frame]] = None) -> Dict[str, tuple]:
    """tf -> (frame, index of its last finished bar) for each timeframe: its own finished bars when they were loaded on
    their own (charts: the broker's bars of that size, so a longer chart has its own, longer history), else built from
    the base frame (only its finished bars count: Frame.higher)."""
    out: Dict[str, tuple] = {}
    for tf in tfs:
        m = TFS[tf]
        own = (charts or {}).get(tf)
        if own is not None and own.n:
            out[tf] = (own, own.n - 1)
            continue
        if m < base.interval or (m != DAY_MINUTES and m % base.interval):
            continue
        if m == base.interval:
            out[tf] = (base, base.n - 1)
            continue
        g, idx = base.higher(m)
        out[tf] = (g, int(idx[-1]) if len(idx) else -1)
    return out


def _tf(f: Frame) -> str:
    return next((k for k, v in TFS.items() if v == f.interval), f"{f.interval}m")


def _fresh(f: Frame, i: int, now: Optional[float]) -> dict:
    """How old the last finished bar is. Only judged when `now` is given and is inside a session."""
    if i < 0:
        return {"age_s": None, "stale": None}
    close_t = int(f.t[i]) + min(f.interval, DAY_MINUTES) * 60
    if now is None:
        return {"age_s": None, "stale": None}
    age = max(0.0, now - close_t)
    local_min = ((int(now) + 19800) % 86400) // 60
    open_now = 555 <= local_min <= 930 and f.interval < DAY_MINUTES
    return {"age_s": round(age), "stale": bool(open_now and age > f.interval * 60 + STALE_AFTER_S)}


def _module(mid: str, f: Frame, i: int, now: Optional[float]) -> dict:
    m = MODULES[mid]
    state, why = engine_status(mid, f, i)
    meta = {"engine": mid, "version": m.version, "timeframe": _tf(f), "at": bar_time(f, i), "quality": m.quality, "warmup_bars": m.warmup,
            "bars": i + 1, **_fresh(f, i, now)}
    if state != AVAILABLE:
        return {"_meta": {**meta, "status": state, "why": why, "available": False}}
    try:
        body = m.read(f, i)
    except Exception as exc:  # noqa: BLE001 - one engine that cannot read these bars does not hide the others
        from .registry import _log
        _log(mid, f, exc)
        return {"_meta": {**meta, "status": ERROR, "why": f"{type(exc).__name__}: {exc}"[:200], "available": False}}
    q = body.get("quality") if isinstance(body.get("quality"), str) else m.quality
    return {**body, "_meta": {**meta, "status": AVAILABLE, "why": None, "available": True, "quality": q}}


def _revision(f: Frame) -> str:
    """The data revision: a hash of the last bars' values, so a corrected bar (same time, other prices) is a new snapshot."""
    tail = np.column_stack([f.t[-3:], f.open[-3:], f.high[-3:], f.low[-3:], f.close[-3:], np.nan_to_num(f.volume[-3:])])
    return hashlib.blake2s(tail.astype(float).tobytes(), digest_size=8).hexdigest()


def build(base: Frame, symbol: str, tf: str = DEFAULT_TF, tfs: Sequence[str] = tuple(TFS), volume_from: Optional[str] = None,
          now: Optional[float] = None, use_cache: bool = True, charts: Optional[Dict[str, Frame]] = None,
          checks: Optional[Dict[str, dict]] = None) -> dict:
    """The bar-based snapshot of `symbol` from its 1-minute (or any shorter) bars. tf: the timeframe the detailed
    engines read; volume_from: where the volume comes from when not the instrument itself (an index's futures); now:
    the clock, for freshness; charts: longer timeframes' own bars, loaded on their own (frames()); checks: the candle
    checks of the bars as they came, before duplicates and the like were dropped (candles.clean), by timeframe."""
    problems = validate(base)
    if problems:
        return {"symbol": symbol, "available": False, "status": "INVALID_DATA", "why": problems,
                "data_quality": {"candles": "INVALID", "problems": problems, "candle_checks": checks or {}}}
    charts = {k: g for k, g in (charts or {}).items() if g is not None and g.n and not validate(g)}
    tfs = tuple(dict.fromkeys(list(tfs) + [tf]))
    key = (symbol, base.symbol, base.interval, tf, tfs, int(base.t[-1]), base.n, _revision(base), volume_from, ENGINE_VERSION,
           tuple(sorted((k, g.n, int(g.t[-1]), _revision(g)) for k, g in charts.items())))
    hit = _CACHE.get(key)
    if use_cache and hit and time.time() - hit[0] < CACHE_TTL:
        out = dict(hit[1])
        out["freshness"] = _fresh(*_primary(base, tf, tfs, charts), now)
        return out
    fr = frames(base, tfs, charts)
    if tf not in fr:
        tf = next(iter(fr))
    f, i = fr[tf]
    structure, regimes, per_tf = {}, {}, {}
    for k, (g, j) in fr.items():
        ms, rg = _module("market_structure", g, j, now), _module("market_regime", g, j, now)
        per_tf[k] = {"bars": j + 1, "last_finished": bar_time(g, j) if j >= 0 else None, "market_structure": ms["_meta"]["status"],
                     "market_regime": rg["_meta"]["status"], **_fresh(g, j, now),
                     "source": "own bars" if k in charts else ("these bars" if g is base else f"built from {_tf(base)} bars"),
                     "history": history(g, k), "candle_check": (checks or {}).get(k) or candles.of_frame(g, now)}
        structure[k] = ms.get("structure") if ms["_meta"]["available"] else None
        regimes[k] = rg.get("regime") if rg["_meta"]["available"] else None
    detail = {mid: _module(mid, f, i, now) for mid in PER_BAR}
    out: dict = {
        "symbol": symbol, "timestamp": bar_time(f, i) if i >= 0 else None, "timeframe": tf, "price": num(f.close[i]) if i >= 0 else None,
        "market_regime": detail["market_regime"].get("regime"), "market_regime_by_timeframe": regimes,
        "market_structure": structure, "market_structure_detail": detail["market_structure"],
    }
    for mid, name in SECTIONS.items():
        out[name] = detail.get(mid)
    out["regime"] = detail["market_regime"]
    has_vol = f.has_volume
    out["engine_status"] = {mid: {k: d["_meta"].get(k) for k in ("status", "why", "bars", "warmup_bars", "quality", "version")} for mid, d in detail.items()}
    out["data_quality"] = {
        "candles": "VALID", "timeframes": per_tf,
        "candle_issues": {k: v["candle_check"].get("problems") for k, v in per_tf.items() if (v.get("candle_check") or {}).get("problems")},
        "history_short": {k: v["history"]["why"] for k, v in per_tf.items() if not v["history"]["ok"]}, "volume": ("FROM " + volume_from) if volume_from and has_vol else ("VALID" if has_vol else UNAVAILABLE),
        "volume_profile": APPROXIMATE if has_vol else UNAVAILABLE, "order_flow": APPROXIMATE if has_vol else UNAVAILABLE,
        "order_flow_exact": UNAVAILABLE, "unavailable": order_flow.UNAVAILABLE_FEATURES,
    }
    out["features"] = feature_list(f, i)
    out["available"] = any(d["_meta"]["available"] for d in detail.values())
    out["engines"] = {mid: {"version": MODULES[mid].version, "quality": MODULES[mid].quality} for mid in MODULES}
    out["engine_version"] = ENGINE_VERSION
    out = _round(out)
    _CACHE[key] = (time.time(), out)
    while len(_CACHE) > CACHE_SIZE:
        _CACHE.popitem(last=False)
    out = dict(out)
    out["freshness"] = _fresh(f, i, now)
    return out


def history(g: Frame, tf: str) -> dict:
    """The sessions a chart holds against the sessions it should (warmup.MIN_SESSIONS); short = still warming up, said."""
    have = sessions_of(g)
    need = warmup.MIN_SESSIONS.get(tf, 0)
    out = {"sessions": have, "need": need, "ok": have >= need}
    if not out["ok"]:
        out["why"] = f"{have} of the {need} sessions a {tf} chart should hold: its longer indicators are still warming up"
    return out


def sessions_of(g: Frame) -> int:
    """The sessions (days) a frame's bars span (cached on the frame)."""
    hit = g.__dict__.get("_sessions")
    if hit is None:
        hit = int(len(np.unique(g.day))) if g.n else 0
        g.__dict__["_sessions"] = hit
    return hit


def _primary(base: Frame, tf: str, tfs: Sequence[str], charts: Optional[Dict[str, Frame]] = None):
    fr = frames(base, tfs, charts)
    return fr.get(tf) or next(iter(fr.values()))


def feature_list(f: Frame, i: int) -> List[dict]:
    """Every engine's numbers with where they come from (full precision; None = unknown, with its engine's status)."""
    vals, st = feature_values(f, i, with_status=True)
    at, tf = bar_time(f, i), _tf(f)
    out = []
    for name, v in vals.items():
        mid = owner(name)
        m = MODULES.get(mid)
        out.append({"feature": name, "engine": mid, "value": v, "timeframe": tf, "at": at, "available": v is not None,
                    "status": (st.get(mid) or {}).get("status"), "quality": m.quality if m else EXACT})
    return out


PREFIX = {"ms": "market_structure", "smc": "smart_money_concepts", "fvg": "fair_value_gap", "liq": "liquidity", "vp": "volume_profile",
          "pa": "price_action", "cs": "candlestick_patterns", "cp": "chart_patterns", "sr": "support_resistance", "sd": "supply_demand",
          "of": "order_flow", "rg": "market_regime"}


def owner(feature: str) -> str:
    return PREFIX.get(feature.removeprefix("mi_").split("_", 1)[0], "")


def _round(x, d: int = 4):
    """Display rounding of the snapshot's sections (the features list keeps full precision)."""
    if isinstance(x, float):
        return round(x, d) if np.isfinite(x) else None
    if isinstance(x, dict):
        return {k: (v if k == "features" else _round(v, d)) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, d) for v in x]
    return x


def with_options(snap: dict, options: Optional[dict]) -> dict:
    """The bar-based snapshot with the live options part attached (cached by its caller, by the chain's own time)."""
    out = dict(snap)
    out["options"] = options
    dq = dict(out.get("data_quality") or {})
    dq["options"] = LIVE_ONLY if options else "NOT_APPLICABLE"
    out["data_quality"] = dq
    return out
