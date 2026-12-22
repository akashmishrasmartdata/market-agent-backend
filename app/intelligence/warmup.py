"""
History needed per chart (the owner's review of 22 Dec 2026, P1): every timeframe gets enough finished sessions for
its indicators and engines to have warmed up, computed from what they need, never less than the owner's minimums:

    1m: 10 sessions   3m: 15   5m: 20   15m: 30   30m: 45   1h: 90   daily: 300 (up to 500)

What a strategy needs on its own chart = the most of: that minimum, its rules' warm-up bars (StrategyDef.bars_needed),
and each engine's warm-up (Module.warmup bars + warmup_sessions whole sessions before them) when an engine is used in
any mode but research only (research-only engines are read too, so they count as well, unless `engines=False`).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional

SESSION_MINUTES = 375  # 09:15-15:30
MIN_SESSIONS: Dict[str, int] = {"1m": 10, "3m": 15, "5m": 20, "10m": 25, "15m": 30, "30m": 45, "1h": 90, "1d": 300}
MAX_DAILY_SESSIONS = 500
MINUTES = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "1d": SESSION_MINUTES}


def bars_per_session(tf: str) -> int:
    m = MINUTES[tf]
    return 1 if tf == "1d" else math.ceil(SESSION_MINUTES / m)


def sessions_for(tf: str, warm_bars: int = 0, warm_sessions: int = 0) -> int:
    """Finished sessions of `tf` bars that hold warm_bars bars after warm_sessions whole sessions, at least the minimum."""
    need = math.ceil(max(0, warm_bars) / bars_per_session(tf)) + max(0, warm_sessions) + (1 if warm_bars or warm_sessions else 0)
    out = max(MIN_SESSIONS.get(tf, 20), need)
    return min(out, MAX_DAILY_SESSIONS) if tf == "1d" else out


def engine_warmup(modules: Optional[Iterable[str]] = None) -> tuple:
    """(bars, sessions) the intelligence engines need on a chart before their values count (None: every engine)."""
    from .registry import MODULES, PER_BAR

    ids = list(PER_BAR if modules is None else modules)
    bars = max((MODULES[k].warmup for k in ids if k in MODULES), default=0)
    sessions = max((MODULES[k].warmup_sessions for k in ids if k in MODULES), default=0)
    # The volume profile's previous week reads the five sessions before the current week.
    if any(k == "volume_profile" for k in ids):
        sessions = max(sessions, 6)
    return bars, sessions


def plan(sd, engines: bool = True) -> Dict[str, dict]:
    """For each chart the strategy reads (its own, its intelligence chart, the longer charts its rules name): the
    sessions and bars it needs, and why."""
    tfs = [sd.timeframe] + [t for t in (getattr(sd, "intelligence_tf", None),) if t] + list(getattr(sd, "higher_tfs", []) or [])
    rules_bars = int(sd.bars_needed()) if hasattr(sd, "bars_needed") else 0
    e_bars, e_sessions = engine_warmup() if engines else (0, 0)
    out: Dict[str, dict] = {}
    for tf in dict.fromkeys(tfs):
        if tf not in MINUTES:
            continue
        own = tf == sd.timeframe
        wb = max(rules_bars if own else 0, e_bars if (own and not sd.intelligence_tf) or tf == sd.intelligence_tf else 0)
        ws = e_sessions if (own and not sd.intelligence_tf) or tf == sd.intelligence_tf else 0
        n = sessions_for(tf, wb, ws)
        why = [f"at least {MIN_SESSIONS.get(tf, 20)} sessions (minimum for {tf})"]
        if wb:
            why.append(f"{wb} bars of warm-up")
        if ws:
            why.append(f"{ws} whole sessions before them")
        out[tf] = {"sessions": n, "bars": n * bars_per_session(tf), "why": "; ".join(why)}
    return out


def bars_needed(sd, engines: bool = True) -> int:
    """Bars of the strategy's own chart its frame should hold (plan()[own chart])."""
    p = plan(sd, engines)
    return p.get(sd.timeframe, {}).get("bars", 0)


def coverage(sessions_have: Dict[str, int], need: Dict[str, dict]) -> Dict[str, dict]:
    """Per chart: the sessions there are against the sessions needed (short = the values are still warming up)."""
    out = {}
    for tf, n in need.items():
        have = int(sessions_have.get(tf, 0))
        out[tf] = {"have": have, "need": n["sessions"], "ok": have >= n["sessions"], "why": n["why"]}
    return out


def own_bars(sd, engines: bool = True) -> int:
    """Bars of the strategy's own chart that hold every chart built from it (its own, its intelligence chart, the
    longer charts its rules read) with their sessions; not the daily chart (a frame with a daily rule keeps every bar
    there is). 0 for a swing strategy (it reads its daily bars on its own)."""
    if getattr(sd, "swing", False) or sd.timeframe not in MINUTES:
        return 0
    per = bars_per_session(sd.timeframe)
    return max((v["sessions"] * per for tf, v in plan(sd, engines).items() if tf != "1d"), default=0)


def history_of(sd, f) -> dict:
    """The sessions a strategy's frame holds against what each chart it reads needs (plan()): short charts are said,
    never filled (their indicators are still warming up). Cached on the frame."""
    key = ("_history", sd.timeframe, getattr(sd, "intelligence_tf", None), tuple(getattr(sd, "higher_tfs", []) or []))
    hit = f.__dict__.get("_history_of")
    if hit is not None and hit[0] == key:
        return hit[1]
    import numpy as np

    have = int(len(np.unique(f.day))) if f.n else 0
    need = plan(sd)
    short = {tf: [have, v["sessions"]] for tf, v in need.items() if have < v["sessions"]}
    out = {"sessions": have, "need": {tf: v["sessions"] for tf, v in need.items()}, "ok": not short}
    if short:
        out["short"] = short
        out["why"] = "; ".join(f"{tf}: {h} of {n} sessions" for tf, (h, n) in short.items()) + " (still warming up, not filled)"
    f.__dict__["_history_of"] = (key, out)
    return out
