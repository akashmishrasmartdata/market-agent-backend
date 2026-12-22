"""
Shared pieces of the market intelligence engines: the module description every engine fills in, and small readers.

Every engine reads a Frame (app/trading/indicators.py) at one bar, from that bar and the bars before it only: what it
reports at a bar is what was known at that bar's close, live and in a backtest alike. Its per-bar detectors are
registered in the indicator registry, so a strategy rule, a backtest and the snapshot read the very same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..trading.indicators import DAY_MINUTES, IST_OFFSET, SESSION_CLOSE_MIN, Frame

IST = timezone(timedelta(hours=5, minutes=30))

# How far a feature can be trusted, given the data there is.
EXACT = "EXACT"  # computed from the bars exactly as defined
APPROXIMATE = "APPROXIMATE"  # estimated from OHLCV bars (true values need trade-by-trade data)
LIVE_ONLY = "LIVE_ONLY"  # read from live data (the option chain, the order book): no history to backtest it
UNAVAILABLE = "UNAVAILABLE"  # needs data this app does not get (trade aggressor side, tick data)

# How a strategy uses an engine (StrategyDef.intelligence).
CONTEXT, CONFIRMATION, MANDATORY, RESEARCH_ONLY = "context", "confirmation", "mandatory", "research_only"
MODES = (CONTEXT, CONFIRMATION, MANDATORY, RESEARCH_ONLY)
MODE_TEXT = {
    CONTEXT: "shown with every decision to explain the market; does not change it",
    CONFIRMATION: "its features go into the trade-outcome model's inputs (they count once that model is validated)",
    MANDATORY: "its condition must hold for the trade's direction, or the trade is rejected",
    RESEARCH_ONLY: "recorded with every decision for research; does not change it",
}


@dataclass
class Module:
    """One intelligence engine."""

    id: str
    label: str
    description: str
    version: str
    quality: str
    read: Callable[[Frame, int], dict]  # what it sees at bar i, structured (the snapshot)
    features: Callable[[Frame, int], Dict[str, Optional[float]]]  # the same as numbers (research, the outcome model)
    # side -> the condition for MANDATORY (None: cannot be mandatory, nor be studied by agreement). With `mandatory_allowed`
    # False the condition is for research only (the feature contribution, an ablation copy): an approximate engine stays
    # context, confirmation or research only until real-data research shows it helps out of sample.
    rule: Optional[Callable[[str], dict]] = None
    rule_text: Dict[str, str] = field(default_factory=dict)  # side -> that condition in words
    not_mandatory: str = ""  # why it cannot be mandatory
    indicators: Tuple[str, ...] = ()  # the registry entries it reads
    per_bar: bool = True  # False: read from live data only (not from bars)
    warmup: int = 60  # bars of its chart before its values are trusted
    warmup_sessions: int = 0  # ... and whole sessions before them (the previous day's or week's levels)
    # After the stop and target are known: why they do not fit this engine (None: they do), for a MANDATORY engine whose
    # condition depends on them (support / resistance against the target). Backtest and live trader both ask.
    level_check: Optional[Callable[[Frame, int, str, float, float, float], Optional[str]]] = None
    needs_volume: bool = False
    mandatory_allowed: bool = True

    @property
    def can_be_mandatory(self) -> bool:
        return self.rule is not None and self.mandatory_allowed

    def describe(self) -> dict:
        return {
            "id": self.id, "label": self.label, "description": self.description, "version": self.version, "quality": self.quality,
            "modes": [m for m in MODES if m != MANDATORY or self.can_be_mandatory], "studied": self.rule is not None,
            "mandatory": self.rule_text or None, "not_mandatory": self.not_mandatory or None,
            "indicators": list(self.indicators), "per_bar": self.per_bar, "warmup_bars": self.warmup, "warmup_sessions": self.warmup_sessions,
            "needs_volume": self.needs_volume,
        }

    def warm(self, f: Frame, i: int) -> Optional[str]:
        """Why this engine cannot be read at bar i yet (None: it can)."""
        if self.needs_volume and not f.has_volume:
            return "no volume in these bars"
        if i + 1 < self.warmup:
            return f"warming up: {i + 1} of {self.warmup} bars"
        if self.warmup_sessions and f.n:
            days = len(np.unique(f.day[: i + 1]))
            if days <= self.warmup_sessions:
                return f"warming up: {days} of {self.warmup_sessions + 1} sessions"
        return None


# --- readers ---------------------------------------------------------------------------------------------------------------


def num(x, d: int = 2) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, d) if math.isfinite(v) else None


def val(f: Frame, ind: str, params: Optional[dict], out: str, i: int, d: Optional[int] = None) -> Optional[float]:
    """The output at bar i at full precision (d: round for display); None = unknown (warming up, no data)."""
    if not f.n or not -f.n <= i < f.n:
        return None
    try:
        v = float(f.get(ind, params or {}, out)[i])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, d) if d is not None else v


def diff(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """a - b of two flags, None when either is unknown (unknown is not neutral)."""
    return None if a is None or b is None else a - b


def flag(f: Frame, ind: str, params: Optional[dict], out: str, i: int) -> bool:
    v = val(f, ind, params, out, i)
    return bool(v) if v is not None else False


def since(a: np.ndarray, i: int, within: int) -> Optional[int]:
    """Bars since the last non-zero value of `a` at or before bar i, looking back `within` bars (None: none)."""
    lo = max(0, i - within)
    seg = a[lo:i + 1]
    hit = np.flatnonzero(np.nan_to_num(seg) != 0)
    return None if not len(hit) else int(i - (lo + hit[-1]))


AMBIGUOUS = "AMBIGUOUS"


def latest(f: Frame, i: int, within: int, events: Dict[str, Tuple[str, dict, str]], side=None) -> Tuple[Optional[str], Optional[int]]:
    """Which of the named events happened last within `within` bars of bar i, and how many bars ago. Two events of
    different sides on that same bar (side(name) -> +1 / -1) give AMBIGUOUS, never one picked at random."""
    best: Tuple[Optional[str], Optional[int]] = (None, None)
    tied: List[str] = []
    for name, (ind, params, out) in events.items():
        s = since(f.get(ind, params, out), i, within)
        if s is None:
            continue
        if best[1] is None or s < best[1]:
            best, tied = (name, s), [name]
        elif s == best[1]:
            tied.append(name)
    if len(tied) > 1:
        sides = {side(n) if side else n for n in tied}
        if len(sides) > 1:
            return AMBIGUOUS, best[1]
    return best


def side_of(name: str) -> int:
    """+1 for an event named ..._UP / BULL..., -1 for ..._DOWN / BEAR..."""
    u = name.upper()
    return 1 if u.endswith("UP") or u.startswith("BULL") else -1 if u.endswith("DOWN") or u.startswith("BEAR") else 0


def masked(out: Dict[str, np.ndarray], known: np.ndarray) -> Dict[str, np.ndarray]:
    """Every output unknown (NaN) where `known` is False: warming up or missing inputs read as unknown, not as 'no'."""
    k = np.asarray(known, bool)
    return {name: np.where(k, np.asarray(a, float), np.nan) for name, a in out.items()}


def bar_time(f: Frame, i: int) -> Optional[str]:
    """The close of bar i, in IST, as ISO text."""
    if not f.n:
        return None
    start = int(f.t[i])
    if f.interval >= DAY_MINUTES:  # a daily bar closes with the session
        end = int(f.day[i]) * 86400 + SESSION_CLOSE_MIN * 60 - IST_OFFSET
    else:  # the session's last bar of a longer timeframe closes at 15:30, not after it
        end = min(start + f.interval * 60, int(f.day[i]) * 86400 + SESSION_CLOSE_MIN * 60 - IST_OFFSET)
    return datetime.fromtimestamp(end, IST).isoformat()


def atr_at(f: Frame, i: int) -> Optional[float]:
    return val(f, "atr", {"period": 14}, "value", i)


def direction(x: Optional[float]) -> Optional[str]:
    if x is None:
        return None
    return "BULLISH" if x > 0 else "BEARISH" if x < 0 else None


def tf_text(minutes: int) -> str:
    return "1d" if minutes >= 375 else f"{minutes // 60}h" if minutes % 60 == 0 else f"{minutes}m"


# --- rule pieces (the same shapes as app/trading/strategy.py's, built here so the engines need not import it) ---------


def I(ind: str, out: Optional[str] = None, **params) -> dict:  # noqa: E743
    d: dict = {"ind": ind, "params": params}
    if out:
        d["out"] = out
    return d


def C(left, op: str, right=None, **kw) -> dict:
    d = {"left": left, "op": op, **kw}
    if right is not None:
        d["right"] = right
    return d


def ALL(*xs) -> dict:
    return {"all": list(xs)}


def ANY(*xs) -> dict:
    return {"any": list(xs)}
