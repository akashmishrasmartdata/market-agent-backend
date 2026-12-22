"""
Market structure engine: confirmed swing highs and lows, compared with the swing before (higher high, higher low,
lower high, lower low), and the structure they make: higher highs with higher lows = BULLISH, lower highs with lower
lows = BEARISH, anything else = SIDEWAYS. The other engines (smart money, liquidity, chart patterns) build on the same
swings.

A swing high is the highest bar of the `strength` bars on each side, so it is known only `strength` bars after it
printed (indicators._swings): the structure at a bar never uses a later bar, in a backtest as live.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..trading.indicators import Frame, P, _swings, reg
from . import incremental
from .base import AMBIGUOUS, EXACT, C, I, Module, direction, latest, side_of, since, val

STRENGTH = 3
RECENT = 10  # bars: a break of structure this recent is "the last break"


@reg("swing_state", "Swing structure (HH / HL / LH / LL)", "structure", [P("strength", STRENGTH, 1, 20, "Swing bars each side")],
     outputs=(("state", "Structure (+1 higher high and higher low, -1 lower high and lower low, 0 mixed)"),
              ("hh", "Last swing high above the one before (1 = yes)"), ("hl", "Last swing low above the one before"),
              ("lh", "Last swing high below the one before"), ("ll", "Last swing low below the one before"),
              ("last_high", "Last confirmed swing high"), ("last_low", "Last confirmed swing low"),
              ("prev_high", "The swing high before it"), ("prev_low", "The swing low before it"),
              ("bars_since_swing", "Bars since the last swing was confirmed")),
     description="The last two confirmed swing highs and lows compared: higher high and higher low = bullish (+1), lower high and "
                 "lower low = bearish (-1), otherwise mixed (0). Unlike 'Market structure', a mixed pair reads 0 instead of keeping "
                 "the old trend.", warmup_bars=60)
def _swing_state(f: Frame, strength):
    fills = {k: np.nan for k in ("last_high", "last_low", "prev_high", "prev_low", "bars_since_swing", "state", "hh", "hl", "lh", "ll")}
    o, _ = incremental.run(f, ("swing_state", int(strength)), lambda src, out: _swing_walk(src, out, int(strength)), fills)
    return o  # flags unknown (NaN) until two swings of each kind


def _swing_walk(src, o, strength):
    """_swing_state bar by bar (a generator a longer frame of the same bars continues: incremental.py)."""
    j = 0
    highs, lows = [], []
    last_t = None
    t = 0
    while True:
        sw = src.swings(strength)
        while t < src.n:
            while j < len(sw) and sw[j][0] <= t:
                (highs if sw[j][3] == 1 else lows).append(sw[j][2])
                last_t = sw[j][0]
                j += 1
            if len(highs) >= 2:
                o["hh"][t], o["lh"][t] = float(highs[-1] > highs[-2]), float(highs[-1] < highs[-2])
                o["prev_high"][t] = highs[-2]
            if len(lows) >= 2:
                o["hl"][t], o["ll"][t] = float(lows[-1] > lows[-2]), float(lows[-1] < lows[-2])
                o["prev_low"][t] = lows[-2]
            if highs:
                o["last_high"][t] = highs[-1]
            if lows:
                o["last_low"][t] = lows[-1]
            if len(highs) >= 2 and len(lows) >= 2:
                if o["hh"][t] and o["hl"][t]:
                    o["state"][t] = 1.0
                elif o["lh"][t] and o["ll"][t]:
                    o["state"][t] = -1.0
                else:
                    o["state"][t] = 0.0  # mixed: known, and neither bullish nor bearish
            if last_t is not None:
                o["bars_since_swing"][t] = t - last_t
            t += 1
        yield


def _p(strength: int = STRENGTH) -> dict:
    return {"strength": strength}


BREAKS = {
    "BOS_UP": ("structure", _p(), "bos_up"), "BOS_DOWN": ("structure", _p(), "bos_down"),
    "CHOCH_UP": ("structure", _p(), "choch_up"), "CHOCH_DOWN": ("structure", _p(), "choch_down"),
}


def _b(x: Optional[float]) -> Optional[bool]:
    return None if x is None else bool(x)


def read(f: Frame, i: int) -> dict:
    p = _p()
    st = val(f, "swing_state", p, "state", i)
    last, ago = latest(f, i, RECENT, BREAKS, side=side_of)
    kind, side = (last.split("_") if last and last != AMBIGUOUS else (last, None))
    return {
        "structure": None if st is None else ("BULLISH" if st > 0 else "BEARISH" if st < 0 else "SIDEWAYS"),
        "trend_kept": direction(val(f, "structure", p, "trend", i)),
        "last_swing_high": val(f, "swing_state", p, "last_high", i, 2), "last_swing_low": val(f, "swing_state", p, "last_low", i, 2),
        "previous_swing_high": val(f, "swing_state", p, "prev_high", i, 2), "previous_swing_low": val(f, "swing_state", p, "prev_low", i, 2),
        "higher_high": _b(val(f, "swing_state", p, "hh", i)), "higher_low": _b(val(f, "swing_state", p, "hl", i)),
        "lower_high": _b(val(f, "swing_state", p, "lh", i)), "lower_low": _b(val(f, "swing_state", p, "ll", i)),
        "last_break": None if last is None else {"type": AMBIGUOUS, "direction": AMBIGUOUS, "bars_ago": ago} if last == AMBIGUOUS else
        {"type": "BOS" if kind == "BOS" else "CHoCH", "direction": "BULLISH" if side == "UP" else "BEARISH", "bars_ago": ago},
        "swing_strength": STRENGTH,
    }


def recent_dir(f: Frame, i: int, up: tuple, down: tuple, within: int = RECENT) -> Optional[float]:
    """+1 / -1: the side of the more recent of two events within `within` bars; 0: neither, or both on the same bar
    (ambiguous); None: the detector is not known at bar i yet."""
    ua, da = f.get(*up), f.get(*down)
    if not (np.isfinite(ua[i]) and np.isfinite(da[i])):
        return None
    a, b = since(ua, i, within), since(da, i, within)
    if a is None and b is None or a == b:
        return 0.0
    if b is None or (a is not None and a < b):
        return 1.0
    return -1.0


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    p = _p()
    return {
        "ms_state": val(f, "swing_state", p, "state", i), "ms_trend": val(f, "structure", p, "trend", i),
        "ms_bos": recent_dir(f, i, ("structure", p, "bos_up"), ("structure", p, "bos_down")),
        "ms_choch": recent_dir(f, i, ("structure", p, "choch_up"), ("structure", p, "choch_down")),
        "ms_bars_since_swing": val(f, "swing_state", p, "bars_since_swing", i),
    }


def rule(side: str) -> dict:
    return C(I("swing_state", "state", strength=STRENGTH), "gt" if side == "long" else "lt", 0)


MODULE = Module(
    id="market_structure", label="Market structure", version="1.0", quality=EXACT,
    description="Confirmed swing highs and lows (3 bars each side), higher/lower highs and lows, the structure they make "
                "(bullish, bearish or sideways) and the last break of structure (BOS) or change of character (CHoCH).",
    read=read, features=features, rule=rule,
    rule_text={"long": "the structure is bullish: higher high and higher low", "short": "the structure is bearish: lower high and lower low"},
    indicators=("swing_state", "structure"), warmup=60,
)

