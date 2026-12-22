"""
Stop placement against the market structure (the owner's review of 22 Dec 2026): where is the trade's idea proven wrong
(its invalidation level), and where is the strategy's stop against it? Report only: nothing here moves a stop or turns
down a trade. The verdict goes with the decision (live) and with each backtest trade, so the research can show whether
stops inside the structure do worse.

    a buy:  the invalidation is the last confirmed swing low below the entry (a higher low broken = the up move failed);
            the stop should sit at or a little under it.
    a sale: the last confirmed swing high above the entry, the stop at or a little over it.

    inside_structure  the stop is more than BUFFER_ATR on the entry's side of the invalidation: an ordinary retest of
                      the swing can stop the trade before the idea is wrong
    at_structure      within BUFFER_ATR inside to WIDE_ATR beyond it
    beyond_structure  more than WIDE_ATR beyond it: more risk than the structure asks for (a smaller position for the
                      same risk)
    unknown           no confirmed swing on the right side of the entry, or no ATR yet (warming up: never "fine")

Swings are confirmed `strength` bars after they print (indicators._swings), so nothing reads a later bar.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..trading.indicators import Frame, _swings
from .market_structure import STRENGTH

BUFFER_ATR = 0.1
WIDE_ATR = 1.5
VERDICTS = ("inside_structure", "at_structure", "beyond_structure", "unknown")


def invalidation(f: Frame, i: int, side: str, entry: float, strength: int = STRENGTH) -> Optional[float]:
    """The last confirmed swing low under the entry (a buy) or swing high over it (a sale) at bar i; None: none yet."""
    i = i % f.n if f.n else 0
    cache = f.__dict__.setdefault("_stop_swings", {})
    if strength not in cache:
        cache[strength] = _swings(f, int(strength))
    best = None
    for t, _, price, kind in reversed(cache[strength]):
        if t > i:
            continue
        if side == "long" and kind == -1 and price < entry:
            best = float(price)
            break
        if side == "short" and kind == 1 and price > entry:
            best = float(price)
            break
    return best


def check(f: Frame, i: int, side: str, entry: float, stop: float) -> dict:
    """The stop against the invalidation level at bar i (see the module text). Report only."""
    i = i % f.n if f.n else 0
    a = f.get("atr", {"period": 14})
    atr = float(a[i]) if f.n and np.isfinite(a[i]) and a[i] > 0 else None
    inv = invalidation(f, i, side, entry)
    if atr is None or inv is None or stop is None:
        why = "ATR not known yet" if atr is None else "no confirmed swing " + ("low under" if side == "long" else "high over") + " the entry yet"
        return {"verdict": "unknown", "invalidation": inv, "stop": stop, "inside_atr": None, "why": why}
    # Positive = the stop is on the entry's side of the invalidation (inside the structure), in ATR.
    inside = (stop - inv) / atr if side == "long" else (inv - stop) / atr
    if inside > BUFFER_ATR:
        verdict = "inside_structure"
        why = (f"the stop {stop:,.2f} is {inside:.2f} ATR inside the last swing {'low' if side == 'long' else 'high'} {inv:,.2f}: "
               "a retest of that swing can stop the trade before the idea is wrong")
    elif inside >= -WIDE_ATR:
        verdict = "at_structure"
        why = f"the stop {stop:,.2f} is at the last swing {'low' if side == 'long' else 'high'} {inv:,.2f} ({-inside:+.2f} ATR beyond it)"
    else:
        verdict = "beyond_structure"
        why = (f"the stop {stop:,.2f} is {-inside:.2f} ATR beyond the last swing {'low' if side == 'long' else 'high'} {inv:,.2f}: "
               "more risk than the structure asks for")
    return {"verdict": verdict, "invalidation": round(inv, 4), "stop": round(float(stop), 4), "inside_atr": round(float(inside), 3), "why": why}
