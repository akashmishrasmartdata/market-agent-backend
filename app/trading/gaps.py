"""
Data gaps in live paper trading: what really happened to an open position while the trader could not see prices.

Found in the first live paper run (15 Dec 2026): Upstox could not be reached from this laptop from 09:32 to 15:29
while four positions were open. At 15:20 they were squared off "at the last price seen" (09:31's), and those made-up
results went into the day's report and the learning samples. Paper trading must not book a price nobody saw:

  prices come back after a gap   the position's 1-minute bars of the gap (Upstox's REST candles) are walked minute by
                                 minute as the backtest walks them: the stop (first when one minute reaches both), the
                                 target, the planned holding time and the square-off. A minute that opens past a level
                                 fills at its open. An exit found there is booked at that level and minute, where a
                                 resting order would have filled it.
  an exit with no price          (the square-off, the kill switch, a stop) the 1-minute bars are walked up to now. If
                                 they cannot be read either, the trade is closed at the last price seen for now, marked
                                 "price pending", kept out of the learning and the paper-run results, and priced again
                                 from the bars when Upstox answers (Trader.reprice).
  the trade is marked            track["gaps"]: each blind span while it was open (the paper-run scorecard keeps such
                                 trades apart from the clean ones: their management, trailing and plan changes, did not
                                 run during the gap).

Pure functions; the Trader reads the bars and books the result.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

GAP_SECONDS = 90  # no price for a position this long = a gap: walked in the 1-minute bars when prices come back
BARS_LAG_SECONDS = 150  # the bars must reach this close to the end of the gap to be trusted for it


def walk(side: str, stop: float, target: float, bars: Sequence[Sequence[float]], since: float, until: float,
         time_at: Optional[float] = None, square_at: Optional[float] = None) -> Optional[Tuple[str, float, float, bool]]:
    """The first exit in 1-minute bars [t (minute start), o, h, l, c, v] from the minute of `since` up to `until`
    (exclusive): (reason, price, at, at_level). reason: stop | target | time | square-off; at_level: the price is the
    stop or target itself (a resting order's fill), else the minute's open (a gap past the level, or an exit at a time).
    None when nothing happened in those bars."""
    long = side == "long"
    start = since // 60 * 60
    for b in bars:
        t = float(b[0])
        if t < start:
            continue
        if t >= until:
            break
        o, h, lo = float(b[1]), float(b[2]), float(b[3])
        if square_at is not None and t >= square_at:
            return "square-off", o, t, False
        if time_at is not None and t >= time_at:
            return "time", o, t, False
        if (o <= stop) if long else (o >= stop):
            return "stop", o, t, False
        if (lo <= stop) if long else (h >= stop):
            return "stop", stop, t, True
        if (o >= target) if long else (o <= target):
            return "target", o, t, False
        if (h >= target) if long else (lo <= target):
            return "target", target, t, True
    return None


def price_at(bars: Sequence[Sequence[float]], ts: float) -> Optional[float]:
    """The price at a moment from 1-minute bars: its minute's open in the first half of the minute, its close in the
    second; the close of the last earlier bar when that minute had no trade. None before the first bar."""
    m = ts // 60 * 60
    last = None
    for b in bars:
        t = float(b[0])
        if t > m:
            break
        if t == m:
            return float(b[1]) if ts - m < 30 else float(b[4])
        last = float(b[4])
    return last


def covers(bars: Sequence[Sequence[float]], until: float, session_end: Optional[float] = None) -> bool:
    """The bars reach the end of the gap (or the session's last minute, for a gap that ran past the close)."""
    if not bars:
        return False
    end = until if session_end is None else min(until, session_end)
    return float(bars[-1][0]) + 60 >= end - BARS_LAG_SECONDS


def note_gap(track: dict, since: float, until: float) -> dict:
    """Adds a blind span to a position's track (merged with the last one when they touch); returns it."""
    spans: List[dict] = track.setdefault("gaps", [])
    if spans and since <= spans[-1]["to"] + 1:
        spans[-1]["to"] = max(spans[-1]["to"], until)
    else:
        spans.append({"from": since, "to": until})
    spans[-1]["minutes"] = round((spans[-1]["to"] - spans[-1]["from"]) / 60, 1)
    return spans[-1]


def blind_minutes(track: Optional[dict]) -> float:
    return round(sum(float(g.get("minutes") or 0) for g in (track or {}).get("gaps") or []), 1)
