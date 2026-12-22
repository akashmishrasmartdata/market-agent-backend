"""
Candle checks (the owner's review of 22 Dec 2026, P1): what is wrong with a set of bars, said in numbers, before any
engine reads them. Nothing here fills a gap or invents a value: a missing bar stays missing (counted), a duplicate
time keeps its last copy (the broker's correction), a bar from the future, off its timeframe's grid or outside the
session is dropped and counted, and a bar with an impossible price stops the read (snapshot.validate).

Bars: rows of [t, open, high, low, close, volume], t = the bar's start in epoch seconds, Indian sessions 09:15-15:30.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

IST_OFFSET = 19800
OPEN_MIN, CLOSE_MIN = 555, 930  # 09:15 and 15:30 IST, minutes of the day
SESSION_MINUTES = CLOSE_MIN - OPEN_MIN
DAY_MINUTES = 1440
FUTURE_SLACK_S = 5.0  # a bar may start this much after `now` (clocks differ a little); later is from the future
STALE_AFTER_S = 180  # beyond the bar's own length: a last bar older than this, with the market open, is stale

MISSING_NOTE = ("A minute without a single trade has no candle at the broker, so a thin stock can miss bars that are not "
                "errors; they are counted, never filled.")


def _slots(t: np.ndarray, minutes: int) -> Tuple[np.ndarray, np.ndarray]:
    local = t.astype(np.int64) + IST_OFFSET
    return local // 86400, (local % 86400) // 60


def check(bars, minutes: int, now: Optional[float] = None, complete_last_day: bool = False) -> dict:
    """The check of these bars as a report (nothing is changed). complete_last_day: the last session is over too (its
    missing bars at the end count)."""
    a = np.asarray(bars, dtype=float).reshape(-1, 6) if len(bars) else np.zeros((0, 6))
    n = len(a)
    out: Dict[str, object] = {"bars": n, "timeframe_minutes": minutes, "duplicates": 0, "out_of_order": 0, "misaligned": 0,
                              "outside_session": 0, "future": 0, "bad_prices": 0, "missing": 0, "missing_days": 0,
                              "sessions": 0, "stale": None, "age_s": None, "problems": []}
    if not n:
        out.update({"status": "EMPTY", "problems": ["no bars"]})
        return out
    t = a[:, 0]
    out["out_of_order"] = int((np.diff(t) < 0).sum())
    uniq, counts = np.unique(t, return_counts=True)
    out["duplicates"] = int((counts - 1).sum())
    px = a[:, 1:5]
    fin = np.isfinite(px).all(axis=1)
    bad = ~fin | (px <= 0).any(axis=1)
    ok = ~bad
    bad |= ok & ((a[:, 2] < np.maximum(a[:, 1], a[:, 4]) - 1e-9) | (a[:, 3] > np.minimum(a[:, 1], a[:, 4]) + 1e-9) | (a[:, 2] < a[:, 3]))
    out["bad_prices"] = int(bad.sum())
    if now is not None:
        out["future"] = int((t > now + FUTURE_SLACK_S).sum())
    intraday = minutes < DAY_MINUTES and minutes < SESSION_MINUTES
    if intraday:
        day, mod = _slots(uniq, minutes)
        out["outside_session"] = int(((mod < OPEN_MIN) | (mod >= CLOSE_MIN)).sum())
        inside = (mod >= OPEN_MIN) & (mod < CLOSE_MIN)
        out["misaligned"] = int((((mod - OPEN_MIN) % minutes != 0) | (uniq % 60 != 0))[inside].sum())
        per = -(-SESSION_MINUTES // minutes)
        good = inside & ((mod - OPEN_MIN) % minutes == 0) & (uniq % 60 == 0)
        if now is not None:
            good &= uniq <= now + FUTURE_SLACK_S  # a bar from the future is not a session
        d, slot = day[good], (mod[good] - OPEN_MIN) // minutes
        days = np.unique(d)
        out["sessions"] = int(len(days))
        missing, short_days = 0, 0
        today, now_min = (None, None)
        if now is not None:
            nd, nm = _slots(np.array([now]), minutes)
            today, now_min = int(nd[0]), int(nm[0])
        for k, dd in enumerate(days):
            s = np.unique(slot[d == dd])
            lo = 0 if k > 0 else int(s[0])  # the first session may start part-way (the frame was cut there)
            if k < len(days) - 1 or complete_last_day or (today is not None and (dd < today or now_min >= CLOSE_MIN)):
                hi = per - 1  # a session that is over: every bar up to its close should be there
            elif today is not None and dd == today:
                hi = max(int(s[-1]), int((now_min - OPEN_MIN) // minutes) - 1)  # up to the bar before the one in progress
            else:
                hi = int(s[-1])
            miss = (hi - lo + 1) - int(((s >= lo) & (s <= hi)).sum())
            if miss > 0:
                missing += miss
                short_days += 1
        out["missing"], out["missing_days"] = int(missing), int(short_days)
    else:
        out["sessions"] = int(len(uniq))
    if now is not None and minutes < DAY_MINUTES:
        last = float(np.max(t))
        age = max(0.0, now - (last + minutes * 60))
        _, nm = _slots(np.array([now]), minutes)
        open_now = OPEN_MIN <= int(nm[0]) <= CLOSE_MIN
        out["age_s"] = round(age)
        out["stale"] = bool(open_now and age > minutes * 60 + STALE_AFTER_S)
    probs: List[str] = []
    if out["bad_prices"]:
        probs.append(f"{out['bad_prices']} bar(s) with a missing or impossible price")
    if out["duplicates"]:
        probs.append(f"{out['duplicates']} duplicate bar time(s)")
    if out["out_of_order"]:
        probs.append(f"{out['out_of_order']} bar(s) out of time order")
    if out["future"]:
        probs.append(f"{out['future']} bar(s) from the future")
    if out["outside_session"]:
        probs.append(f"{out['outside_session']} bar(s) outside the session")
    if out["misaligned"]:
        probs.append(f"{out['misaligned']} bar(s) off the {minutes}-minute grid")
    if out["missing"]:
        probs.append(f"{out['missing']} missing bar(s) over {out['missing_days']} session(s)")
    if out["stale"]:
        probs.append(f"the last bar is {out['age_s']} s old (stale)")
    out["problems"] = probs
    out["status"] = "INVALID" if out["bad_prices"] else ("PROBLEMS" if probs else "VALID")
    if out["missing"]:
        out["missing_note"] = MISSING_NOTE
    return out


def clean(bars, minutes: int, now: Optional[float] = None) -> Tuple[np.ndarray, dict]:
    """The bars in time order with duplicate times (last copy kept), future bars and, intraday, bars off the grid or
    outside the session dropped; and the check of the bars as they came. Bars with impossible prices are kept, so the
    reader stops on them (snapshot.validate) instead of reading around them; missing bars are not filled."""
    report = check(bars, minutes, now)
    a = np.asarray(bars, dtype=float).reshape(-1, 6) if len(bars) else np.zeros((0, 6))
    if not len(a):
        return a, report
    order = np.argsort(a[:, 0], kind="stable")
    a = a[order]
    keep = np.r_[a[1:, 0] != a[:-1, 0], True]  # the last copy of each time
    if now is not None:
        keep &= a[:, 0] <= now + FUTURE_SLACK_S
    if minutes < DAY_MINUTES and minutes < SESSION_MINUTES:
        _, mod = _slots(a[:, 0], minutes)
        keep &= (mod >= OPEN_MIN) & (mod < CLOSE_MIN) & ((mod - OPEN_MIN) % minutes == 0) & (a[:, 0] % 60 == 0)
    dropped = int((~keep).sum())
    report["dropped"] = dropped
    return a[keep], report


def of_frame(f, now: Optional[float] = None) -> dict:
    """The check of a frame's bars (cached on the frame; the frame's bars never change)."""
    hit = f.__dict__.get("_candle_check")
    if hit is not None and (now is None or hit[0] == int(now // 60)):
        return hit[1]
    from ..trading.indicators import DAY_MINUTES as FRAME_DAY

    bars = np.column_stack([f.t, f.open, f.high, f.low, f.close, np.nan_to_num(f.volume)]) if f.n else np.zeros((0, 6))
    rep = check(bars, f.interval if f.interval < FRAME_DAY else DAY_MINUTES, now)
    if not f.has_volume:
        rep["volume"] = "UNAVAILABLE"
    small = {k: rep[k] for k in ("status", "bars", "sessions", "duplicates", "out_of_order", "misaligned", "outside_session",
                                 "future", "bad_prices", "missing", "missing_days", "stale", "age_s", "problems")}
    f.__dict__["_candle_check"] = (None if now is None else int(now // 60), small)
    return small
