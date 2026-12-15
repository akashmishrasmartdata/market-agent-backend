"""
The events calendar: dated events that can move Indian prices, and which of them stop NEW trades right now.

  kinds   results, dividend, split, bonus, board_meeting (a stock's: symbol set), expiry (F&O), rbi_policy, cpi, gdp,
          budget (market-wide: symbol null) and custom (either).
  sources Yahoo Finance company facts (next results date, ex-dividend date, the last split; source "yahoo"), Upstox's
          option contracts (NIFTY / BANKNIFTY expiries and the stock F&O monthly expiry; "upstox"), macro dates read
          on the official pages (RBI, MoSPI; the source URL on each row, OFFICIAL below) and the user's own ("user").
          Nothing is guessed: a date that could not be checked is not added (the user can add it).

Restriction windows. Each event may carry restrict_before_minutes / restrict_after_minutes (both null = information
only). Minutes are MARKET minutes: only minutes while NSE is open (09:15-15:30 IST, weekdays, known holidays skipped)
count, so "30 after" an after-hours event means the next session's first 30 minutes. An event with a time spans that
instant; one without a time spans its whole session. The window runs from `before` market minutes before the span to
`after` market minutes after it.

  defaults (default_window; per event the user may change them, and a refresh keeps a hand-set window)
    results (confirmed)  the whole results day, plus the next session's first 30 minutes when the results come after
                         the close or at an unknown time (Yahoo's dates carry no reliable time)
    results (estimated)  information only (Yahoo's estimate, not a confirmed date)
    split / bonus        the whole ex-date (the price and its history jump)
    dividend, board meeting, expiry   information only
    rbi_policy 15 before / 45 after its time; budget 15 / 120; cpi, gdp 0 / 15 (they come out at 16:00, so the next
    open's first 15 minutes); a high-impact market-wide event with no time blocks its whole day; low impact = none.
  who is blocked: a stock's event blocks that stock (and its futures and options); a market-wide high-impact event
  blocks every instrument, a medium or low one only index instruments (Nifty, Bank Nifty... and their F&O).

EventsCalendar.restriction(symbol, instrument_kind, now) answers from an in-memory index per IST day (rebuilt when an
event changes, or after 10 minutes), so the trading engine can ask on every bar.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time as _time
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

from sqlalchemy import select

from .. import db
from . import symbols

logger = logging.getLogger("market.events")

IST = ZoneInfo("Asia/Kolkata")
OPEN, CLOSE = dtime(9, 15), dtime(15, 30)
SESSION_MINUTES = 375
MAX_WINDOW_MINUTES = 7 * SESSION_MINUTES  # a week of sessions at most

KINDS = ("results", "dividend", "split", "bonus", "board_meeting", "expiry", "rbi_policy", "cpi", "gdp", "budget", "custom")
STOCK_KINDS = ("results", "dividend", "split", "bonus", "board_meeting")
MACRO_KINDS = ("rbi_policy", "cpi", "gdp", "budget")
IMPACTS = ("high", "medium", "low")
KIND_LABELS = {
    "results": "Results", "dividend": "Ex-dividend", "split": "Split", "bonus": "Bonus", "board_meeting": "Board meeting", "expiry": "F&O expiry",
    "rbi_policy": "RBI policy", "cpi": "CPI inflation", "gdp": "GDP", "budget": "Union Budget", "custom": "Custom",
}
# (before, after) market minutes around a timed macro event.
MACRO_WINDOWS = {"rbi_policy": (15, 45), "budget": (15, 120), "cpi": (0, 15), "gdp": (0, 15)}
RESULTS_CARRY = 30  # minutes of the next session blocked after results that come after the close

INDEX_INSTRUMENTS = "index instruments (Nifty, Bank Nifty and other index futures and options)"

# Why a kind of event stops new trades, in plain words.
KIND_WHY = {
    "results": "results can move the price sharply, and a position opened just before them is a gamble on the numbers",
    "split": "the price and its history are adjusted on the ex-date, so signals read from earlier bars are misleading",
    "bonus": "the price and its history are adjusted on the ex-date, so signals read from earlier bars are misleading",
    "dividend": "the price drops by the dividend on the ex-date",
    "board_meeting": "the board's decision can move the price",
    "rbi_policy": "the RBI's rate decision moves the index, banks and rates within minutes",
    "budget": "the Budget speech moves the whole market while it is read",
    "cpi": "the inflation number changes rate expectations; the next open often gaps",
    "gdp": "the GDP number can make the next open gap",
    "expiry": "expiry-day option flows make index moves erratic",
    "custom": "you marked this event as one to stay out of",
}

# Macro dates read on the official pages (checked 2026-12-14). Only what the source states; times as noted.
RBI_SCHEDULE_URL = "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=62422"
RBI_DEC_2026_URL = "https://www.rbi.org.in/Scripts/BS_PressReleaseDisplay.aspx?prid=64116"
MOSPI_CPI_OCT_2026_URL = "https://www.mospi.gov.in/uploads/latestreleasesfiles/1794480048335-Press%20Release%20of%20CPI%20for%20October%202026%20.pdf"
MOSPI_ARC_URL = "https://www.mospi.gov.in/uploads/documents/releaseCalender/1793948871564-ARC%202026-27%20updated%20till%20October%202026.pdf"
MOSPI_GDP_Q2_URL = "https://www.mospi.gov.in/uploads/release_calendar/1796035887893_Press_Note_on_GDP_Estimates_for_Q2_2026-27.pdf"
MOSPI_TIME = "16:00 IST is the embargo time of MoSPI's releases (their press notes say 4:00 PM); the calendar itself gives no time."
MOSPI_HOLIDAY = "MoSPI moves a release to the next working day when the date is a holiday."

OFFICIAL: List[dict] = [
    {
        "ext_key": "official:rbi_policy:2027-02-05", "kind": "rbi_policy", "day": "2027-02-05", "time": "10:00", "impact": "high",
        "title": "RBI monetary policy decision (MPC meeting 3-5 Feb 2027)", "source": RBI_SCHEDULE_URL,
        "note": "Meeting dates from RBI's MPC schedule for 2026-27 (press release of 23 Mar 2026), confirmed in the 4 Dec 2026 resolution "
        "(\"The next meeting of the MPC is scheduled for February 3 to 5, 2027\"). 10:00 IST is when the Governor's statement usually "
        "starts; RBI's release does not state the time: change it here if it differs.",
    },
    {
        "ext_key": "official:rbi_minutes:2026-12-18", "kind": "rbi_policy", "day": "2026-12-18", "time": None, "impact": "low",
        "title": "RBI publishes the minutes of the December 2026 MPC meeting", "source": RBI_DEC_2026_URL,
        "note": "\"The minutes of the MPC's meeting will be published on December 18, 2026.\" (MPC resolution of 4 Dec 2026)",
    },
    {
        "ext_key": "official:cpi:2026-12-14", "kind": "cpi", "day": "2026-12-14", "time": "16:00", "impact": "medium",
        "title": "CPI inflation for November 2026 (MoSPI)", "source": MOSPI_CPI_OCT_2026_URL,
        "note": "\"CPI for November 2026 will be released on 14th December, 2026 (Monday)\" (MoSPI's October 2026 CPI release). " + MOSPI_TIME,
    },
    {
        "ext_key": "official:cpi:2027-01-12", "kind": "cpi", "day": "2027-01-12", "time": "16:00", "impact": "medium",
        "title": "CPI inflation for December 2026 (MoSPI)", "source": MOSPI_ARC_URL,
        "note": "MoSPI Advance Release Calendar 2026-27: \"12th Jan All India Consumer Price Index (CPI)\". " + MOSPI_TIME + " " + MOSPI_HOLIDAY,
    },
    {
        "ext_key": "official:cpi:2027-02-12", "kind": "cpi", "day": "2027-02-12", "time": "16:00", "impact": "medium",
        "title": "CPI inflation for January 2027 (MoSPI)", "source": MOSPI_ARC_URL,
        "note": "MoSPI Advance Release Calendar 2026-27: \"12th Feb All India Consumer Price Index (CPI)\". " + MOSPI_TIME + " " + MOSPI_HOLIDAY,
    },
    {
        "ext_key": "official:cpi:2027-03-12", "kind": "cpi", "day": "2027-03-12", "time": "16:00", "impact": "medium",
        "title": "CPI inflation for February 2027 (MoSPI)", "source": MOSPI_ARC_URL,
        "note": "MoSPI Advance Release Calendar 2026-27: \"12th March All India Consumer Price Index (CPI)\". " + MOSPI_TIME + " " + MOSPI_HOLIDAY,
    },
    {
        "ext_key": "official:gdp:2027-01-07", "kind": "gdp", "day": "2027-01-07", "time": "16:00", "impact": "medium",
        "title": "GDP: first advance estimates for FY 2026-27 (MoSPI)", "source": MOSPI_GDP_Q2_URL,
        "note": "\"The release of First Advance Estimates (FAE) for the FY 2026-27 is scheduled on 7th January, 2027.\" (MoSPI's Q2 GDP press note; "
        "also in the Advance Release Calendar). " + MOSPI_TIME,
    },
    {
        "ext_key": "official:gdp:2027-02-26", "kind": "gdp", "day": "2027-02-26", "time": "16:00", "impact": "medium",
        "title": "GDP for Oct-Dec 2026 (Q3 FY 2026-27) and second advance estimates (MoSPI)", "source": MOSPI_GDP_Q2_URL,
        "note": "\"The next release of Quarterly GDP estimates for the Third Quarter (October-December) of FY 2026-27 ... is scheduled on 26th "
        "February, 2027.\" (MoSPI's Q2 GDP press note; also in the Advance Release Calendar). " + MOSPI_TIME,
    },
]

# Index names (the trading engine's underlyings and the dashboard's symbols) -> one key; the dashboard's symbol for it.
_INDEX_KEYS = {
    "^NSEI": "NIFTY", "NIFTY": "NIFTY", "NIFTY50": "NIFTY", "NIFTY 50": "NIFTY",
    "^NSEBANK": "BANKNIFTY", "BANKNIFTY": "BANKNIFTY", "BANK NIFTY": "BANKNIFTY", "NIFTYBANK": "BANKNIFTY",
    "^CNXFIN": "FINNIFTY", "FINNIFTY": "FINNIFTY", "MIDCPNIFTY": "MIDCPNIFTY", "NIFTYNXT50": "NIFTYNXT50",
    "^BSESN": "SENSEX", "SENSEX": "SENSEX", "^BSEBANKEX": "BANKEX", "BANKEX": "BANKEX",
}
_INDEX_SYMBOL = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "FINNIFTY": "^CNXFIN", "SENSEX": "^BSESN", "BANKEX": "^BSEBANKEX"}


class EventError(ValueError):
    """A request the calendar refuses, with the reason in plain words."""


# --- symbols ----------------------------------------------------------------------------------------------------------


def symbol_key(symbol: Optional[str]) -> Optional[str]:
    """RELIANCE / RELIANCE.NS / reliance.bo -> RELIANCE; ^NSEI / NIFTY -> NIFTY. None for nothing."""
    s = (symbol or "").strip().upper()
    if not s:
        return None
    if s in _INDEX_KEYS:
        return _INDEX_KEYS[s]
    if s.endswith((".NS", ".BO")):
        return s[:-3]
    return s.lstrip("^") if s.startswith("^") else s


def canonical(symbol: Optional[str]) -> Optional[str]:
    """The stored form, as the dashboard writes symbols: RELIANCE -> RELIANCE.NS, NIFTY -> ^NSEI."""
    s = (symbol or "").strip()
    if not s:
        return None
    up = s.upper()
    if up in _INDEX_KEYS:
        return _INDEX_SYMBOL.get(_INDEX_KEYS[up], up if up.startswith("^") else _INDEX_KEYS[up])
    if up.startswith("^") or up.endswith((".NS", ".BO", ".MCX", ".CDS")):
        return up
    if re.fullmatch(r"[A-Z0-9&\-]{1,20}", up):
        return f"{up}.NS"  # a bare NSE trading symbol, as the trading engine writes them
    return up


def is_index(key: Optional[str]) -> bool:
    return bool(key) and (key in _INDEX_SYMBOL or key in _INDEX_KEYS.values() or f"^{key}" in symbols.INDICES)


def short_name(symbol: Optional[str]) -> str:
    if not symbol:
        return ""
    if symbol in symbols.INDICES:
        return symbols.INDICES[symbol][1]
    return symbols.NAMES_BY_SYMBOL.get(symbol) or (symbol_key(symbol) or symbol)


# --- market minutes -----------------------------------------------------------------------------------------------------


def _at(d: date, t: dtime) -> datetime:
    return datetime.combine(d, t, IST)


def session_day(d: date, holidays: Iterable[date] = ()) -> bool:
    return d.weekday() < 5 and d not in holidays


def add_market_minutes(t: datetime, minutes: float, holidays: Set[date] = frozenset()) -> datetime:
    """`minutes` of open market after `t` (minutes while NSE is closed do not count)."""
    if minutes <= 0:
        return t
    cur, left = t.astimezone(IST), float(minutes)
    d = cur.date()
    for _ in range(3700):
        if session_day(d, holidays):
            o, c = _at(d, OPEN), _at(d, CLOSE)
            cur = max(cur, o)
            if cur < c:
                room = (c - cur).total_seconds() / 60
                if left <= room:
                    return cur + timedelta(minutes=left)
                left -= room
        d += timedelta(days=1)
        cur = _at(d, OPEN)
    return cur


def sub_market_minutes(t: datetime, minutes: float, holidays: Set[date] = frozenset()) -> datetime:
    """`minutes` of open market before `t`."""
    if minutes <= 0:
        return t
    cur, left = t.astimezone(IST), float(minutes)
    d = cur.date()
    for _ in range(3700):
        if session_day(d, holidays):
            o, c = _at(d, OPEN), _at(d, CLOSE)
            cur = min(cur, c)
            if cur > o:
                room = (cur - o).total_seconds() / 60
                if left <= room:
                    return cur - timedelta(minutes=left)
                left -= room
        d -= timedelta(days=1)
        cur = _at(d, CLOSE)
    return cur


def parse_time(text: Optional[str]) -> Optional[dtime]:
    if not text:
        return None
    m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", text.strip())
    if not m:
        raise EventError(f'"{text}" is not a time: write it as HH:MM in IST, e.g. 10:00 or 16:30')
    return dtime(int(m.group(1)), int(m.group(2)))


def _whole_day(t: Optional[dtime], carry: int) -> Tuple[int, int]:
    """(before, after) that cover the event's whole session, plus `carry` minutes of the next one when the event comes
    after the close or at an unknown time."""
    if t is None:
        return 0, carry
    m, o, c = t.hour * 60 + t.minute, OPEN.hour * 60 + OPEN.minute, CLOSE.hour * 60 + CLOSE.minute
    if m < o:
        return 0, SESSION_MINUTES
    if m >= c:
        return SESSION_MINUTES, carry
    return m - o, c - m


def default_window(kind: str, symbol: Optional[str], time_text: Optional[str], impact: str, tentative: bool = False) -> Tuple[Optional[int], Optional[int]]:
    """The restriction window an event gets unless one is set by hand: (before, after) market minutes, (None, None) =
    information only. See the module's notes."""
    t = parse_time(time_text)
    if kind == "results":
        return (None, None) if tentative else _whole_day(t, RESULTS_CARRY)
    if kind in ("split", "bonus"):
        return _whole_day(t, 0)
    if kind in ("dividend", "board_meeting", "expiry"):
        return None, None
    if impact == "low":
        return None, None
    if kind in MACRO_WINDOWS:
        if t is None:
            return (0, 0) if impact == "high" else (None, None)
        return MACRO_WINDOWS[kind]
    # custom: only a high-impact one blocks by default
    if impact != "high":
        return None, None
    if t is None:
        return 0, 0
    return 15, 30


def window_of(day: date, time_text: Optional[str], before: Optional[int], after: Optional[int], holidays: Set[date] = frozenset()) -> Optional[Tuple[datetime, datetime]]:
    """When the event stops new trades: (from, until) in IST, or None (information only)."""
    if before is None and after is None:
        return None
    t = parse_time(time_text)
    span = (_at(day, t), _at(day, t)) if t else (_at(day, OPEN), _at(day, CLOSE))
    start = sub_market_minutes(span[0], min(max(0, before or 0), MAX_WINDOW_MINUTES), holidays)
    if not session_day(day, holidays):
        start = max(start, _at(day, dtime(0, 0)))  # a weekend / holiday event does not reach back into Friday
    end = add_market_minutes(span[1], min(max(0, after or 0), MAX_WINDOW_MINUTES), holidays)
    return (start, end) if end > start else None


def applies_to(symbol: Optional[str], impact: str) -> str:
    """symbol (that stock and its F&O) | all | index."""
    if symbol:
        return "symbol"
    return "all" if impact == "high" else "index"


def _hm(t: datetime) -> str:
    return t.astimezone(IST).strftime("%H:%M")


def _day_text(d: date, weekday: bool = True) -> str:
    return (d.strftime("%a ") if weekday else "") + f"{d.day} {d.strftime('%b')}"


def who_text(symbol: Optional[str], impact: str) -> str:
    scope = applies_to(symbol, impact)
    if scope == "symbol":
        return f"{symbol_key(symbol)} (and its futures and options)"
    return "any instrument" if scope == "all" else INDEX_INSTRUMENTS


def span_text(start: datetime, end: datetime, holidays: Set[date] = frozenset()) -> str:
    """'all of Thu 15 Jan, then until 09:45 IST on Fri 16 Jan', '09:45-10:45 IST on Fri 5 Feb', 'from the next open
    until 09:30 IST on Tue 15 Dec'."""
    s, e = start.astimezone(IST), end.astimezone(IST)
    sd, ed = s.date(), e.date()
    if sd == ed:
        if s.time() <= OPEN and e.time() >= CLOSE:
            return f"all of {_day_text(sd)}"
        return f"{_hm(s)}-{_hm(e)} IST on {_day_text(sd)}"
    # From the close (or later) of one day: in effect from the next open.
    if s.time() >= CLOSE or not session_day(sd, holidays):
        if e.time() >= CLOSE:
            return f"all of {_day_text(ed)}"
        return f"from the next open until {_hm(e)} IST on {_day_text(ed)}"
    head = f"all of {_day_text(sd)}" if s.time() <= OPEN else f"from {_hm(s)} IST on {_day_text(sd)}"
    if e.time() >= CLOSE:
        return f"{head} through {_day_text(ed)}"
    if e.time() <= OPEN:
        return f"{head}" if s.time() <= OPEN else f"{head} to the close"
    return f"{head}, then until {_hm(e)} IST on {_day_text(ed)}"


def restriction_text(symbol: Optional[str], impact: str, win: Optional[Tuple[datetime, datetime]], holidays: Set[date] = frozenset()) -> str:
    if win is None:
        return "Information only: it does not stop trading."
    return f"No new trades in {who_text(symbol, impact)}: {span_text(win[0], win[1], holidays)}."


def event_out(e: db.MarketEvent, holidays: Set[date] = frozenset(), now: Optional[datetime] = None) -> dict:
    win = window_of(e.day, e.time, e.restrict_before_minutes, e.restrict_after_minutes, holidays)
    now = now or datetime.now(timezone.utc)
    when = db.aware(e.updated_at)
    return {
        "id": e.id, "kind": e.kind, "kind_label": KIND_LABELS.get(e.kind, e.kind), "symbol": e.symbol, "symbol_name": short_name(e.symbol) if e.symbol else None,
        "date": e.day.isoformat(), "time": e.time, "title": e.title, "impact": e.impact, "source": e.source,
        "restrict_before_minutes": e.restrict_before_minutes, "restrict_after_minutes": e.restrict_after_minutes,
        "restrict_custom": bool(e.restrict_custom), "tentative": bool(e.tentative), "note": e.note or "", "created_by": e.created_by,
        "editable": "all" if e.created_by == "user" else "restriction",
        "restriction": {
            "blocks": win is not None,
            "applies_to": applies_to(e.symbol, e.impact) if win else None,
            "from": win[0].isoformat() if win else None,
            "until": win[1].isoformat() if win else None,
            "text": restriction_text(e.symbol, e.impact, win, holidays),
            "active": bool(win and win[0] <= now < win[1]),
        },
        "updated_at": when.isoformat() if when else None,
    }


# --- Yahoo company facts and Upstox expiries -> events (pure: tested without the network) ------------------------------


def _ist_day(epoch) -> Optional[date]:
    try:
        x = float(epoch)
        if not math.isfinite(x) or x <= 0:
            return None
        return datetime.fromtimestamp(x, IST).date()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def yahoo_events(symbol: str, info: dict, today: date) -> List[dict]:
    """A stock's next results date, ex-dividend date and last split from Yahoo's company facts, when they fall within
    30 days back to 200 days ahead. Yahoo's results times are a placeholder, so results are dated only (all day)."""
    lo, hi = today - timedelta(days=30), today + timedelta(days=200)
    name = str(info.get("longName") or info.get("shortName") or short_name(symbol) or symbol).strip()
    out: List[dict] = []

    def add(kind: str, d: date, title: str, impact: str, tentative: bool = False, note: str = "") -> None:
        if lo <= d <= hi:
            out.append({
                "ext_key": f"yahoo:{symbol}:{kind}:{d.isoformat()}", "kind": kind, "symbol": symbol, "day": d.isoformat(), "time": None,
                "title": title, "impact": impact, "source": "yahoo", "tentative": tentative, "note": note,
            })

    start, end = _ist_day(info.get("earningsTimestampStart")), _ist_day(info.get("earningsTimestampEnd"))
    last = _ist_day(info.get("earningsTimestamp"))
    estimate = bool(info.get("isEarningsDateEstimate"))
    nxt = start or last
    if nxt:
        rng = end and end != nxt
        tentative = estimate or bool(rng)
        note = (
            f"Yahoo Finance expects them between {_day_text(nxt, False)} and {_day_text(end, False)}; the company has not confirmed a date." if rng
            else "Yahoo Finance's estimate: the company has not confirmed the date yet." if tentative
            else "Date from Yahoo Finance. The time is not known, so the whole day and the next session's first 30 minutes are treated as results time."
        )
        add("results", nxt, f"{name}: results" + (" (expected, not confirmed)" if tentative else ""), "medium" if tentative else "high", tentative, note)
    if last and last != nxt and last < today:
        add("results", last, f"{name}: results", "high", False, "Results date from Yahoo Finance (already out).")
    exd = _ist_day(info.get("exDividendDate"))
    if exd:
        amount = info.get("lastDividendValue") if _ist_day(info.get("lastDividendDate")) == exd else None
        each = f" ₹{float(amount):,.2f} a share" if isinstance(amount, (int, float)) and amount > 0 else ""
        add("dividend", exd, f"{name}: ex-dividend{each}", "low", note="Ex-dividend date from Yahoo Finance: the price drops by the dividend at the open.")
    sd = _ist_day(info.get("lastSplitDate"))
    if sd:
        factor = str(info.get("lastSplitFactor") or "").strip()
        add("split", sd, f"{name}: split or bonus{(' ' + factor) if factor else ''} (ex-date)", "high",
            note="Yahoo Finance records bonus issues as splits. Prices before the ex-date are adjusted.")
    return out


def expiry_events(info: dict, today: date, group: str, horizon_days: int = 100) -> List[dict]:
    """OptionChains.expiries() -> expiry events. group: NIFTY | BANKNIFTY (that index) or STOCKS (stock F&O, market-wide)."""
    out = []
    for e in info.get("expiries") or []:
        try:
            d = date.fromisoformat(str(e.get("date")))
        except ValueError:
            continue
        if not (today <= d <= today + timedelta(days=horizon_days)):
            continue
        weekly = bool(e.get("weekly"))
        if group == "STOCKS":
            if weekly:
                continue
            title, symbol, impact = "Stock F&O monthly expiry", None, "medium"
        else:
            label = {"NIFTY": "Nifty 50", "BANKNIFTY": "Nifty Bank"}.get(group, group)
            title, symbol, impact = f"{label} {'weekly' if weekly else 'monthly'} F&O expiry", _INDEX_SYMBOL.get(group), "low" if weekly else "medium"
        out.append({
            "ext_key": f"upstox:expiry:{group}:{d.isoformat()}", "kind": "expiry", "symbol": symbol, "day": d.isoformat(), "time": "15:30",
            "title": title, "impact": impact, "source": "upstox", "tentative": False,
            "note": "From the exchange's option contracts (Upstox). Contracts settle at the close; information only unless you set a window.",
        })
    return out


# --- the calendar -------------------------------------------------------------------------------------------------------


@dataclass
class _Win:
    start: datetime
    end: datetime
    key: Optional[str]  # symbol key; None = market-wide
    scope: str  # symbol | all | index
    event: dict


class EventsCalendar:
    INDEX_TTL = 600.0  # seconds a day's index is trusted before it is read again

    def __init__(self, market=None, options=None, refresh_hour: Tuple[int, int] = (7, 30)) -> None:
        self.market = market
        self.options = options
        self.refresh_hour = refresh_hour
        self.holidays: Set[date] = set()
        self.last_refresh: Optional[dict] = None
        self._version = 0
        self._index: Dict[date, Tuple[int, float, List[_Win]]] = {}
        self._refresh_lock: Optional[asyncio.Lock] = None
        self._task: Optional[asyncio.Task] = None
        self._lazy: Set[asyncio.Task] = set()
        self._fetched: Dict[str, date] = {}  # symbol -> the IST day its Yahoo facts were last read
        self._sem: Optional[asyncio.Semaphore] = None

    # --- cache --------------------------------------------------------------------------------------------------------

    def changed(self) -> None:
        """An event was added, edited or removed: the next restriction() reads the database again."""
        self._version += 1
        self._index.clear()

    async def _day_index(self, d: date) -> List[_Win]:
        hit = self._index.get(d)
        if hit and hit[0] == self._version and _time.monotonic() - hit[1] < self.INDEX_TTL:
            return hit[2]
        version = self._version
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.MarketEvent).where(db.MarketEvent.day >= d - timedelta(days=12), db.MarketEvent.day <= d + timedelta(days=12)))).scalars().all()
        wins: List[_Win] = []
        for e in rows:
            try:
                w = window_of(e.day, e.time, e.restrict_before_minutes, e.restrict_after_minutes, self.holidays)
            except EventError:
                continue
            if w is None:
                continue
            wins.append(_Win(w[0], w[1], symbol_key(e.symbol), applies_to(e.symbol, e.impact), {
                "id": e.id, "kind": e.kind, "symbol": e.symbol, "date": e.day.isoformat(), "time": e.time, "title": e.title, "impact": e.impact, "source": e.source,
            }))
        if len(self._index) > 20:
            self._index.clear()
        self._index[d] = (version, _time.monotonic(), wins)
        return wins

    # --- for the trading engine -----------------------------------------------------------------------------------------

    async def restriction(self, symbol: Optional[str], instrument_kind: str, now: datetime) -> Optional[dict]:
        """The event that stops NEW trades in this instrument at `now`, or None.

        symbol: the stock or index (RELIANCE, RELIANCE.NS, NIFTY, ^NSEI; an option's or future's underlying), or None
        for market-wide events only. instrument_kind: equity | future | option | index.
        Returns {"event": {id, kind, symbol, date, time, title, impact, source}, "why": plain words, "from": ISO IST,
        "until": ISO IST (when new trades are allowed again), "scope": symbol | all | index}."""
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        local = now.astimezone(IST)
        key = symbol_key(symbol)
        index_like = instrument_kind == "index" or is_index(key)
        self._maybe_fetch(symbol, key, index_like, local.date())
        best: Optional[_Win] = None
        for w in await self._day_index(local.date()):
            if not (w.start <= now < w.end):
                continue
            if w.key is not None:
                if w.key != key:
                    continue
            elif w.scope == "index" and not index_like:
                continue
            if best is None or w.end > best.end:
                best = w
        if best is None:
            return None
        return {"event": dict(best.event), "why": self._why(best, key, local), "from": best.start.isoformat(), "until": best.end.isoformat(), "scope": best.scope}

    def _why(self, w: _Win, key: Optional[str], local: datetime) -> str:
        e = w.event
        d = date.fromisoformat(e["date"])
        when = "today" if d == local.date() else f"on {_day_text(d)}"
        at = f" at {e['time']} IST" if e.get("time") and e["kind"] != "expiry" else ""
        until = w.end.astimezone(IST)
        until_text = f"{_hm(until)} IST" + ("" if until.date() == local.date() else f" on {_day_text(until.date())}")
        who = symbol_key(e["symbol"]) if w.scope == "symbol" else ("any instrument" if w.scope == "all" else "index instruments")
        lead = f"{e['title']}, {when}{at}"
        if e["kind"] == "results" and d < local.date():
            reason = "the results came out after the last session closed, so the start of this session is skipped while the price settles"
        else:
            reason = KIND_WHY.get(e["kind"], KIND_WHY["custom"])
        return f"{lead}. No new trades in {who} until {until_text}: {reason}."

    def _maybe_fetch(self, symbol: Optional[str], key: Optional[str], index_like: bool, today: date) -> None:
        """A stock the calendar has not read today: its Yahoo facts are read in the background (only while the daily
        refresh runs, i.e. in the live backend), so the next calls know its results date."""
        if self._task is None or not key or index_like or self._fetched.get(key) == today or self.market is None:
            return
        self._fetched[key] = today
        t = asyncio.create_task(self._refresh_symbols([canonical(symbol)], today, {"yahoo": {"symbols": 0, "added": 0, "updated": 0, "removed": 0}, "errors": []}))
        self._lazy.add(t)
        t.add_done_callback(self._lazy.discard)

    # --- listing and editing ---------------------------------------------------------------------------------------------

    async def list(self, frm: date, to: date, symbol: Optional[str] = None, kinds: Optional[List[str]] = None, market_wide: bool = True) -> List[dict]:
        async with db.sessions()() as s:
            q = select(db.MarketEvent).where(db.MarketEvent.day >= frm, db.MarketEvent.day <= to)
            if kinds:
                q = q.where(db.MarketEvent.kind.in_(kinds))
            rows = (await s.execute(q)).scalars().all()
        rows = sorted(rows, key=lambda e: (e.day, e.time or "", e.symbol is not None, e.title))  # all-day first, market-wide first
        key = symbol_key(symbol)
        if key:
            rows = [e for e in rows if symbol_key(e.symbol) == key or (market_wide and e.symbol is None)]
        now = datetime.now(timezone.utc)
        out = []
        for e in rows:
            try:
                out.append(event_out(e, self.holidays, now))
            except EventError:  # a malformed time typed straight into the database
                continue
        return out

    async def create(self, data: dict) -> dict:
        kind = data["kind"]
        sym = canonical(data.get("symbol"))
        if kind in STOCK_KINDS and not sym:
            raise EventError(f"A {KIND_LABELS[kind].lower()} event belongs to a stock: choose the stock")
        if kind == "expiry" and sym and not is_index(symbol_key(sym)) and not sym.endswith((".NS", ".BO")):
            raise EventError("An expiry belongs to an index or an F&O stock, or to the whole market (no symbol)")
        if sym and not symbols.is_indian(sym) and not is_index(symbol_key(sym)):
            raise EventError(symbols.not_indian(sym))
        parse_time(data.get("time"))
        impact = data.get("impact") or ("high" if kind in ("results", "rbi_policy", "budget", "split", "bonus") else "medium")
        given = data.get("_window_given", False)
        before, after = (data.get("restrict_before_minutes"), data.get("restrict_after_minutes")) if given else default_window(kind, sym, data.get("time"), impact)
        e = db.MarketEvent(
            kind=kind, symbol=sym, day=data["date"], time=(data.get("time") or None), title=data["title"].strip(), impact=impact,
            source=(data.get("source") or "user").strip() or "user", restrict_before_minutes=before, restrict_after_minutes=after,
            restrict_custom=bool(given), tentative=False, note=(data.get("note") or "").strip(), created_by="user",
        )
        async with db.sessions()() as s:
            s.add(e)
            await s.commit()
        self.changed()
        return event_out(e, self.holidays)

    async def update(self, event_id: str, data: dict) -> dict:
        """data: the fields to change. A system event takes only its window (or reset_restriction)."""
        async with db.sessions()() as s:
            e = await s.get(db.MarketEvent, event_id)
            if e is None:
                raise LookupError("No event with this id (it may have been deleted). Refresh the list.")
            content = {k for k in data if k in ("kind", "symbol", "date", "time", "title", "impact", "source", "note")}
            if e.created_by != "user" and content:
                raise PermissionError(
                    f"This event comes from {_source_name(e.source)}, so only its restriction window can be changed "
                    f"({', '.join(sorted(content))} cannot). Add your own event for anything else."
                )
            if "kind" in data:
                e.kind = data["kind"]
            if "symbol" in data:
                sym = canonical(data["symbol"])
                if e.kind in STOCK_KINDS and not sym:
                    raise EventError(f"A {KIND_LABELS[e.kind].lower()} event belongs to a stock: choose the stock")
                e.symbol = sym
            elif e.kind in STOCK_KINDS and not e.symbol:
                raise EventError(f"A {KIND_LABELS[e.kind].lower()} event belongs to a stock: choose the stock")
            if "date" in data:
                e.day = data["date"]
            if "time" in data:
                parse_time(data["time"])
                e.time = data["time"] or None
            for k in ("title", "impact", "source", "note"):
                if k in data and data[k] is not None:
                    setattr(e, k, str(data[k]).strip() if k != "impact" else data[k])
            if data.get("reset_restriction"):
                e.restrict_before_minutes, e.restrict_after_minutes = default_window(e.kind, e.symbol, e.time, e.impact, bool(e.tentative))
                e.restrict_custom = False
            elif data.get("_window_given"):
                e.restrict_before_minutes = data["restrict_before_minutes"] if "restrict_before_minutes" in data else e.restrict_before_minutes
                e.restrict_after_minutes = data["restrict_after_minutes"] if "restrict_after_minutes" in data else e.restrict_after_minutes
                e.restrict_custom = True
            elif content and not e.restrict_custom:
                # The kind, time or impact changed: the default window follows.
                e.restrict_before_minutes, e.restrict_after_minutes = default_window(e.kind, e.symbol, e.time, e.impact, bool(e.tentative))
            await s.commit()
            out = event_out(e, self.holidays)
        self.changed()
        return out

    async def delete(self, event_id: str) -> None:
        async with db.sessions()() as s:
            e = await s.get(db.MarketEvent, event_id)
            if e is None:
                raise LookupError("No event with this id (it may have been deleted already). Refresh the list.")
            if e.created_by != "user":
                raise PermissionError(
                    f"This event comes from {_source_name(e.source)} and would come back with the next refresh. "
                    "To stop it from blocking trades, set its window to none instead."
                )
            await s.delete(e)
            await s.commit()
        self.changed()

    # --- refresh from the sources --------------------------------------------------------------------------------------

    def _lock(self) -> asyncio.Lock:
        if self._refresh_lock is None:
            self._refresh_lock = asyncio.Lock()
        return self._refresh_lock

    async def seed_official(self) -> dict:
        """The verified macro dates (OFFICIAL): added when missing, updated when the list here changed."""
        stats = await self._sync(OFFICIAL, "official:", date.min)
        self.changed()
        return stats

    async def refresh(self, symbols_: Optional[List[str]] = None) -> dict:
        """Re-reads the automatic sources: the official macro dates, Yahoo for the stocks (Nifty 50, the watchlist, and
        every stock with events or asked about), Upstox's expiries, and the next sessions' holidays."""
        async with self._lock():
            t0 = _time.monotonic()
            today = datetime.now(IST).date()
            report: dict = {"errors": []}
            report["official"] = await self._sync(OFFICIAL, "official:", date.min)
            wanted = [canonical(s) for s in symbols_] if symbols_ else await self._default_symbols(today)
            report["yahoo"] = {"symbols": 0, "added": 0, "updated": 0, "removed": 0}
            await self._refresh_symbols(wanted, today, report)
            report["expiries"] = await self._refresh_expiries(today, report)
            await self._refresh_holidays(today)
            report["holidays_known"] = sorted(d.isoformat() for d in self.holidays if d >= today)
            report["at"] = datetime.now(timezone.utc).isoformat()
            report["seconds"] = round(_time.monotonic() - t0, 1)
            self.last_refresh = report
            self.changed()
            return report

    async def _default_symbols(self, today: date) -> List[str]:
        wanted = [s for s in symbols.NIFTY50 + symbols.DEFAULT_WATCHLIST if s.endswith((".NS", ".BO")) and symbols.KIND_BY_SYMBOL.get(s) != "etf"]
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.MarketEvent.symbol).where(db.MarketEvent.source == "yahoo", db.MarketEvent.day >= today - timedelta(days=60)))).scalars().all()
        wanted += [r for r in rows if r]
        wanted += [canonical(k) for k in self._fetched]
        return list(dict.fromkeys(w for w in wanted if w and not is_index(symbol_key(w))))

    async def _refresh_symbols(self, wanted: List[str], today: date, report: dict) -> None:
        if self.market is None or not hasattr(self.market, "info"):
            return
        if self._sem is None:
            self._sem = asyncio.Semaphore(4)

        async def one(sym: str) -> None:
            async with self._sem:
                try:
                    info = await asyncio.wait_for(self.market.info(sym), timeout=30)
                except Exception as exc:  # noqa: BLE001 - one stock's facts failing leaves its events as they were
                    report["errors"].append(f"{sym}: Yahoo did not answer ({type(exc).__name__})")
                    return
            self._fetched[symbol_key(sym) or sym] = today
            if not isinstance(info, dict) or not info:
                return
            if str(info.get("quoteType") or "EQUITY").upper() not in ("EQUITY", ""):
                return
            stats = await self._sync(yahoo_events(sym, info, today), f"yahoo:{sym}:", today - timedelta(days=30))
            y = report.setdefault("yahoo", {"symbols": 0, "added": 0, "updated": 0, "removed": 0})
            y["symbols"] += 1
            for k in ("added", "updated", "removed"):
                y[k] += stats[k]
            if any(stats.values()):
                self.changed()  # only when something changed: a lazy read of an unchanged stock keeps the day's index

        await asyncio.gather(*(one(s) for s in dict.fromkeys(wanted) if s))

    async def _refresh_expiries(self, today: date, report: dict) -> dict:
        out = {"added": 0, "updated": 0, "removed": 0, "groups": []}
        if self.options is None:
            out["note"] = "no option contracts without Upstox (UPSTOX_ACCESS_TOKEN)"
            return out
        for group, name in (("NIFTY", "NIFTY"), ("BANKNIFTY", "BANKNIFTY"), ("STOCKS", "RELIANCE.NS")):
            try:
                info = await asyncio.wait_for(self.options.expiries(name), timeout=30)
            except Exception as exc:  # noqa: BLE001 - expiries stay as they were
                report["errors"].append(f"{group} expiries: Upstox did not answer ({type(exc).__name__}: {exc})")
                continue
            stats = await self._sync(expiry_events(info, today, group), f"upstox:expiry:{group}:", today)
            out["groups"].append(group)
            for k in ("added", "updated", "removed"):
                out[k] += stats[k]
        return out

    async def _refresh_holidays(self, today: date) -> None:
        """NSE holidays of the next two weeks from Upstox's market calendar (weekdays it says are closed)."""
        timings = getattr(self.market, "timings", None)
        if timings is None:
            return
        found = {d for d in self.holidays if d < today}
        for i in range(15):
            d = today + timedelta(days=i)
            if d.weekday() >= 5:
                continue
            try:
                if await asyncio.wait_for(timings(d), timeout=15) is None:
                    found.add(d)
            except Exception:  # noqa: BLE001 - an unknown day counts as open
                continue
        self.holidays = found

    async def _sync(self, rows: List[dict], prefix: str, delete_from: date) -> dict:
        """Upserts system events by ext_key; deletes this source's events (under `prefix`) from `delete_from` on that the
        source no longer lists. A hand-set window is kept."""
        stats = {"added": 0, "updated": 0, "removed": 0}
        async with db.sessions()() as s:
            have = {
                e.ext_key: e
                for e in (await s.execute(select(db.MarketEvent).where(db.MarketEvent.ext_key.like(prefix.replace("%", "") + "%")))).scalars().all()
                if e.ext_key and e.ext_key.startswith(prefix)
            }
            keep = set()
            for r in rows:
                d = date.fromisoformat(r["day"])
                fields = {
                    "kind": r["kind"], "symbol": r.get("symbol"), "day": d, "time": r.get("time"), "title": r["title"], "impact": r["impact"],
                    "source": r["source"], "tentative": bool(r.get("tentative")), "note": r.get("note", ""),
                }
                before, after = default_window(r["kind"], r.get("symbol"), r.get("time"), r["impact"], bool(r.get("tentative")))
                e = have.get(r["ext_key"])
                keep.add(r["ext_key"])
                if e is None:
                    s.add(db.MarketEvent(ext_key=r["ext_key"], created_by="system", restrict_before_minutes=before, restrict_after_minutes=after, restrict_custom=False, **fields))
                    stats["added"] += 1
                    continue
                changed = False
                for k, v in fields.items():
                    if getattr(e, k) != v:
                        setattr(e, k, v)
                        changed = True
                if not e.restrict_custom and (e.restrict_before_minutes, e.restrict_after_minutes) != (before, after):
                    e.restrict_before_minutes, e.restrict_after_minutes = before, after
                    changed = True
                stats["updated"] += int(changed)
            for k, e in have.items():
                if k not in keep and e.day >= delete_from:
                    await s.delete(e)
                    stats["removed"] += 1
            await s.commit()
        return stats

    # --- the daily refresh ----------------------------------------------------------------------------------------------

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="events")

    async def stop(self) -> None:
        tasks = [t for t in [self._task, *self._lazy] if t]
        self._task = None
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._lazy.clear()

    def next_refresh(self, now: datetime) -> datetime:
        local = now.astimezone(IST)
        at = local.replace(hour=self.refresh_hour[0], minute=self.refresh_hour[1], second=0, microsecond=0)
        return at if at > local else at + timedelta(days=1)

    async def _loop(self) -> None:
        await asyncio.sleep(20)  # let the backend start first
        while True:
            try:
                r = await self.refresh()
                logger.info("events refreshed: %s", {k: r.get(k) for k in ("official", "yahoo", "expiries", "seconds")})
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a database or network blip must not end the worker
                logger.exception("events refresh failed")
            now = datetime.now(timezone.utc)
            await asyncio.sleep(max(60.0, (self.next_refresh(now) - now.astimezone(IST)).total_seconds()))

    def describe(self) -> dict:
        return {"running": self._task is not None, "last_refresh": (self.last_refresh or {}).get("at"), "holidays_known": len(self.holidays)}


def _source_name(source: str) -> str:
    if source == "yahoo":
        return "Yahoo Finance"
    if source == "upstox":
        return "the exchange's option contracts (Upstox)"
    if source.startswith("http"):
        return "an official source"
    return source or "the system"
