"""
The events calendar (app/market/events.py): results, ex-dates, F&O expiries, RBI policy, CPI, GDP, the Budget and the
user's own events, with the windows in which they stop new trades. Every route needs X-API-Key.

  GET    /v1/events                 ?from=&to=&symbol=&kinds=results,cpi&market_wide=true (dates in IST; default: today
                                    to 60 days ahead)
  POST   /v1/events                 a user event
  PUT    /v1/events/{id}            a user event: any field; a system event: only its window (or reset_restriction)
  DELETE /v1/events/{id}            user events only
  POST   /v1/events/refresh         re-read the automatic sources now ({"symbols": [...]} = only those stocks' Yahoo facts)
  GET    /v1/events/restriction     ?symbol=&instrument=equity|future|option|index&at=ISO: what blocks new trades then
"""

from __future__ import annotations

import datetime as dt
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from ..market.events import IST, KIND_LABELS, KINDS, MAX_WINDOW_MINUTES, EventError, EventsCalendar
from ..security import require_api_key

router = APIRouter(prefix="/v1/events", dependencies=[Depends(require_api_key)], tags=["events"])

Kind = Literal["results", "dividend", "split", "bonus", "board_meeting", "expiry", "rbi_policy", "cpi", "gdp", "budget", "custom"]
Impact = Literal["high", "medium", "low"]
TIME_PATTERN = r"^([01]\d|2[0-3]):[0-5]\d$"
HOW = (
    "Times are IST. A window counts market minutes only (09:15-15:30 on trading days), so 30 minutes after an event that "
    "comes after the close means the next session's first 30 minutes. An event with no time spans its whole session. "
    "No window = information only."
)


class EventIn(BaseModel):
    kind: Kind
    symbol: Optional[str] = Field(default=None, max_length=40, description="RELIANCE.NS, ^NSEI...; empty = the whole market")
    date: dt.date
    time: Optional[str] = Field(default=None, pattern=TIME_PATTERN, description="HH:MM IST; empty = time not known / all day")
    title: str = Field(min_length=1, max_length=300)
    impact: Optional[Impact] = None
    source: Optional[str] = Field(default=None, max_length=500)
    restrict_before_minutes: Optional[int] = Field(default=None, ge=0, le=MAX_WINDOW_MINUTES)
    restrict_after_minutes: Optional[int] = Field(default=None, ge=0, le=MAX_WINDOW_MINUTES)
    note: str = Field(default="", max_length=2000)


class EventUpdate(BaseModel):
    kind: Optional[Kind] = None
    symbol: Optional[str] = Field(default=None, max_length=40)
    date: Optional[dt.date] = None
    time: Optional[str] = Field(default=None, pattern=TIME_PATTERN)
    title: Optional[str] = Field(default=None, min_length=1, max_length=300)
    impact: Optional[Impact] = None
    source: Optional[str] = Field(default=None, max_length=500)
    restrict_before_minutes: Optional[int] = Field(default=None, ge=0, le=MAX_WINDOW_MINUTES)
    restrict_after_minutes: Optional[int] = Field(default=None, ge=0, le=MAX_WINDOW_MINUTES)
    reset_restriction: bool = Field(default=False, description="Back to the default window for the event's kind")
    note: Optional[str] = Field(default=None, max_length=2000)


class RefreshIn(BaseModel):
    symbols: Optional[List[str]] = Field(default=None, max_length=200)


def calendar(request: Request) -> EventsCalendar:
    cal = getattr(request.app.state.runtime.s, "events", None)
    if cal is None:
        raise HTTPException(503, "The events calendar is not running. Restart the backend; if it repeats, check its log.")
    return cal


def _data(body: BaseModel) -> dict:
    data = body.model_dump(exclude_unset=True)
    windows = {"restrict_before_minutes", "restrict_after_minutes"} & body.model_fields_set
    if windows:
        data["_window_given"] = True
    return data


def _fail(exc: Exception) -> HTTPException:
    if isinstance(exc, PermissionError):
        return HTTPException(403, str(exc))
    if isinstance(exc, LookupError):
        return HTTPException(404, str(exc))
    return HTTPException(422, str(exc).rstrip(".") + ".")


@router.get("")
async def list_events(
    request: Request,
    frm: Optional[dt.date] = Query(default=None, alias="from"),
    to: Optional[dt.date] = None,
    symbol: Optional[str] = Query(default=None, max_length=40),
    kinds: Optional[str] = Query(default=None, description="comma-separated kinds"),
    market_wide: bool = True,
) -> dict:
    today = dt.datetime.now(IST).date()
    frm = frm or today
    to = to or frm + dt.timedelta(days=60)
    if to < frm:
        raise HTTPException(422, "The end date is before the start date: swap them.")
    if (to - frm).days > 400:
        raise HTTPException(422, "Ask for at most 400 days at a time.")
    wanted = [k.strip() for k in (kinds or "").split(",") if k.strip()]
    bad = [k for k in wanted if k not in KINDS]
    if bad:
        raise HTTPException(422, f"Unknown kind {', '.join(bad)}: use {', '.join(KINDS)}.")
    cal = calendar(request)
    events = await cal.list(frm, to, symbol=symbol, kinds=wanted or None, market_wide=market_wide)
    return {
        "from": frm.isoformat(), "to": to.isoformat(), "events": events,
        "restricting_now": [e["id"] for e in events if e["restriction"]["active"]],
        "kinds": KIND_LABELS, "last_refresh": cal.last_refresh, "timezone": "Asia/Kolkata", "how": HOW,
    }


@router.post("", status_code=201)
async def create_event(body: EventIn, request: Request) -> dict:
    try:
        return await calendar(request).create(_data(body))
    except (EventError, PermissionError, LookupError) as exc:
        raise _fail(exc) from exc


@router.put("/{event_id}")
async def update_event(event_id: str, body: EventUpdate, request: Request) -> dict:
    data = _data(body)
    if not data:
        raise HTTPException(422, "Nothing to change: send the fields to update.")
    try:
        return await calendar(request).update(event_id, data)
    except (EventError, PermissionError, LookupError) as exc:
        raise _fail(exc) from exc


@router.delete("/{event_id}", status_code=204)
async def delete_event(event_id: str, request: Request) -> Response:
    try:
        await calendar(request).delete(event_id)
    except (EventError, PermissionError, LookupError) as exc:
        raise _fail(exc) from exc
    return Response(status_code=204)


@router.post("/refresh")
async def refresh(request: Request, body: Optional[RefreshIn] = None) -> dict:
    """Re-reads Yahoo (results, ex-dividend, splits), Upstox (expiries) and the official macro list. Takes a few seconds
    to a minute (about 60 stocks; Yahoo's answers are cached for 6 hours)."""
    return await calendar(request).refresh((body.symbols if body else None) or None)


@router.get("/restriction")
async def restriction(
    request: Request,
    symbol: Optional[str] = Query(default=None, max_length=40),
    instrument: Literal["equity", "future", "option", "index"] = "equity",
    at: Optional[dt.datetime] = None,
) -> dict:
    """What stops new trades in this instrument at `at` (default now): the same answer the trading engine gets."""
    when = at or dt.datetime.now(dt.timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=IST)
    r = await calendar(request).restriction(symbol, instrument, when)
    return {"symbol": symbol, "instrument": instrument, "at": when.astimezone(IST).isoformat(), "restricted": r is not None, "restriction": r}
