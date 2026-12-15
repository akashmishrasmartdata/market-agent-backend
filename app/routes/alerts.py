"""
Alerts: price / today's-change rules, the notifications they make, the channels they go to, and the scheduled reports
that are sent out. Every route needs X-API-Key. Channel keys are set only in Backend/.env (app/notify.py).
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select, update

from .. import alerts, db
from ..market.data import MarketDataError, resolve
from ..notify import Notifier
from ..security import require_api_key

router = APIRouter(prefix="/v1/alerts", dependencies=[Depends(require_api_key)], tags=["alerts"])

Channel = Literal["telegram", "email", "whatsapp"]


class RuleIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=60, description="A symbol or name: ^NSEI, RELIANCE.NS, 'bank nifty', gold")
    metric: Literal["price", "change_pct"] = "price"
    direction: Literal["above", "below", "cross"] = "above"
    level: float
    channels: List[Channel] = Field(default_factory=list)
    repeat: Literal["once", "every"] = "once"
    cooldown_minutes: int = Field(default=30, ge=1, le=1440)
    note: str = Field(default="", max_length=500)
    name: str = Field(default="", max_length=200)


class RuleUpdate(BaseModel):
    direction: Optional[Literal["above", "below", "cross"]] = None
    level: Optional[float] = None
    channels: Optional[List[Channel]] = None
    repeat: Optional[Literal["once", "every"]] = None
    cooldown_minutes: Optional[int] = Field(default=None, ge=1, le=1440)
    note: Optional[str] = Field(default=None, max_length=500)
    enabled: Optional[bool] = None


class ReadIn(BaseModel):
    ids: Optional[List[str]] = None  # none = all


def _notifier(request: Request) -> Notifier:
    return getattr(request.app.state, "notifier", None) or Notifier()


def _changed(request: Request) -> None:
    engine = getattr(request.app.state, "alerts", None)
    if engine is not None:
        engine.changed()


def _iso(dt) -> Optional[str]:
    dt = db.aware(dt)
    return dt.isoformat() if dt else None


def rule_out(r: db.AlertRule, live: Optional[dict] = None) -> dict:
    out = {
        "id": r.id, "name": r.name or alerts.rule_text(r), "text": alerts.rule_text(r), "symbol": r.symbol, "symbol_name": alerts.display_name(r.symbol),
        "metric": r.metric, "direction": r.direction, "level": r.level, "channels": r.channels or [], "repeat": r.repeat,
        "cooldown_minutes": r.cooldown_minutes, "note": r.note, "enabled": r.enabled, "fire_count": r.fire_count,
        "last_fired_at": _iso(r.last_fired_at), "created_at": _iso(r.created_at),
    }
    q = (live or {}).get(r.symbol)
    if q is not None:
        value = alerts.value_of(r.metric, q)
        out["now"] = {"price": round(q.price, 2), "value": round(value, 3) if value is not None else None, "time": q.time.isoformat(), "market_open": q.market_open}
        if value is not None:
            out["distance_pct"] = round(100 * (r.level / q.price - 1), 3) if r.metric == "price" else round(r.level - value, 3)
    return out


async def _live(request: Request, symbols: List[str]) -> dict:
    if not symbols:
        return {}
    try:
        return await request.app.state.runtime.s.market.live(sorted(set(symbols)))
    except MarketDataError:
        return {}


def _already(r: db.AlertRule, value: Optional[float]) -> Optional[str]:
    if value is None:
        return None
    level = alerts.pct_text(r.level) if r.metric == "change_pct" else alerts.money(r.symbol, r.level)
    if r.direction == "above" and value >= r.level:
        return f"It is already above {level}: the alert goes off the next time it crosses up through it."
    if r.direction == "below" and value <= r.level:
        return f"It is already below {level}: the alert goes off the next time it crosses down through it."
    return None


# --- channels -------------------------------------------------------------------------------------------------------


@router.get("/channels")
async def channels(request: Request) -> dict:
    return {
        "channels": _notifier(request).describe(),
        "how": "Set a channel up in Backend/.env (the names under 'missing'), then restart the backend: docker compose up -d. Keys never go through the dashboard.",
    }


@router.post("/channels/{channel}/test")
async def test_channel(channel: Channel, request: Request) -> dict:
    n = _notifier(request)
    if not n.ready(channel):
        missing = ", ".join(n.describe()[channel]["missing"])
        raise HTTPException(400, f"{channel.capitalize()} is not set up: add {missing} to Backend/.env and restart the backend (docker compose up -d).")
    ev = await alerts.record(n, "test", "Test alert from Market Intelligence", "If you can read this, alerts will reach you here.", [channel])
    if not str(ev["deliveries"].get(channel, "")).startswith("sent"):
        raise HTTPException(502, f"The test did not reach {channel}: {ev['deliveries'].get(channel)}")
    return ev


# --- rules ----------------------------------------------------------------------------------------------------------


@router.get("/rules")
async def rules(request: Request) -> dict:
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.AlertRule).order_by(db.AlertRule.enabled.desc(), db.AlertRule.created_at.desc()))).scalars().all()
    live = await _live(request, [r.symbol for r in rows])
    engine = getattr(request.app.state, "alerts", None)
    return {"rules": [rule_out(r, live) for r in rows], "engine": engine.describe() if engine else {"running": False}}


@router.post("/rules", status_code=201)
async def create_rule(body: RuleIn, request: Request) -> dict:
    market = request.app.state.runtime.s.market
    try:
        inst = await resolve(market, body.symbol)
    except MarketDataError as exc:
        raise HTTPException(400, f"No alert was made: {exc}") from exc
    sym = inst["symbol"]
    live = await _live(request, [sym])
    q = live.get(sym)
    if q is None:
        raise HTTPException(400, f"No alert was made: no live price for {sym} right now (check the symbol, or try again in a minute).")
    value = alerts.value_of(body.metric, q)
    if body.metric == "price" and not (0.2 * q.price <= body.level <= 5 * q.price):
        raise HTTPException(400, f"No alert was made: {alerts.money(sym, body.level)} is far from today's price {alerts.money(sym, q.price)}. Check the level.")
    day = q.time.astimezone(alerts.IST).date()
    async with db.sessions()() as s:
        r = db.AlertRule(
            name=body.name.strip(), symbol=sym, metric=body.metric, direction=body.direction, level=body.level, channels=list(dict.fromkeys(body.channels)),
            repeat=body.repeat, cooldown_minutes=body.cooldown_minutes, note=body.note.strip(), last_value=value, last_value_day=day,
        )
        s.add(r)
        await s.commit()
    _changed(request)
    out = rule_out(r, live)
    out["warning"] = _already(r, value)
    not_ready = [c for c in r.channels if not _notifier(request).ready(c)]
    if not_ready:
        out["channel_warning"] = f"{', '.join(c.capitalize() for c in not_ready)} not set up yet: until it is, this alert shows in the dashboard only."
    return out


@router.put("/rules/{rule_id}")
async def update_rule(rule_id: str, body: RuleUpdate, request: Request) -> dict:
    async with db.sessions()() as s:
        r = await s.get(db.AlertRule, rule_id)
        if r is None:
            raise HTTPException(404, "No alert with this id (deleted?).")
        changes = {k: v for k, v in body.model_dump().items() if v is not None}
        restart = "level" in changes or "direction" in changes or (changes.get("enabled") and not r.enabled)
        for k, v in changes.items():
            setattr(r, k, list(dict.fromkeys(v)) if k == "channels" else v.strip() if k == "note" else v)
        live = await _live(request, [r.symbol])
        q = live.get(r.symbol)
        if restart and q is not None:
            # From now on: a crossing is counted from the current value, not from before the change.
            r.last_value, r.last_value_day = alerts.value_of(r.metric, q), q.time.astimezone(alerts.IST).date()
        await s.commit()
    _changed(request)
    out = rule_out(r, live)
    out["warning"] = _already(r, alerts.value_of(r.metric, q)) if restart and q is not None and r.enabled else None
    return out


@router.delete("/rules/{rule_id}", status_code=204, response_class=Response)
async def delete_rule(rule_id: str, request: Request) -> Response:
    async with db.sessions()() as s:
        r = await s.get(db.AlertRule, rule_id)
        if r is None:
            raise HTTPException(404, "No alert with this id (deleted?).")
        await s.delete(r)
        await s.commit()
    _changed(request)
    return Response(status_code=204)


# --- notifications ----------------------------------------------------------------------------------------------------


@router.get("/events")
async def events(limit: int = 50, after: Optional[str] = None, unread: bool = False) -> dict:
    """The newest notifications (after = an ISO time: only newer ones), and how many are unread."""
    async with db.sessions()() as s:
        q = select(db.AlertEvent).order_by(db.AlertEvent.created_at.desc()).limit(max(1, min(limit, 200)))
        if after:
            try:
                q = q.where(db.AlertEvent.created_at > datetime.fromisoformat(after))
            except ValueError as exc:
                raise HTTPException(400, "after is an ISO time, e.g. 2026-12-14T09:15:00+05:30") from exc
        if unread:
            q = q.where(db.AlertEvent.read.is_(False))
        rows = (await s.execute(q)).scalars().all()
        count = (await s.execute(select(func.count()).select_from(db.AlertEvent).where(db.AlertEvent.read.is_(False)))).scalar_one()
    return {"events": [alerts.event_out(e) for e in rows], "unread": count}


@router.post("/events/read")
async def mark_read(body: ReadIn) -> dict:
    async with db.sessions()() as s:
        q = update(db.AlertEvent).where(db.AlertEvent.read.is_(False))
        if body.ids:
            q = q.where(db.AlertEvent.id.in_(body.ids))
        res = await s.execute(q.values(read=True))
        await s.commit()
    return {"marked": res.rowcount or 0}


@router.delete("/events", status_code=204, response_class=Response)
async def clear_events() -> Response:
    async with db.sessions()() as s:
        await s.execute(delete(db.AlertEvent))
        await s.commit()
    return Response(status_code=204)


# --- scheduled reports --------------------------------------------------------------------------------------------------


@router.get("/reports")
async def reports() -> dict:
    """Every agent's schedules (e.g. the daily pre-market report), with where each run's answer is sent."""
    from .agents import schedule_out

    async with db.sessions()() as s:
        rows = (await s.execute(select(db.Schedule, db.Agent.name).join(db.Agent, db.Agent.id == db.Schedule.agent_id).order_by(db.Agent.name, db.Schedule.label))).all()
    return {"reports": [{**schedule_out(sch), "agent_name": name} for sch, name in rows]}
