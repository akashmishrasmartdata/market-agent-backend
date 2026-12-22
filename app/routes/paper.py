"""
Paper portfolios: virtual cash, orders at live prices, live P&L, and a portfolio that follows the agents' signals
(app/paper.py). Every route needs X-API-Key. Paper trading only: nothing here reaches a broker.
"""

from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from .. import config, db, paper
from ..market.data import MarketDataError, resolve
from ..security import require_api_key

router = APIRouter(prefix="/v1/portfolios", dependencies=[Depends(require_api_key)], tags=["paper"])


class SignalSettings(BaseModel):
    agent_id: Optional[str] = Field(default=None, description="Follow this agent's signals only; none = every agent")
    min_confidence: Literal["low", "medium", "high"] = "medium"
    allocation_pct: float = Field(default=10.0, ge=1, le=50, description="Each buy uses this share of the starting cash")


class PortfolioIn(BaseModel):
    name: str = Field(default="My paper portfolio", min_length=1, max_length=200)
    starting_cash: float = Field(default=paper.DEFAULT_CASH, ge=10_000, le=1_000_000_000)
    kind: Literal["manual", "signals"] = "manual"
    signals: Optional[SignalSettings] = None


class PortfolioUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    signals: Optional[SignalSettings] = None


class OrderIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=60)
    side: Literal["buy", "sell"]
    quantity: int = Field(ge=1, le=10_000_000)
    note: str = Field(default="", max_length=500)


def _market(request: Request):
    return request.app.state.runtime.s.market


def _raise(exc: paper.PaperError):
    raise HTTPException(exc.status, f"{str(exc)[0].upper()}{str(exc)[1:]}.") from exc


async def _symbol(request: Request, text: str) -> str:
    try:
        return (await resolve(_market(request), text))["symbol"]
    except MarketDataError as exc:
        raise HTTPException(400, f"No order was placed: {exc}") from exc


@router.get("")
async def portfolios(request: Request) -> dict:
    async with db.sessions()() as s:
        ids = [p.id for p in (await s.execute(select(db.Portfolio).order_by(db.Portfolio.created_at))).scalars().all()]
    out = []
    for pid in ids:
        snap = await paper.snapshot(_market(request), pid, orders=0)
        out.append({k: v for k, v in snap.items() if k not in ("holdings", "orders", "signal_log")} | {"holdings": len(snap["holdings"])})
    # single_strategy: every trade comes from a switched-on strategy, so no portfolio may follow the prediction signals (paper.SIGNALS_OFF)
    return {"portfolios": out, "single_strategy": config.SINGLE_STRATEGY}


@router.post("", status_code=201)
async def create(body: PortfolioIn, request: Request) -> dict:
    settings = (body.signals or SignalSettings()).model_dump() if body.kind == "signals" else {}
    if body.kind == "signals" and settings.get("agent_id"):
        async with db.sessions()() as s:
            if await s.get(db.Agent, settings["agent_id"]) is None:
                raise HTTPException(404, "No agent with this id to follow.")
    try:
        p = await paper.create(_market(request), body.name, body.starting_cash, body.kind, settings)
    except paper.PaperError as exc:
        _raise(exc)
    return await paper.snapshot(_market(request), p.id)


@router.get("/{portfolio_id}")
async def one(portfolio_id: str, request: Request) -> dict:
    try:
        return await paper.snapshot(_market(request), portfolio_id)
    except paper.PaperError as exc:
        _raise(exc)


@router.put("/{portfolio_id}")
async def update(portfolio_id: str, body: PortfolioUpdate, request: Request) -> dict:
    async with db.sessions()() as s:
        p = await s.get(db.Portfolio, portfolio_id)
        if p is None:
            raise HTTPException(404, "That paper portfolio does not exist (deleted?).")
        if body.name:
            p.name = body.name.strip()
        if body.signals is not None:
            if p.kind != "signals":
                raise HTTPException(400, "Only a signals portfolio has signal settings.")
            p.settings = {**(p.settings or {}), **body.signals.model_dump()}
        await s.commit()
    return await paper.snapshot(_market(request), portfolio_id)


@router.delete("/{portfolio_id}", status_code=204, response_class=Response)
async def remove(portfolio_id: str) -> Response:
    async with db.sessions()() as s:
        p = await s.get(db.Portfolio, portfolio_id)
        if p is None:
            raise HTTPException(404, "That paper portfolio does not exist (deleted?).")
        # Its orders and positions too (MongoDB has no cascade).
        await s.execute(delete(db.PaperOrder).where(db.PaperOrder.portfolio_id == portfolio_id))
        await s.execute(delete(db.Position).where(db.Position.portfolio_id == portfolio_id))
        await s.delete(p)
        await s.commit()
    return Response(status_code=204)


@router.post("/{portfolio_id}/orders/preview")
async def preview(portfolio_id: str, body: OrderIn, request: Request) -> dict:
    sym = await _symbol(request, body.symbol)
    try:
        return await paper.preview(_market(request), portfolio_id, sym, body.side, body.quantity)
    except paper.PaperError as exc:
        _raise(exc)


@router.post("/{portfolio_id}/orders", status_code=201)
async def order(portfolio_id: str, body: OrderIn, request: Request) -> dict:
    sym = await _symbol(request, body.symbol)
    try:
        return await paper.place(_market(request), portfolio_id, sym, body.side, body.quantity, note=body.note.strip())
    except paper.PaperError as exc:
        _raise(exc)


@router.delete("/{portfolio_id}/orders/{order_id}")
async def cancel(portfolio_id: str, order_id: str) -> dict:
    try:
        return await paper.cancel(portfolio_id, order_id)
    except paper.PaperError as exc:
        _raise(exc)
