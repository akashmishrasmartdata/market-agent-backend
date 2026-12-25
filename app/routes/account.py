"""
The owner's real Upstox account and the dashboard's Demo / Real switch (app/upstox_account.py, governance.account_mode).

  GET    /v1/account/mode               (anyone signed in) which account the dashboard is on, for the header
  GET    /v1/account/state              (admin) the switch, the sign-in, what is missing, the traders' real-order gates
  POST   /v1/account/mode               (admin) {"mode": "demo" | "real", "phrase"}: Real needs the typed phrase
  PUT    /v1/account/limits             (admin) {"manual_max_order_value"}
  POST   /v1/account/upstox/connect     (admin) {"url"}: Upstox's sign-in page
  GET    /v1/account/upstox/callback    (Upstox sends the browser here) ?code&state, then back to the dashboard
  DELETE /v1/account/upstox             (admin) sign out of Upstox here
  GET    /v1/account/summary            (admin) funds, holdings, positions
  GET    /v1/account/orders | trades    (admin) today's order book / executed trades
  GET    /v1/account/history            (admin) ?start&end&segment: earlier trades
  GET    /v1/account/analysis           (admin) ?start&end&segment&filters&fresh: earlier trades matched and analysed
  POST   /v1/account/orders             (admin, Real account) a real order placed by hand (NSE / BSE shares and ETFs)
  PUT    /v1/account/orders/{id}        (admin, Real account) change a working order
  DELETE /v1/account/orders/{id}        (admin) cancel a working order (also on Demo: it only lowers risk)
  POST   /v1/account/positions/exit     (admin) close a whole position at market (also on Demo)
"""

from __future__ import annotations

import logging
import uuid
from datetime import date, timedelta
from typing import Literal, Optional
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from .. import config, trade_analysis, upstox_account
from ..security import current_principal, require_api_key
from ..sessions import Principal
from ..trading.broker import BrokerError, OrderRequest, UpstoxBroker
from ..upstox_account import Account, AccountError

logger = logging.getLogger("market_agent.account")

router = APIRouter(prefix="/v1/account", dependencies=[Depends(require_api_key)], tags=["account"])
public = APIRouter(prefix="/v1/account", tags=["account"])


async def owner(request: Request) -> Principal:
    p = await current_principal(request, request.headers.get("x-api-key"), request.headers.get("authorization"))
    if not p.is_admin:
        raise HTTPException(403, "Only the admin can see or use the real account.")
    return p


def _gov(request: Request):
    return request.app.state.trading.gov


def _fail(exc: Exception) -> HTTPException:
    msg = str(exc)
    msg = f"{msg[:1].upper()}{msg[1:]}" + ("" if msg.endswith(".") else ".")
    status = exc.status if isinstance(exc, AccountError) else (502 if isinstance(exc, BrokerError) and exc.transient else 400)
    return HTTPException(status, msg)


class ModeIn(BaseModel):
    mode: Literal["demo", "real"]
    phrase: str = ""


class LimitsIn(BaseModel):
    manual_max_order_value: float = Field(ge=1_000, le=10_000_000)


class OrderIn(BaseModel):
    symbol: str = Field(min_length=1, max_length=40)
    side: Literal["buy", "sell"]
    qty: int = Field(ge=1, le=1_000_000)
    order_type: Literal["market", "limit", "stop", "stop_limit"] = "market"
    price: Optional[float] = Field(default=None, gt=0)
    trigger: Optional[float] = Field(default=None, gt=0)
    product: Literal["I", "D"] = "D"


class ModifyIn(BaseModel):
    order_type: Literal["market", "limit", "stop", "stop_limit"] = "limit"
    qty: Optional[int] = Field(default=None, ge=1)
    price: Optional[float] = Field(default=None, gt=0)
    trigger: Optional[float] = Field(default=None, gt=0)


class ExitIn(BaseModel):
    instrument_key: str = Field(min_length=3, max_length=80)
    product: str = Field(min_length=1, max_length=5)


def _mode(request: Request) -> dict:
    g = _gov(request)
    return {"mode": g.s.account_mode, "real_on": g.real_on(), "connected": upstox_account.connected(),
            "real_orders_enabled": config.LIVE_TRADING_ENABLED, "problems": g.real_problems() if g.s.account_mode == "real" else []}


@router.get("/mode")
async def mode(request: Request) -> dict:
    await request.app.state.trading.ready()
    return _mode(request)


@router.get("/state")
async def state(request: Request, who: Principal = Depends(owner)) -> dict:
    m = request.app.state.trading
    await m.ready()
    g = m.gov
    from sqlalchemy import select

    from .. import db

    async with db.sessions()() as s:
        agents = (await s.execute(select(db.TradingAgent))).scalars().all()
    traders = []
    for a in agents:
        broker = ((a.settings or {}).get("execution") or {}).get("broker", "paper")
        st = g.live_status(a.id, broker)
        traders.append({"agent_id": a.id, "name": a.name, "status": a.status, "broker": broker, "live": st["live"],
                        "permission": st["permission"], "gates": st["gates"]})
    return {**_mode(request), "real_phrase": upstox_account.REAL_PHRASE, "real_problems": g.real_problems(),
            "session": upstox_account.session_info(), "setup_problems": upstox_account.setup_problems(),
            "redirect_uri": config.upstox_redirect_uri(), "manual_max_order_value": g.s.manual_max_order_value,
            "kill_all": g.s.kill_all, "traders": traders}


@router.post("/mode")
async def set_mode(body: ModeIn, request: Request, who: Principal = Depends(owner)) -> dict:
    m = request.app.state.trading
    await m.ready()
    try:
        await m.gov.set_account_mode(body.mode, body.phrase, actor=who.username)
    except ValueError as exc:
        raise _fail(exc) from exc
    return _mode(request)


@router.put("/limits")
async def set_limits(body: LimitsIn, request: Request, who: Principal = Depends(owner)) -> dict:
    m = request.app.state.trading
    await m.ready()
    try:
        await m.gov.set_manual_limit(body.manual_max_order_value, actor=who.username)
    except ValueError as exc:
        raise _fail(exc) from exc
    return {"manual_max_order_value": m.gov.s.manual_max_order_value}


# --- the daily sign-in -----------------------------------------------------------------------------------------------


@router.post("/upstox/connect")
async def connect(who: Principal = Depends(owner)) -> dict:
    try:
        return {"url": upstox_account.login_url(who.user_id or who.username)}
    except AccountError as exc:
        raise _fail(exc) from exc


def _back(**q: str) -> RedirectResponse:
    base = config.frontend_url()
    return RedirectResponse(f"{base}/account?{urlencode(q)}", status_code=302)


@public.get("/upstox/callback", include_in_schema=False)
async def callback(request: Request, code: str = "", state: str = "", error: str = "", error_description: str = "") -> RedirectResponse:
    if error:
        return _back(upstox="error", reason=(error_description or error)[:200])
    who = upstox_account.check_state(state)
    if not who:
        return _back(upstox="error", reason="The sign-in link had expired or was not made here. Press Connect Upstox again.")
    if not code:
        return _back(upstox="error", reason="Upstox sent no sign-in code. Press Connect Upstox again.")
    try:
        info = await upstox_account.exchange(code)
    except AccountError as exc:
        return _back(upstox="error", reason=str(exc)[:200])
    m = request.app.state.trading
    try:
        await m.ready()
        await m.gov.audit("upstox_connected", None, f"Upstox connected ({info.get('user_id') or 'account'}) until {info.get('expires_at')}", actor=who)
    except Exception:  # noqa: BLE001 - the audit never stops the sign-in
        logger.exception("could not audit the Upstox sign-in")
    return _back(upstox="connected")


@router.delete("/upstox", status_code=204, response_class=Response)
async def disconnect(request: Request, who: Principal = Depends(owner)) -> Response:
    await upstox_account.disconnect()
    trade_analysis.forget()  # the account's trades are not kept after signing out
    m = request.app.state.trading
    await m.ready()
    await m.gov.audit("upstox_disconnected", None, "Upstox signed out here" + (" (the dashboard stays on Real, but nothing reaches Upstox until you connect again)" if m.gov.s.account_mode == "real" else ""),
                      actor=who.username)
    return Response(status_code=204)


# --- reading the account -----------------------------------------------------------------------------------------------


@router.get("/summary")
async def summary(who: Principal = Depends(owner)) -> dict:
    try:
        return await Account().summary()
    except AccountError as exc:
        raise _fail(exc) from exc


@router.get("/orders")
async def orders(who: Principal = Depends(owner)) -> dict:
    try:
        return {"orders": await Account().orders()}
    except AccountError as exc:
        raise _fail(exc) from exc


@router.get("/trades")
async def trades(who: Principal = Depends(owner)) -> dict:
    try:
        return {"trades": await Account().trades()}
    except AccountError as exc:
        raise _fail(exc) from exc


@router.get("/history")
async def history(start: Optional[date] = None, end: Optional[date] = None, segment: Literal["EQ", "FO", "COM", "CD", "MF"] = "EQ",
                  who: Principal = Depends(owner)) -> dict:
    end = end or date.today()
    start = start or end - timedelta(days=30)
    if start > end:
        raise HTTPException(400, "The start date is after the end date.")
    if (end - start).days > 366:
        raise HTTPException(400, "Ask for one year at a time at most.")
    try:
        return {"trades": await Account().history(start, end, segment), "start": start.isoformat(), "end": end.isoformat(), "segment": segment}
    except AccountError as exc:
        raise _fail(exc) from exc


@router.get("/analysis")
async def analysis(start: Optional[date] = None, end: Optional[date] = None, segment: Literal["ALL", "EQ", "FO", "COM", "CD"] = "ALL",
                   underlying: str = "", kind: str = "", expiry: str = "", direction: str = "", holding: str = "", result: str = "",
                   fresh: bool = False, who: Principal = Depends(owner)) -> dict:
    """Earlier trades analysed (app/trade_analysis.py): closed trades with their P&L, by day / month / underlying / kind /
    weekday / days to expiry / holding, Upstox's P&L statement and charges. The filters narrow everything but the
    statement and the charges, which are for the whole range."""
    today = trade_analysis.today_ist()
    end = end or today
    start = start or end - timedelta(days=364)
    if start > end:
        raise HTTPException(400, "The start date is after the end date.")
    if (end - start).days > 3 * 366:
        raise HTTPException(400, "Upstox keeps the last three financial years: ask for three years at most.")
    try:
        data = await trade_analysis.load(start, end, segment, fresh)
    except AccountError as exc:
        raise _fail(exc) from exc
    return trade_analysis.build(data, trade_analysis.Filters.parse(underlying, kind, expiry, direction, holding, result), today)


# --- orders by hand ------------------------------------------------------------------------------------------------------


def _broker() -> UpstoxBroker:
    try:
        return UpstoxBroker(transport=upstox_account.TRANSPORT)
    except BrokerError as exc:
        raise _fail(exc) from exc


def _real_only(request: Request) -> None:
    g = _gov(request)
    if not config.LIVE_TRADING_ENABLED:
        raise HTTPException(400, config.PAPER_ONLY_TEXT)
    if g.s.account_mode != "real":
        raise HTTPException(409, "The dashboard is on the Demo account. Switch to the Real account to place a real order.")
    if g.s.kill_all:
        raise HTTPException(409, "The global kill switch is on: no new order may be placed until it is released (Control room).")
    if not upstox_account.connected():
        raise HTTPException(409, "Upstox is not connected: press Connect Upstox and sign in (it ends every day at 3:30 IST).")


async def _audit(request: Request, action: str, target: str, detail: str, data: dict, who: Principal) -> None:
    try:
        await _gov(request).audit(action, target, detail, data, actor=who.username)
    except Exception:  # noqa: BLE001 - an order already sent is never undone by a failed audit write
        logger.exception("could not audit %s", action)


def _result(res) -> dict:
    return {"status": res.status, "order_id": res.broker_order_id, "filled_qty": res.filled_qty, "avg_price": res.avg_price, "note": res.note}


@router.post("/orders", status_code=201)
async def place(body: OrderIn, request: Request, who: Principal = Depends(owner)) -> dict:
    m = request.app.state.trading
    await m.ready()
    _real_only(request)
    symbol = body.symbol.strip().upper()
    if not symbol.endswith((".NS", ".BO")):
        raise HTTPException(400, "Orders by hand are for NSE / BSE shares and ETFs (e.g. RELIANCE.NS). Futures and options trade through the agents.")
    if body.order_type in ("limit", "stop_limit") and not body.price:
        raise HTTPException(422, "A limit order needs its limit price.")
    if body.order_type in ("stop", "stop_limit") and not body.trigger:
        raise HTTPException(422, "A stop-loss order needs its trigger price.")
    market = request.app.state.runtime.s.market
    if not hasattr(market, "instrument"):
        raise HTTPException(503, "Upstox market data is not set up on this server, so the order's instrument cannot be found.")
    try:
        inst = await market.instrument(symbol)
    except Exception as exc:  # noqa: BLE001 - said in plain words
        raise HTTPException(502, f"Upstox's instrument list could not be read ({type(exc).__name__}). Try again.") from exc
    if inst is None:
        raise HTTPException(400, f"Upstox does not list {symbol}.")
    px = body.price if body.order_type in ("limit", "stop_limit") else body.trigger if body.order_type == "stop" else None
    if px is None:
        try:
            q = (await market.live([symbol])).get(symbol)
            px = q.price if q else None
        except Exception:  # noqa: BLE001 - no price: refused below
            px = None
    if not px:
        raise HTTPException(503, f"No live price for {symbol}, so the order's value cannot be checked. Try again in a moment.")
    value = round(body.qty * float(px), 2)
    limit = _gov(request).s.manual_max_order_value
    if value > limit:
        raise HTTPException(400, f"This order is worth about ₹{value:,.0f}, more than the most allowed for one order (₹{limit:,.0f}). "
                                 "Lower the quantity, or raise the limit on the Real account page.")
    req = OrderRequest(idem=uuid.uuid4().hex, purpose="manual", symbol=symbol, instrument_key=inst.key, side=body.side, qty=body.qty,
                       order_type=body.order_type, limit_price=body.price, trigger_price=body.trigger, product=body.product, tag="dashboard")
    data = {"symbol": symbol, "instrument_key": inst.key, "side": body.side, "qty": body.qty, "order_type": body.order_type, "price": body.price,
            "trigger": body.trigger, "product": body.product, "value": value}
    try:
        res = await _broker().place(req)
    except BrokerError as exc:
        await _audit(request, "real_order_failed", symbol, f"{body.side} {body.qty} {symbol}: {exc}", data, who)
        raise _fail(exc) from exc
    await _audit(request, "real_order", symbol, f"{body.side} {body.qty} {symbol} ({body.order_type}, ~₹{value:,.0f}) -> {res.status}",
                 {**data, **_result(res)}, who)
    return {**_result(res), "value": value}


@router.put("/orders/{order_id}")
async def modify(order_id: str, body: ModifyIn, request: Request, who: Principal = Depends(owner)) -> dict:
    m = request.app.state.trading
    await m.ready()
    _real_only(request)
    try:
        res = await _broker().modify(order_id, qty=body.qty, price=body.price, trigger=body.trigger, order_type=body.order_type)
    except BrokerError as exc:
        raise _fail(exc) from exc
    await _audit(request, "real_order_modified", order_id, f"changed order {order_id}", body.model_dump(), who)
    return _result(res)


@router.delete("/orders/{order_id}")
async def cancel(order_id: str, request: Request, who: Principal = Depends(owner)) -> dict:
    m = request.app.state.trading
    await m.ready()
    if not config.LIVE_TRADING_ENABLED:
        raise HTTPException(400, config.PAPER_ONLY_TEXT)
    try:
        res = await _broker().cancel(order_id)
    except BrokerError as exc:
        raise _fail(exc) from exc
    await _audit(request, "real_order_cancelled", order_id, f"cancelled order {order_id}", {}, who)
    return _result(res)


@router.post("/positions/exit")
async def exit_position(body: ExitIn, request: Request, who: Principal = Depends(owner)) -> dict:
    """Closes a whole open position at market. Allowed on Demo too and with the kill switch on: it only lowers risk."""
    m = request.app.state.trading
    await m.ready()
    if not config.LIVE_TRADING_ENABLED:
        raise HTTPException(400, config.PAPER_ONLY_TEXT)
    try:
        positions = await Account().positions()
    except AccountError as exc:
        raise _fail(exc) from exc
    p = next((x for x in positions if x["instrument_key"] == body.instrument_key and str(x["product"]) == body.product and x["qty"]), None)
    if p is None:
        raise HTTPException(404, "That position is not open at Upstox any more.")
    side = "sell" if p["qty"] > 0 else "buy"
    req = OrderRequest(idem=uuid.uuid4().hex, purpose="exit", symbol=str(p["symbol"] or body.instrument_key), instrument_key=body.instrument_key,
                       side=side, qty=abs(int(p["qty"])), order_type="market", product=body.product, tag="dashboard-exit")
    try:
        res = await _broker().place(req)
    except BrokerError as exc:
        raise _fail(exc) from exc
    await _audit(request, "real_exit", str(p["symbol"]), f"closed {abs(p['qty'])} {p['symbol']} ({side}) -> {res.status}", {**body.model_dump(), **_result(res)}, who)
    return _result(res)
