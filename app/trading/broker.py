"""
The trade execution engine's brokers: where an order goes once the risk engine has passed it.

PaperBroker (the default, and the only one that runs unless real trading is switched on): market orders fill against
the live order book (execution.py); limit orders fill when the market reaches their price; nothing leaves the
backend.

UpstoxBroker: real orders through Upstox's order API (V3 place / modify / cancel on api-hft.upstox.com, order
details and short-term positions on api.upstox.com/v2). It is used only when ALL of these hold: LIVE_TRADING_ENABLED=1
in Backend/.env, UPSTOX_TRADING_TOKEN set (the OAuth access token: the Analytics Token is read-only and cannot place
orders), the trader is switched to the broker in its settings, live trading is allowed for that trader on the Safety
page (governance.py, typed confirmation), and no kill switch or circuit breaker is on. Upstox also rejects order
traffic that does not come from the account's registered static IP once the exchange's algo rules are enforced
(error UDAPI1154), and limits order calls (10 a second for regular algos; HTTP 429 = UDAPI10005).

Written from Upstox's documentation; it has NOT been run against a real account (that would place real orders).
Test it with the smallest quantity first.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import httpx

from ..market.upstox import unreachable
from .execution import fill as book_fill
from .scanner import Quote

logger = logging.getLogger("trading.broker")

HFT = "https://api-hft.upstox.com"
API = "https://api.upstox.com"
# Upstox order statuses -> ours (appendix "order status"); anything else = still working.
DONE = {"complete": "filled", "rejected": "rejected", "cancelled": "cancelled", "cancelled after market order": "cancelled", "not cancelled": "open"}
PLAIN = {
    "UDAPI1154": "Upstox refused the order: it did not come from the account's registered static IP (set it in the Upstox developer app)",
    "UDAPI100049": "Upstox has restricted order APIs for this account (Upstox says to use 'Uplink Business')",
    "UDAPI10005": "too many order calls: Upstox's rate limit was hit",
    "UDAPI100074": "Upstox's order API is closed now (it is open 5:30 to 24:00 IST)",
}


class BrokerError(Exception):
    def __init__(self, message: str, transient: bool = False, code: Optional[str] = None) -> None:
        super().__init__(message)
        self.transient = transient
        self.code = code


@dataclass
class OrderRequest:
    idem: str
    purpose: str  # entry | exit | partial | stop
    symbol: str
    instrument_key: str
    side: str  # buy | sell
    qty: int
    order_type: str = "market"  # market | limit | stop
    limit_price: Optional[float] = None
    trigger_price: Optional[float] = None
    lot: int = 1
    product: str = "I"  # I intraday, D delivery (swing)
    tag: str = ""


@dataclass
class OrderResult:
    status: str  # filled | partial | open | rejected | failed | cancelled
    filled_qty: int = 0
    avg_price: Optional[float] = None
    broker_order_id: Optional[str] = None
    note: str = ""
    levels: int = 0
    history: List[dict] = field(default_factory=list)


class PaperBroker:
    name = "paper"
    live = False

    def __init__(self, slippage_bps: float = 2.0) -> None:
        self.slippage_bps = slippage_bps

    async def place(self, req: OrderRequest, quote: Optional[Quote], must_complete: bool = False) -> OrderResult:
        if quote is None:
            return OrderResult("rejected", note="no live price for the order")
        if req.order_type == "limit":
            return self.try_limit(req, quote) or OrderResult("open", note=f"resting: limit {req.limit_price:,.2f}")
        f = book_fill(req.side, req.qty, quote, self.slippage_bps, req.lot, must_complete=must_complete)
        if f is None:
            return OrderResult("rejected", note="the order book held less than a fifth of the order")
        return OrderResult("filled" if f.qty >= req.qty else "partial", f.qty, f.price, note=f.note, levels=f.levels)

    def try_limit(self, req: OrderRequest, quote: Quote) -> Optional[OrderResult]:
        """A resting limit order fills once the other side of the book reaches its price (at the limit or better)."""
        lim = float(req.limit_price or 0)
        if req.side == "buy":
            px = quote.ask or quote.ltp
            if px and px <= lim:
                return OrderResult("filled", req.qty, round(min(px, lim), 4), note="limit reached")
        else:
            px = quote.bid or quote.ltp
            if px and px >= lim:
                return OrderResult("filled", req.qty, round(max(px, lim), 4), note="limit reached")
        return None

    async def modify(self, broker_order_id: str, **changes) -> OrderResult:
        return OrderResult("open", broker_order_id=broker_order_id, note="modified")

    async def cancel(self, broker_order_id: str) -> OrderResult:
        return OrderResult("cancelled", broker_order_id=broker_order_id)

    async def positions(self) -> Optional[List[dict]]:
        return None  # paper: the engine's own book is the truth

    def describe(self) -> dict:
        return {"broker": "paper", "live": False, "note": "orders fill against the live order book; nothing reaches a broker"}


class UpstoxBroker:
    """Real orders. See the module's notes: every gate must be open before the engine creates one of these."""

    name = "upstox"
    live = True

    def __init__(self, token: str, transport: Optional[httpx.AsyncBaseTransport] = None, retries: int = 2) -> None:
        if not token:
            raise BrokerError("no UPSTOX_TRADING_TOKEN in Backend/.env (the OAuth access token; the Analytics Token cannot place orders)")
        self._token = token
        self._transport = transport
        self.retries = retries

    def _client(self, base: str) -> httpx.AsyncClient:
        headers = {"Authorization": f"Bearer {self._token}", "Accept": "application/json", "Content-Type": "application/json"}
        return httpx.AsyncClient(base_url=base, headers=headers, timeout=10.0, transport=self._transport)

    async def _call(self, base: str, method: str, path: str, *, json: Optional[dict] = None, params: Optional[dict] = None) -> dict:
        last: Optional[BrokerError] = None
        for attempt in range(self.retries + 1):
            try:
                async with self._client(base) as c:
                    r = await c.request(method, path, json=json, params=params)
            except httpx.HTTPError as exc:
                last = BrokerError(unreachable(exc), transient=True)
            else:
                if r.status_code < 400:
                    return r.json()
                code, msg = None, r.text[:300]
                try:
                    errs = r.json().get("errors") or []
                    if errs:
                        code = errs[0].get("errorCode") or errs[0].get("error_code")
                        msg = errs[0].get("message") or msg
                except ValueError:
                    pass
                plain = PLAIN.get(code or "", f"Upstox {r.status_code}: {msg}")
                last = BrokerError(plain, transient=r.status_code in (429, 500, 502, 503, 504), code=code)
                if not last.transient:
                    raise last
            if attempt < self.retries:
                await asyncio.sleep(0.5 * (attempt + 1))
        raise last or BrokerError("Upstox did not answer")

    @staticmethod
    def _type(req: OrderRequest) -> str:
        return {"market": "MARKET", "limit": "LIMIT", "stop": "SL-M", "stop_limit": "SL"}[req.order_type]

    async def place(self, req: OrderRequest, quote: Optional[Quote] = None, must_complete: bool = False) -> OrderResult:
        body = {
            "quantity": int(req.qty), "product": req.product, "validity": "DAY", "price": float(req.limit_price or 0),
            "tag": (req.tag or req.idem)[:40], "instrument_token": req.instrument_key, "order_type": self._type(req),
            "transaction_type": req.side.upper(), "disclosed_quantity": 0, "trigger_price": float(req.trigger_price or 0),
            "is_amo": False, "slice": True,
        }
        d = await self._call(HFT, "POST", "/v3/order/place", json=body)
        ids = (d.get("data") or {}).get("order_ids") or []
        if not ids:
            return OrderResult("failed", note="Upstox accepted the call but returned no order id")
        res = OrderResult("open", broker_order_id=ids[0], note=f"sent to Upstox ({len(ids)} order(s))")
        if req.order_type == "market":
            return await self.wait(ids[0])
        return res

    async def status(self, order_id: str) -> OrderResult:
        d = await self._call(API, "GET", "/v2/order/details", params={"order_id": order_id})
        o = d.get("data") or {}
        raw = str(o.get("status") or "").lower()
        st = DONE.get(raw, "open")
        filled = int(o.get("filled_quantity") or 0)
        if st == "open" and filled:
            st = "partial"
        return OrderResult(st, filled, float(o["average_price"]) if o.get("average_price") else None, order_id, o.get("status_message") or raw)

    async def wait(self, order_id: str, seconds: float = 5.0) -> OrderResult:
        """A market order's outcome: polled for a few seconds (complete, rejected, or still open = reported as such)."""
        res = OrderResult("open", broker_order_id=order_id)
        loop = asyncio.get_running_loop()
        end = loop.time() + seconds
        while loop.time() < end:
            res = await self.status(order_id)
            if res.status in ("filled", "rejected", "cancelled"):
                return res
            await asyncio.sleep(0.4)
        return res

    async def modify(self, broker_order_id: str, qty: Optional[int] = None, price: Optional[float] = None, trigger: Optional[float] = None,
                     order_type: str = "stop") -> OrderResult:
        body: Dict[str, object] = {"order_id": broker_order_id, "validity": "DAY", "price": float(price or 0),
                                   "order_type": {"market": "MARKET", "limit": "LIMIT", "stop": "SL-M", "stop_limit": "SL"}[order_type],
                                   "trigger_price": float(trigger or 0)}
        if qty:
            body["quantity"] = int(qty)
        await self._call(HFT, "PUT", "/v3/order/modify", json=body)
        return OrderResult("open", broker_order_id=broker_order_id, note="modified at Upstox")

    async def cancel(self, broker_order_id: str) -> OrderResult:
        await self._call(HFT, "DELETE", "/v3/order/cancel", params={"order_id": broker_order_id})
        return OrderResult("cancelled", broker_order_id=broker_order_id)

    async def positions(self) -> Optional[List[dict]]:
        d = await self._call(API, "GET", "/v2/portfolio/short-term-positions")
        return [{"instrument_key": p.get("instrument_token"), "qty": int(p.get("quantity") or 0), "avg": p.get("average_price"), "pnl": p.get("pnl")}
                for p in (d.get("data") or [])]

    def describe(self) -> dict:
        return {"broker": "upstox", "live": True, "note": "REAL orders through Upstox"}
