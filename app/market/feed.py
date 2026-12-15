"""
Upstox's market data feed (WebSocket, V3): every trade of the instruments the dashboards are showing, pushed the moment
it happens, instead of asking every 15 seconds. The Analytics Token is enough (GET /v3/feed/market-data-feed/authorize
gives a one-time wss:// address).

One connection serves the whole backend: each dashboard (GET /v1/market/stream, Server-Sent Events) adds its symbols,
the feed subscribes to them in "ltpc" mode (last price, its time, previous close; up to 5000 instruments) and hands each
trade to the dashboards watching that symbol. Trades also refresh UpstoxMarketData's live prices, so /quotes stays as
fresh. The connection reconnects by itself (1 s doubling to 30 s) and closes after 5 minutes with nobody watching.

Messages are protobuf (MarketDataFeedV3.proto in Upstox's SDKs). Only the price fields are read, with the small wire
decoder below, so no generated code or protobuf package is needed:
  FeedResponse { Type type = 1; map<string, Feed> feeds = 2; int64 currentTs = 3; ... }
  Feed { oneof { LTPC ltpc = 1; FullFeed fullFeed = 2; ... } }
  FullFeed { oneof { MarketFullFeed marketFF = 1; IndexFullFeed indexFF = 2; } }   (both have LTPC ltpc = 1)
  LTPC { double ltp = 1; int64 ltt = 2; int64 ltq = 3; double cp = 4; }   (ltt: epoch milliseconds)
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .data import LiveQuote, MarketDataError
from .upstox import Instrument, UpstoxError, UpstoxMarketData, live_from

logger = logging.getLogger("market.feed")

AUTHORIZE = "/v3/feed/market-data-feed/authorize"
MODE = "ltpc"
KEYS_PER_MESSAGE = 1000
IDLE_SECONDS = 300  # close the connection this long after the last dashboard left
QUIET_SECONDS = 30  # no message for this long is normal at night; the connection's pings tell a dead one


# --- protobuf wire format ----------------------------------------------------------------------------------------------


def _varint(buf: bytes, i: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        if i >= len(buf) or shift > 63:
            raise ValueError("truncated varint")
        b = buf[i]
        i += 1
        value |= (b & 0x7F) << shift
        if not b & 0x80:
            return value, i
        shift += 7


def wire_fields(buf: bytes) -> List[Tuple[int, int, Any]]:
    """A protobuf message -> [(field number, wire type, value)]: an int for varints, bytes otherwise."""
    out, i = [], 0
    while i < len(buf):
        tag, i = _varint(buf, i)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = buf[i : i + 8], i + 8
        elif wire == 2:
            n, i = _varint(buf, i)
            value, i = buf[i : i + n], i + n
        elif wire == 5:
            value, i = buf[i : i + 4], i + 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        if i > len(buf):
            raise ValueError("truncated message")
        out.append((field, wire, value))
    return out


def _ltpc(buf: bytes) -> dict:
    out: dict = {}
    for f, w, v in wire_fields(buf):
        if f == 1 and w == 1:
            out["ltp"] = struct.unpack("<d", v)[0]
        elif f == 2 and w == 0:
            out["ltt"] = v
        elif f == 4 and w == 1:
            out["cp"] = struct.unpack("<d", v)[0]
    return out


def _feed(buf: bytes) -> Optional[dict]:
    for f, w, v in wire_fields(buf):
        if f == 1 and w == 2:  # ltpc mode
            return _ltpc(v)
        if f == 2 and w == 2:  # full mode: FullFeed -> marketFF / indexFF -> ltpc
            for _, w2, inner in wire_fields(v):
                if w2 == 2:
                    for f3, w3, ltpc in wire_fields(inner):
                        if f3 == 1 and w3 == 2:
                            return _ltpc(ltpc)
    return None


def decode_feed(buf: bytes) -> Tuple[int, Dict[str, dict]]:
    """A FeedResponse -> (type: 0 first prices, 1 live, 2 market status; {instrument key: {ltp, ltt, cp}})."""
    kind, feeds = 0, {}
    for f, w, v in wire_fields(buf):
        if f == 1 and w == 0:
            kind = v
        elif f == 2 and w == 2:  # a map entry: key = 1, value = 2
            key, value = None, None
            for f2, w2, v2 in wire_fields(v):
                if f2 == 1 and w2 == 2:
                    key = v2.decode("utf-8", "replace")
                elif f2 == 2 and w2 == 2:
                    value = _feed(v2)
            if key and value:
                feeds[key] = value
    return kind, feeds


def tick_quote(symbol: str, inst: Instrument, tick: dict, now: datetime, previous: Optional[LiveQuote] = None) -> Optional[LiveQuote]:
    """One trade -> LiveQuote. The previous close comes with it (cp); if not, the last known one is kept."""
    price = float(tick.get("ltp") or 0)
    prev = float(tick.get("cp") or 0) or (previous.previous_close if previous else 0.0)
    if price <= 0 or prev <= 0:
        return None
    return live_from({"last_price": price, "cp": prev, "last_trade_time": tick.get("ltt") or 0}, symbol, inst, now)


# --- the feed -----------------------------------------------------------------------------------------------------------


class Listener:
    """One dashboard's symbols and the newest trade of each not yet sent (a slow browser gets the latest, not a queue)."""

    def __init__(self) -> None:
        self.symbols: Set[str] = set()
        self.latest: Dict[str, LiveQuote] = {}
        self.event = asyncio.Event()

    def push(self, q: LiveQuote) -> None:
        self.latest[q.symbol] = q
        self.event.set()

    def take(self) -> List[LiveQuote]:
        out = list(self.latest.values())
        self.latest.clear()
        self.event.clear()
        return out


class UpstoxFeed:
    def __init__(self, market: UpstoxMarketData, connect: Optional[Callable[..., Any]] = None) -> None:
        self.market = market
        self._connect = connect
        self.instruments: Dict[str, Dict[str, Instrument]] = {}  # instrument key -> {symbol: instrument}
        self.keys: Set[str] = set()  # subscribed (or to subscribe on connect)
        self.listeners: Set[Listener] = set()
        self._ws: Any = None
        self._task: Optional[asyncio.Task] = None
        self.connected = False
        self.error: Optional[str] = None
        self.last_message: Optional[float] = None

    def describe(self) -> dict:
        return {
            "connected": self.connected,
            "dashboards": len(self.listeners),
            "instruments": len(self.keys),
            "last_message": datetime.fromtimestamp(self.last_message, timezone.utc).isoformat() if self.last_message else None,
            "error": self.error,
        }

    async def watch(self, wanted: List[str]) -> Listener:
        """A dashboard starts watching these symbols (Indian ones Upstox carries; the rest are left out)."""
        listener = Listener()
        new: Set[str] = set()
        for s in wanted:
            try:
                inst = await self.market._resolve(s)
            except MarketDataError:
                continue
            if inst is None:
                continue
            listener.symbols.add(s)
            self.instruments.setdefault(inst.key, {})[s] = inst
            if inst.key not in self.keys:
                self.keys.add(inst.key)
                new.add(inst.key)
            hit = self.market._live.get(s)
            if hit:
                listener.push(hit[1])  # what is already known goes out at once
        self.listeners.add(listener)
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())
        elif new and self.connected and self._ws is not None:
            try:
                await self._subscribe(self._ws, new)
            except Exception as exc:  # noqa: BLE001 - the reconnect subscribes everything again
                logger.warning("Upstox feed subscribe failed: %s", exc)
        return listener

    def unwatch(self, listener: Listener) -> None:
        self.listeners.discard(listener)

    async def close(self) -> None:
        self.listeners.clear()
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self) -> None:
        delay = 1.0
        while True:
            try:
                await self._session()
                delay = 1.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - said in /health and the stream's status; then retried
                self.error = f"live feed: {exc}" if isinstance(exc, UpstoxError) else f"live feed lost ({type(exc).__name__}: {str(exc)[:120]})"
                logger.warning("Upstox feed: %s", self.error)
            finally:
                self.connected, self._ws = False, None
            if not self.listeners:
                return  # nobody watching: the next dashboard starts it again
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)

    async def _session(self) -> None:
        data = await self.market._get(AUTHORIZE)
        uri = data.get("authorized_redirect_uri") or data.get("authorizedRedirectUri")
        if not uri:
            raise UpstoxError("Upstox gave no feed address")
        connect = self._connect
        if connect is None:
            import websockets

            connect = websockets.connect
        async with connect(uri, max_size=None, ping_interval=20, ping_timeout=20, open_timeout=15) as ws:
            self._ws, self.connected, self.error = ws, True, None
            logger.info("Upstox feed connected (%d instruments)", len(self.keys))
            await self._subscribe(ws, set(self.keys))
            idle_since: Optional[float] = None
            while True:
                try:
                    msg = await asyncio.wait_for(ws.recv(), QUIET_SECONDS)
                except asyncio.TimeoutError:
                    msg = None
                if isinstance(msg, (bytes, bytearray)):
                    self.last_message = time.time()
                    self._handle(bytes(msg))
                if self.listeners:
                    idle_since = None
                elif idle_since is None:
                    idle_since = time.monotonic()
                elif time.monotonic() - idle_since > IDLE_SECONDS:
                    logger.info("Upstox feed closed: nobody watching")
                    return

    async def _subscribe(self, ws: Any, keys: Set[str]) -> None:
        ordered = sorted(keys)
        for n in range(0, len(ordered), KEYS_PER_MESSAGE):
            msg = {"guid": uuid.uuid4().hex, "method": "sub", "data": {"mode": MODE, "instrumentKeys": ordered[n : n + KEYS_PER_MESSAGE]}}
            await ws.send(json.dumps(msg).encode())  # Upstox wants binary frames

    def _handle(self, msg: bytes) -> None:
        try:
            _, feeds = decode_feed(msg)
        except (ValueError, struct.error, UnicodeDecodeError) as exc:
            logger.debug("Upstox feed message not read: %s", exc)
            return
        now = datetime.now(timezone.utc)
        stamp = time.time()
        for key, tick in feeds.items():
            for symbol, inst in self.instruments.get(key, {}).items():
                old = self.market._live.get(symbol)
                q = tick_quote(symbol, inst, tick, now, old[1] if old else None)
                if q is None:
                    continue
                self.market._live[symbol] = (stamp, q)
                for listener in self.listeners:
                    if symbol in listener.symbols:
                        listener.push(q)
