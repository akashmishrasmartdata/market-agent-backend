"""
Upstox's market data feed (WebSocket, V3): every trade of the instruments the dashboards are showing, pushed the moment
it happens, instead of asking every 15 seconds. The Analytics Token is enough (GET /v3/feed/market-data-feed/authorize
gives a one-time wss:// address).

One connection serves the whole backend: each dashboard (GET /v1/market/stream, Server-Sent Events) adds its symbols,
the feed subscribes to them in "ltpc" mode (last price, its time, previous close; up to 5000 instruments) and hands each
trade to the dashboards watching that symbol. Trades also refresh UpstoxMarketData's live prices, so /quotes stays as
fresh. The connection reconnects by itself (1 s doubling to 30 s) and closes after 5 minutes with nobody watching.

The live traders use the same connection (TradeWatch, app/trading/views.LiveView): their instruments are subscribed in
"full" mode (also the 5-level order book, the day's open / high / low, volume and average price; Upstox allows 2000),
so a trader reads its quotes from the feed instead of asking Upstox every few seconds. Its "hot" instruments (open
positions and resting orders) wake it on every trade, and the highest and lowest trade since it last looked are kept,
so a stop or target touched between two looks is not missed. Keys a trader no longer wants go back to "ltpc" when a
dashboard still shows them, else they are unsubscribed.

A full-mode message also carries the instrument's last finished 1-minute candle ("I1"), from the moment the minute ends
(Upstox's REST candles have it 20-25 s later; on 16 Dec the two were the same to the paisa). Each connection keeps
those minutes per instrument (minutes, first_minute): from its first message on none is missed, so a trader builds its
newest bars from them and asks REST only for the older part (app/trading/views.LiveView.bars).

Messages are protobuf (MarketDataFeedV3.proto in Upstox's SDKs). Only the price fields are read, with the small wire
decoder below, so no generated code or protobuf package is needed:
  FeedResponse { Type type = 1; map<string, Feed> feeds = 2; int64 currentTs = 3; ... }
  Feed { oneof { LTPC ltpc = 1; FullFeed fullFeed = 2; ... } }
  FullFeed { oneof { MarketFullFeed marketFF = 1; IndexFullFeed indexFF = 2; } }   (both have LTPC ltpc = 1)
  LTPC { double ltp = 1; int64 ltt = 2; int64 ltq = 3; double cp = 4; }   (ltt: epoch milliseconds)
  MarketFullFeed { LTPC ltpc = 1; MarketLevel marketLevel = 2; MarketOHLC marketOHLC = 4; double atp = 5; int64 vtt = 6;
                   double oi = 7; ... }   IndexFullFeed { LTPC ltpc = 1; MarketOHLC marketOHLC = 2; }
  MarketLevel { repeated Quote bidAskQuote = 1; }   Quote { int64 bidQ = 1; double bidP = 2; int64 askQ = 3; double askP = 4; }
  MarketOHLC { repeated OHLC ohlc = 1; }   OHLC { string interval = 1; double open = 2, high = 3, low = 4, close = 5; int64 vol = 6;
                                                     int64 ts = 7; }   ("1d" the day, "I1" the last finished minute; ts epoch ms)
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
FULL_MODE = "full"  # the traders' instruments: price, 5-level order book, day OHLC, volume, average price
FULL_LIMIT = 1500  # Upstox allows 2000 instruments in full mode; a trader's open positions and resting orders come first
KEYS_PER_MESSAGE = 1000
MINUTES_KEEP = 400  # finished minutes kept per trader instrument (a session is 375)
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


def _double(v: bytes) -> float:
    return struct.unpack("<d", v)[0]


def _levels(buf: bytes) -> Tuple[List[tuple], List[tuple]]:
    """MarketLevel -> (bids, asks), each [(price, quantity)] best first, empty levels left out."""
    bids, asks = [], []
    for f, w, v in wire_fields(buf):
        if f != 1 or w != 2:
            continue
        q: dict = {}
        for f2, w2, v2 in wire_fields(v):
            if w2 == 0 and f2 in (1, 3):
                q["bq" if f2 == 1 else "aq"] = v2
            elif w2 == 1 and f2 in (2, 4):
                q["bp" if f2 == 2 else "ap"] = _double(v2)
        if q.get("bp") and q.get("bq"):
            bids.append((q["bp"], float(q["bq"])))
        if q.get("ap") and q.get("aq"):
            asks.append((q["ap"], float(q["aq"])))
    return bids, asks


def _candles(buf: bytes) -> Dict[str, dict]:
    """MarketOHLC -> {interval: {open, high, low, close, vol, ts}}: "1d" the day so far, "I1" the last finished minute."""
    out: Dict[str, dict] = {}
    for f, w, v in wire_fields(buf):
        if f != 1 or w != 2:
            continue
        c: dict = {}
        for f2, w2, v2 in wire_fields(v):
            if f2 == 1 and w2 == 2:
                c["interval"] = v2.decode("utf-8", "replace")
            elif 2 <= f2 <= 5 and w2 == 1:
                c[("open", "high", "low", "close")[f2 - 2]] = _double(v2)
            elif f2 == 6 and w2 == 0:
                c["vol"] = v2
            elif f2 == 7 and w2 == 0:
                c["ts"] = v2
        name = c.pop("interval", None)
        if name:
            out[name] = c
    return out


def _day_ohlc(buf: bytes) -> Optional[dict]:
    """MarketOHLC -> the day's candle ({open, high, low, close, vol}), from its "1d" entry."""
    day = _candles(buf).get("1d")
    if day is not None:
        day.pop("ts", None)
    return day


def _minute(c: Optional[dict]) -> Optional[list]:
    """The "I1" candle -> a 1-minute bar [start (epoch s), open, high, low, close, volume] like Upstox's REST candles."""
    if not c or not c.get("ts") or not c.get("close"):
        return None
    close = c["close"]
    return [int(c["ts"]) // 1000, c.get("open") or close, c.get("high") or close, c.get("low") or close, close, float(c.get("vol") or 0)]


def _full(buf: bytes, index: bool) -> dict:
    """MarketFullFeed (index=False) or IndexFullFeed -> {ltp, ltt, cp, bids, asks, day, minute, atp, vtt, oi, full: True}
    (minute: the last finished 1-minute bar)."""
    out: dict = {"full": True, "bids": [], "asks": []}
    for f, w, v in wire_fields(buf):
        if f == 1 and w == 2:
            out.update(_ltpc(v))
        elif w == 2 and ((index and f == 2) or (not index and f == 4)):
            cs = _candles(v)
            day = cs.get("1d")
            if day:
                day.pop("ts", None)
                out["day"] = day
            m = _minute(cs.get("I1"))
            if m:
                out["minute"] = m
        elif not index and f == 2 and w == 2:
            out["bids"], out["asks"] = _levels(v)
        elif not index and w == 1 and f in (5, 7):
            out["atp" if f == 5 else "oi"] = _double(v)
        elif not index and f == 6 and w == 0:
            out["vtt"] = v
    return out


def _feed(buf: bytes) -> Optional[dict]:
    for f, w, v in wire_fields(buf):
        if f == 1 and w == 2:  # ltpc mode
            return _ltpc(v)
        if f == 2 and w == 2:  # full mode: FullFeed -> marketFF (1) / indexFF (2)
            for f2, w2, inner in wire_fields(v):
                if w2 == 2 and f2 in (1, 2):
                    return _full(inner, index=f2 == 2)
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


class TradeWatch:
    """One live trader's instruments (by Upstox key). Hot ones (its open positions and resting orders) wake it on every
    trade and keep the highest and lowest trade since it last looked (take_ranges); the others only keep their newest
    quote fresh (UpstoxFeed.ticks)."""

    def __init__(self) -> None:
        self.keys: Set[str] = set()
        self.hot: Set[str] = set()
        self.event = asyncio.Event()
        self._ranges: Dict[str, List[float]] = {}

    def tick(self, key: str, price: float) -> None:
        if key not in self.hot or price <= 0:
            return
        r = self._ranges.get(key)
        if r is None:
            self._ranges[key] = [price, price]
        else:
            r[0], r[1] = max(r[0], price), min(r[1], price)
        self.event.set()

    def take_ranges(self, keys: List[str]) -> Dict[str, Tuple[float, float, None]]:
        """{key: (highest, lowest, None)} of the trades since the last take, for these keys (then forgotten)."""
        out = {}
        for k in keys:
            r = self._ranges.pop(k, None)
            if r is not None:
                out[k] = (r[0], r[1], None)
        return out

    def set(self, keys: Set[str], hot: Set[str]) -> None:
        for k in (self.hot ^ hot):  # newly hot: no trades from before; no longer hot: nothing kept
            self._ranges.pop(k, None)
        self.keys, self.hot = set(keys) | set(hot), set(hot)


class UpstoxFeed:
    def __init__(self, market: UpstoxMarketData, connect: Optional[Callable[..., Any]] = None) -> None:
        self.market = market
        self._connect = connect
        self.instruments: Dict[str, Dict[str, Instrument]] = {}  # instrument key -> {symbol: instrument}
        self.keys: Set[str] = set()  # the dashboards' keys, subscribed in ltpc mode unless a trader has them in full mode
        self.listeners: Set[Listener] = set()
        self.traders: Set[TradeWatch] = set()
        self.full_keys: Set[str] = set()  # the traders' keys, subscribed in full mode
        self.ticks: Dict[str, Tuple[float, dict]] = {}  # full-mode key -> (received at, its newest full message)
        # Full-mode key -> {minute start: [t, o, h, l, c, v]}: the finished minutes this connection sent, and the first one
        # it sent (from there on none is missed: every message after a minute ends carries it).
        self.minutes: Dict[str, Dict[int, list]] = {}
        self.first_minute: Dict[str, int] = {}
        self._ws: Any = None
        self._task: Optional[asyncio.Task] = None
        self.connected = False
        self.error: Optional[str] = None
        self.last_message: Optional[float] = None

    def describe(self) -> dict:
        return {
            "connected": self.connected,
            "dashboards": len(self.listeners),
            "instruments": len(self.keys | self.full_keys),
            "traders": len(self.traders),
            "trader_instruments": len(self.full_keys),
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
        elif new - self.full_keys and self.connected and self._ws is not None:
            try:
                await self._subscribe(self._ws, new - self.full_keys)  # a trader's full-mode key already has the price
            except Exception as exc:  # noqa: BLE001 - the reconnect subscribes everything again
                logger.warning("Upstox feed subscribe failed: %s", exc)
        return listener

    def unwatch(self, listener: Listener) -> None:
        self.listeners.discard(listener)

    # --- the live traders ---------------------------------------------------------------------------------------------

    def trade_watch(self) -> TradeWatch:
        w = TradeWatch()
        self.traders.add(w)
        return w

    async def trade_keys(self, w: TradeWatch, keys: Set[str], hot: Set[str]) -> None:
        """A trader's instruments now: subscribes what is new in full mode and lets go of what nobody wants."""
        if w.keys == set(keys) | set(hot) and w.hot == set(hot) and w in self.traders:
            return
        w.set(keys, hot)
        self.traders.add(w)
        await self._sync_full()

    async def trade_unwatch(self, w: TradeWatch) -> None:
        self.traders.discard(w)
        w.set(set(), set())
        await self._sync_full()

    async def _sync_full(self) -> None:
        hot = set().union(*(w.hot for w in self.traders))
        want = set().union(*(w.keys for w in self.traders))
        if len(want) > FULL_LIMIT:
            want = hot | set(sorted(want - hot)[: max(0, FULL_LIMIT - len(hot))])
        add, drop = want - self.full_keys, self.full_keys - want
        self.full_keys = want
        for k in drop:
            self.ticks.pop(k, None)
            self.minutes.pop(k, None)
            self.first_minute.pop(k, None)
        if want and (self._task is None or self._task.done()):
            self._task = asyncio.create_task(self._run())  # the new connection subscribes everything
            return
        ws = self._ws
        if not (add or drop) or not self.connected or ws is None:
            return
        try:
            if add - self.keys:
                await self._send(ws, "sub", add - self.keys, FULL_MODE)
            if add & self.keys:
                await self._send(ws, "change_mode", add & self.keys, FULL_MODE)
            if drop & self.keys:
                await self._send(ws, "change_mode", drop & self.keys, MODE)  # a dashboard still shows it
            if drop - self.keys:
                await self._send(ws, "unsub", drop - self.keys)
        except Exception as exc:  # noqa: BLE001 - the reconnect subscribes everything again
            logger.warning("Upstox feed subscription change failed: %s", exc)

    def trade_quote(self, key: str) -> Optional[Tuple[float, dict]]:
        """(received at, the newest full-mode message) of a trader's instrument, while the feed is connected."""
        return self.ticks.get(key) if self.connected else None

    def trade_minutes(self, key: str) -> Optional[Tuple[int, Dict[int, list]]]:
        """(the first finished minute this connection sent, {minute start: bar}) of a trader's instrument, while the
        feed is connected; None before its first full message."""
        if not self.connected or key not in self.first_minute:
            return None
        return self.first_minute[key], self.minutes.get(key, {})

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
                self.minutes.clear()  # a new connection starts its minutes again (a gap is not filled from here)
                self.first_minute.clear()
            if not self.listeners and not self.full_keys:
                return  # nobody watching: the next dashboard or trader starts it again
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
            await self._subscribe(ws, self.keys - self.full_keys)
            if self.full_keys:
                await self._send(ws, "sub", set(self.full_keys), FULL_MODE)
            idle_since: Optional[float] = None
            while True:
                try:
                    msg = await asyncio.wait_for(ws.recv(), QUIET_SECONDS)
                except asyncio.TimeoutError:
                    msg = None
                if isinstance(msg, (bytes, bytearray)):
                    self.last_message = time.time()
                    self._handle(bytes(msg))
                if self.listeners or self.full_keys:
                    idle_since = None
                elif idle_since is None:
                    idle_since = time.monotonic()
                elif time.monotonic() - idle_since > IDLE_SECONDS:
                    logger.info("Upstox feed closed: nobody watching")
                    return

    async def _subscribe(self, ws: Any, keys: Set[str]) -> None:
        await self._send(ws, "sub", keys, MODE)

    async def _send(self, ws: Any, method: str, keys: Set[str], mode: Optional[str] = None) -> None:
        """sub / change_mode (with a mode) or unsub, KEYS_PER_MESSAGE keys a message."""
        ordered = sorted(keys)
        for n in range(0, len(ordered), KEYS_PER_MESSAGE):
            data: dict = {"instrumentKeys": ordered[n : n + KEYS_PER_MESSAGE]}
            if mode:
                data["mode"] = mode
            msg = {"guid": uuid.uuid4().hex, "method": method, "data": data}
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
            if tick.get("full") and key in self.full_keys:
                old_tick = self.ticks.get(key)
                if old_tick is not None:  # a message without these keeps the ones before (the order book never carries over)
                    for k in ("cp", "day", "atp", "vtt", "oi"):
                        if k not in tick and k in old_tick[1]:
                            tick[k] = old_tick[1][k]
                self.ticks[key] = (stamp, tick)
                m = tick.get("minute")
                if m:
                    book = self.minutes.setdefault(key, {})
                    book[m[0]] = m
                    self.first_minute.setdefault(key, m[0])
                    if len(book) > MINUTES_KEEP:
                        for t in sorted(book)[: len(book) - MINUTES_KEEP]:
                            del book[t]
            price = float(tick.get("ltp") or 0)
            if price > 0:
                for w in self.traders:
                    if key in w.keys:
                        w.tick(key, price)
            for symbol, inst in self.instruments.get(key, {}).items():
                old = self.market._live.get(symbol)
                q = tick_quote(symbol, inst, tick, now, old[1] if old else None)
                if q is None:
                    continue
                self.market._live[symbol] = (stamp, q)
                for listener in self.listeners:
                    if symbol in listener.symbols:
                        listener.push(q)
