"""Upstox's live feed: the protobuf messages, trades into live prices, and one connection shared by the dashboards."""

from __future__ import annotations

import asyncio
import json
import struct
import time
from datetime import datetime, timezone

from app.market.data import LiveQuote
from app.market.feed import UpstoxFeed, decode_feed, tick_quote
from app.market.upstox import Instrument

from .test_upstox import market

# A real message from Upstox's feed (14 Dec 2026, 14:50 IST): a live trade of the Nifty 50.
REAL = b"\x08\x01\x121\n\x12NSE_INDEX|Nifty 50\x12\x1b\n\x19\tffff\xe6?\xd9@\x10\xf0\xc4\xea\x9e\xa74!3333sP\xd9@\x18\xc0\xc7\xea\x9e\xa74"


def _varint(n: int) -> bytes:
    out = b""
    while True:
        b, n = n & 0x7F, n >> 7
        out += bytes([b | (0x80 if n else 0)])
        if not n:
            return out


def _field(no: int, value) -> bytes:
    if isinstance(value, float):
        return _varint(no << 3 | 1) + struct.pack("<d", value)
    if isinstance(value, int):
        return _varint(no << 3) + _varint(value)
    data = value.encode() if isinstance(value, str) else value
    return _varint(no << 3 | 2) + _varint(len(data)) + data


def ltpc(price: float, ltt: int, cp: float = 0.0) -> bytes:
    return _field(1, price) + _field(2, ltt) + _field(3, 5) + (_field(4, cp) if cp else b"")


def response(feeds: dict, kind: int = 1, full: bool = False) -> bytes:
    out = _field(1, kind) if kind else b""
    for key, body in feeds.items():
        feed = _field(2, _field(1, _field(1, body))) if full else _field(1, body)  # full: FullFeed.marketFF.ltpc
        out += _field(2, _field(1, key) + _field(2, feed))
    return out + _field(3, int(time.time() * 1000))


def test_decodes_upstox_messages():
    kind, feeds = decode_feed(REAL)
    assert kind == 1 and feeds == {"NSE_INDEX|Nifty 50": {"ltp": 25855.6, "ltt": 1797240038000, "cp": 25921.8}}
    kind, feeds = decode_feed(response({"MCX_FO|2": ltpc(126600.0, 1797240038000, 127688.0)}, kind=0, full=True))
    assert kind == 0 and feeds["MCX_FO|2"]["ltp"] == 126600.0 and feeds["MCX_FO|2"]["cp"] == 127688.0
    assert decode_feed(_field(1, 2))[1] == {}  # market status only


def test_a_trade_becomes_a_live_price():
    inst = Instrument("NSE_INDEX|Nifty 50", "NSE", "Nifty 50", "")
    now = datetime.fromtimestamp(1797240040, timezone.utc)  # 14:50:40 IST, a Monday
    q = tick_quote("^NSEI", inst, decode_feed(REAL)[1]["NSE_INDEX|Nifty 50"], now)
    assert (q.price, q.previous_close, q.market_open) == (25855.6, 25921.8, True)
    before = LiveQuote("^NSEI", 25850.0, 25921.8, now, "", True)
    assert tick_quote("^NSEI", inst, {"ltp": 25860.0, "ltt": 1797240039000}, now, before).previous_close == 25921.8  # no cp: kept
    assert tick_quote("^NSEI", inst, {"ltp": 25860.0}, now) is None and tick_quote("^NSEI", inst, {"cp": 1.0}, now) is None


class FakeSocket:
    def __init__(self) -> None:
        self.sent: list = []
        self.inbox: asyncio.Queue = asyncio.Queue()

    async def send(self, data: bytes) -> None:
        self.sent.append(json.loads(data))

    async def recv(self) -> bytes:
        return await self.inbox.get()


class FakeConnect:
    def __init__(self, ws: FakeSocket) -> None:
        self.ws, self.uris = ws, []

    def __call__(self, uri: str, **_):
        self.uris.append(uri)
        return self

    async def __aenter__(self):
        return self.ws

    async def __aexit__(self, *_):
        return False


async def _until(cond, seconds: float = 2.0) -> None:
    t0 = time.monotonic()
    while not cond():
        assert time.monotonic() - t0 < seconds, "timed out"
        await asyncio.sleep(0.01)


def test_one_connection_serves_every_dashboard():
    async def run():
        m, _ = market()
        ws = FakeSocket()
        connect = FakeConnect(ws)
        feed = UpstoxFeed(m, connect=connect)
        first = await feed.watch(["RELIANCE.NS", "GOLD.MCX", "AAPL"])
        assert first.symbols == {"RELIANCE.NS", "GOLD.MCX"}  # nothing abroad
        await _until(lambda: ws.sent)
        assert connect.uris == ["wss://feed.test/feeds?code=one-time"] and feed.connected
        assert ws.sent[0]["method"] == "sub" and ws.sent[0]["data"] == {"mode": "ltpc", "instrumentKeys": ["MCX_FO|2", "NSE_EQ|INE002A01018"]}

        ltt = int(time.time() * 1000)
        ws.inbox.put_nowait(response({"NSE_EQ|INE002A01018": ltpc(1290.5, ltt, 1284.7), "MCX_FO|2": ltpc(126600.0, ltt, 127688.0)}))
        await asyncio.wait_for(first.event.wait(), 2)
        got = {q.symbol: q for q in first.take()}
        assert got["RELIANCE.NS"].price == 1290.5 and got["RELIANCE.NS"].previous_close == 1284.7 and got["GOLD.MCX"].unit == "per 10 g"
        assert m._live["RELIANCE.NS"][1].price == 1290.5  # /quotes answers with it too

        second = await feed.watch(["^NSEI", "RELIANCE.NS"])  # a second dashboard: same connection, one new key
        assert len(connect.uris) == 1 and ws.sent[-1]["data"]["instrumentKeys"] == ["NSE_INDEX|Nifty 50"]
        assert [q.price for q in second.take()] == [1290.5]  # what is known goes out at once
        ws.inbox.put_nowait(response({"NSE_INDEX|Nifty 50": ltpc(25855.6, ltt, 25921.8)}))
        await asyncio.wait_for(second.event.wait(), 2)
        assert [q.symbol for q in second.take()] == ["^NSEI"] and not first.event.is_set()  # only who watches it
        assert feed.describe()["dashboards"] == 2 and feed.describe()["instruments"] == 3

        feed.unwatch(first)
        feed.unwatch(second)
        await feed.close()

    asyncio.run(run())


def test_without_upstox_the_stream_says_to_poll(client):
    from .test_api import KEY

    r = client.get("/v1/market/stream", params={"symbols": "^NSEI"}, headers=KEY)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.text.startswith("event: off\n") and "UPSTOX_ACCESS_TOKEN" in r.text
