"""Phase 2 of the 16 Dec review: Upstox's WebSocket feed straight into the live trader. Full-mode messages (order book,
day candle, volume, average price), the traders' subscriptions on the one shared connection, quotes from the feed with
REST for the rest, a trade on a position waking the trader (at most twice a second), and a stop, target or limit
reached between two looks filled at its level."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import select

from app import db
from app.market.feed import TradeWatch, UpstoxFeed, decode_feed
from app.trading import store
from app.trading.broker import OrderRequest
from app.trading.manager import MIN_STEP_SECONDS, TradingManager
from app.trading.scanner import Quote, quote_from_tick
from app.trading.views import FEED_FRESH, LiveView

from .conftest import run
from .test_feed import FakeConnect, FakeSocket, _field, _until, ltpc
from .test_paper_fixes import _held, _trader
from .test_trading import DAY, FUT, STOCK, _open
from .test_upstox import market as upstox_market

RELIANCE = "NSE_EQ|INE002A01018"


def full_feed(price: float, ltt: int, cp: float, bids, asks, day=(1000.0, 1012.0, 990.0, 1005.0, 50_000), atp: float = 1001.5, vtt: int = 123_456) -> bytes:
    """A Feed in full mode: FullFeed.marketFF with the price, the order book, the day's candle, average price, volume."""
    level = b"".join(_field(1, _field(1, int(bq)) + _field(2, float(bp)) + _field(3, int(aq)) + _field(4, float(ap))) for (bp, bq), (ap, aq) in zip(bids, asks))
    o, h, lo, c, vol = day
    candles = _field(1, _field(1, "I1") + _field(2, 1.0) + _field(3, 2.0) + _field(4, 0.5) + _field(5, 1.5) + _field(6, 7)) \
        + _field(1, _field(1, "1d") + _field(2, o) + _field(3, h) + _field(4, lo) + _field(5, c) + _field(6, vol))
    mff = _field(1, ltpc(price, ltt, cp)) + _field(2, level) + _field(4, candles) + _field(5, atp) + _field(6, vtt) + _field(7, 2500.0)
    return _field(2, _field(1, mff))


def index_feed(price: float, ltt: int) -> bytes:
    candles = _field(1, _field(1, "1d") + _field(2, 25800.0) + _field(3, 25900.0) + _field(4, 25700.0) + _field(5, 25850.0))
    return _field(2, _field(2, _field(1, ltpc(price, ltt, 25921.8)) + _field(2, candles)))


def message(feeds: dict, kind: int = 1) -> bytes:
    out = _field(1, kind) if kind else b""
    for key, feed in feeds.items():
        out += _field(2, _field(1, key) + _field(2, feed))
    return out + _field(3, int(time.time() * 1000))


BOOK = ([(1000.0, 120), (999.9, 300)], [(1000.2, 80), (1000.3, 500)])


def _quote(price: float, **kw) -> Quote:
    base = dict(key=STOCK.key, ltp=price, prev_close=price, open=price, high=price, low=price, volume=1000.0, vwap=price, bid=price - 0.1, ask=price + 0.1,
                bids=[(price - 0.1, 10_000)], asks=[(price + 0.1, 10_000)], time=time.time())
    base.update(kw)
    return Quote(**base)


# --- full-mode messages --------------------------------------------------------------------------------------------------


def test_a_full_mode_message_carries_the_order_book_and_the_day():
    ltt = 1797240038000
    _, feeds = decode_feed(message({"NSE_FO|1": full_feed(1000.1, ltt, 995.0, *BOOK), "NSE_INDEX|Nifty 50": index_feed(25855.6, ltt)}))
    t = feeds["NSE_FO|1"]
    assert (t["ltp"], t["ltt"], t["cp"], t["full"]) == (1000.1, ltt, 995.0, True)
    assert t["bids"] == [(1000.0, 120.0), (999.9, 300.0)] and t["asks"] == [(1000.2, 80.0), (1000.3, 500.0)]
    assert t["day"] == {"open": 1000.0, "high": 1012.0, "low": 990.0, "close": 1005.0, "vol": 50_000}  # the 1d candle, not the minute's
    assert (t["atp"], t["vtt"], t["oi"]) == (1001.5, 123_456, 2500.0)
    i = feeds["NSE_INDEX|Nifty 50"]
    assert i["ltp"] == 25855.6 and i["day"]["high"] == 25900.0 and i["bids"] == [] and i["asks"] == []


def test_a_feed_message_becomes_the_traders_quote():
    _, feeds = decode_feed(message({"K": full_feed(1000.1, 1797240038000, 995.0, *BOOK)}))
    rest = _quote(999.0, key="K", lower_circuit=900.0, upper_circuit=1100.0)
    q = quote_from_tick("K", feeds["K"], rest)
    assert (q.ltp, q.prev_close, q.open, q.high, q.low, q.volume, q.vwap) == (1000.1, 995.0, 1000.0, 1012.0, 990.0, 123_456, 1001.5)
    assert (q.bid, q.ask, q.bids[1], q.time) == (1000.0, 1000.2, (999.9, 300.0), 1797240038.0)
    assert (q.lower_circuit, q.upper_circuit) == (900.0, 1100.0)  # the feed has no circuit limits: kept from REST
    assert quote_from_tick("K", {"ltp": 1000.0, "ltt": 1}) is None  # ltpc mode only: no order book, asked over REST


# --- the traders on the shared connection ----------------------------------------------------------------------------------


def test_traders_subscribe_in_full_mode_on_the_dashboards_connection():
    async def go():
        m, _ = upstox_market()
        ws = FakeSocket()
        connect = FakeConnect(ws)
        feed = UpstoxFeed(m, connect=connect)
        w = feed.trade_watch()
        await feed.trade_keys(w, {"NSE_FO|1", "NSE_FO|2"}, {"NSE_FO|1"})
        await _until(lambda: ws.sent)
        assert ws.sent[0]["method"] == "sub" and ws.sent[0]["data"] == {"mode": "full", "instrumentKeys": ["NSE_FO|1", "NSE_FO|2"]}
        board = await feed.watch(["RELIANCE.NS"])  # a dashboard: ltpc
        assert ws.sent[-1]["data"] == {"mode": "ltpc", "instrumentKeys": [RELIANCE]} and len(connect.uris) == 1
        await feed.trade_keys(w, {"NSE_FO|1", "NSE_FO|2", RELIANCE}, {"NSE_FO|1"})  # the trader shortlists it too
        assert ws.sent[-1]["method"] == "change_mode" and ws.sent[-1]["data"] == {"mode": "full", "instrumentKeys": [RELIANCE]}
        n = len(ws.sent)
        await feed.trade_keys(w, {"NSE_FO|1", "NSE_FO|2", RELIANCE}, {"NSE_FO|1"})  # nothing changed: nothing sent
        assert len(ws.sent) == n

        ltt = int(time.time() * 1000)
        ws.inbox.put_nowait(message({"NSE_FO|2": full_feed(500.0, ltt, 498.0, *BOOK)}))  # not hot: kept, no wake
        await _until(lambda: "NSE_FO|2" in feed.ticks)
        assert not w.event.is_set()
        for px in (1000.0, 1003.5, 996.0, 1001.0):  # hot: wakes it, highest and lowest kept
            ws.inbox.put_nowait(message({"NSE_FO|1": full_feed(px, ltt, 995.0, *BOOK)}))
        await _until(lambda: feed.ticks.get("NSE_FO|1", (0, {}))[1].get("ltp") == 1001.0)
        assert w.event.is_set() and w.take_ranges(["NSE_FO|1"]) == {"NSE_FO|1": (1003.5, 996.0, None)} and w.take_ranges(["NSE_FO|1"]) == {}
        ws.inbox.put_nowait(message({RELIANCE: full_feed(1290.5, ltt, 1284.7, *BOOK)}))
        await asyncio.wait_for(board.event.wait(), 2)
        assert [q.price for q in board.take()] == [1290.5]  # the dashboard still gets its price from the full-mode message

        await feed.trade_keys(w, {"NSE_FO|1"}, {"NSE_FO|1"})  # the shortlist moved on
        sent = {x["method"]: x["data"] for x in ws.sent[n:]}
        assert sent["change_mode"] == {"mode": "ltpc", "instrumentKeys": [RELIANCE]}  # the dashboard still shows it
        assert sent["unsub"] == {"instrumentKeys": ["NSE_FO|2"]} and "NSE_FO|2" not in feed.ticks
        assert feed.describe()["traders"] == 1 and feed.describe()["trader_instruments"] == 1
        await feed.trade_unwatch(w)
        assert ws.sent[-1] == {**ws.sent[-1], "method": "unsub", "data": {"instrumentKeys": ["NSE_FO|1"]}} and not feed.full_keys
        feed.unwatch(board)
        await feed.close()

    asyncio.run(go())


def test_a_newly_hot_instrument_starts_with_no_old_trades():
    w = TradeWatch()
    w.set({"A", "B"}, set())
    w.tick("A", 100.0)  # only shortlisted: no range, no wake
    assert w.take_ranges(["A"]) == {} and not w.event.is_set()
    w.set({"A", "B"}, {"A"})  # a position opened on it
    w.tick("A", 101.0)
    assert w.take_ranges(["A"]) == {"A": (101.0, 101.0, None)}


# --- the live view -----------------------------------------------------------------------------------------------------------


class RestMarket:
    def __init__(self) -> None:
        self.asked: list = []

    async def full_quotes(self, keys):
        self.asked.append(list(keys))
        return {k: {"instrument_token": k, "last_price": 990.0, "cp": 980.0, "lower_circuit_limit": 900.0, "upper_circuit_limit": 1100.0,
                    "last_trade_time": str(int(time.time() * 1000)), "depth": {"buy": [{"price": 989.9, "quantity": 50}], "sell": [{"price": 990.1, "quantity": 50}]}}
                for k in keys}


def test_the_live_view_reads_the_feed_and_asks_over_rest_only_for_the_rest():
    async def go():
        feed = UpstoxFeed(market=None)
        feed.connected = True
        mkt = RestMarket()
        view = LiveView(mkt, None, store.Cache(), feed)
        tick = decode_feed(message({"A": full_feed(1000.1, int(time.time() * 1000), 995.0, *BOOK)}))[1]["A"]
        feed.ticks["A"] = (time.time() - FEED_FRESH - 1, tick)  # no message for a while: over REST
        first = await view.quotes(["A", "B"])
        feed.ticks["A"] = (time.time(), tick)
        second = await view.quotes(["A", "B"])
        feed.connected = False
        third = await view.quotes(["A"])
        return mkt.asked, first, second, third, view.feed_state()

    asked, first, second, third, state = run(go())
    assert asked == [["A", "B"], ["B"], ["A"]]
    assert first["A"].ltp == 990.0 and second["A"].ltp == 1000.1 and second["B"].ltp == 990.0 and third["A"].ltp == 990.0
    assert second["A"].lower_circuit == 900.0  # from the earlier REST quote
    assert state["quotes_from_feed"] == 1 and state["quotes_over_rest"] == 4 and state["live"] is False


def test_a_trade_on_a_position_wakes_the_view_and_others_do_not():
    async def go():
        feed = UpstoxFeed(market=None)
        feed.connected = True
        feed._task = asyncio.get_running_loop().create_future()  # stands in for a running connection
        view = LiveView(RestMarket(), None, store.Cache(), feed)
        await view.watch({"A", "B"}, {"A"})
        assert feed.full_keys == {"A", "B"}
        t0 = time.monotonic()
        asyncio.get_running_loop().call_later(0.05, feed._handle, message({"B": full_feed(10.0, 1, 9.0, *BOOK)}))
        quiet = await view.wait(0.3)  # a shortlisted stock's trade: no wake
        asyncio.get_running_loop().call_later(0.05, feed._handle, message({"A": full_feed(10.0, 1, 9.0, *BOOK)}))
        woke = await view.wait(3.0)
        took = time.monotonic() - t0
        await view.close()
        return quiet, woke, took, feed.full_keys

    quiet, woke, took, left = run(go())
    assert quiet is False and woke is True and took < 1.0 and left == set()


# --- the trader --------------------------------------------------------------------------------------------------------------


def test_a_trade_wakes_the_trader_at_most_twice_a_second():
    steps: list = []

    async def go():
        class View:
            def now(self):
                return time.time()

            async def wait(self, timeout):
                await asyncio.sleep(0.01)
                return True  # a trade on a position every 10 ms

        async def nothing(*a, **k):
            return None

        async def step():
            steps.append(time.monotonic())

        tr = SimpleNamespace(lock=asyncio.Lock(), view=View(), positions={"p": 1}, cfg=SimpleNamespace(monitor_seconds=3), _session={}, last_error=None,
                             recover=nothing, step=step, sync_feed=nothing, event=nothing)
        task = asyncio.create_task(TradingManager._loop(SimpleNamespace(), tr))
        await asyncio.sleep(1.3)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    run(go())
    gaps = np.diff(steps)
    assert 2 <= len(steps) <= 4 and all(g >= MIN_STEP_SECONDS - 0.02 for g in gaps) and all(g < 1.0 for g in gaps)  # not every 3 s


def test_the_trader_tells_the_feed_what_to_push():
    async def go():
        tr = _trader()
        now = _open(DAY) + 3600
        tr.view.advance(now)
        tr._session[DAY] = (_open(DAY), _open(DAY) + 375 * 60)
        await _held(tr, None, now - 60)
        tr.pending["o1"] = {"trade_key": "NSE_FO|LIMIT"}
        tr._watch_targets = [STOCK.key, "NSE_EQ|OTHER"]
        tr._futs = {"NIFTY": {"key": FUT["key"]}}
        seen = []

        async def watch(keys, hot):
            seen.append((set(keys), set(hot)))

        tr.view.watch = watch
        tr.replay = False
        await tr.sync_feed()
        tr.view.advance(_open(DAY) + 380 * 60)  # after the close, nothing held
        tr.positions.clear()
        tr.pending.clear()
        await tr.sync_feed()
        return seen

    seen = run(go())
    assert seen[0] == ({STOCK.key, "NSE_FO|LIMIT", "NSE_EQ|OTHER", FUT["key"]}, {STOCK.key, "NSE_FO|LIMIT"})
    assert seen[1] == (set(), set())


async def _exit_of(tr, trade_id: str):
    async with db.sessions()() as s:
        return (await s.execute(select(db.TradingTrade.exit_price, db.TradingTrade.exit_reason).where(db.TradingTrade.id == trade_id))).one()


@pytest.mark.parametrize("now_price,expect", [(1000.0, "level"), (985.0, "book")])
def test_a_stop_reached_between_two_looks_fills_at_the_stop(now_price, expect):
    async def go():
        tr = _trader(plan={"manage": False})
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        p = await _held(tr, None, now - 600)  # long 10 at 1000, stop 990, target 1020
        p.track["seen"] = now - 5  # looked at a moment ago (a longer gap is walked in the 1-minute bars: test_paper_run.py)
        tr.replay, tr._last_reconcile = False, time.time()

        async def quotes(keys):
            return {k: _quote(now_price) for k in keys}

        tr.view.quotes = quotes
        tr.view.ranges = lambda keys: {STOCK.key: (1001.0, 989.5, None)}  # it traded at 989.50 since the last look
        await tr.monitor(now, _open(DAY) + 375 * 60)
        return tr.positions, await _exit_of(tr, p.id)

    held, (price, reason) = run(go())
    assert held == {} and reason == "stop"
    if expect == "level":  # back above the stop now: a resting stop would have filled at it, not at 1000
        assert price == pytest.approx(990.0 * (1 - 2 / 10000))
    else:  # still below it: the market now, as before
        assert price < 985.0


def test_a_resting_limit_reached_between_two_looks_fills_at_its_limit():
    async def go():
        tr = _trader()
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr.replay = False
        req = OrderRequest("idem-l", "entry", "AAA", STOCK.key, "buy", 10, order_type="limit", limit_price=995.0)
        tr.pending["o1"] = {"trade_key": STOCK.key, "expires": now + 600, "req": req, "limit": 995.0, "placed": now - 60, "d": {"notes": []}, "label": "AAA", "sym": "AAA",
                           "side": "long", "tg": {"sector": STOCK.industry}, "margin": 9950.0, "notional": 9950.0}  # as _place_limit leaves it
        fills = []

        async def fake_open(plan, fill, at, **kw):
            fills.append(fill)

        async def quotes(keys):
            return {k: _quote(1000.0) for k in keys}

        tr._open, tr.view.quotes = fake_open, quotes
        tr.view.ranges = lambda keys: {STOCK.key: (1001.0, 994.5, None)}
        await tr._work_pending(now)
        return fills, tr.pending

    fills, pending = run(go())
    assert pending == {} and len(fills) == 1 and fills[0].price == 995.0 and fills[0].qty == 10
