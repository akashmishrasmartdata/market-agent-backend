"""The real-order fixes of 17 Dec 2026 (doc items 25-31), on a made-up Upstox (FakeUpstox: no network, no account):
a position keeps the broker it was opened with, so the global kill switch, a revoked permission or a paper setting
still close a real position at Upstox; a restart leaves today's protective stops resting; part fills of real limit
and market orders become the position (or are sold again when trading stopped); a real fill past the stop is closed
again; modify_order changes Upstox first; manual_exit answers what really happened. Also: a stop that filled at
Upstox is the exit (no second order), and a paper-only server never books a real position on paper."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app import db
from app.trading import strategy as strategies
from app.trading.broker import BrokerError, OrderRequest, OrderResult, UpstoxBroker
from app.trading.engine import NotDone, pos_from_row
from app.trading.manager import TradingError, TradingManager
from app.trading.scanner import Quote

from .conftest import run
from .test_paper_fixes import _row, _trader
from .test_trading import BREAKOUT, DAY, STOCK, _open, _strategy

NOW = _open(DAY) + 3600  # 10:15 IST


class FakeUpstox:
    """Upstox's order API in memory: market orders fill at `price` (or `fill_qty` of them), resting orders wait until a
    test fills them; failures on demand. settle() is the real broker's own code. Its positions are what the account
    holds: `base` (bought before the test) plus every fill; `held` replaces them when a test sets it. `today` and
    `history` are the trades the account shows (today's / an earlier day's)."""

    name = "upstox"
    live = True
    settle = UpstoxBroker.settle

    def __init__(self, price: float = 1001.0) -> None:
        self.price = price
        self.fill_qty = None  # None: market orders fill whole
        self.fail_place = None
        self.fail_modify = None
        self.fail_cancel: set = set()
        self.orders: dict = {}
        self.calls: list = []
        self.held = None
        self.base: dict = {}
        self.fail_positions = None
        self.today: list = []
        self.history: list = []
        self.extra: list = []  # rows the account shows besides the intraday ones (delivery holdings)

    def add(self, oid: str, kind: str, qty: int, status: str = "open", filled: int = 0, avg=None, **kw) -> None:
        self.orders[oid] = {"kind": kind, "qty": qty, "status": status, "filled": filled, "avg": avg, **kw}

    def hold(self, key: str, qty: int) -> None:
        self.base[key] = self.base.get(key, 0) + qty

    async def place(self, req, quote=None, must_complete=False):
        self.calls.append(("place", req.purpose, req.order_type, req.side, req.qty))
        if self.fail_place:
            raise BrokerError(self.fail_place)
        oid = f"U{len(self.orders) + 1}"
        if req.order_type == "market":
            q = req.qty if self.fill_qty is None else min(self.fill_qty, req.qty)
            st = "filled" if q >= req.qty else ("partial" if q else "open")
            self.add(oid, "market", req.qty, st, q, self.price if q else None, side=req.side, key=req.instrument_key)
            return OrderResult(st, q, self.price if q else None, oid)
        self.add(oid, req.order_type, req.qty, trigger=req.trigger_price, limit=req.limit_price, side=req.side, key=req.instrument_key)
        return OrderResult("open", broker_order_id=oid)

    async def status(self, oid):
        self.calls.append(("status", oid))
        o = self.orders[oid]
        return OrderResult(o["status"], o["filled"], o["avg"], oid, o["status"])

    async def wait(self, oid, seconds=5.0):
        return await self.status(oid)

    async def cancel(self, oid):
        self.calls.append(("cancel", oid))
        if oid in self.fail_cancel:
            raise BrokerError("Upstox 503: busy", transient=True)
        o = self.orders[oid]
        if o["status"] in ("filled", "cancelled", "rejected"):
            raise BrokerError("Upstox 400: the order is not open")
        o["status"] = "cancelled"
        return OrderResult("cancelled", broker_order_id=oid)

    async def modify(self, oid, qty=None, price=None, trigger=None, order_type="stop"):
        self.calls.append(("modify", oid, qty, price, trigger))
        if self.fail_modify:
            raise BrokerError(self.fail_modify)
        self.orders[oid].update({"qty": qty or self.orders[oid]["qty"], "limit": price, "trigger": trigger})
        return OrderResult("open", broker_order_id=oid)

    async def positions(self):
        self.calls.append(("positions",))
        if self.fail_positions:
            raise BrokerError(self.fail_positions)
        if self.held is not None:
            return self.held
        net = dict(self.base)
        for o in self.orders.values():
            if o.get("side") and o.get("filled"):
                net[o["key"]] = net.get(o["key"], 0) + (o["filled"] if o["side"] == "buy" else -o["filled"])
        return [{"instrument_key": k, "qty": v, "product": "I"} for k, v in net.items()] + self.extra

    async def trades_today(self):
        self.calls.append(("trades_today",))
        return self.today

    async def trade_history(self, day, segment="EQ"):
        self.calls.append(("trade_history", day.isoformat(), segment))
        return [t for t in self.history if t["day"] == day.isoformat()]

    def placed(self, purpose=None):
        return [c for c in self.calls if c[0] == "place" and (purpose is None or c[1] == purpose)]


def _live(monkeypatch, tr, fake: FakeUpstox, gates: bool = False) -> None:
    """The trader live (not a replay) on a server with real orders on; gates: every gate open for NEW real entries."""
    from app import config as app_config

    monkeypatch.setattr(app_config, "LIVE_TRADING_ENABLED", True)
    tr.replay = False
    tr._real_brk = fake
    tr.view.advance(NOW)
    if gates:
        monkeypatch.setattr(app_config, "UPSTOX_TRADING_TOKEN", "tok")
        tr.cfg.execution.broker = "upstox"
        tr.gov.s.live[tr.agent_id] = {"max_order_value": 50_000}
        tr.gov.s.account_mode = "real"  # the dashboard's Demo / Real switch on Real


async def _real_position(tr, fake: FakeUpstox, sid: str, broker: str = "upstox", tid: str = "t-real", stop_status: str = "open", **kw):
    """A position as _open leaves it: its DB row, its broker, and (real) its protective stop resting at Upstox."""
    qty, sign = kw.get("qty", 10), (1 if kw.get("side", "long") == "long" else -1)
    track = {"broker": broker, "qty0": qty, "partials": [], "watch_price": 1000.0, "trade_price": 1000.0, "seen": NOW}
    if broker == "upstox":
        fake.hold(kw.get("trade_key", STOCK.key), sign * qty)  # bought (sold short) there when it opened
        stop_id = f"S{len([o for o in fake.orders if o.startswith('S')]) + 1}"
        fake.add(stop_id, "stop", qty, stop_status, trigger=990.0, side="sell" if sign > 0 else "buy", key=kw.get("trade_key", STOCK.key))
        track["stop_order"] = stop_id
    row = _row(**{"id": tid, "idem_key": f"i-{tid}", "strategy_id": sid, "mode": tr.mode, "track": track,
                  "entry_time": datetime.fromtimestamp(NOW - 600, timezone.utc), **kw})
    async with db.sessions()() as s:
        s.add(row)
        await s.commit()
    tr.positions[row.id] = pos_from_row(row, None)
    return tr.positions[row.id]


async def _trade(tid: str) -> db.TradingTrade:
    async with db.sessions()() as s:
        return await s.get(db.TradingTrade, tid)


async def _orders(**where) -> list:
    async with db.sessions()() as s:
        q = select(db.TradingOrder)
        for k, v in where.items():
            q = q.where(getattr(db.TradingOrder, k) == v)
        return (await s.execute(q)).scalars().all()


def _quotes(px: float = 1000.0) -> dict:
    return {STOCK.key: Quote(key=STOCK.key, ltp=px, prev_close=px, open=px, high=px, low=px, volume=1e5, vwap=px, bid=px - 0.05, ask=px + 0.05,
                             bids=[(px - 0.05, 10_000)], asks=[(px + 0.05, 10_000)], time=NOW)}


def _plan(tr, sid: str, broker: str = "upstox", boid: str = "L1", qty: int = 10, limit: float = 995.0, stop: float = 980.0) -> dict:
    """A resting limit entry as _place_limit leaves it on the book."""
    sd = strategies.parse(BREAKOUT)
    req = OrderRequest(idem=f"sig-{boid}", purpose="entry", symbol="AAA", instrument_key=STOCK.key, side="buy", qty=qty, order_type="limit",
                       limit_price=limit, lot=1, product="I", tag="sa-test")
    d = {"strategy_name": "Test breakout", "side": "long", "symbol": "AAA", "notes": [], "max_hold": 60}
    return {"row": SimpleNamespace(id=sid, name="Test breakout"), "sd": sd, "key": STOCK.key, "tg": {"sector": STOCK.industry, "kind": "stock"}, "side": "long",
            "d": d, "notes": [], "size_notes": [], "factor": 1.0, "sym": "AAA", "idem": req.idem, "instrument": "equity", "segment": "equity_intraday",
            "trade_key": STOCK.key, "lot": 1, "label": "AAA", "exec_side": "long", "margin_pu": 200.0, "rpu": limit - stop, "w_entry": limit,
            "stop": stop, "target": limit + 2 * (limit - stop), "qty": qty, "limit": limit, "expires": NOW + 600, "req": req, "broker_order_id": boid,
            "placed": NOW - 120, "broker": broker, "order_id": None, "margin": 200.0 * qty, "notional": limit * qty}


async def _rest(tr, fake: FakeUpstox, plan: dict) -> str:
    """Files the resting order and puts it on the book (and at the fake Upstox)."""
    oid = await tr._record_order(plan["req"], OrderResult("open", broker_order_id=plan["broker_order_id"]), now=NOW - 120, broker=plan["broker"])
    plan["order_id"] = oid
    tr.pending[oid] = plan
    if plan["broker"] == "upstox":
        fake.add(plan["broker_order_id"], "limit", plan["qty"], limit=plan["limit"], side=plan["req"].side, key=plan["key"])
    return oid


# --- 25. the global kill switch closes real positions at Upstox ---------------------------------------------------------------


def test_the_global_kill_switch_closes_a_real_position_at_upstox(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake, gates=True)
        assert tr.broker() is fake
        await _real_position(tr, fake, sid)
        oid = await _rest(tr, fake, _plan(tr, sid))
        await tr.gov.kill_all("test")  # shuts the gate for new real entries first, as manager.kill_all does
        new_entries = tr.broker().name
        n = await tr.kill()
        return n, new_entries, fake, await _trade("t-real"), oid, await _orders(trade_id="t-real", purpose="exit"), tr

    n, new_entries, fake, t, oid, exits, tr = run(go())
    assert new_entries == "paper"  # new entries: the kill switch's gate is shut
    assert n == 1 and t.status == "closed" and t.exit_price == pytest.approx(1001.0)  # Upstox's fill, not a paper one
    assert ("cancel", "S1") in fake.calls and ("cancel", "L1") in fake.calls  # its stop and the resting limit cancelled there
    assert fake.placed("exit") == [("place", "exit", "market", "sell", 10)]
    assert [o.broker for o in exits] == ["upstox"] and tr.positions == {} and tr.pending == {} and tr.stuck() == []


def test_the_kill_switch_keeps_a_real_position_it_could_not_close_and_says_so(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        await _real_position(tr, fake, sid)
        fake.fail_place = "Upstox 500: try later"
        n = await tr.kill()
        first = list(fake.calls)
        await tr.monitor(NOW + 5, NOW + 6 * 3600)  # within EXIT_RETRY: not sent again
        again = len(fake.placed())
        fake.fail_place = None
        await tr.monitor(NOW + 20, NOW + 6 * 3600)
        return n, first, again, tr, fake, await _trade("t-real")

    n, first, again, tr, fake, t = run(go())
    assert n == 0 and ("place", "exit", "market", "sell", 10) in first
    assert ("place", "stop", "stop", "sell", 10) in first  # its stop placed again: the position is still open there
    assert again == 2  # the exit and the new stop; nothing more 5 s later
    assert tr.positions == {} and t.status == "closed" and t.exit_reason == "kill switch"  # tried again after the wait


# --- 26. a position keeps its broker ------------------------------------------------------------------------------------------------


def test_a_real_position_is_closed_at_upstox_after_its_permission_is_revoked(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake, gates=True)
        p = await _real_position(tr, fake, sid)
        await tr.gov.revoke_live(tr.agent_id)
        tr.cfg.execution.broker = "paper"
        ok = await tr.close(p, "target", NOW, _quotes())
        return ok, fake, await _trade("t-real")

    ok, fake, t = run(go())
    assert ok and t.status == "closed" and fake.placed("exit") == [("place", "exit", "market", "sell", 10)]


def test_a_paper_position_stays_on_paper_when_real_orders_are_switched_on(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake, gates=True)
        p = await _real_position(tr, fake, sid, broker="paper", tid="t-paper")
        ok = await tr.close(p, "target", NOW, _quotes())
        return ok, fake, await _trade("t-paper"), await _orders(trade_id="t-paper")

    ok, fake, t, orders = run(go())
    assert ok and t.status == "closed" and fake.calls == []  # no shares were bought at Upstox, so none are sold there
    assert [o.broker for o in orders] == ["paper"]


def test_a_paper_only_server_never_books_a_real_position_on_paper(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        from app import config as app_config

        monkeypatch.setattr(app_config, "LIVE_TRADING_ENABLED", False)  # switched off with the position open at Upstox
        ok = await tr.close(p, "target", NOW, _quotes())
        try:
            await tr.manual_exit("t-real")
            refused = None
        except NotDone as exc:
            refused = str(exc)
        marked = await tr.manual_exit("t-real", closed_in_upstox_at=1004.5)
        return ok, refused, marked, fake, await _trade("t-real"), tr

    ok, refused, marked, fake, t, tr = run(go())
    assert not ok and "switched off" in refused and fake.calls == []
    assert marked["closed"] and "could not be cancelled" in marked["warning"]  # its stop there is told, not forgotten
    assert t.status == "closed" and t.exit_price == pytest.approx(1004.5) and t.exit_reason == "closed in Upstox by hand"
    assert tr.positions == {}


def test_only_a_real_position_can_be_marked_closed_in_upstox(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        await _real_position(tr, fake, sid, broker="paper", tid="t-paper")
        with pytest.raises(ValueError, match="only a position held at Upstox"):
            await tr.manual_exit("t-paper", closed_in_upstox_at=1000.0)

    run(go())


# --- 27. a restart leaves today's protective stops resting ------------------------------------------------------------------------


def test_a_restart_keeps_the_protective_stop_of_a_position_managed_again(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        req = OrderRequest(idem="stop:t-real:0", purpose="stop", symbol="AAA", instrument_key=STOCK.key, side="sell", qty=10, order_type="stop", trigger_price=990.0)
        await tr._record_order(req, OrderResult("open", broker_order_id="S1"), trade_id="t-real", now=NOW - 600, broker="upstox")
        await tr.recover()
        return fake, p, await _orders(trade_id="t-real", purpose="stop"), tr

    fake, p, stops, tr = run(go())
    assert ("cancel", "S1") not in fake.calls and fake.orders["S1"]["status"] == "open"
    assert p.track["stop_order"] == "S1" and [o.status for o in stops] == ["open"] and "t-real" in tr.positions


def test_a_stop_that_filled_while_the_backend_was_down_is_the_exit(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        await _real_position(tr, fake, sid, stop_status="filled")
        fake.orders["S1"].update({"filled": 10, "avg": 989.4})
        req = OrderRequest(idem="stop:t-real:0", purpose="stop", symbol="AAA", instrument_key=STOCK.key, side="sell", qty=10, order_type="stop", trigger_price=990.0)
        await tr._record_order(req, OrderResult("open", broker_order_id="S1"), trade_id="t-real", now=NOW - 600, broker="upstox")
        await tr.recover()
        return fake, await _trade("t-real"), await _orders(trade_id="t-real", purpose="stop")

    fake, t, stops = run(go())
    assert t.status == "closed" and t.exit_price == pytest.approx(989.4) and fake.placed() == []  # no second order
    assert [o.status for o in stops] == ["filled"]


def test_a_real_limit_that_filled_while_the_backend_was_down_is_sold_again(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        plan = _plan(tr, sid)
        await _rest(tr, fake, plan)
        tr.pending.clear()  # the restart: the plan lived in memory
        fake.orders["L1"].update({"status": "filled", "filled": 10, "avg": 995.0})
        await tr.recover()
        return fake, await _orders(purpose="entry")

    fake, entries = run(go())
    assert fake.placed() == [("place", "exit", "market", "sell", 10)]
    assert entries[0].status == "filled" and entries[0].filled_qty == 10


# --- 28. part fills of real orders --------------------------------------------------------------------------------------------------


def test_the_filled_part_of_a_real_limit_that_runs_out_of_time_becomes_the_position(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        plan = _plan(tr, sid)
        oid = await _rest(tr, fake, plan)
        fake.orders["L1"].update({"status": "partial", "filled": 4, "avg": 995.0})
        await tr.monitor(NOW, NOW + 6 * 3600)  # still waiting for the rest
        waiting = dict(tr.pending[oid])
        await tr.monitor(NOW + 700, NOW + 6 * 3600)  # its time is up
        return waiting, tr, fake, await _orders(purpose="entry")

    waiting, tr, fake, entries = run(go())
    assert waiting["filled"] == 4
    (p,) = tr.positions.values()
    assert p.qty == 4 and p.entry_price == pytest.approx(995.0) and p.track["broker"] == "upstox"
    assert ("cancel", "L1") in fake.calls and fake.placed("stop") == [("place", "stop", "stop", "sell", 4)]
    assert entries[0].status == "filled" and entries[0].filled_qty == 4 and entries[0].trade_id == p.id


def test_the_filled_part_is_sold_again_when_the_kill_switch_cancels_the_limit(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        await _rest(tr, fake, _plan(tr, sid))
        fake.orders["L1"].update({"status": "partial", "filled": 4, "avg": 995.0})
        await tr.kill()
        return tr, fake

    tr, fake = run(go())
    assert tr.positions == {} and fake.placed() == [("place", "exit", "market", "sell", 4)]


def test_a_real_limit_upstox_could_not_cancel_stays_on_the_book(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        oid = await _rest(tr, fake, _plan(tr, sid))
        fake.fail_cancel.add("L1")
        m = TradingManager.__new__(TradingManager)
        m.live, m.gov = {tr.agent_id: tr}, tr.gov
        with pytest.raises(TradingError) as err:
            await m.cancel_order(tr.agent_id, oid)
        return err.value, tr, oid

    err, tr, oid = run(go())
    assert err.status == 502 and "still waiting there" in str(err) and oid in tr.pending


def test_a_real_market_entry_filled_in_part_keeps_the_part_and_cancels_the_rest(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox(price=995.0)
        _live(monkeypatch, tr, fake)
        fake.fill_qty = 6
        plan = _plan(tr, sid, boid="M1")
        plan.update({"req": None, "atr": 5.0, "close": 995.0})
        await tr._send_entry({**plan, "sd": strategies.parse({**BREAKOUT, "entry": {"type": "market"}}), "row": SimpleNamespace(id=sid, name="Test breakout")},
                             NOW, fake, _quotes(995.0))
        return tr, fake

    tr, fake = run(go())
    (p,) = tr.positions.values()
    assert p.qty == 6 and ("cancel", "U1") in fake.calls and fake.orders["U1"]["status"] == "cancelled"


# --- 29. a real limit filled past its stop is closed again ---------------------------------------------------------------------------


def test_a_real_limit_filled_past_its_stop_is_closed_again_at_once(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        oid = await _rest(tr, fake, _plan(tr, sid))
        fake.orders["L1"].update({"status": "filled", "filled": 10, "avg": 975.0})  # a gap through the stop 980
        await tr.monitor(NOW, NOW + 6 * 3600)
        return tr, fake, await _orders(id=oid)

    tr, fake, (o,) = run(go())
    assert tr.positions == {} and fake.placed() == [("place", "exit", "market", "sell", 10)]
    assert o.status == "cancelled" and "beyond the stop" in o.reason


# --- 30. modify_order changes Upstox first ------------------------------------------------------------------------------------------


def test_modify_order_changes_nothing_when_upstox_refuses(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        oid = await _rest(tr, fake, _plan(tr, sid))
        fake.fail_modify = "Upstox 400: the price is outside the circuit"
        m = TradingManager.__new__(TradingManager)
        m.live, m.gov = {tr.agent_id: tr}, tr.gov
        with pytest.raises(TradingError) as err:
            await m.modify_order(tr.agent_id, oid, 990.0)
        kept = (tr.pending[oid]["limit"], tr.pending[oid]["req"].limit_price)
        fake.fail_modify = None
        await m.modify_order(tr.agent_id, oid, 990.0)
        return err.value, kept, tr.pending[oid]["limit"], fake

    err, kept, after, fake = run(go())
    assert err.status == 502 and "circuit" in str(err) and "still waits at ₹995.00" in str(err)
    assert kept == (995.0, 995.0) and after == 990.0 and fake.orders["L1"]["limit"] == 990.0


def test_a_stop_moved_by_hand_says_when_upstox_did_not_move_its_order(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        await _real_position(tr, fake, sid)
        fake.fail_modify = "Upstox 503: busy"
        return await tr.modify_position("t-real", stop=995.0)

    out = run(go())
    assert out["stop"] == 995.0 and "was not moved" in out["warning"]


# --- 31. manual_exit answers what really happened ----------------------------------------------------------------------------------


def test_a_real_exit_that_failed_is_not_answered_as_closed(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        await _real_position(tr, fake, sid)
        fake.fail_place = "Upstox 400: insufficient margin"
        m = TradingManager.__new__(TradingManager)
        m.live, m.gov = {tr.agent_id: tr}, tr.gov
        with pytest.raises(TradingError) as err:
            await m.manual_exit(tr.agent_id, "t-real", 1.0)
        return err.value, tr

    err, tr = run(go())
    assert err.status == 502 and "still open" in str(err) and "insufficient margin" in str(err) and "t-real" in tr.positions


def test_a_real_exit_upstox_filled_in_part_books_the_part_and_keeps_the_rest_open(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        fake.fill_qty = 6
        with pytest.raises(NotDone) as err:
            await tr.manual_exit("t-real")
        return str(err.value), p, fake

    msg, p, fake = run(go())
    assert "6 closed, 4 still open" in msg and p.qty == 4 and p.track["partials"][0]["qty"] == 6
    assert ("place", "stop", "stop", "sell", 4) in fake.calls  # the rest protected again


def test_a_part_exit_by_hand_tells_the_real_reason(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        tr.view.advance(NOW)

        async def no_quotes(keys):
            return {}

        tr.view.quotes = no_quotes
        await _real_position(tr, FakeUpstox(), sid, broker="paper", tid="t-paper")
        await _real_position(tr, FakeUpstox(), sid, broker="paper", tid="t-small", qty=1)
        with pytest.raises(NotDone) as no_price:
            await tr.manual_exit("t-paper", 0.5)
        with pytest.raises(ValueError, match="whole lots"):
            await tr.manual_exit("t-small", 0.5)
        return no_price.value, tr.positions["t-small"]

    no_price, small = run(go())
    assert no_price.status == 409 and "no live price" in str(no_price)
    assert not small.track.get("scaled")  # its strategy's own scale-out still runs later


# --- related: a stop that filled at Upstox is the exit; settle; reconcile ------------------------------------------------------------


def test_a_stop_that_filled_at_upstox_is_the_exit_and_no_second_order_is_sent(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid, stop_status="filled")
        fake.orders["S1"].update({"filled": 10, "avg": 989.6})
        ok = await tr.close(p, "stop", NOW, _quotes(989.0), level=990.0)
        return ok, fake, await _trade("t-real")

    ok, fake, t = run(go())
    assert ok and fake.placed() == [] and t.exit_price == pytest.approx(989.6) and "stop order filled" in " ".join(t.review.get("notes") or [])


def test_settle_cancels_the_rest_of_a_market_order_and_reports_one_it_could_not():
    async def go():
        fake = FakeUpstox()
        fake.add("A", "market", 10, "partial", 3, 1000.0)
        fake.add("B", "market", 10, "open", 0, None)
        fake.fail_cancel.add("B")
        return await fake.settle(OrderResult("partial", 3, 1000.0, "A")), await fake.settle(OrderResult("open", broker_order_id="B"))

    a, b = run(go())
    assert a.status == "cancelled" and a.filled_qty == 3 and "the rest cancelled" in a.note
    assert b.status == "open" and "could not be cancelled" in b.note


def test_reconcile_compares_only_the_real_positions_with_upstox(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        await _real_position(tr, fake, sid)
        await _real_position(tr, fake, sid, broker="paper", tid="t-paper")
        fake.held = [{"instrument_key": STOCK.key, "qty": 10}]
        return await tr.reconcile()

    out = run(go())
    assert out["broker_mismatch"] == []  # the paper position's 10 shares are not expected at Upstox


def test_a_real_order_of_an_earlier_day_is_expired_without_asking_upstox(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        req = OrderRequest(idem="stop:old:0", purpose="stop", symbol="AAA", instrument_key=STOCK.key, side="sell", qty=10, order_type="stop", trigger_price=990.0)
        await tr._record_order(req, OrderResult("open", broker_order_id="OLD1"), now=NOW - 86400, broker="upstox")
        await tr.recover()
        return fake, await _orders(broker_order_id="OLD1"), tr

    fake, (o,), tr = run(go())
    assert fake.calls == [] and o.status == "expired" and "ended with that day" in o.reason
    assert not any(k.startswith("unsettled") for k in tr.gov.s.active)  # no breaker for an order that cannot be working


def test_a_failed_real_scale_out_waits_before_it_is_tried_again(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        fake.fail_place = "Upstox 503: busy"
        first = await tr.partial_exit(p, 0.5, "scale-out at 1R", NOW, _quotes())
        tries = len(fake.placed())
        again = await tr.partial_exit(p, 0.5, "scale-out at 1R", NOW + 5, _quotes())
        return first, again, tries, len(fake.placed()), p

    first, again, tries, after, p = run(go())
    assert first is None and again is None and tries == 1 and after == 1 and p.qty == 10 and not p.track.get("scaled")


# --- the three gaps of 17 Dec: what Upstox really holds, the shared account, an earlier day's price ---------------------------------


def _trade_row(oid: str, side: str, qty: int, price: float, key: str = STOCK.key, symbol: str = "AAA") -> dict:
    return {"order_id": oid, "instrument_token": key, "symbol": symbol, "side": side, "qty": qty, "price": price}


def test_an_exit_never_sends_more_than_upstox_holds_and_books_what_closed_outside_at_its_price(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        # 4 of the 10 were sold in Upstox by hand (order X9); the account's other trades are not this position's
        fake.hold(STOCK.key, -4)
        fake.today = [_trade_row("E1", "buy", 10, 1000.0), _trade_row("X9", "sell", 4, 1003.0),
                      _trade_row("Z1", "sell", 7, 2000.0, key="NSE_EQ|INE000OTHER", symbol="BBB")]
        ok = await tr.close(p, "target", NOW, _quotes())
        return ok, fake, await _trade("t-real"), await _orders(trade_id="t-real", purpose="exit")

    ok, fake, t, exits = run(go())
    assert ok and fake.placed("exit") == [("place", "exit", "market", "sell", 6)]  # 10 would have left Upstox short 4
    assert t.status == "closed" and t.exit_price == pytest.approx((4 * 1003.0 + 6 * 1001.0) / 10)
    outside = [o for o in exits if o.broker_order_id == "X9"]
    assert len(outside) == 1 and outside[0].filled_qty == 4 and outside[0].avg_price == pytest.approx(1003.0) and "outside the engine" in outside[0].reason


def test_shares_upstox_does_not_hold_are_not_sent_and_no_stop_is_placed_for_them(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        fake.hold(STOCK.key, -10)  # closed in Upstox (by hand or its own square-off); no trade there matches 10
        fake.extra = [{"instrument_key": STOCK.key, "qty": 50, "product": "D"}]  # the account's own delivery shares: not the engine's to sell
        fake.today = [_trade_row("X1", "sell", 3, 1003.0)]
        ok = await tr.close(p, "target", NOW, _quotes())
        state = (dict(p.track), "t-real" in tr.positions)
        marked = await tr.manual_exit("t-real", closed_in_upstox_at=1004.0)
        return ok, state, marked, fake, await _trade("t-real")

    ok, (track, still), marked, fake, t = run(go())
    assert not ok and still and fake.placed() == []  # no exit (it would open a short) and no new stop
    assert "does not hold 10" in track["exit_error"] and "Closed in Upstox" in track["exit_error"] and track["exit_retry_at"] == NOW + 60
    assert marked["closed"] and t.exit_price == pytest.approx(1004.0)


def test_an_exit_is_sent_as_it_is_when_upstox_positions_cannot_be_read(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        fake.fail_positions = "Upstox 503: busy"
        ok = await tr.close(p, "target", NOW, _quotes())
        return ok, fake

    ok, fake = run(go())
    assert ok and fake.placed("exit") == [("place", "exit", "market", "sell", 10)]


def test_a_part_exit_is_refused_when_upstox_holds_less_than_the_part(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        fake.hold(STOCK.key, -6)  # Upstox holds 4
        with pytest.raises(NotDone) as err:
            await tr.manual_exit("t-real", 0.5)
        return err.value, fake, p

    err, fake, p = run(go())
    assert err.status == 409 and "holds only 4" in str(err) and fake.placed() == [] and p.qty == 10


def test_another_traders_real_position_counts_in_what_upstox_holds(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        p = await _real_position(tr, fake, sid)
        fake.hold(STOCK.key, 10)  # agent-2's 10 shares of the same stock, in the same account
        tr.portfolio = lambda: [{"agent_id": "agent-2", "real": {STOCK.key: 10}}]
        fake.hold(STOCK.key, -10)  # ...and 10 sold in Upstox by hand: 10 left there, all agent-2's
        ok = await tr.close(p, "target", NOW, _quotes())
        return ok, fake, p

    ok, fake, p = run(go())
    assert not ok and fake.placed() == [] and "does not hold 10" in p.track["exit_error"]  # agent-2's shares are not sold


def test_reconcile_checks_the_account_against_every_trader_and_a_difference_counts_when_seen_twice(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        await _real_position(tr, fake, sid)
        tr.portfolio = lambda: [{"agent_id": "agent-2", "real": {STOCK.key: 10}}]
        fake.held = [{"instrument_key": STOCK.key, "qty": 20, "product": "I"}, {"instrument_key": STOCK.key, "qty": 50, "product": "D"}]
        shared = await tr.reconcile()  # 10 here + 10 of agent-2's (the delivery holding is not the engine's)
        fake.held = [{"instrument_key": STOCK.key, "qty": 25, "product": "I"}]
        first = await tr.reconcile()  # an order on its way shows for a moment: not counted yet
        tripped_first = any(k.startswith("reconciliation") for k in tr.gov.s.active)
        second = await tr.reconcile()
        return shared, first, tripped_first, second, tr

    shared, first, tripped_first, second, tr = run(go())
    assert shared["broker_mismatch"] == [] and not shared.get("broker_checking")
    assert first["broker_mismatch"] == [] and len(first["broker_checking"]) == 1 and not tripped_first
    assert len(second["broker_mismatch"]) == 1 and "broker 25, engine (all traders) 20" in second["broker_mismatch"][0]
    assert any(k.startswith("reconciliation") for k in tr.gov.s.active)


def test_an_earlier_day_real_position_is_booked_at_upstoxs_own_square_off_price(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        then = NOW - 86400
        day = datetime.fromtimestamp(then + 5.5 * 3600, timezone.utc).date().isoformat()
        p = await _real_position(tr, fake, sid, qty=6, entry_time=datetime.fromtimestamp(then, timezone.utc))
        p.track["qty0"] = 10
        # that day the engine sold 4 of the 10 at 1005 itself; Upstox squared off the other 6 at 15:20
        req = OrderRequest(idem="part:t-real:1", purpose="partial", symbol="AAA", instrument_key=STOCK.key, side="sell", qty=4)
        await tr._record_order(req, OrderResult("filled", 4, 1005.0, "P1"), trade_id="t-real", now=then + 1800, broker="upstox")
        fake.history = [{"instrument_token": STOCK.key, "symbol": "AAA", "side": "buy", "qty": 10, "price": 1000.0, "day": day},
                        {"instrument_token": STOCK.key, "symbol": "AAA", "side": "sell", "qty": 4, "price": 1005.0, "day": day},
                        {"instrument_token": STOCK.key, "symbol": "AAA", "side": "sell", "qty": 6, "price": 1010.0, "day": day}]
        await tr.recover()
        return fake, await _trade("t-real"), day, tr

    fake, t, day, tr = run(go())
    assert ("trade_history", day, "EQ") in fake.calls and fake.placed() == []  # nothing sent now
    assert t.status == "closed" and t.exit_price == pytest.approx(1010.0) and "Upstox" in t.exit_reason and tr.positions == {}


def test_an_earlier_day_real_position_keeps_the_estimate_when_the_trades_do_not_match(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        then = NOW - 86400
        day = datetime.fromtimestamp(then + 5.5 * 3600, timezone.utc).date().isoformat()
        await _real_position(tr, fake, sid, entry_time=datetime.fromtimestamp(then, timezone.utc))
        fake.history = [{"instrument_token": STOCK.key, "symbol": "AAA", "side": "sell", "qty": 7, "price": 1010.0, "day": day}]  # 7, not 10
        await tr.recover()
        async with db.sessions()() as s:
            evs = (await s.execute(select(db.TradingEvent).where(db.TradingEvent.kind == "risk"))).scalars().all()
        return fake, await _trade("t-real"), [e.message for e in evs]

    fake, t, msgs = run(go())
    assert fake.placed() == [] and t.status == "closed" and "Upstox" not in (t.exit_reason or "")
    assert any("could not be matched" in m and "contract note" in m for m in msgs)


def test_an_earlier_day_fo_position_does_not_ask_the_trade_history(monkeypatch):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        fake = FakeUpstox()
        _live(monkeypatch, tr, fake)
        then = NOW - 86400
        await _real_position(tr, fake, sid, instrument="future", trade_key="NSE_FO|12345", entry_time=datetime.fromtimestamp(then, timezone.utc))
        await tr.recover()
        async with db.sessions()() as s:
            evs = (await s.execute(select(db.TradingEvent).where(db.TradingEvent.kind == "risk"))).scalars().all()
        return fake, await _trade("t-real"), [e.message for e in evs]

    fake, t, msgs = run(go())
    assert not any(c[0] == "trade_history" for c in fake.calls) and t.status == "closed"
    assert any("names no instrument for F&O trades" in m for m in msgs)


def test_upstox_trades_are_read_into_the_engines_shape():
    import httpx

    pages = {"1": {"data": [{"transaction_type": "SELL", "quantity": 6, "price": 1010.5, "trade_date": "2026-12-16", "instrument_token": STOCK.key,
                            "scrip_name": "AAA"}], "meta_data": {"page": {"page_number": 1, "total_pages": 1}}}}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/get-trades-for-day"):
            return httpx.Response(200, json={"status": "success", "data": [{"order_id": "231", "instrument_token": STOCK.key, "trading_symbol": "AAA",
                                                                            "transaction_type": "SELL", "quantity": 4, "average_price": 1003.25}]})
        assert request.url.params["segment"] == "EQ" and request.url.params["start_date"] == "2026-12-16"
        return httpx.Response(200, json={"status": "success", **pages[request.url.params["page_number"]]})

    async def go():
        brk = UpstoxBroker.__new__(UpstoxBroker)  # no gate: the transport is made up, nothing leaves the test
        brk._token_fn, brk._transport, brk.retries = (lambda: "tok"), httpx.MockTransport(handler), 0
        from datetime import date

        return await brk.trades_today(), await brk.trade_history(date(2026, 12, 16))

    today, hist = run(go())
    assert today == [{"order_id": "231", "instrument_token": STOCK.key, "symbol": "AAA", "side": "sell", "qty": 4, "price": 1003.25}]
    assert hist == [{"instrument_token": STOCK.key, "symbol": "AAA", "side": "sell", "qty": 6, "price": 1010.5, "day": "2026-12-16"}]
