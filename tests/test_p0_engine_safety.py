"""P0 safety fixes of the main AutoTrader (24 Dec 2026), one injected failure per test: a bad trading-hours setting
(refused on save; at read time the default is used and the problem reported, never raising in the monitor), one
position's failure never stopping the others' exits, a closed trade written before it leaves the book (a failed write
booked once, never twice), the portfolio limits failing closed for new entries only, an unknown spread refusing a live
entry (a replay unchanged), stale quotes at a stop entry's fire, a resting limit's fill and the re-check, and models
waiting for the owner's approval unless MODEL_AUTO_PROMOTE is on (a failing champion still retired by itself)."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
from datetime import datetime, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.sql.dml import Update

from app import config, db
from app import mongo as mongo_mod
from app.trading import engine as engine_mod
from app.trading import pipelines as pl
from app.trading import risk, store
from app.trading.meta import MetaModel
from app.trading.risk import Book, Candidate, RiskConfig

from .conftest import KEY, run
from .test_atps import STOP_ENTRY, _order, _stop_plan
from .test_paper_fixes import _row, _trader
from .test_pipelines import OutcomeML, PipeML, _direction_result, _pipes, _samples
from .test_real_orders import NOW, _plan, _quotes, _rest
from .test_trading import DAY, STOCK, _open, _strategy, _trades, replay_day


async def _events(kind: str) -> list:
    async with db.sessions()() as s:
        return [e.message for e in (await s.execute(select(db.TradingEvent).where(db.TradingEvent.kind == kind))).scalars().all()]


async def _price_at(tr, t: float) -> float:
    tr.view.advance(t)
    return (await tr.view.quotes([STOCK.key]))[STOCK.key].ltp


async def _long_at_target(tr, sid: str, tid: str, px: float, entry_ts: float) -> None:
    """An open long whose target (5 below the price now) is reached at the next look, as it would be again after a
    restart: a second booking of it would show at once."""
    async with db.sessions()() as s:
        s.add(_row(id=tid, idem_key=f"i-{tid}", strategy_id=sid, entry_price=px - 10, watch_entry=px - 10, stop=px - 30, cur_stop=px - 30,
                   target=px - 5, qty=10, risk_rupees=200.0, entry_time=datetime.fromtimestamp(entry_ts, timezone.utc)))
        await s.commit()


# --- 1. the trading hours ------------------------------------------------------------------------------------------------------


def test_trading_hours_are_read_as_real_hhmm_times_only():
    assert risk.hhmm("09:20") == 9 * 60 + 20 and risk.hhmm("15:20") == 15 * 60 + 20
    for bad in ("0920", "9:20", "15:60", "24:00", "", None, 1520, "15:20:00", " 15:20", "15h20"):
        assert risk.hhmm(bad) is None, bad
    # "0920" used to be read as 09:00 (the square-off then came at once); now it is not a time and the default is used
    m, why = risk.minute_of(RiskConfig(square_off="0920"), "square_off")
    assert m == 15 * 60 + 20 and "'0920'" in why and "15:20" in why
    assert risk.minute_of(RiskConfig(), "square_off") == (15 * 60 + 20, None)
    assert risk.hours_problems(RiskConfig()) == []
    probs = risk.hours_problems(RiskConfig(start_trading="0920", no_new_after="15:25", square_off="15:20"))
    assert any(p.startswith("start_trading is '0920', not a time: send it as HH:MM") for p in probs)
    assert any("no_new_after (15:25) must not be later than square_off (15:20)" in p for p in probs)
    assert any("outside the trading session" in p for p in risk.hours_problems(RiskConfig(start_trading="08:00")))
    assert any("must be earlier" in p for p in risk.hours_problems(RiskConfig(start_trading="15:10", no_new_after="15:10")))
    assert RiskConfig(square_off=1520).square_off == "1520"  # kept as text and refused on save, never a load error


def test_the_api_refuses_trading_hours_that_are_not_hhmm_with_what_to_send(client):
    r = client.post("/v1/trading/agents", json={"name": "Desk", "settings": {"risk": {"square_off": "0920"}}}, headers=KEY)
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail.startswith("The trading hours were not saved: square_off is '0920', not a time") and "HH:MM" in detail and "'15:20'" in detail
    r = client.post("/v1/trading/agents", json={"name": "Desk", "settings": {"risk": {"square_off": 1520}}}, headers=KEY)
    assert r.status_code == 400 and "square_off is '1520'" in r.json()["detail"]
    r = client.post("/v1/trading/agents", json={"name": "Desk", "settings": {"risk": {"no_new_after": "15:25"}}}, headers=KEY)
    assert r.status_code == 400 and "must not be later than square_off" in r.json()["detail"]
    r = client.post("/v1/trading/agents", json={"name": "Desk", "settings": {"risk": {"start_trading": "08:00"}}}, headers=KEY)
    assert r.status_code == 400 and "from 09:15 to 15:30" in r.json()["detail"]
    aid = client.post("/v1/trading/agents", json={"name": "Desk"}, headers=KEY).json()["id"]
    r = client.put(f"/v1/trading/agents/{aid}", json={"settings": {"risk": {"square_off": "15:2"}}}, headers=KEY)
    assert r.status_code == 400 and "square_off is '15:2'" in r.json()["detail"]
    assert client.get(f"/v1/trading/agents/{aid}", headers=KEY).json()["settings"]["risk"]["square_off"] == "15:20"  # not saved
    r = client.put(f"/v1/trading/agents/{aid}", json={"settings": {"risk": {"square_off": "15:15"}}}, headers=KEY)
    assert r.status_code == 200 and r.json()["settings"]["risk"]["square_off"] == "15:15"


@pytest.mark.parametrize("stored", ["bad", "0920"])
def test_a_bad_stored_square_off_never_stops_the_exits_and_is_reported(stored):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid, risk={"square_off": stored})  # saved before the check (the API refuses it now)
        await tr.load()
        await replay_day(tr, tr.view)
        return tr, await _trades(), await _events("error")

    tr, trades, errors = run(go())
    assert trades and all(t.status == "closed" for t in trades) and not tr.positions
    # the default 15:20 was used: the trades ran to their own exits (never squared off at once, as "0920" -> 09:00 did)
    assert not any((t.exit_reason or "").startswith("square-off") for t in trades)
    why = tr.settings_problems["square_off"]
    assert f"{stored!r}" in why and "the default 15:20 is used" in why
    assert tr.snapshot()["settings_problems"] == {"square_off": why}
    assert sum(1 for e in errors if e.startswith("Settings: the square_off setting")) == 1  # reported once, not every look


# --- 2. one position's failure never stops the others --------------------------------------------------------------------------


class _BrokenTrack(dict):
    """A position whose look raises part-way (a bad value in its record)."""

    def get(self, k, default=None):
        if k == "best":
            raise RuntimeError("corrupt track")
        return super().get(k, default)


def test_one_positions_failure_never_stops_the_other_exits():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        now = _open(DAY) + 3600 + 60
        px = await _price_at(tr, now)
        for tid in ("t-1", "t-2"):
            await _long_at_target(tr, sid, tid, px, now - 60)
        await tr.load()
        tr.positions["t-1"].track = _BrokenTrack(tr.positions["t-1"].track)
        _, close_ts = await tr.session(DAY)
        await tr.monitor(now, close_ts)
        await tr.monitor(now + 1, close_ts)  # looked at again; recorded once
        async with db.sessions()() as s:
            rows = {t.id: t.status for t in (await s.execute(select(db.TradingTrade))).scalars().all()}
        return tr, rows, await _events("error")

    tr, rows, errors = run(go())
    assert rows == {"t-1": "open", "t-2": "closed"} and set(tr.positions) == {"t-1"}
    assert tr.counts["position check failed"] == 2 and "corrupt track" in tr.last_error
    assert sum(1 for e in errors if "checking this position failed (RuntimeError: corrupt track)" in e) == 1


# --- 3. a closed trade is written before it leaves the book --------------------------------------------------------------------


@pytest.mark.parametrize("lost_answer", [False, True], ids=["write-failed", "written-answer-lost"])
def test_a_close_whose_record_cannot_be_written_is_booked_once(monkeypatch, lost_answer):
    box = {"fail": True, "tries": 0}
    real_commit, real_execute = mongo_mod.MongoSession.commit, mongo_mod.MongoSession.execute

    async def commit(self):  # the write as a session commit holding the closed trade
        closing = any(isinstance(o, db.TradingTrade) and o.status == "closed" for o in self._identity.values())
        if closing and box["fail"]:
            box["tries"] += 1
            if lost_answer:
                await real_commit(self)  # written, but the answer never came back
            raise ConnectionError("the database went away")
        await real_commit(self)

    async def execute(self, stmt, params=None):  # the write as one conditional UPDATE of the trade's status
        if box["fail"] and isinstance(stmt, Update) and stmt.table.name == "trading_trades" and any(getattr(k, "key", k) == "status" for k in stmt._values):
            box["tries"] += 1
            if lost_answer:
                await real_execute(self, stmt, params)  # written, but the answer never came back
            raise ConnectionError("the database went away")
        return await real_execute(self, stmt, params)

    monkeypatch.setattr(mongo_mod.MongoSession, "commit", commit)
    monkeypatch.setattr(mongo_mod.MongoSession, "execute", execute)

    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        now = _open(DAY) + 3600 + 60
        px = await _price_at(tr, now)
        await _long_at_target(tr, sid, "t-1", px, now - 60)
        await tr.load()
        _, close_ts = await tr.session(DAY)
        p = tr.positions["t-1"]
        try:
            first = await tr.close(p, "target", now, await tr.view.quotes([STOCK.key]), level=p.target)
        except ConnectionError:
            first = "raised"
        held = ("t-1" in tr.positions, tr.realized, tr.counts["closed"], (tr.snapshot()["positions"] or [{}])[0].get("closing"))
        box["fail"] = False
        for k in (1, 2):  # the next looks, each with the reconcile a live trader runs every minute
            tr.view.advance(now + 60 * k)
            await tr.reconcile()
            await tr.monitor(now + 60 * k, close_ts)
        async with db.sessions()() as s:
            row = await s.get(db.TradingTrade, "t-1")
            exits = (await s.execute(select(db.TradingOrder).where(db.TradingOrder.trade_id == "t-1", db.TradingOrder.purpose == "exit"))).scalars().all()
        return tr, first, held, row, exits, await _events("exit")

    tr, first, held, row, exits, exit_events = run(go())
    assert first is False  # not booked: the position stays on the book, nothing counted
    assert held[:3] == (True, 0.0, 0) and held[3]["reason"] == "target" and "ConnectionError" in held[3]["error"]
    assert row.status == "closed" and row.exit_reason == "target" and "closing" not in (row.track or {})
    assert tr.positions == {} and tr.counts["closed"] == 1 and tr.counts["close not saved"] == 1
    assert tr.realized == pytest.approx(row.net, abs=0.01) and row.net > 0  # counted once (the record rounds to paise), at the price decided first
    assert len(exits) == 1 and len(exit_events) == 1  # one exit order, one exit in the log


# --- 3b. exactly once across processes: a crash after the write, two processes closing at once, a restart ---------------


class _ProcessDied(BaseException):
    """The process stops here (a crash, a kill, a deploy): nothing after this line runs."""


async def _close_trail(tid: str = "t-1") -> dict:
    """What a close leaves in the database: the record, its exit orders, its learning samples, its exit events."""
    async with db.sessions()() as s:
        row = await s.get(db.TradingTrade, tid)
        orders = (await s.execute(select(db.TradingOrder).where(db.TradingOrder.trade_id == tid, db.TradingOrder.purpose == "exit"))).scalars().all()
        samples = (await s.execute(select(db.TradingSample).where(db.TradingSample.trade_id == tid))).scalars().all()
    return {"row": row, "orders": len(orders), "samples": len(samples), "exits": len([e for e in await _events("exit") if "AAA" in e])}


async def _two_processes(sid: str, now: float):
    """Two Trader instances of the same agent over the same database (two overlapping deploys or processes), both
    holding the same open position."""
    one, two = _trader(sid=sid), _trader(sid=sid)
    for tr in (one, two):
        tr.view.advance(now)
        await tr.load()
    return one, two


def test_a_close_written_before_the_process_died_is_counted_once_by_the_next_process():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        now = _open(DAY) + 3600 + 60
        px = await _price_at(tr, now)
        await _long_at_target(tr, sid, "t-1", px, now - 60)
        await tr.load()
        p = tr.positions["t-1"]
        real_write = tr._write_closed

        async def write_then_die(*a, **k):
            await real_write(*a, **k)
            raise _ProcessDied()  # the closed record is written; the process dies before it books anything

        tr._write_closed = write_then_die
        with pytest.raises(_ProcessDied):
            await tr.close(p, "target", now, await tr.view.quotes([STOCK.key]), level=p.target)
        nxt = _trader(sid=sid)  # the next process
        nxt.view.advance(now + 60)
        await nxt.load()
        _, close_ts = await nxt.session(DAY)
        for k in (1, 2):
            nxt.view.advance(now + 60 * k)
            await nxt.reconcile()
            await nxt.monitor(now + 60 * k, close_ts)
        return nxt, await _close_trail()

    nxt, trail = run(go())
    row = trail["row"]
    assert row.status == "closed" and row.net > 0
    assert nxt.positions == {} and nxt.realized == pytest.approx(row.net, abs=0.01)  # the record counted once (from the record itself)
    assert trail["orders"] <= 1 and nxt.counts["closed"] == 0  # never a second exit order; nothing booked twice
    assert trail["samples"] <= 1 and trail["exits"] <= 1


def test_two_processes_closing_the_same_position_at_once_book_it_once(monkeypatch):
    real_commit, real_execute = mongo_mod.MongoSession.commit, mongo_mod.MongoSession.execute
    box = {"n": 0, "both": None}

    async def meet():
        # both processes reach the write of the closed record before either writes it (two overlapping deploys)
        box["both"] = box["both"] or asyncio.Event()
        box["n"] += 1
        if box["n"] >= 2:
            box["both"].set()
        try:
            await asyncio.wait_for(box["both"].wait(), 3.0)
        except asyncio.TimeoutError:
            pass

    async def commit(self):
        if any(isinstance(o, db.TradingTrade) and o.status == "closed" for o in self._identity.values()):
            await meet()
        await real_commit(self)

    async def execute(self, stmt, params=None):
        if isinstance(stmt, Update) and stmt.table.name == "trading_trades" and any(getattr(k, "key", k) == "status" for k in stmt._values):
            await meet()
        return await real_execute(self, stmt, params)

    monkeypatch.setattr(mongo_mod.MongoSession, "commit", commit)
    monkeypatch.setattr(mongo_mod.MongoSession, "execute", execute)

    async def go():
        sid = await _strategy()
        now = _open(DAY) + 3600 + 60
        probe = _trader(sid=sid)
        px = await _price_at(probe, now)
        await _long_at_target(probe, sid, "t-1", px, now - 60)
        one, two = await _two_processes(sid, now)
        p1, p2 = one.positions["t-1"], two.positions["t-1"]
        q = await one.view.quotes([STOCK.key])
        won = await asyncio.gather(one.close(p1, "target", now, q, level=p1.target), two.close(p2, "time", now, q))
        return one, two, won, await _close_trail()

    one, two, won, trail = run(go())
    row = trail["row"]
    assert sorted(won) == [False, True]  # one process closes it; the other finds it closed and books nothing
    winner, loser = (one, two) if won[0] else (two, one)
    assert row.status == "closed" and row.exit_reason == ("target" if won[0] else "time")  # the record is the winner's, written once
    assert winner.realized == pytest.approx(row.net, abs=0.01) and loser.realized == 0.0 and winner.counts["closed"] == 1 and loser.counts["closed"] == 0
    assert winner.positions == {} and loser.positions == {}
    assert trail["orders"] == 1 and trail["samples"] == 1 and trail["exits"] == 1  # one exit order, one learning sample, one exit


def test_a_position_marked_closing_is_booked_once_after_a_restart(monkeypatch):
    real_execute, real_commit = mongo_mod.MongoSession.execute, mongo_mod.MongoSession.commit
    box = {"fail": True}

    def closing_write(stmt=None, identity=None) -> bool:
        if stmt is not None:
            return isinstance(stmt, Update) and stmt.table.name == "trading_trades" and any(getattr(k, "key", k) == "status" for k in stmt._values)
        return any(isinstance(o, db.TradingTrade) and o.status == "closed" for o in identity.values())

    async def execute(self, stmt, params=None):
        if box["fail"] and closing_write(stmt):
            raise ConnectionError("the database went away")
        return await real_execute(self, stmt, params)

    async def commit(self):
        if box["fail"] and closing_write(identity=self._identity):
            raise ConnectionError("the database went away")
        await real_commit(self)

    monkeypatch.setattr(mongo_mod.MongoSession, "execute", execute)
    monkeypatch.setattr(mongo_mod.MongoSession, "commit", commit)

    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        now = _open(DAY) + 3600 + 60
        px = await _price_at(tr, now)
        await _long_at_target(tr, sid, "t-1", px, now - 60)
        await tr.load()
        p = tr.positions["t-1"]
        first = await tr.close(p, "target", now, await tr.view.quotes([STOCK.key]), level=p.target)  # decided; its record not written
        decided = dict(p.track["closing"])
        await tr._persist(p)  # the periodic save of its track went through before the process stopped
        box["fail"] = False
        nxt = _trader(sid=sid)  # the next process
        nxt.view.advance(now + 300)
        await nxt.load()
        held = dict(nxt.positions["t-1"].track.get("closing") or {})
        _, close_ts = await nxt.session(DAY)
        for k in (5, 6):
            nxt.view.advance(now + 60 * k)
            await nxt.reconcile()
            await nxt.monitor(now + 60 * k, close_ts)
        return first, decided, held, nxt, await _close_trail()

    first, decided, held, nxt, trail = run(go())
    row = trail["row"]
    assert first is False and held["price"] == decided["price"] and held["reason"] == "target"
    assert row.status == "closed" and row.exit_reason == "target" and row.exit_price == pytest.approx(round(decided["price"], 4))  # the first decision's price
    assert nxt.positions == {} and nxt.realized == pytest.approx(row.net, abs=0.01) and nxt.counts["closed"] == 1
    assert trail["orders"] == 1 and trail["samples"] == 1 and trail["exits"] == 1 and "closing" not in (row.track or {})


# --- 3c. Phase 3.2: a stale write never rewrites a closed record; a restart rebuilds the day's risk state from the records ----


_FINAL = ("status", "exit_price", "exit_time", "exit_reason", "gross", "charges", "net", "r", "qty", "margin", "cur_stop", "target", "track", "review")


async def _final(tid: str = "t-1") -> dict:
    """The fields of a trade record a close decides, and those an open position's save writes."""
    async with db.sessions()() as s:
        row = await s.get(db.TradingTrade, tid)
    return {k: getattr(row, k) for k in _FINAL}


def _hook_trade_writes(monkeypatch, box: dict, wanted) -> None:
    """Runs box['between']() once, right before the first write of a trade record that wanted(stmt or None) picks: as a
    session commit holding a trade record (read, changed, committed) or as one UPDATE statement, whichever the code uses."""

    real_commit, real_execute = mongo_mod.MongoSession.commit, mongo_mod.MongoSession.execute

    async def between():
        box["armed"] = False
        await box["between"]()

    async def commit(self):
        if box.get("armed") and wanted(None) and any(isinstance(o, db.TradingTrade) and o.id == box["id"] for o in self._identity.values()):
            await between()
        await real_commit(self)

    async def execute(self, stmt, params=None):
        if box.get("armed") and isinstance(stmt, Update) and stmt.table.name == "trading_trades" and wanted(stmt):
            await between()
        return await real_execute(self, stmt, params)

    monkeypatch.setattr(mongo_mod.MongoSession, "commit", commit)
    monkeypatch.setattr(mongo_mod.MongoSession, "execute", execute)


@pytest.mark.parametrize("save", ["track", "part"], ids=["periodic-track-save", "part-sold-save"])
def test_a_stale_save_never_rewrites_a_trade_another_process_closed_in_between(monkeypatch, save):
    box = {"armed": False, "id": "t-1"}
    _hook_trade_writes(monkeypatch, box, lambda stmt: True)

    async def go():
        sid = await _strategy()
        now = _open(DAY) + 3600 + 60
        probe = _trader(sid=sid)
        px = await _price_at(probe, now)
        await _long_at_target(probe, sid, "t-1", px, now - 60)
        one, two = await _two_processes(sid, now)
        p1, p2 = one.positions["t-1"], two.positions["t-1"]
        q = await one.view.quotes([STOCK.key])
        won: dict = {}

        async def close_it():  # process one closes the trade after process two's save began and before that save writes
            won["booked"] = await one.close(p1, "target", now, q, level=p1.target)
            won["record"] = await _final()

        box["between"] = close_it
        # process two's copy of the position moved on in memory meanwhile: a new best price, or a part sold
        p2.track["best"], p2.track["seen"] = px + 50, now + 30
        box["armed"] = True
        if save == "track":
            saved = await two._persist(p2)  # the periodic save of the track (monitor)
        else:
            p2.track.setdefault("partials", []).append({"qty": 4, "price": px, "why": "scale-out", "at": now + 30})
            p2.qty, p2.margin, p2.cur_stop = p2.qty - 4, p2.margin * 0.6, p2.watch_entry
            saved = await two._persist(p2, qty=p2.qty, margin=p2.margin, cur_stop=p2.cur_stop)  # as _book_part saves it
        after = await _final()
        _, close_ts = await two.session(DAY)
        two.view.advance(now + 60)
        await two.reconcile()  # monitoring goes on: the stale book lets the position go, uncounted
        await two.monitor(now + 60, close_ts)
        return won, saved, after, two, await _close_trail(), px

    won, saved, after, two, trail, px = run(go())
    assert won["booked"] is True and won["record"]["status"] == "closed" and won["record"]["track"].get("close_id")
    assert after == won["record"]  # every field the winner wrote stands: close id, exit, figures, quantity, margin, stop, track
    assert after["track"].get("best") != px + 50 and "scale-out" not in str(after["track"].get("partials"))  # nothing of the stale save
    assert saved is False and two.counts["save skipped (record not open)"] == 1  # said so; never raised
    assert two.positions == {} and two.counts["closed"] == 0 and two.realized == 0.0
    assert trail["orders"] == 1 and trail["samples"] == 1 and trail["exits"] == 1


async def _losing_long(sid: str, tid: str, underlying: str, px: float, entry_ts: float) -> None:
    """An open long on `underlying` whose stop (10 below its entry) is where it is closed: a loss."""
    async with db.sessions()() as s:
        s.add(_row(id=tid, idem_key=f"i-{tid}", strategy_id=sid, symbol=underlying, underlying=underlying, entry_price=px + 10, watch_entry=px + 10,
                   stop=px, cur_stop=px, target=px + 40, qty=10, risk_rupees=100.0, entry_time=datetime.fromtimestamp(entry_ts, timezone.utc)))
        await s.commit()


def _named(res: dict, name: str) -> dict:
    return next(x for x in res["checks"] if x["check"] == name)


def test_a_restart_after_a_close_written_but_never_booked_restores_the_days_risk_state():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        t0 = _open(DAY) + 3600
        px = await _price_at(tr, t0)
        for i, u in enumerate(("AAA", "BBB", "CCC"), 1):
            await _losing_long(sid, f"t-{i}", u, px, t0 - 600 + 60 * i)
        await tr.load()
        await tr._roll_day(DAY)  # the day's risk state, as a live trader keeps it (saved with the agent)
        tr.state["trades_today"] = 3  # the three entries, counted when they filled
        for i in (1, 2):  # two losses in a row, booked
            tr.view.advance(t0 + 60 * i)
            p = tr.positions[f"t-{i}"]
            assert await tr.close(p, "stop", t0 + 60 * i, {}, level=p.cur_stop)
        real_write = tr._write_closed

        async def write_then_die(*a, **k):
            await real_write(*a, **k)
            raise _ProcessDied()  # the 3rd loss is written closed; the process dies before it is counted anywhere

        tr._write_closed = write_then_die
        tr.view.advance(t0 + 180)
        p = tr.positions["t-3"]
        with pytest.raises(_ProcessDied):
            await tr.close(p, "stop", t0 + 180, {}, level=p.cur_stop)
        saved = copy.deepcopy(tr.state)  # the most the agent's saved state can hold: the 3rd loss is not in it
        nxt = _trader(sid=sid)  # the next process, started from the saved state
        nxt.state = copy.deepcopy(saved)
        nxt.view.advance(t0 + 240)
        await nxt.load()
        async with db.sessions()() as s:
            rows = {t.id: t for t in (await s.execute(select(db.TradingTrade))).scalars().all()}
        book = nxt.book()
        stopped = await nxt._check_suspension(t0 + 240)
        check = risk.check(nxt.cfg.risk, nxt.book(), _candidate(symbol="CCC", underlying="CCC"), engine_mod.ist_minute(t0 + 240), t0 + 240)
        return saved, nxt, rows, book, stopped, check

    saved, nxt, rows, book, stopped, check = run(go())
    assert saved["consecutive_losses"] == 2 and set(saved["last_loss_at"]) == {"AAA", "BBB"}  # what the crash left in the saved state
    assert all(t.status == "closed" and t.net < 0 for t in rows.values())
    assert nxt.realized == pytest.approx(sum(t.net for t in rows.values()), abs=1e-6)  # realized P&L rebuilt exactly from the closed records
    # the daily loss and drawdown checks read that equity against the saved day start and peak: all three losses count
    assert book.equity == pytest.approx(nxt.cfg.risk.capital + sum(t.net for t in rows.values()), abs=1e-6)
    assert book.day_start_equity == saved["day_start_equity"] and book.peak_equity >= saved["peak_equity"]
    lost_at = db.aware(rows["t-3"].exit_time).timestamp()
    assert book.consecutive_losses == 3  # the 3rd loss in a row counted again from its record
    assert book.last_loss_at["CCC"] == pytest.approx(lost_at, abs=0.001) and book.last_loss_at["AAA"] == saved["last_loss_at"]["AAA"]
    assert stopped and stopped.startswith("3 losses in a row")  # new trades stop, as they would have before the crash
    assert not _named(check, "Losses in a row")["ok"] and not _named(check, "No revenge trade")["ok"]
    # never looser than the saved state: every limit's count is at least what was saved
    assert book.consecutive_losses >= saved["consecutive_losses"] and book.trades_today >= saved["trades_today"]
    assert all(book.last_loss_at[k] >= v for k, v in saved["last_loss_at"].items())


def test_a_restart_counts_an_entry_written_before_the_process_died_in_the_days_trades():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid, risk={"max_trades_per_day": 2})
        t0 = _open(DAY) + 3600
        px = await _price_at(tr, t0)
        await tr.load()
        await tr._roll_day(DAY)
        for i, u in enumerate(("AAA", "BBB"), 1):  # two entries written today ...
            await _losing_long(sid, f"t-{i}", u, px, t0 + 60 * i)
        saved = dict(copy.deepcopy(tr.state), trades_today=1)  # ... the second's count never saved (the process died first)
        nxt = _trader(sid=sid, risk={"max_trades_per_day": 2})
        nxt.state = copy.deepcopy(saved)
        nxt.view.advance(t0 + 180)
        await nxt.load()
        check = risk.check(nxt.cfg.risk, nxt.book(), _candidate(symbol="ZZZ", underlying="ZZZ"), engine_mod.ist_minute(t0 + 180), t0 + 180)
        return saved, nxt, check

    saved, nxt, check = run(go())
    assert saved["trades_today"] == 1 and nxt.book().trades_today == 2  # both of today's entries counted
    assert not _named(check, "Trades today")["ok"]  # the day's limit (2) holds after the restart


@pytest.mark.parametrize("saved_by", ["this-code", "older-code"])
def test_a_restart_keeps_the_owners_resume_after_losses_in_a_row(saved_by):
    """Coverage (passes before and after): the check against the records never undoes the owner's resume, which counts
    losses in a row again from then; nor does it for a state saved by the code before it (no 'streak_from' kept)."""

    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        t0 = _open(DAY) + 3600
        px = await _price_at(tr, t0)
        for i, u in enumerate(("AAA", "BBB", "CCC", "DDD"), 1):
            await _losing_long(sid, f"t-{i}", u, px, t0 - 600 + 60 * i)
        await tr.load()
        await tr._roll_day(DAY)
        for i in (1, 2, 3):
            tr.view.advance(t0 + 60 * i)
            p = tr.positions[f"t-{i}"]
            assert await tr.close(p, "stop", t0 + 60 * i, {}, level=p.cur_stop)
        stopped = (tr.state.get("suspended") or {}).get("reason")
        tr.view.advance(t0 + 200)
        tr.resume()  # the owner resumes: losses in a row count again from now
        tr.view.advance(t0 + 240)
        p = tr.positions["t-4"]
        assert await tr.close(p, "stop", t0 + 240, {}, level=p.cur_stop)  # one more loss after the resume
        saved = copy.deepcopy(tr.state)
        if saved_by == "older-code":
            saved.pop("streak_from", None)
        nxt = _trader(sid=sid)
        nxt.state = copy.deepcopy(saved)
        nxt.view.advance(t0 + 300)
        await nxt.load()
        return stopped, saved, nxt.book(), risk.suspension(nxt.cfg.risk, nxt.book())

    stopped, saved, book, why = run(go())
    assert stopped and stopped.startswith("3 losses in a row")
    assert saved["consecutive_losses"] == 1 and book.consecutive_losses == 1 and why is None  # not stopped again by the restart
    assert set(book.last_loss_at) == {"AAA", "BBB", "CCC", "DDD"}  # the cool-downs are kept


def test_two_processes_pricing_the_same_pending_exit_apply_it_once(monkeypatch):
    """A trade closed with no price (price pending) priced again from the 1-minute bars by two processes of the trader
    at once (an overlapping restart): one applies it; the other finds the record changed and writes nothing, so the
    day's report, the learning and the record are put right once."""

    box = {"n": 0, "both": None}

    async def go():
        sid = await _strategy()
        t0 = _open(DAY) + 3600
        probe = _trader(sid=sid)
        px = await _price_at(probe, t0)
        exit_at = datetime.fromtimestamp(t0 + 120, timezone.utc)
        sample = {"trade_id": "t-1", "strategy": sid, "side": "long", "r": -1.0, "net": -105.0, "exit_reason": "stop", "timeframe": "1m"}
        async with db.sessions()() as s:
            s.add(_row(id="t-1", idem_key="i-t-1", strategy_id=sid, status="closed", entry_price=px + 10, watch_entry=px + 10, stop=px, cur_stop=px,
                       target=px + 40, qty=10, risk_rupees=100.0, entry_time=datetime.fromtimestamp(t0, timezone.utc), exit_price=px, exit_time=exit_at,
                       exit_reason="stop", gross=-100.0, charges=5.0, net=-105.0, r=-1.05, updated_at=exit_at,
                       track={"close_id": "c-1", "sample": sample,
                              "price_pending": {"since": t0 + 60, "until": t0 + 120, "reason": "stop", "provisional": px}}))
            s.add(db.TradingDay(agent_id="agent-1", mode="replay:t1", day=DAY, start_equity=1e6, end_equity=1e6 - 105.0,
                                report={"equity": {"start": 1e6, "end": 1e6 - 105.0}}))
            await s.commit()
        one, two = await _two_processes(sid, t0 + 600)

        async def blind_exit(p, since, until, due=None):  # both read the record before either writes it
            box["both"] = box["both"] or asyncio.Event()
            box["n"] += 1
            if box["n"] >= 2:
                box["both"].set()
            try:
                await asyncio.wait_for(box["both"].wait(), 3.0)
            except asyncio.TimeoutError:
                pass
            return {"reason": "stop (gap)", "price": px - 5.0, "at": t0 + 90, "note": "found in the 1-minute bars"}

        for tr in (one, two):
            tr.replay = False  # the live path (reprice), on the test's replay data
            tr._unpriced = {"t-1"}
            tr._blind_exit = blind_exit
        done = await asyncio.gather(one.reprice(), two.reprice())
        again = [await one.reprice(), await two.reprice()]  # the next passes find it priced
        async with db.sessions()() as s:
            row = await s.get(db.TradingTrade, "t-1")
            day = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == "agent-1"))).scalar_one()
            samples = (await s.execute(select(db.TradingSample).where(db.TradingSample.trade_id == "t-1"))).scalars().all()
        return one, two, list(done), again, row, day, samples

    one, two, done, again, row, day, samples = run(go())
    assert sorted(done) == [0, 1] and again == [0, 0]  # priced once
    assert row.exit_reason == "stop (gap)" and "price_pending" not in row.track and row.track["close_id"] == "c-1"
    delta = row.net - (-105.0)
    assert day.end_equity == pytest.approx(1e6 - 105.0 + delta, abs=0.01)  # the day's report put right once, not twice
    assert len(samples) == 1  # learnt from once
    assert sorted([one.realized, two.realized]) == pytest.approx(sorted([-105.0, -105.0 + delta]), abs=0.01)  # each from the record at load; the change once
    assert not one._unpriced and not two._unpriced


def test_the_after_exit_measure_never_writes_over_a_newer_write_of_the_closed_trade(monkeypatch):
    """The end of day's after-exit measure (a read, then a write of the review and track) of a trade closed at its
    target, while another write of the same record lands in between (a note, a price put right): both stand."""

    box = {"armed": False, "id": "t-1"}
    _hook_trade_writes(monkeypatch, box, lambda stmt: stmt is None or any(getattr(k, "key", k) == "review" for k in stmt._values))
    monkeypatch.setattr(engine_mod, "after_exit_r", lambda t, bars: 1.7)

    async def go():
        sid = await _strategy()
        t0 = _open(DAY) + 3600
        tr = _trader(sid=sid)
        px = await _price_at(tr, t0)
        exit_at = datetime.fromtimestamp(t0 + 120, timezone.utc)
        async with db.sessions()() as s:
            s.add(_row(id="t-1", idem_key="i-t-1", strategy_id=sid, status="closed", entry_price=px - 10, watch_entry=px - 10, stop=px - 30,
                       cur_stop=px - 30, target=px + 10, qty=10, risk_rupees=200.0, entry_time=datetime.fromtimestamp(t0, timezone.utc),
                       exit_price=px + 10, exit_time=exit_at, exit_reason="target", gross=200.0, charges=5.0, net=195.0, r=0.975,
                       updated_at=exit_at, track={"close_id": "c-1"}, review={"notes": ["closed at its target"]}))
            await s.commit()
        await tr.load()

        async def other_write():  # another writer of the closed record, between the measure's read and its write
            async with db.sessions()() as s:
                t = await s.get(db.TradingTrade, "t-1")
                t.review = {**(t.review or {}), "llm_note": "a note written meanwhile"}
                t.track = {**(t.track or {}), "repriced": {"price": px + 10}}
                await s.commit()

        box["between"] = other_write
        box["armed"] = True
        n = await tr.after_exits(DAY)
        async with db.sessions()() as s:
            row = await s.get(db.TradingTrade, "t-1")
        return n, row

    n, row = run(go())
    assert n == 1 and row.status == "closed" and row.exit_price is not None and row.net == 195.0
    assert row.review["after_exit_r"] == 1.7 and row.review["llm_note"] == "a note written meanwhile"  # both writes stand
    assert row.track["after_exit_r"] == 1.7 and row.track["repriced"] and row.track["close_id"] == "c-1"


# --- 4. the portfolio limits fail closed for new entries only --------------------------------------------------------------------


def _boom():
    raise RuntimeError("the other traders' books could not be read")


def test_no_new_entry_while_the_portfolio_limits_cannot_be_checked_but_exits_go_on():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        o = _open(DAY)
        px = await _price_at(tr, o + 60)
        await _long_at_target(tr, sid, "t-1", px, o)
        await tr.load()
        tr.portfolio = _boom
        await replay_day(tr, tr.view)
        return tr, await _trades(), await _events("risk")

    tr, trades, notes = run(go())
    assert [(t.id, t.status) for t in trades] == [("t-1", "closed")]  # the open position's exit went on; nothing new opened
    assert tr.counts["portfolio check failed"] >= 1
    assert any(n.startswith("No new trades: the portfolio limits could not be checked (RuntimeError") for n in notes)


def test_an_entry_is_refused_when_the_portfolio_check_before_its_order_fails():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        await tr.load()
        tr.portfolio = lambda: [{"capital": 1e6, "day_pnl": 0.0, "open": len(tr.positions), "exposure": 0.0}]
        room = tr.gov.portfolio_room

        def failing_room(books, extra=0.0):
            if extra:  # the check right before the order, with its value
                raise RuntimeError("the exposure could not be added up")
            return room(books, extra)

        tr.gov.portfolio_room = failing_room
        await replay_day(tr, tr.view)
        return tr, await _trades(), await _events("reject")

    tr, trades, rejects = run(go())
    assert trades == [] and not tr.positions and tr.counts["rejected: risk"] >= 1
    assert any("no new trades now: the portfolio limits could not be checked (RuntimeError: the exposure could not be added up)" in e for e in rejects)


def test_a_swing_buy_is_skipped_when_the_portfolio_limits_cannot_be_checked():
    async def go():
        tr = _trader()
        tr.replay = False
        tr.portfolio = _boom
        notes = []

        async def event(kind, msg, *a, **k):
            notes.append(msg)

        tr.event = event
        o = {"symbol": "AAA", "key": STOCK.key, "stop": 900.0, "target": 1100.0, "strategy_id": "swing-breakout", "strategy_name": "Swing", "day": DAY.isoformat(),
             "close": 950.0}
        await tr.swing._enter(o, 950.0, _open(DAY) + 300)
        return tr, notes

    tr, notes = run(go())
    assert tr.swing.positions == {} and tr.entering == {}
    assert "Swing buy of AAA skipped" in notes[-1] and "the portfolio limits could not be checked" in notes[-1]


# --- 5. an unknown spread on a live quote ----------------------------------------------------------------------------------------


def _candidate(**kw) -> Candidate:
    base = dict(symbol="AAA", underlying="AAA", sector="X", side="long", entry=1000.0, stop=990.0, target=1020.0, margin_per_unit=1000.0, risk_per_unit=10.0,
                reward_per_unit=20.0, lot=1, charges_per_unit=0.5, spread_bps=None, quote_age_s=1.0)
    base.update(kw)
    return Candidate(**base)


def _book() -> Book:
    return Book(capital=1e6, equity=1e6, day_start_equity=1e6, peak_equity=1e6, blocked=0, open=[], trades_today=0, consecutive_losses=0, last_loss_at={})


def _spread(res: dict) -> dict:
    return next(x for x in res["checks"] if x["check"] == "Spread")


def test_the_risk_engine_refuses_an_unknown_spread_unless_the_quotes_have_no_book():
    live = risk.check(RiskConfig(), _book(), _candidate(), 10 * 60, 0)
    assert not live["ok"] and _spread(live) == {"check": "Spread", "ok": False, "detail": "unknown: the quote has no bid and ask"}
    c = _candidate()
    c.need_spread = False  # a replay's quotes (bars, no order book): not checked, as before
    replay = risk.check(RiskConfig(), _book(), c, 10 * 60, 0)
    assert replay["ok"] and _spread(replay)["ok"] and "replay" in _spread(replay)["detail"]
    known = risk.check(RiskConfig(), _book(), _candidate(spread_bps=40.0), 10 * 60, 0)
    assert not known["ok"] and _spread(known)["detail"] == "40.0 bps (most 15)"


@pytest.mark.parametrize("book_expected", [False, True], ids=["replay-unchanged", "live-quotes-without-a-book"])
def test_the_engine_asks_for_a_spread_only_where_quotes_carry_a_book(monkeypatch, book_expected):
    seen = []
    real = engine_mod.risk_check

    def spy(cfg, book, c, minute, now):
        res = real(cfg, book, c, minute, now)
        seen.append((getattr(c, "need_spread", None), _spread(res)))
        return res

    monkeypatch.setattr(engine_mod, "risk_check", spy)

    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        await tr.load()
        if book_expected:
            tr.view.replay = False  # the view's quotes are a live book's (only the spread rule reads it; the trader steps as a replay)
        await replay_day(tr, tr.view)
        return await _trades()

    trades = run(go())
    assert seen and all(s[0] is book_expected for s in seen)
    if book_expected:
        assert trades == [] and all(not s[1]["ok"] and s[1]["detail"] == "unknown: the quote has no bid and ask" for s in seen)
    else:
        assert trades and all(s[1]["ok"] for s in seen)


# --- 6. stale quotes at a stop entry's fire, a resting limit's fill and the re-check ------------------------------------------


@pytest.mark.parametrize("age,fills", [(300, False), (None, False), (2, True)], ids=["5-minutes-old", "no-time", "fresh"])
def test_a_live_stop_entry_fires_only_on_a_fresh_quote(age, fills):
    async def go():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr.replay = False
        oid = await tr._place_stop(_stop_plan(tr, sid, 1000.0), 1000.0, now)

        async def quotes(keys):
            q = _quotes(1000.5)[STOCK.key]
            return {k: dataclasses.replace(q, time=None if age is None else now + 40 - age) for k in keys}

        tr.view.quotes = quotes
        tr.view.ranges = lambda keys: {}
        await tr._work_pending(now + 40)  # crossed: 1000.5 is over the 1000 trigger
        return tr, oid, await _order(oid)

    tr, oid, order = run(go())
    assert oid not in tr.pending
    if fills:
        assert len(tr.positions) == 1 and order.status == "filled"
    else:
        assert tr.positions == {} and order.status == "rejected" and order.reason.startswith("no fresh quote when the price was crossed (AAA: the quote")
        assert ("no trade time" if age is None else "300 s old (most 30 s)") in order.reason


def test_a_resting_limit_is_not_filled_on_a_stale_quote_and_fills_on_a_fresh_one():
    async def go():
        tr = _trader()
        tr.replay = False
        tr.view.advance(NOW)
        plan = _plan(tr, "test-breakout", broker="paper", boid=None, limit=995.0)
        oid = await _rest(tr, None, plan)
        box = {"time": NOW - 300}

        async def quotes(keys):
            return {k: dataclasses.replace(_quotes(994.0)[STOCK.key], time=box["time"]) for k in keys}  # the ask (994.05) reaches the limit

        tr.view.quotes = quotes
        tr.view.ranges = lambda keys: {}
        await tr._work_pending(NOW)
        await tr._work_pending(NOW + 5)
        held = (oid in tr.pending, dict(tr.positions), tr.counts["limit fill held: stale quote"], list(plan["d"]["notes"]))
        box["time"] = NOW + 9
        await tr._work_pending(NOW + 10)
        return tr, oid, held

    tr, oid, (waiting, positions, held, notes) = run(go())
    assert waiting and positions == {} and held == 2
    assert sum(1 for n in notes if n.startswith("limit not filled on a stale quote (the quote is 300 s old")) == 1
    assert oid not in tr.pending and len(tr.positions) == 1  # filled once the quote is fresh


def test_the_recheck_before_a_waiting_entry_treats_a_quote_without_a_time_as_stale():
    sent = []

    async def go():
        tr = _trader()
        tr.view.advance(NOW)

        async def send(plan, now, brk, tq):
            sent.append(plan["idem"])
            return "sent"

        tr._send_entry = send
        out = {}
        for idem, t in (("no-time", None), ("fresh", NOW - 1)):
            q = dataclasses.replace(_quotes(995.0)[STOCK.key], time=t)
            plan = _plan(tr, "test-breakout", broker="paper", boid=idem, limit=995.0)
            plan.update(entry_u=995.0, tq=q, since=NOW, rc=_candidate(entry=995.0, stop=980.0, target=1025.0, margin_per_unit=995.0, risk_per_unit=15.0,
                                                                    reward_per_unit=30.0, spread_bps=1.0, quote_age_s=1.0))
            tr._quotes[STOCK.key] = q
            out[idem] = (await tr._execute(plan, NOW, recheck=True), plan["d"].get("checks"))
        return tr, out

    tr, out = run(go())
    assert out["fresh"][0] == "sent" and sent == ["sig-fresh"]
    result, checks = out["no-time"]
    fresh = next(x for x in checks if x["check"] == "Fresh price")
    assert result is None and fresh == {"check": "Fresh price", "ok": False, "detail": "no price"} and tr.counts["rejected: risk"] == 1


# --- 7. models wait for the owner's approval (MODEL_AUTO_PROMOTE off) ---------------------------------------------------------


@pytest.fixture
def no_auto_promote(monkeypatch):
    monkeypatch.setattr(config, "MODEL_AUTO_PROMOTE", False, raising=False)  # the default (raising=False: the same test runs on older code)
    monkeypatch.setattr(pl, "DATA_SYMBOLS", ["AAA.NS", "BBBB.NS"])


def test_the_switch_is_strict_and_off_by_default(monkeypatch):
    for value, on in (("1", True), ("on", True), ("TRUE", True), ("yes", True), ("", False), ("0", False), ("enabled", False), ("2", False)):
        monkeypatch.setenv("MODEL_AUTO_PROMOTE", value)
        assert config._strict_on("MODEL_AUTO_PROMOTE") is on
    monkeypatch.delenv("MODEL_AUTO_PROMOTE", raising=False)
    assert config._strict_on("MODEL_AUTO_PROMOTE") is False
    assert config.MODEL_AUTO_PROMOTE is False  # the tests' environment does not set it: off, the default


def test_a_passing_direction_model_waits_for_approval_and_a_failing_champion_is_still_retired(no_auto_promote):
    changed = []

    async def go():
        ml = PipeML()
        p = _pipes(ml, on_change=lambda: changed.append(1))
        first = await p.run("direction", "manual")
        rec1, used1, waiting = await p.record("direction"), await p.in_use(), await p.candidates()
        approved = await p.decide("direction", "5m", True, by="owner-test", note="checked the scores")
        rejected = await p.decide("direction", "15m", False, by="owner-test")
        rec2, used2 = await p.record("direction"), await p.in_use()
        ml.pooled = _direction_result(0.700, champion=0.70, on_champion_rows=0.70)  # the champion no longer beats the base rate
        second = await p.run("direction")
        return first, rec1, used1, waiting, approved, rejected, rec2, used2, second, await p.record("direction"), await p.in_use()

    first, rec1, used1, waiting, approved, rejected, rec2, used2, second, rec3, used3 = run(go())
    assert first["decision"] == "candidate pending" and rec1["champion"] == {} and rec1["state"] == "candidate pending" and "direction" not in used1
    assert set(rec1["pending"]) == {"5m", "15m"} and rec1["pending"]["5m"]["candidate"]["ahead"] == 6 and rec1["pending"]["5m"]["at"]
    assert rec1["pending"]["5m"]["metrics"] and rec1["pending"]["5m"]["why"] and "MODEL_AUTO_PROMOTE is off" in rec1["pending"]["5m"]["state"]
    assert {(c["pipeline"], c["slot"]) for c in waiting} == {("direction", "5m"), ("direction", "15m")}
    assert approved["decision"] == "approved" and approved["by"] == "owner-test" and approved["champion"]["id"] == rec1["pending"]["5m"]["candidate"]["id"]
    assert rejected["decision"] == "rejected" and set(rec2["champion"]) == {"5m"} and rec2["pending"] == {} and used2["direction"] == rec2["champion"]
    assert [d["decision"] for d in rec2["decisions"]] == ["approved", "rejected"]
    assert changed == [1, 1]  # the traders were told when the owner approved, and when the champion was retired; never for a candidate
    assert second["decision"] == "retired" and rec3["champion"] == {} and "direction" not in used3


def test_a_passing_market_model_waits_for_approval_and_is_retired_by_itself_when_it_fails(no_auto_promote):
    async def go():
        ml = PipeML()
        p = _pipes(ml)
        ml.holdouts = {"hmm": {"beats_gaussian": True, "better": True, "candidate": -1.1, "gaussian": -1.3}}
        first = await p.run("hmm")
        rec1 = await p.record("hmm")
        with pytest.raises(pl.PipelineError) as none_waiting:
            await p.decide("hmm", "5m", True)
        await p.decide("hmm", "nifty", True)
        rec2 = await p.record("hmm")
        ml.holdouts = {"hmm": {"beats_gaussian": False, "champion_beats_gaussian": False, "better": False}}
        second = await p.run("hmm")
        return first, rec1, none_waiting.value, rec2, second, await p.record("hmm")

    first, rec1, none_waiting, rec2, second, rec3 = run(go())
    assert first["decision"] == "candidate pending" and rec1["champion"] == {} and set(rec1["pending"]) == {"nifty"}
    assert none_waiting.status == 404
    assert rec2["champion"]["nifty"]["id"] == rec1["pending"]["nifty"]["candidate"]["id"] and rec2["pending"] == {}
    assert second["decision"] == "retired" and rec3["champion"] == {}


class FairOutcomeML(OutcomeML):
    async def outcome_score(self, model_id, rows) -> dict:
        if self.champion_probs == "fair":  # beats the base rate, but not the new model
            return {"probs": [0.65 if r["s_rsi"] > 50 else 0.35 for r in rows]}
        if self.champion_probs == "wrong":  # worse than the base rate
            return {"probs": [0.3 if r["s_rsi"] > 50 else 0.7 for r in rows]}
        return await super().outcome_score(model_id, rows)


def test_the_trade_outcome_model_waits_for_approval_and_a_failing_champion_is_still_dropped(no_auto_promote):
    async def go():
        ml = FairOutcomeML()
        m = MetaModel(ml, store.Cache())
        first = await m.check(_samples(100, 1000.0))
        before = await m.win_chance(_samples(100, 1000.0), _samples(1, 1.0)[0])
        approved = await m.approve("owner-test", "looks right")
        after = await m.win_chance(_samples(100, 1000.0), _samples(1, 1.0)[0])
        champ = dict(m.status["champion"])
        later = _samples(100, 1000.0) + _samples(30, champ["at"] + 10)
        ml.champion_probs = "fair"
        kept = dict(await m.check(later))
        ml.champion_probs = "wrong"  # the champion no longer beats the base rate on the newest trades
        dropped = dict(await m.check(later))
        rejected = await m.reject("owner-test")
        return first, before, approved, after, champ, kept, dropped, rejected, m.status

    first, before, approved, after, champ, kept, dropped, rejected, st = run(go())
    assert first["useful"] is False and first["model_id"] is None and first["champion"] is None and first["state"] == "no edge"
    assert first["pending"]["model_id"] == "outcome-2" and "waits for your approval" in first["decision"] and before is None
    assert approved["decision"] == "approved" and champ["model_id"] == "outcome-2" and after == 0.5
    assert kept["useful"] and kept["model_id"] == "outcome-2" and kept["champion"]["model_id"] == "outcome-2"
    assert kept["pending"]["model_id"] == "outcome-4" and kept["decision"].endswith("the champion stays in use")
    assert dropped["useful"] is False and dropped["model_id"] is None and "no longer beats the base rate" in dropped["decision"]
    assert rejected["decision"] == "rejected" and st["pending"] is None and [d["decision"] for d in st["decisions"]] == ["approved", "rejected"]


def test_with_auto_promote_on_a_passing_model_takes_over_by_itself(monkeypatch):
    monkeypatch.setattr(config, "MODEL_AUTO_PROMOTE", True, raising=False)
    monkeypatch.setattr(pl, "DATA_SYMBOLS", ["AAA.NS", "BBBB.NS"])

    async def go():
        p = _pipes(PipeML())
        m = MetaModel(OutcomeML(), store.Cache())
        return await p.run("direction"), await p.record("direction"), await m.check(_samples(100, 1000.0))

    run_, rec, st = run(go())
    assert run_["decision"] == "promoted" and set(rec["champion"]) == {"5m", "15m"} and rec["pending"] == {}
    assert st["useful"] and st["model_id"] == "outcome-2" and not st.get("pending")


def test_the_owner_lists_approves_and_rejects_candidates_through_the_api(client):
    m = client.app.state.trading
    cand = {"candidate": {"id": "pooled-00000000000000aa", "ahead": 6}, "metrics": {"lightgbm": {"log_loss": 0.69}}, "at": 1.0, "why": "beats the base rate",
            "replaces": None, "state": "waiting for the owner's approval (MODEL_AUTO_PROMOTE is off)"}
    client.portal.call(m.pipelines._save, {"key": "direction", "state": "candidate pending", "champion": {}, "pending": {"5m": cand, "15m": cand}})
    m.meta.status, m.meta._loaded = {"state": "no edge", "useful": False, "model_id": None, "pending": {"model_id": "outcome-9", "auc": 0.7, "at": 1.0}}, True
    r = client.get("/v1/trading/pipelines/candidates", headers=KEY)
    assert r.status_code == 200 and r.json()["auto_promote"] is False
    assert {(c["pipeline"], c["slot"]) for c in r.json()["candidates"]} == {("direction", "5m"), ("direction", "15m"), ("trade_outcome", "all")}
    r = client.post("/v1/trading/pipelines/direction/candidates/5m/approve", json={"by": "owner-test", "note": "ok"}, headers=KEY)
    assert r.status_code == 200 and r.json()["champion"]["id"] == "pooled-00000000000000aa" and r.json()["decision"] == "approved"
    r = client.post("/v1/trading/pipelines/direction/candidates/15m/reject", json={}, headers=KEY)
    assert r.status_code == 200 and r.json()["decision"] == "rejected" and r.json()["champion"] is None
    assert client.post("/v1/trading/pipelines/direction/candidates/5m/approve", json={}, headers=KEY).status_code == 404  # decided already
    assert client.post("/v1/trading/pipelines/nope/candidates/5m/approve", json={}, headers=KEY).status_code == 404
    r = client.post("/v1/trading/pipelines/trade_outcome/candidates/all/approve", json={"by": "owner-test"}, headers=KEY)
    assert r.status_code == 200 and m.meta.status["model_id"] == "outcome-9" and m.meta.status["useful"] is True
    assert client.post("/v1/trading/pipelines/trade_outcome/candidates/all/reject", json={}, headers=KEY).status_code == 404  # none waiting now
    assert [c["pipeline"] for c in client.get("/v1/trading/pipelines/candidates", headers=KEY).json()["candidates"]] == []
    rec = client.get("/v1/trading/pipelines", headers=KEY).json()
    assert next(p for p in rec["pipelines"] if p["key"] == "direction")["state"] == "ok"
    assert client.post("/v1/trading/pipelines/direction/candidates/5m/approve", json={}).status_code == 401
    assert client.get("/v1/trading/pipelines/candidates").status_code == 401
