"""The options trial's execution safety (app/trading/opt_trial.py; the review of 25 Dec 2026): the open positions' exits
are checked beside the entries however long an entry waits (Upstox's margin calculator, the chain, the quotes); only
the instance holding the lease writes the books, its lease is renewed while a look runs, and one whose lease was taken
writes nothing more; an entry is checked again on the clock after its waits; a close lost in a crash is one trade
after the reload; an exit with no executable price stays UNRESOLVED_EXIT, never priced up.

The market is test_opt_trial's fake (the real chain of 23 Dec 2026, premiums moved by delta); nothing here is a test
of any strategy's profitability, and no rule of any strategy is changed."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
from datetime import date

import pytest

from app import db
from app.trading import opt_strats as S, opt_trial as O, store

from .conftest import run
from .test_opt_trial import (DAY, F0, SID, UPSTOX_ANSWER, FakeFeed, MarginFeed, daily_rows, ep, history, run_day, session,
                             trial_with)

D_ = DAY.isoformat()
NEXT = date(2026, 12, 24)  # the next session (a Thursday)


class _SellPut(S.Strategy):
    """A harness strategy (never in the trial): sells the at-the-money put once `at` is reached (a sold leg: Upstox's
    margin calculator is asked before it is filled)."""

    sid, name, short, verified = "t-sell-put", "harness", "harness", "experimental"

    def __init__(self, at: int = 9 * 60 + 30, strike: dict = None) -> None:
        self.at, self.strike = at, strike or {"atm": 0}

    def decide(self, c, st):
        if c.minute >= self.at and not st.get("done"):
            st["done"] = True
            return {"why": "harness sell", "legs": [{"type": "PE", "side": "sell", "strike": dict(self.strike)}], "dir": 1, "expiry": "nearest"}
        return None


class SlowFeed(MarginFeed):
    """The fake market with Upstox's margin calculator, whose answer can be slow: `delay` real seconds, `advance` seconds
    on the trial's own clock, `during` (a coroutine function, run once while it is awaited). NIFTY moved by `jump`
    points at once; the options' last trades `lag` seconds old."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, answer=UPSTOX_ANSWER, **k)
        self.delay, self.advance, self.during, self.jump, self.lag = 0.0, 0.0, None, 0.0, 0.0
        self.trial = None
        self.waits = []  # (start, end) of each margin call on the trial's clock

    def fut_px(self) -> float:
        return super().fut_px() + self.jump

    def q(self, key):
        out = super().q(key)
        if self.lag and key in self.by_key:
            out = dataclasses.replace(out, time=self.now - self.lag)
        return out

    async def margin(self, legs):
        self.asked.append([dict(l) for l in legs])
        t0 = self.trial.clock() if self.trial is not None else 0.0
        if self.advance and self.trial is not None:
            self.trial._t_now += self.advance  # the answer took this long on the trial's clock
        if self.during is not None:
            during, self.during = self.during, None
            await during()
        if self.delay:
            await asyncio.sleep(self.delay)
        self.waits.append((t0, self.trial.clock() if self.trial is not None else 0.0))
        return self.answer


class Notes:
    """A recorder stand-in: every note the trial hands over, kept."""

    def __init__(self) -> None:
        self.calls = []

    def __getattr__(self, name):
        def note(*a):
            self.calls.append((name, a))

        return note

    def evals(self, sid):
        return [(a[2], a[3]) for n, a in self.calls if n == "note_evaluation" and a[0] == sid]


class Shared:
    """One store for several trial instances (their own FencedCache each): its entries, the lease's epochs, each
    entry's fence, and every write as (whose, how, key, written)."""

    def __init__(self) -> None:
        self.d, self.epoch, self.fence, self.writes = {}, {}, {}, []


class FencedCache:
    """store.Cache's surface in memory, its atomic lease and fenced writes included (the MongoDB ones are tested on
    MongoDB below)."""

    def __init__(self, shared: Shared, name: str) -> None:
        self.s, self.name = shared, name

    async def get(self, key):
        return copy.deepcopy(self.s.d.get(key))

    async def put(self, key, value):
        self.s.writes.append((self.name, "put", key, True))
        self.s.d[key] = copy.deepcopy(value)

    async def prefix(self, prefix):
        return {k: copy.deepcopy(v) for k, v in self.s.d.items() if k.startswith(prefix)}

    async def drop_prefix(self, prefix, keep=()):
        ks = [k for k in self.s.d if k.startswith(prefix) and k not in keep]
        for k in ks:
            del self.s.d[k]
        return len(ks)

    def _free(self, key, owner, now) -> bool:
        cur = self.s.d.get(key) or {}
        return cur.get("owner") in (None, owner) or (cur.get("until") or 0) <= now

    async def take_lease(self, key, owner, now, until):
        if not self._free(key, owner, now):
            return False
        self.s.d[key] = {"owner": owner, "until": until, "at": now}
        return True

    async def release_lease(self, key, owner):
        if (self.s.d.get(key) or {}).get("owner") == owner:
            self.s.d[key] = {"owner": None, "until": 0, "at": 0}

    async def take_lease_fenced(self, key, owner, now, until):
        if not self._free(key, owner, now):
            return None
        mine = (self.s.d.get(key) or {}).get("owner") == owner
        self.s.epoch[key] = self.s.epoch.get(key, 1) if mine else self.s.epoch.get(key, 0) + 1
        self.s.d[key] = {"owner": owner, "until": until, "at": now}
        return self.s.epoch[key]

    async def put_fenced(self, key, value, lease_key, owner, epoch):
        lease = self.s.d.get(lease_key) or {}
        ok = lease.get("owner") == owner and self.s.epoch.get(lease_key) == epoch and self.s.fence.get(key, 0) <= epoch
        self.s.writes.append((self.name, "fenced", key, ok))
        if ok:
            self.s.d[key] = copy.deepcopy(value)
            self.s.fence[key] = epoch
        return ok

    async def raise_fence(self, keys, epoch):
        for k in keys:
            if k in self.s.d:
                self.s.fence[k] = max(self.s.fence.get(k, 0), epoch)


class LoggedCache(store.Cache):
    """store.Cache on MongoDB, each write of this instance logged as (whose, how, key, written)."""

    def __init__(self, name: str, log: list) -> None:
        self.name, self.log = name, log

    async def put(self, key, value):
        await super().put(key, value)
        self.log.append((self.name, "put", key, True))

    async def put_fenced(self, key, value, lease_key, owner, epoch):
        ok = await super().put_fenced(key, value, lease_key, owner, epoch)
        self.log.append((self.name, "fenced", key, ok))
        return ok


async def ticks(feed, trials, frm, to, every: float = 5.0, day: date = DAY) -> None:
    t, end = ep(day, *frm), ep(day, *to)
    while t <= end:
        feed.now = t
        for tr in trials:
            try:  # as the trial's own loop: a failed look is counted and the next one goes on
                await tr.tick(t)
            except Exception as exc:  # noqa: BLE001
                tr.status["errors"] += 1
                tr.status["last_error"] = str(exc)
        t += every


def book_writes(log, who=None, written=None):
    return [w for w in log if w[2].startswith(O.BOOK_KEY) and (who is None or w[0] == who) and (written is None or w[3] == written)]


def strats(*extra):
    return {SID: S.ALL[SID], **{s.sid: s for s in extra}}


def leg(pos_or_trade, t):
    return next(l for l in pos_or_trade["legs"] if l["type"] == t)


# --- 1. the exits are checked beside the entries ------------------------------------------------------------------------


def test_a_margin_call_slower_than_three_looks_never_delays_the_exits_of_an_open_position(monkeypatch):
    monkeypatch.setattr(O, "POLL_S", 0.05)
    monkeypatch.setattr(O, "MONITOR_S", 0.05)
    feed = SlowFeed(history() + session(DAY, [F0] * 375), daily_rows())
    seller = _SellPut()
    tr = trial_with(feed, SID, seller.sid, strategies=strats(seller))
    feed.trial = tr
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 29, 55))
    b = tr.books[SID]
    assert b["position"] is not None and tr.books[seller.sid]["position"] is None
    ce = leg(b["position"], "CE")
    feed.delay = 10 * O.POLL_S  # Upstox's margin answer for the seller takes ten looks' time

    async def nifty_jumps():  # while it is awaited, the call's offer goes through its stop
        feed.jump = 300.0

    feed.during = nifty_jumps
    m0 = tr.status.get("monitors") or 0
    run_day(tr, feed, frm=(9, 30, 0), to=(9, 30, 0))
    w0, w1 = feed.waits[-1]
    assert w1 - w0 >= 3 * O.POLL_S
    assert ce.get("exit") is not None and ce["exit_reason"].startswith("leg stop"), b["events"][-3:]
    assert w0 <= ce["exit_decided_at"] <= ce["exit_filled_at"] < w1  # decided and closed while the margin call was still awaited
    assert ce["exit"] == pytest.approx(feed.q(ce["key"]).asks[0][0])  # at its offer then, never at the stop
    assert (tr.status.get("monitors") or 0) - m0 >= 3  # the open position looked at again every MONITOR_S meanwhile
    assert tr.books[seller.sid]["position"] is not None  # the entry itself goes on as before
    assert leg(b["position"], "PE").get("exit") is None  # the put's own stop was not crossed


def test_the_next_look_comes_at_most_monitor_s_after_the_last_exit_check_while_a_position_is_open():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 21, 0))
    assert tr.books[SID]["position"] is not None
    import time as _t

    tr._exits_mono = _t.monotonic() - (O.MONITOR_S - 1.0)  # a look whose entries took long: its exits were checked MONITOR_S - 1 s ago
    assert tr.next_wait(O.POLL_S) <= 1.0
    tr._exits_mono = _t.monotonic()
    assert tr.next_wait(O.POLL_S) == pytest.approx(O.POLL_S, abs=0.05)
    assert tr.next_wait(30.0) <= O.MONITOR_S  # never longer while a position is open
    tr._exits_mono = None  # outside the session's looks: as before
    assert tr.next_wait(30.0) == 30.0


# --- 3. an entry checked again after its waits -------------------------------------------------------------------------


def test_an_entry_whose_window_closed_while_its_margin_was_awaited_is_refused():
    feed = SlowFeed(history() + session(DAY, [F0] * 375), daily_rows())
    late = _SellPut(at=15 * 60 + 14)  # its exit time is the published square-off, 15:15
    tr = trial_with(feed, late.sid, strategies={late.sid: late})
    tr.intel = notes = Notes()
    feed.trial = tr
    feed.advance = O.MARGIN_TIMEOUT_S  # the answer takes 6 s: the clock passes 15:15 meanwhile
    run_day(tr, feed, frm=(15, 14, 57), to=(15, 14, 57))
    b = tr.books[late.sid]
    assert len(feed.asked) == 1
    assert b["position"] is None and b["trades"] == []  # before: entered at 15:15:03, after its own exit time
    why = b["rejected"][D_][-1]["why"]
    assert why.startswith("no entry at or after 15:15") and b["state"][D_]["skipped"].startswith("no entry at or after 15:15")
    assert ("OUTSIDE_ENTRY_WINDOW", b["state"][D_]["skipped"]) in notes.evals(late.sid)
    assert O.skip_status(why) == "OUTSIDE_ENTRY_WINDOW"


def test_leg_quotes_are_aged_on_the_clock_after_the_margin_wait_and_the_fill_is_on_a_fresh_read():
    feed = SlowFeed(history() + session(DAY, [F0] * 375), daily_rows())
    seller = _SellPut()
    tr = trial_with(feed, seller.sid, strategies={seller.sid: seller})
    tr.intel = notes = Notes()
    feed.trial = tr
    feed.lag = O.STALE_S - 5  # the options' last trades 25 s old at the look: fresh then
    feed.advance = O.MARGIN_TIMEOUT_S  # 31 s old once Upstox's margin answer is in
    run_day(tr, feed, frm=(9, 30, 0), to=(9, 30, 0))
    b = tr.books[seller.sid]
    assert len(feed.asked) == 1 and b["position"] is None  # before: filled on a quote 31 s old
    why = b["rejected"][D_][-1]["why"]
    assert "(stale)" in why and "31s old" in why and O.skip_status(why) == "STALE_DATA"
    assert any(st == "STALE_DATA" and "(stale)" in r for st, r in notes.evals(seller.sid))
    assert not b["state"][D_].get("done")  # a passing reason: the same signal is tried again at the next look
    # fresh quotes: the leg is read again after the wait and filled on that read, at its bid then (NIFTY moved meanwhile)
    feed.lag = 0.0
    planned = {}

    async def nifty_moves():
        planned.update(feed.asked[-1][0])
        feed.jump = -60.0

    feed.during = nifty_moves
    run_day(tr, feed, frm=(9, 30, 5), to=(9, 30, 5))
    pos = b["position"]
    assert pos is not None
    pe = leg(pos, "PE")
    q = feed.q(pe["key"])
    assert pe["entry"] == pytest.approx(round(O.walk(q.bids, pe["qty"]), 2)) and pe["entry"] != pytest.approx(planned["price"])
    assert pe["quote_at"] == q.time and pe["entry_at"] == ep(DAY, 9, 30, 5) and pe["filled_at"] >= ep(DAY, 9, 30, 5) + O.MARGIN_TIMEOUT_S


# --- 2. the lease: renewed while a look runs, and only its holder writes -------------------------------------------------


def test_the_lease_is_renewed_while_a_look_outlasts_it_and_no_other_instance_takes_the_books(monkeypatch):
    monkeypatch.setattr(O, "POLL_S", 0.02)  # the heartbeat's period here
    sh = Shared()
    feed = SlowFeed(history() + session(DAY, [F0] * 375), daily_rows())
    seller = _SellPut()
    a = trial_with(feed, seller.sid, cache=FencedCache(sh, "A"), strategies={seller.sid: seller})
    other = O.OptionsTrial(feed, FencedCache(sh, "B"), strategies={seller.sid: seller})
    feed.trial = a
    took = []

    async def a_long_wait():  # 45 s on A's clock (longer than its 30 s lease) while B tries to take the books
        for _ in range(9):
            a._t_now += 5.0
            await asyncio.sleep(0.06)
            took.append(await other.lease(a.clock()))

    feed.during = a_long_wait
    mark = len(sh.writes)
    asyncio.run(ticks(feed, [a], (9, 30, 0), (9, 30, 0)))
    assert len(took) == 9 and not any(took)  # before: B took the lease once A's ran out, mid-look
    assert a.status["lease"] == "this instance" and "another server instance" in other.status["lease"]
    assert sh.d[O.LEASE_KEY]["owner"] == a.me and sh.d[O.LEASE_KEY]["until"] > ep(DAY, 9, 30, 45)
    assert book_writes(sh.writes[mark:], "A", True) and not book_writes(sh.writes[mark:], written=False)  # A's own save still went in
    assert not book_writes(sh.writes, "B")
    # the futures' last trade was read 46 s before the fill would have been: the entry is refused, tried again
    assert "NIFTY futures' last trade" in a.books[seller.sid]["rejected"][D_][-1]["why"]


def _takeover(feed, a, b, log_mark, jump_after=True):
    """While A's entry waits for Upstox's margin answer, A's lease runs out and B takes the books; then NIFTY jumps,
    so that A (not knowing yet) closes the straddle's call in memory and tries to write it."""

    async def during():
        feed.delay = 0.0
        t = a._lease_until + 1.0
        feed.now = t
        log_mark.append(t)
        await b.tick(t)
        if jump_after:
            feed.jump = 300.0
            await asyncio.sleep(0.15)  # A's exits monitor runs meanwhile (MONITOR_S is small here)

    return during


def _check_takeover(a, b, stored, log, mark, seller):
    after = log[mark:]
    assert not book_writes(after, "A", True)  # nothing of A's is written once B holds the lease
    assert book_writes(after, "B", True)
    assert book_writes(after, "A", False)  # A tried (its monitor's exit) and was refused
    assert b.status["lease"] == "this instance" and a.status["lease"] == O.LEASE_LOST
    for sid in (SID, seller.sid):
        assert stored[sid] == b.books[sid], sid  # the books are B's
    st = stored[SID]
    assert leg(st["position"], "CE").get("exit") is None  # A's close in memory never reached the books
    assert stored[seller.sid]["position"]["opened_at"] > ep(DAY, 9, 30, 0)  # B's own entry; A's was refused (it lost the lease)
    assert O.LEASE_LOST in a.books[seller.sid]["rejected"][D_][-1]["why"] or not a.loaded


def test_two_trials_on_one_store_only_the_lease_holder_writes_and_one_whose_lease_was_taken_mid_look_writes_nothing(monkeypatch):
    monkeypatch.setattr(O, "MONITOR_S", 0.02)
    sh = Shared()
    feed = SlowFeed(history() + session(DAY, [F0] * 375), daily_rows())
    seller = _SellPut()
    a = trial_with(feed, SID, seller.sid, cache=FencedCache(sh, "A"), strategies=strats(seller))
    b = O.OptionsTrial(feed, FencedCache(sh, "B"), strategies=strats(seller))
    feed.trial = a
    asyncio.run(ticks(feed, [a, b], (9, 19, 0), (9, 29, 55)))
    assert a.status["lease"] == "this instance" and "another server instance" in b.status["lease"]
    assert a.books[SID]["position"] is not None
    assert not [w for w in sh.writes if w[0] == "B"]  # the instance without the lease writes nothing at all
    assert all(w[3] for w in book_writes(sh.writes, "A"))
    marks = []
    feed.during = _takeover(feed, a, b, marks)
    feed.delay = 0.5
    mark = len(sh.writes)
    asyncio.run(ticks(feed, [a], (9, 30, 0), (9, 30, 0)))
    stored = {sid: sh.d[O.BOOK_KEY + sid] for sid in (SID, seller.sid)}
    _check_takeover(a, b, stored, sh.writes, mark, seller)
    # B goes on: its own look closes the call once (at its offer then)
    asyncio.run(_b_next(feed, b, marks[0] + 5))
    ce = leg(sh.d[O.BOOK_KEY + SID]["position"], "CE")
    assert ce["exit_reason"].startswith("leg stop") and ce["exit_at"] == marks[0] + 5
    assert len([e for e in sh.d[O.BOOK_KEY + SID]["events"] if e["kind"] == "exit"]) == 1


async def _b_next(feed, b, t):
    feed.now = t
    await b.tick(t)


def test_on_mongodb_a_trial_whose_lease_was_taken_mid_look_writes_nothing(monkeypatch):
    monkeypatch.setattr(O, "MONITOR_S", 0.02)

    async def go():
        log = []
        feed = SlowFeed(history() + session(DAY, [F0] * 375), daily_rows())
        seller = _SellPut()
        a = O.OptionsTrial(feed, LoggedCache("A", log), strategies=strats(seller))
        b = O.OptionsTrial(feed, LoggedCache("B", log), strategies=strats(seller))
        feed.trial = a
        for sid in (SID, seller.sid):
            await a.set_on(sid, True, now=feed.now)
        await ticks(feed, [a, b], (9, 19, 0), (9, 29, 55))
        assert a.status["lease"] == "this instance" and "another server instance" in b.status["lease"]
        assert not [w for w in log if w[0] == "B"] and all(w[3] for w in book_writes(log, "A"))
        marks = []
        feed.during = _takeover(feed, a, b, marks)
        feed.delay = 0.5
        mark = len(log)
        await ticks(feed, [a], (9, 30, 0), (9, 30, 0))
        c = store.Cache()
        stored = {sid: await c.get(O.BOOK_KEY + sid) for sid in (SID, seller.sid)}
        _check_takeover(a, b, stored, log, mark, seller)
        lease = await db.mongo().coll(db.TradingCache.__tablename__).find_one({"_id": O.LEASE_KEY})
        assert lease["value"]["owner"] == b.me and lease["epoch"] == 2
        fence = await db.mongo().coll(db.TradingCache.__tablename__).find_one({"_id": O.BOOK_KEY + SID})
        assert fence["fence"] == 2  # every book fenced at B's epoch
        return True

    assert run(go())


def test_the_store_s_fenced_writes_on_mongodb():
    async def go():
        c = store.Cache()
        coll = db.mongo().coll(db.TradingCache.__tablename__)
        await c.put("optrial:book:x", {"v": 0})  # a book stored before fences: it loads as before and takes fenced writes
        assert await c.take_lease_fenced("L", "a", 1000.0, 1030.0) == 1
        assert await c.take_lease_fenced("L", "a", 1010.0, 1040.0) == 1  # its owner renews: the same epoch
        assert await c.take_lease_fenced("L", "b", 1020.0, 1050.0) is None  # still a's
        assert await c.put_fenced("optrial:book:x", {"v": 1}, "L", "a", 1) and await c.get("optrial:book:x") == {"v": 1}
        assert await c.put_fenced("optrial:book:new", {"v": 1}, "L", "a", 1)  # a new entry
        assert not await c.put_fenced("optrial:book:x", {"v": 9}, "L", "b", 1)  # not the holder
        assert await c.take_lease_fenced("L", "b", 1041.0, 1071.0) == 2  # expired: b takes it, the epoch goes up
        await c.raise_fence(["optrial:book:x", "optrial:book:missing"], 2)
        assert await coll.find_one({"_id": "optrial:book:missing"}) is None  # nothing made up
        assert not await c.put_fenced("optrial:book:x", {"v": 9}, "L", "a", 1)  # a lost it: refused
        assert await c.get("optrial:book:x") == {"v": 1}
        # a write of an earlier epoch is refused by the entry's own fence even when it got past the lease check (a race)
        await coll.update_one({"_id": "L"}, {"$set": {"value.owner": "a", "epoch": 1}})
        assert not await c.put_fenced("optrial:book:x", {"v": 9}, "L", "a", 1) and await c.get("optrial:book:x") == {"v": 1}
        await coll.update_one({"_id": "L"}, {"$set": {"value.owner": "b", "epoch": 2}})
        assert await c.put_fenced("optrial:book:x", {"v": 2}, "L", "b", 2)
        await c.release_lease("L", "b")
        assert (await c.get("L"))["owner"] is None
        assert await c.take_lease_fenced("L", "a", 1100.0, 1130.0) == 3  # never back to an earlier epoch
        await c.put("optrial:book:x", {"v": 3})  # an unfenced put (an instance that never held the lease) keeps the fence
        assert (await coll.find_one({"_id": "optrial:book:x"}))["fence"] == 2 and await c.get("optrial:book:x") == {"v": 3}
        res = await asyncio.gather(*(c.take_lease_fenced("L2", f"i{i}", 1000.0, 1030.0) for i in range(8)))
        assert sum(r is not None for r in res) == 1 and [r for r in res if r is not None] == [1]
        winner = f"i{next(i for i, r in enumerate(res) if r is not None)}"
        assert await c.put_fenced("optrial:book:y", {"v": 1}, "L2", winner, 1)
        assert await c.take_lease("L2", "z", 1031.0, 1061.0)  # the old take_lease (the recorder's) still works beside it ...
        assert not await c.put_fenced("optrial:book:y", {"v": 9}, "L2", winner, 1)  # ... and the earlier holder writes nothing more
        assert await c.get("optrial:book:y") == {"v": 1}
        return True

    assert run(go())


# --- crash after a close -------------------------------------------------------------------------------------------------


class Died(BaseException):
    """The process died (not an error the trial catches)."""


def test_a_close_lost_in_a_crash_before_its_save_is_one_trade_after_the_reload():
    sh = Shared()
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    a = trial_with(feed, SID, cache=FencedCache(sh, "A"))
    run_day(a, feed, frm=(9, 19, 0), to=(15, 14, 55), every=30)
    assert a.books[SID]["position"] is not None and sh.d[O.BOOK_KEY + SID]["position"] is not None
    entry_charges = sh.d[O.BOOK_KEY + SID]["charges"]

    async def died(*a_, **k):
        raise Died()

    a.save = died  # the 15:15 square-off is made in memory, and the process dies before the books are written
    with pytest.raises(Died):
        asyncio.run(a.tick(ep(DAY, 15, 15, 0)))
    lost = a.books[SID]["trades"]
    assert len(lost) == 1 and sh.d[O.BOOK_KEY + SID]["position"] is not None and sh.d[O.BOOK_KEY + SID]["trades"] == []
    b = O.OptionsTrial(feed, FencedCache(sh, "B"))
    run_day(b, feed, frm=(15, 15, 5), to=(15, 15, 25), every=5)  # A's lease (renewed at 15:15:00) still runs: B waits
    assert "another server instance" in b.status["lease"] and not book_writes(sh.writes, "B")
    run_day(b, feed, frm=(15, 15, 35), to=(15, 25, 0), every=30)  # then B takes the books and squares off itself
    bk = sh.d[O.BOOK_KEY + SID]
    assert bk == b.books[SID] and bk["position"] is None
    assert len(bk["trades"]) == 1 and bk["trades"][0]["id"] == lost[0]["id"]  # one closed trade, under the same id
    t = bk["trades"][0]
    assert bk["realized"] == t["net"] and bk["state"][D_]["trades"] == 1
    assert bk["charges"] == pytest.approx(t["charges"]) and t["charges"] > entry_charges  # each order's charges counted once
    assert all(l["exit_reason"] == "time 15:15" and l["exit_at"] >= ep(DAY, 15, 15, 35) for l in t["legs"])
    assert O.summary(bk)["trades"] == 1 and O.summary(bk)["net"] == t["net"]


def test_an_exit_made_beside_a_slow_entry_is_written_at_once_and_survives_a_crash_before_the_look_ends(monkeypatch):
    monkeypatch.setattr(O, "MONITOR_S", 0.02)
    sh = Shared()
    feed = SlowFeed(history() + session(DAY, [F0] * 375), daily_rows())
    seller = _SellPut()
    a = trial_with(feed, SID, seller.sid, cache=FencedCache(sh, "A"), strategies=strats(seller))
    feed.trial = a
    run_day(a, feed, frm=(9, 19, 0), to=(9, 29, 55))
    seen = {}

    async def jump_then_die():
        feed.jump = 300.0
        await asyncio.sleep(0.2)  # the monitor closes the call (its offer through its stop) and writes it
        seen["stored"] = copy.deepcopy(sh.d[O.BOOK_KEY + SID])
        raise Died()  # the process dies inside Upstox's margin call: the look never ends, nothing else is written

    feed.during = jump_then_die
    with pytest.raises(Died):
        asyncio.run(a.tick(ep(DAY, 9, 30, 0)))
    ce = leg(seen["stored"]["position"], "CE")
    assert ce["exit_reason"].startswith("leg stop") and ce["exit"] is not None  # before: written only at the look's end, so lost
    b = O.OptionsTrial(feed, FencedCache(sh, "B"), strategies=strats(seller))
    run_day(b, feed, frm=(9, 30, 35), to=(15, 25, 0), every=30)
    bk = sh.d[O.BOOK_KEY + SID]
    assert bk["position"] is None and len(bk["trades"]) == 1
    t = bk["trades"][0]
    assert leg(t, "CE")["exit"] == ce["exit"] and leg(t, "CE")["exit_at"] == ce["exit_at"]  # A's close, not made again
    assert leg(t, "PE")["exit_reason"] == "time 15:15"
    assert len([e for e in bk["events"] if e["kind"] == "exit"]) == 2  # one exit a leg
    assert bk["charges"] == pytest.approx(t["charges"]) and bk["realized"] == t["net"]


# --- 4. UNRESOLVED_EXIT under the monitor ----------------------------------------------------------------------------------


def test_a_square_off_with_no_price_decided_beside_a_slow_entry_stays_unresolved_and_closes_next_session(monkeypatch):
    monkeypatch.setattr(O, "MONITOR_S", 0.02)
    sh = Shared()
    feed = SlowFeed(history() + session(DAY, [F0] * 375), daily_rows())
    late = _SellPut(at=15 * 60 + 14, strike={"from_atm": -2})  # not the straddle's put (its quotes go missing below)
    a = trial_with(feed, SID, late.sid, cache=FencedCache(sh, "A"), strategies=strats(late))
    feed.trial = a
    run_day(a, feed, frm=(9, 19, 0), to=(15, 13, 30), every=30)
    pos = a.books[SID]["position"]
    assert pos is not None
    feed.dead.update(l["key"] for l in pos["legs"])  # no quote for either leg from here to the close

    async def past_1515():  # the clock passes 15:15 while the late seller's margin is awaited: the monitor squares off
        a._t_now += 6.0
        await asyncio.sleep(0.15)

    feed.during = past_1515
    asyncio.run(ticks(feed, [a], (15, 14, 57), (15, 14, 57)))
    assert all(l.get("exit") is None and l["closing"] == "time 15:15" for l in pos["legs"])  # decided, no price made up
    assert all(l["exit_decided_at"] >= ep(DAY, 15, 15, 0) for l in pos["legs"]) and pos["exit_decided_at"] >= ep(DAY, 15, 15, 0)
    assert a.books[late.sid]["position"] is None  # its window closed meanwhile: refused
    asyncio.run(ticks(feed, [a], (15, 15, 30), (15, 33, 0), every=30))
    stored = sh.d[O.BOOK_KEY + SID]
    assert stored["position"]["unresolved"]["status"] == "UNRESOLVED_EXIT" and stored["trades"] == []
    assert len([e for e in stored["events"] if e["kind"] == "unresolved"]) == 1
    asyncio.run(a.stop())
    # the next session: a new instance takes the books and closes at the first executable price, said so on the trade
    feed2 = FakeFeed(history(NEXT) + session(NEXT, [F0] * 375), daily_rows(last=DAY), day=NEXT)
    b = O.OptionsTrial(feed2, FencedCache(sh, "B"), strategies=strats(late))
    run_day(b, feed2, frm=(9, 15, 5), to=(9, 15, 5))
    bk = sh.d[O.BOOK_KEY + SID]
    assert bk["position"] is None and len(bk["trades"]) == 1
    t = bk["trades"][0]
    assert t["unresolved_exit"]["status"] == "UNRESOLVED_EXIT" and t["exit_reason"] == "time 15:15"
    for l in t["legs"]:
        assert l["exit_note"].startswith(f"UNRESOLVED_EXIT on {D_}") and l["exit_at"] == ep(NEXT, 9, 15, 5)
        assert l["exit"] == pytest.approx(feed2.q(l["key"]).asks[0][0])  # its offer then
        assert l["exit_decided_at"] < l["exit_filled_at"]  # decided on 23 Dec, filled on 24 Dec
    assert t["exit_decided_at"] == t["legs"][-1]["exit_decided_at"]


# --- the records' fields --------------------------------------------------------------------------------------------------


def test_positions_legs_and_trades_keep_their_timing_fields_and_exit_decided_at():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 21, 0))
    b = tr.books[SID]
    pos = b["position"]
    assert {"id", "decided_at", "opened_at"} <= set(pos) and b.get("uid")
    for l in pos["legs"]:
        assert {"filled_at", "quote_at", "entry_at"} <= set(l) and "exit_decided_at" not in l
    run_day(tr, feed, frm=(9, 21, 30), to=(15, 25, 0), every=30)
    t = b["trades"][0]
    assert t["exit_reason"] == "time 15:15" and t["decided_at"] == pos["decided_at"]
    for l in t["legs"]:
        assert {"exit_filled_at", "exit_quote_at", "exit_decided_at", "exit_at"} <= set(l)
        assert l["exit_at"] == ep(DAY, 15, 15, 0) and l["exit_at"] <= l["exit_decided_at"] <= l["exit_filled_at"]
        assert l["exit_decided_at"] == round(l["exit_decided_at"], 3)
    assert t["exit_decided_at"] == t["legs"][0]["exit_decided_at"]
    assert "unresolved_exit" in t and t["unresolved_exit"] is None
