"""Phase 3.2 of the options trial (app/trading/opt_trial.py; the external review, items P0.2 and P0.4).

P0.2: an entry is never filled outside its strategy's own entry window. A strategy decides inside its window (its
decide() in opt_strats.py, never changed); its entry then waits (Upstox's margin calculator, each leg's own read) and the
fill is checked again on the clock immediately before each leg: the strategy's own last entry minute
(opt_trial.last_entry_min, read from the strategy), the trial's window, the lease, the futures' and the leg's data age.

P0.4: the paper book and the trade-intelligence records are crash-consistent: the paper fill, the fenced write of its
book (the exits' books before any entry waits), and only then its records (note_trade_open / close, a signal's trade,
UNRESOLVED_EXIT, the owner's exit); a write refused drops them, counted.

The market is test_opt_trial's fake (the real chain of 23 Dec 2026, premiums moved by delta): a harness for the trial's
mechanics; no rule, entry, stop, target or size of any strategy is changed or tested for profitability."""

from __future__ import annotations

import asyncio
import copy
import inspect
import time
from types import SimpleNamespace

import pytest

from app.trading import opt_strats as S, opt_trial as O, store

from .conftest import run
from .test_opt_trial import DAY, F0, SID, LeaseCache, daily_rows, ep, history, run_day, session, trial_with
from .test_opt_trial_safety import Died, FencedCache, LoggedCache, Notes, Shared, SlowFeed, _SellPut, book_writes, strats, ticks

D_ = DAY.isoformat()
EXEC = ("note_trade_open", "note_trade_close", "note_unresolved", "note_event")


class HookFeed(SlowFeed):
    """SlowFeed (Upstox's margin calculator, its `advance` / `during`) whose n-th one-contract read (an entry's leg, in
    fill order) and n-th margin call can each run a coroutine function first (on_leg[n], on_margin[n])."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.on_leg, self.on_margin, self.leg_reads, self.margins = {}, {}, 0, 0

    async def quotes(self, keys):
        if len(keys) == 1 and keys[0] in self.by_key:
            self.leg_reads += 1
            hook = self.on_leg.pop(self.leg_reads, None)
            if hook is not None:
                await hook()
        return await super().quotes(keys)

    async def margin(self, legs):
        self.margins += 1
        hook = self.on_margin.pop(self.margins, None)
        if hook is not None:
            await hook()
        return await super().margin(legs)


class _SellPut2(_SellPut):
    sid = "t-sell-put-2"


class Timeline:
    """One log for the books' writes and the records handed to the recorder: (what, key or note name, data)."""

    def __init__(self) -> None:
        self.log = []


class TNotes(Notes):
    """The recorder stand-in, each note also on the timeline."""

    def __init__(self, tl: Timeline) -> None:
        super().__init__()
        self.tl = tl

    def __getattr__(self, name):
        def note(*a):
            self.calls.append((name, a))
            self.tl.log.append(("note", name, a))

        return note


class TFencedCache(FencedCache):
    """FencedCache, each book write that went in on the timeline (with the book as written); before_put: a coroutine
    function run once just before the next fenced write (another instance takes the lease meanwhile)."""

    def __init__(self, shared, name, tl: Timeline) -> None:
        super().__init__(shared, name)
        self.tl, self.before_put = tl, None

    async def put_fenced(self, key, value, lease_key, owner, epoch):
        if self.before_put is not None:
            hook, self.before_put = self.before_put, None
            await hook()
        ok = await super().put_fenced(key, value, lease_key, owner, epoch)
        if ok:
            self.tl.log.append(("write", key, copy.deepcopy(value)))
        return ok


def names(notes, sid=None):
    return [n for n, a in notes.calls if n in EXEC + ("note_signal_result",) and (sid is None or _sid_of(n, a) == sid)]


def _sid_of(name, a):
    return None if name == "note_signal_result" else a[0]


# --- P0.2: each strategy's own window ----------------------------------------------------------------------------------


EXPECTED_LAST = {  # each configuration's last entry minute, as its decide() in opt_strats.py has it (its last minute included)
    "opt-pdh-pdl": "14:30", "opt-swing-structure": "14:30", "opt-orb-30": "13:30", "opt-straddle-920-sl25": "09:25",
    "opt-straddle-920-sl40": "09:25", "opt-straddle-1200-sl25": "12:05", "opt-ema-vwap": "14:45", "opt-supertrend-ema": "14:30",
    "opt-sweep-choch": "14:30", "opt-smc-fvg": "14:30", "opt-volume-profile": "14:30", "opt-vwap-rejection": "14:30",
    "opt-bull-call-spread": "13:00", "opt-bear-put-spread": "13:00", "opt-iron-condor": "09:50", "opt-iron-fly": "09:40",
}


def test_every_one_of_the_sixteen_configurations_has_an_entry_deadline_read_from_its_own_rules():
    assert len(S.IDS) == 16 and set(S.IDS) == set(EXPECTED_LAST)
    for sid in S.IDS:
        s = S.ALL[sid]
        last = O.last_entry_min(s)
        assert last is not None, f"{sid}: no entry deadline: the execution guard cannot check its window (give last_entry_min one)"
        src = inspect.getsource(type(s).decide)  # its own decide() (inherited for the experimental rules)
        rules = " ".join(s.rules.values())  # its published rules
        if sid in O.LITERAL_LAST_ENTRY:  # a window written as numbers inside decide(): the same number there and in its rules
            assert f"m({last // 60}, {last % 60})" in src, sid
            assert O.hhmm(last) in rules, sid
        elif hasattr(s, "entry_min"):  # the straddles: "the entry time was missed" after entry_min + 5
            assert last == s.entry_min + 5 and "c.minute > self.entry_min + 5" in src and f"at {O.hhmm(s.entry_min)}" in rules, sid
        elif hasattr(s, "ENTRY"):  # the iron condor and the iron fly: likewise after ENTRY + 5
            assert last == s.ENTRY + 5 and "c.minute > self.ENTRY + 5" in src and O.hhmm(s.ENTRY) in rules, sid
        elif hasattr(s, "LAST"):  # the EMA + VWAP scalp: a 1-minute close START..LAST
            assert last == s.LAST and "self.LAST" in src and f"{O.hhmm(s.START)}-{O.hhmm(last)}" in rules, sid
        else:  # the experimental rules and the debit spreads: window(c, start, last)
            assert last == s.last and "window(c, self.start, self.last)" in src and f"{O.hhmm(s.start)}-{O.hhmm(last)}" in rules, sid
        assert last < min(s.exit_min, O.FLAT_MIN), sid  # inside the trial's own window
    assert {sid: O.hhmm(O.last_entry_min(S.ALL[sid])) for sid in S.IDS} == EXPECTED_LAST
    # the timed ones on their own decide(): a look in the last minute is in time, the next one "missed"
    for sid in ("opt-straddle-920-sl25", "opt-straddle-920-sl40", "opt-straddle-1200-sl25", "opt-iron-condor", "opt-iron-fly"):
        s, last = S.ALL[sid], O.last_entry_min(S.ALL[sid])
        st_in, st_out = {}, {}
        s.decide(SimpleNamespace(minute=last, today=[]), st_in)
        s.decide(SimpleNamespace(minute=last + 1, today=[]), st_out)
        assert not str(st_in.get("skipped") or "").startswith("the entry time was missed"), sid
        assert st_out["skipped"].startswith("the entry time was missed"), sid
    # a harness strategy without a window of its own: only the trial's window applies
    assert O.last_entry_min(_SellPut()) is None


def test_the_guard_lets_each_strategy_fill_in_its_last_entry_minute_and_refuses_the_next_one_final():
    tr = O.OptionsTrial(None, LeaseCache())
    midnight = ep(DAY, 0, 0, 0)
    for sid in S.IDS:
        s = S.ALL[sid]
        h, mi = map(int, EXPECTED_LAST[sid].split(":"))
        last = h * 60 + mi
        for t, ok in ((midnight + last * 60 + 59, True), (midnight + (last + 1) * 60, False)):
            ctx = SimpleNamespace(day=D_, now=t - 3.0, ltp_time=t - 1.0)  # decided 3 s before, the futures fresh
            tr._t_now, tr._t_mono = t, time.monotonic()
            late = tr._late(s, ctx)
            if ok:
                assert late is None, (sid, late)
            else:  # before: None (only min(its exit time, FLAT_MIN) was checked)
                assert late is not None and late[1] is True, (sid, late)
                assert late[0].startswith(f"no entry at or after {O.hhmm(last + 1)}: the strategy's own entry window (to {O.hhmm(last)}) passed"), sid
                assert O.skip_status(late[0]) == "OUTSIDE_ENTRY_WINDOW", sid


def test_the_920_straddle_decided_at_092558_with_upstox_answering_at_092604_is_never_filled_outside_its_window():
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, SID)
    tr.intel = notes = Notes()
    feed.trial = tr
    feed.advance = 6.0  # Upstox's margin answer takes 6 s on the trial's clock: 09:25:58 -> 09:26:04
    run_day(tr, feed, frm=(9, 25, 58), to=(9, 25, 58))
    b = tr.books[SID]
    assert len(feed.asked) == 1  # decided at 09:25:58, inside its window (09:20 + 5 minutes), and Upstox asked
    assert O.minute_of(feed.waits[0][1]) == 9 * 60 + 26
    assert b["position"] is None and b["trades"] == [] and feed.leg_reads == 0  # before: filled at 09:26:04, outside its window
    why = b["rejected"][D_][-1]["why"]
    assert why.startswith("no entry at or after 09:26: the strategy's own entry window (to 09:25) passed while the entry waited")
    assert "decided 09:25:58, now 09:26:04" in why and O.skip_status(why) == "OUTSIDE_ENTRY_WINDOW"
    st = b["state"][D_]
    assert st["done"] and st["skipped"] == why  # final: the signal is spent, as a look after 09:25 would have skipped it
    assert ("OUTSIDE_ENTRY_WINDOW", why) in notes.evals(SID)
    res = [a for n, a in notes.calls if n == "note_signal_result"]
    assert len(res) == 1 and res[0][1] is None and res[0][2] == why and res[0][3] is True
    assert not [n for n, _ in notes.calls if n in ("note_trade_open", "note_trade_close")]
    run_day(tr, feed, frm=(9, 26, 5), to=(9, 30, 0))
    assert b["position"] is None and b["trades"] == [] and len(feed.asked) == 1  # never tried again


def test_a_window_that_passes_while_the_legs_are_read_refuses_the_entry_before_its_first_fill():
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, SID)
    tr.intel = notes = Notes()
    feed.trial = tr

    async def slow_read():  # the first leg's read takes 15 s on the trial's clock: 09:25:50 -> 09:26:05
        tr._t_now += 15.0

    feed.on_leg[1] = slow_read
    run_day(tr, feed, frm=(9, 25, 50), to=(9, 25, 50))
    b = tr.books[SID]
    assert len(feed.asked) == 1 and feed.leg_reads == 1  # Upstox answered at once (09:25:50), the first leg was read, nothing more
    assert b["position"] is None and b["trades"] == []  # before: both legs filled at 09:26:05 (its quote 16 s old: fresh)
    why = b["rejected"][D_][-1]["why"]
    assert why.startswith("no entry at or after 09:26: the strategy's own entry window (to 09:25) passed while the entry waited")
    assert b["state"][D_]["skipped"] == why and O.skip_status(why) == "OUTSIDE_ENTRY_WINDOW"
    assert not [n for n, _ in notes.calls if n in ("note_trade_open", "note_trade_close")]


def test_a_lease_lost_between_two_legs_unwinds_the_filled_leg_as_an_entry_not_completed_and_nothing_is_written_or_recorded():
    sh = Shared()
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    a = trial_with(feed, SID, cache=FencedCache(sh, "A"))
    a.intel = notes = Notes()
    b = O.OptionsTrial(feed, FencedCache(sh, "B"))
    feed.trial = a
    took = []

    async def b_takes_the_books():  # A's lease record ran out (its renewal did not land): B takes it between A's two legs
        sh.d[O.LEASE_KEY]["until"] = 0.0
        took.append(await b.lease(feed.now))

    feed.on_leg[2] = b_takes_the_books
    mark = len(sh.writes)
    run_day(a, feed, frm=(9, 20, 0), to=(9, 20, 0))
    assert took == [True] and a.status["lease"] == O.LEASE_LOST
    mem = a.books[SID]  # A's books in memory (read again before any further use): the entry not completed, as always
    assert mem["position"] is None and len(mem["trades"]) == 1  # before: both legs filled, the position open in memory
    t = mem["trades"][0]
    assert t["incomplete"] == f"entry not completed: {O.LEASE_LOST}" and len(t["legs"]) == 1
    l1 = t["legs"][0]
    assert l1["type"] == "CE" and l1["exit"] is not None and "filled legs closed" in l1["exit_reason"] and l1["exit_at"] == t["opened_at"]
    stored = sh.d[O.BOOK_KEY + SID]  # the books: nothing of it (B holds them)
    assert stored["position"] is None and stored["trades"] == [] and not book_writes(sh.writes[mark:], "A", True)
    assert not [n for n, _ in notes.calls if n in ("note_trade_open", "note_trade_close")]  # nor in trade intelligence
    assert not [a_ for n, a_ in notes.calls if n == "note_signal_result" and a_[1]]
    assert a.status["executions_not_committed"] == 3  # its open, its close, its signal's result (each dropped as it was made)
    assert a.status["executions_not_committed_last"]["records"] == [f"{SID}: note_signal_result"]


def test_futures_gone_stale_between_two_legs_unwind_the_filled_leg_through_the_entry_not_completed():
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, SID)
    tr.intel = notes = Notes()
    feed.trial = tr

    async def slow_second_read():  # the second leg's read takes 31 s: its own quote is fresh (read now), the futures' last trade not
        tr._t_now += O.STALE_S + 1
        feed.now += O.STALE_S + 1
        await tr._renew(tr._epoch)  # the lease renewed meanwhile, as its heartbeat does every POLL_S

    feed.on_leg[2] = slow_second_read
    run_day(tr, feed, frm=(9, 20, 0), to=(9, 20, 0))
    b = tr.books[SID]
    assert b["position"] is None and len(b["trades"]) == 1  # before: the second leg filled, the straddle open
    t = b["trades"][0]
    assert t["incomplete"].startswith("entry not completed: NIFTY futures' last trade is") and t["incomplete"].endswith("s old (stale)")
    assert len(t["legs"]) == 1 and t["legs"][0]["type"] == "CE" and "filled legs closed" in t["legs"][0]["exit_reason"]
    assert t["net"] == pytest.approx(t["gross"] - t["charges"]) and b["realized"] == t["net"] and O.summary(b)["incomplete_entries"] == 1
    stored = tr.cache.d[O.BOOK_KEY + SID]
    assert stored["trades"] == b["trades"] and stored["position"] is None
    assert names(notes) == ["note_trade_open", "note_trade_close", "note_signal_result"]  # as the procedure records it, once written
    assert tr.status["executions_not_committed"] == 0


def test_an_entry_inside_its_window_whose_margin_wait_stays_inside_it_is_entered_exactly_as_without_the_wait():
    def enter(advance):
        feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
        tr = trial_with(feed, SID)
        tr.intel = notes = Notes()
        feed.trial = tr
        feed.advance = advance  # 09:25:50 -> 09:25:56: still its window's last minute
        run_day(tr, feed, frm=(9, 25, 50), to=(9, 25, 50))
        return feed, tr, notes

    feed, tr, notes = enter(O.MARGIN_TIMEOUT_S)
    _, ref, ref_notes = enter(0.0)
    pos, pos0 = tr.books[SID]["position"], ref.books[SID]["position"]
    assert pos is not None and not pos.get("incomplete") and len(pos["legs"]) == 2 and feed.leg_reads == 2
    assert pos["opened_at"] == ep(DAY, 9, 25, 50) and all(O.minute_of(l["filled_at"]) == 9 * 60 + 25 for l in pos["legs"])
    assert all(l["filled_at"] >= ep(DAY, 9, 25, 56) for l in pos["legs"])  # filled after the wait, on fresh reads
    for l in pos["legs"]:
        q = feed.q(l["key"])
        assert l["entry"] == pytest.approx(round(O.walk(q.bids, l["qty"]), 2)) and l["stop"] == pytest.approx(round(l["entry"] * 1.25, 2))
    timing = ("filled_at", "decided_at", "id")
    assert [{k: v for k, v in l.items() if k not in timing} for l in pos["legs"]] == [{k: v for k, v in l.items() if k not in timing} for l in pos0["legs"]]
    assert {k: v for k, v in pos.items() if k not in timing + ("legs",)} == {k: v for k, v in pos0.items() if k not in timing + ("legs",)}
    assert pos["margin"] == 185000.0 and pos["margin_basis"] == "upstox"
    assert names(notes) == names(ref_notes) == ["note_trade_open", "note_signal_result"]
    assert not tr.books[SID].get("rejected")


# --- P0.4: the paper fill, the book's write, then the records ------------------------------------------------------------


def _straddle_and_late_seller(tl, at=9 * 60 + 40):
    sh = Shared()
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    seller = _SellPut(at=at)
    a = trial_with(feed, SID, seller.sid, cache=TFencedCache(sh, "A", tl), strategies=strats(seller))
    a.intel = notes = TNotes(tl)
    feed.trial = a
    run_day(a, feed, frm=(9, 19, 0), to=(9, 39, 30), every=30)  # the straddle sold at 09:20 and open
    assert a.books[SID]["position"] is not None and len(feed.asked) == 1
    feed.now = ep(DAY, 9, 39, 45)
    asyncio.run(a.request_exit(SID, now=feed.now))  # the owner's exit: it closes at the next look's first pass (exits)
    return sh, feed, seller, a, notes


def test_an_exit_of_the_first_pass_is_in_the_books_and_then_recorded_before_any_entry_waits():
    tl = Timeline()
    sh, feed, seller, a, notes = _straddle_and_late_seller(tl)
    seen = {}

    async def at_the_margin_call():  # the seller's entry waits for Upstox's margin answer
        seen["stored"] = copy.deepcopy(sh.d[O.BOOK_KEY + SID])
        seen["log"] = list(tl.log)

    feed.on_margin[2] = at_the_margin_call
    run_day(a, feed, frm=(9, 40, 0), to=(9, 40, 0))
    st = seen["stored"]
    assert st["position"] is None and len(st["trades"]) == 1 and st["trades"][0]["manual"]  # before: still open in the books then
    assert a.books[seller.sid]["position"] is not None  # the entry itself as before
    log = seen["log"]
    w = next(i for i, x in enumerate(log) if x[0] == "write" and x[1] == O.BOOK_KEY + SID and x[2]["trades"])
    c = next(i for i, x in enumerate(log) if x[0] == "note" and x[1] == "note_trade_close")
    assert w < c  # the close recorded after its book's write
    assert log[c][2][2] == log[w][2]["trades"][0]  # the trade recorded is the trade written
    assert [x[1] for x in log if x[0] == "note" and x[1] in EXEC] == ["note_trade_open", "note_event", "note_trade_close"]


def test_a_crash_during_a_later_entry_s_margin_wait_leaves_the_books_and_the_records_in_agreement():
    tl = Timeline()
    sh, feed, seller, a, notes = _straddle_and_late_seller(tl)
    seen = {}

    async def jump_then_die():
        seen["stored"] = copy.deepcopy(sh.d[O.BOOK_KEY + SID])
        feed.jump = 120.0  # NIFTY moves: a second close would be at other prices
        raise Died()  # the process dies inside Upstox's margin call for the seller

    feed.on_margin[2] = jump_then_die
    feed.now = ep(DAY, 9, 40, 0)
    with pytest.raises(Died):
        asyncio.run(a.tick(feed.now))
    closes = [x[2] for x in tl.log if x[0] == "note" and x[1] == "note_trade_close"]
    assert len(closes) == 1 and seen["stored"]["position"] is None  # before: recorded closed, its book still open
    rec = closes[0][2]
    assert seen["stored"]["trades"] == [rec]
    # a new instance takes the books: the trade is not closed again (at another price)
    b = O.OptionsTrial(feed, FencedCache(sh, "B"), strategies=strats(seller))
    b.intel = b_notes = Notes()
    run_day(b, feed, frm=(9, 40, 35), to=(9, 41, 0))
    bk = sh.d[O.BOOK_KEY + SID]
    assert bk["position"] is None and bk["trades"] == [rec] and bk["realized"] == rec["net"]
    assert not [x for x in b_notes.calls if x[0] == "note_trade_close" and x[1][0] == SID]
    assert sh.d[O.BOOK_KEY + seller.sid]["position"] is not None  # B made the seller's entry (A's died before its fill)


def test_on_mongodb_a_crash_during_a_later_entry_s_wait_leaves_the_close_written_before_it_is_recorded():
    async def go():
        log, tl = [], Timeline()
        feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
        seller = _SellPut(at=9 * 60 + 40)
        a = O.OptionsTrial(feed, LoggedCache("A", log), strategies=strats(seller))
        a.intel = TNotes(tl)
        feed.trial = a
        for sid in (SID, seller.sid):
            await a.set_on(sid, True, now=feed.now)
        await ticks(feed, [a], (9, 19, 0), (9, 39, 30), every=30)
        feed.now = ep(DAY, 9, 39, 45)
        await a.request_exit(SID, now=feed.now)
        seen = {}

        async def die():
            seen["stored"] = await store.Cache().get(O.BOOK_KEY + SID)
            seen["notes"] = [x[1] for x in tl.log]
            raise Died()

        feed.on_margin[2] = die
        feed.now = ep(DAY, 9, 40, 0)
        try:
            await a.tick(feed.now)
        except Died:
            pass
        assert seen["stored"]["position"] is None and len(seen["stored"]["trades"]) == 1  # in MongoDB before the entry waited
        assert "note_trade_close" in seen["notes"]
        close = next(x[2] for x in tl.log if x[1] == "note_trade_close")[2]
        stored = seen["stored"]["trades"][0]
        assert close["id"] == stored["id"] and close["net"] == stored["net"] and close["closed_at"] == stored["closed_at"]
        assert [l["exit"] for l in close["legs"]] == [l["exit"] for l in stored["legs"]]  # the trade recorded is the trade written
        return True

    assert run(go())


def test_a_book_write_refused_drops_its_executions_records_and_counts_them():
    tl = Timeline()
    sh = Shared()
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    seller = _SellPut()
    cache = TFencedCache(sh, "A", tl)
    a = trial_with(feed, seller.sid, cache=cache, strategies={seller.sid: seller})
    a.intel = notes = TNotes(tl)
    b = O.OptionsTrial(feed, FencedCache(sh, "B"), strategies={seller.sid: seller})
    feed.trial = a
    run_day(a, feed, frm=(9, 29, 0), to=(9, 29, 55))

    async def b_takes_the_books():  # just before A's write of the look lands, B holds the lease (A's record ran out)
        sh.d[O.LEASE_KEY]["until"] = 0.0
        assert await b.lease(feed.now)

    cache.before_put = b_takes_the_books
    run_day(a, feed, frm=(9, 30, 0), to=(9, 30, 0))
    assert a.status["lease"] == O.LEASE_LOST
    assert sh.d[O.BOOK_KEY + seller.sid]["position"] is None  # never written
    assert not [n for n, _ in notes.calls if n in ("note_trade_open", "note_trade_close")]  # before: the trade was recorded at its fill
    assert not [a_ for n, a_ in notes.calls if n == "note_signal_result" and a_[1]]
    assert a.status["executions_not_committed"] == 2
    assert a.status["executions_not_committed_last"]["records"] == [f"{seller.sid}: note_trade_open", f"{seller.sid}: note_signal_result"]
    assert ("TRADE_EXECUTED" in [s for s, _ in notes.evals(seller.sid)])  # the evaluation (an observation) is noted at once, as before


def test_a_lease_lost_during_a_later_entry_s_wait_drops_the_earlier_entry_s_records():
    sh = Shared()
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    s1, s2 = _SellPut(), _SellPut2()
    a = trial_with(feed, s1.sid, s2.sid, cache=FencedCache(sh, "A"), strategies={s1.sid: s1, s2.sid: s2})
    a.intel = notes = Notes()
    b = O.OptionsTrial(feed, FencedCache(sh, "B"), strategies={s1.sid: s1, s2.sid: s2})
    feed.trial = a
    run_day(a, feed, frm=(9, 29, 0), to=(9, 29, 55))

    async def b_takes_the_books():  # while the second entry waits for Upstox: B takes the lease (A's record ran out)
        sh.d[O.LEASE_KEY]["until"] = 0.0
        assert await b.lease(feed.now)

    feed.on_margin[2] = b_takes_the_books
    mark = len(sh.writes)
    run_day(a, feed, frm=(9, 30, 0), to=(9, 30, 0))
    assert len(feed.asked) == 2 and a.status["lease"] == O.LEASE_LOST
    assert not book_writes(sh.writes[mark:], "A", True) and sh.d[O.BOOK_KEY + s1.sid]["position"] is None
    assert not [n for n, _ in notes.calls if n in ("note_trade_open", "note_trade_close")]  # before: s1's trade recorded, never written
    assert a.status["executions_not_committed"] == 2
    assert O.LEASE_LOST in a.books[s2.sid]["rejected"][D_][-1]["why"]  # the second entry refused, as before


def test_an_entry_made_beside_an_open_position_is_written_then_recorded_before_the_next_entry_s_wait_ends(monkeypatch):
    monkeypatch.setattr(O, "MONITOR_S", 0.02)
    tl = Timeline()
    sh = Shared()
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    s1, s2 = _SellPut(), _SellPut2()
    a = trial_with(feed, SID, s1.sid, s2.sid, cache=TFencedCache(sh, "A", tl), strategies=strats(s1, s2))
    a.intel = TNotes(tl)
    feed.trial = a
    run_day(a, feed, frm=(9, 19, 0), to=(9, 29, 55))
    assert a.books[SID]["position"] is not None and feed.margins == 1
    seen = {}

    async def slow_answer():  # Upstox's answer for the second seller takes a while: the exits monitor runs meanwhile
        await asyncio.sleep(0.3)
        seen["stored"] = copy.deepcopy(sh.d[O.BOOK_KEY + s1.sid])
        seen["log"] = list(tl.log)

    feed.on_margin[3] = slow_answer
    run_day(a, feed, frm=(9, 30, 0), to=(9, 30, 0))
    assert seen["stored"]["position"] is not None  # the first seller's entry in the books before the second entry's wait ended
    log, key = seen["log"], O.BOOK_KEY + s1.sid
    w = next(i for i, x in enumerate(log) if x[0] == "write" and x[1] == key and x[2]["position"])
    o = next(i for i, x in enumerate(log) if x[0] == "note" and x[1] == "note_trade_open" and x[2][0] == s1.sid)
    noted, written = log[o][2][2], log[w][2]["position"]
    assert w < o and noted["id"] == written["id"] and [l["entry"] for l in noted["legs"]] == [l["entry"] for l in written["legs"]]
    assert "last_pnl" not in noted and "last_pnl" in written  # the record: the position as opened (the book was marked since, as before)
    assert a.books[s2.sid]["position"] is not None and a.status["executions_not_committed"] == 0


def test_a_normal_day_hands_over_the_same_records_each_after_its_book_s_write():
    tl = Timeline()
    sh = Shared()
    feed = HookFeed(history() + session(DAY, [F0] * 375), daily_rows())
    a = trial_with(feed, SID, cache=TFencedCache(sh, "A", tl))
    a.intel = notes = TNotes(tl)
    feed.trial = a
    run_day(a, feed, frm=(9, 19, 0), to=(9, 21, 0))
    run_day(a, feed, frm=(9, 21, 30), to=(15, 25, 0), every=30)
    b = a.books[SID]
    assert b["position"] is None and len(b["trades"]) == 1 and b["trades"][0]["exit_reason"] == "time 15:15"
    assert names(notes) == ["note_trade_open", "note_signal_result", "note_trade_close"]  # the same records, in the same order
    log = tl.log
    key = O.BOOK_KEY + SID
    opened = next(i for i, x in enumerate(log) if x[0] == "write" and x[1] == key and x[2]["position"])
    closed = next(i for i, x in enumerate(log) if x[0] == "write" and x[1] == key and x[2]["trades"])
    i_open = next(i for i, x in enumerate(log) if x[0] == "note" and x[1] == "note_trade_open")
    i_res = next(i for i, x in enumerate(log) if x[0] == "note" and x[1] == "note_signal_result")
    i_close = next(i for i, x in enumerate(log) if x[0] == "note" and x[1] == "note_trade_close")
    assert opened < i_open < i_res and closed < i_close  # before: each before its book's write
    # their arguments: as the trial had them at the execution (the position opened, the trade closed: what was written)
    _, s, pos, now, book_id, ver = log[i_open][2]
    assert s is S.ALL[SID] and pos == log[opened][2]["position"] and now == pos["opened_at"] and book_id == a.book_id(SID) and ver == O.VERSION
    assert log[i_res][2][1] == pos["id"] and log[i_res][2][2] is None and log[i_res][2][4] == pos["opened_at"]
    trade = log[i_close][2][2]
    assert trade == log[closed][2]["trades"][0] == b["trades"][0]
    # a trade's marks never before the trade itself (the recorder keeps its MFE / MAE from its note_trade_open)
    i_mark = next(i for i, x in enumerate(log) if x[0] == "note" and x[1] == "note_mark")
    assert i_open < i_mark and a.status["executions_not_committed"] == 0 and not a._outbox
