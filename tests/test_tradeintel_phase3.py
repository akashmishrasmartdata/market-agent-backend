"""
Phase 3 of the owner's review of TradeIntel-Review-2 (24 Dec 2026): each fix with its failure injected.

A durability: a flush cancelled half-way, the WAL's disk failing, an older revision never over a newer one (memory and
MongoDB), two writers of one record at once, a record replayed twice or out of order, a line cut by a crash, a version-1
spool file. B execution: exits before entries with a slow entry between them, a position unresolved after the close.
C point in time: a snapshot's available_at counts the tick's own work before it. D data: the evaluation counters and
availability, the opportunity's identity (retries, gaps, decisions, restarts, the same words), the book reconciliation.
E/F research: the per-feature point in time, frozen datasets (exact rows, late trades, integrity), walk-forward folds,
the ranking's gates and out-of-sample, the condition matrix, the model interface. The archive's immutability and
restore. The routes' defaults. Nothing here changes a strategy's rules, stops, targets or sizing.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

import pytest

from app.tradeintel import analytics as A, archive as AR, durable as D, records as R, research as RS
from app.tradeintel.recorder import Recorder
from app.tradeintel.shadow import ShadowNotes
from app.tradeintel.store import MISSING, MemoryStore, MongoStore
from app.trading import opt_strats, opt_trial as O

from .conftest import KEY, confirmed, run
from .test_opt_trial import DAY, F0, FakeFeed, _BuyCall, daily_rows, ep, history, run_day, session, trial_with
from .test_tradeintel import SID, cfg, run_both, setup

D_ = DAY.isoformat()


class SlowStore(MemoryStore):
    """A database whose every write takes `delay` seconds (before it is done)."""

    def __init__(self, delay: float) -> None:
        super().__init__()
        self.delay = delay

    async def put(self, name, doc):
        await asyncio.sleep(self.delay)
        return await super().put(name, doc)


# --- A: durability ------------------------------------------------------------------------------------------------------


def test_a_flush_cancelled_half_way_loses_no_record_and_writes_each_once(tmp_path):
    st = SlowStore(0.05)
    rec = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    for i in range(6):
        rec._push("put", "trade_events", {"_id": f"e{i}", "day": D_, "at": 1.0 + i})

    async def go():
        task = asyncio.create_task(rec.flush(time.time()))
        await asyncio.sleep(0.13)  # two written, the third half-way
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        written, left = len(st.d["trade_events"]), len(rec._q)
        assert 0 < written < 6 and written + left == 6  # the one half-way stayed at the head: nothing lost
        assert [it[2]["_id"] for it in rec._q] == [f"e{i}" for i in range(written, 6)]  # in order
        await rec.flush(time.time())

    asyncio.run(go())
    assert sorted(st.d["trade_events"]) == [f"e{i}" for i in range(6)] and not rec._q
    assert rec.wal.sync() and D.read_run(str(tmp_path / rec.owner))[0] == []  # every one acked once written
    rec.wal.close()


class _FullDisk:
    def write(self, _):
        raise OSError(28, "No space left on device")

    def flush(self):
        raise OSError(28, "No space left on device")

    def fileno(self):
        raise OSError(28, "No space left on device")

    def close(self):
        pass


def test_the_wal_s_disk_full_is_said_once_and_the_records_still_reach_the_database(tmp_path):
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    rec._push("put", "trade_events", {"_id": "before", "day": D_, "at": 1.0})
    assert rec.wal.sync()
    rec.wal._f = _FullDisk()  # the disk fills up (and stays full: since 3.1 a failed WAL reopens its file and writes again)
    rec.wal._open_file = lambda path: _FullDisk()
    rec._push("put", "trade_events", {"_id": "after", "day": D_, "at": 2.0})
    rec.wal.sync()
    assert not rec.wal.ok and rec.wal.status()["failed_since"] is not None
    asyncio.run(rec.flush(time.time()))
    asyncio.run(rec.flush(time.time()))
    assert {"before", "after"} <= set(st.d["trade_events"])  # kept in memory meanwhile and written
    rows = [v for v in st.d["data_quality_events"].values() if v["kind"] == "wal_unavailable"]
    assert len(rows) == 1 and "No space left" in rows[0]["text"]
    asyncio.run(rec.flush(time.time()))
    assert len([v for v in st.d["data_quality_events"].values() if v["kind"] == "wal_unavailable"]) == 1  # said once an episode
    assert rec.status["wal"]["errors"] >= 1


def test_an_older_revision_never_replaces_a_newer_one_in_memory():
    st = MemoryStore()
    assert asyncio.run(st.put("strategy_trade_history", {"_id": "T", "net": 2.0, "_rev": 20}))
    assert asyncio.run(st.put("strategy_trade_history", {"_id": "T", "net": 1.0, "_rev": 10})) is False  # a late retry
    assert st.d["strategy_trade_history"]["T"]["net"] == 2.0
    assert asyncio.run(st.put("strategy_trade_history", {"_id": "T", "net": 2.0, "_rev": 20}))  # the same one again: fine
    assert asyncio.run(st.cas_put("strategy_trade_history", {"_id": "T", "net": 3.0, "_rev": 21}, 19)) is False  # read an older one
    assert asyncio.run(st.cas_put("strategy_trade_history", {"_id": "T", "net": 3.0, "_rev": 21}, 20))
    assert asyncio.run(st.cas_put("strategy_trade_history", {"_id": "N", "_rev": 1}, MISSING))
    assert asyncio.run(st.cas_put("strategy_trade_history", {"_id": "N", "_rev": 2}, MISSING)) is False  # someone wrote it first


def test_an_older_revision_never_replaces_a_newer_one_on_mongodb():
    async def go():
        st = MongoStore()
        await st.ensure()
        assert await st.put("strategy_trade_history", {"_id": "T", "day": D_, "net": 2.0, "_rev": 20})
        assert await st.put("strategy_trade_history", {"_id": "T", "day": D_, "net": 1.0, "_rev": 10}) is False
        assert (await st.get("strategy_trade_history", "T"))["net"] == 2.0
        assert await st.put_many("trade_events", [{"_id": "e1", "day": D_, "_rev": 5}, {"_id": "e2", "day": D_, "_rev": 5}]) == 2
        assert await st.put_many("trade_events", [{"_id": "e1", "day": D_, "_rev": 4, "x": 1}, {"_id": "e3", "day": D_, "_rev": 1}]) == 1
        assert "x" not in await st.get("trade_events", "e1")
        assert await st.cas_put("strategy_trade_history", {"_id": "T", "day": D_, "net": 3.0, "_rev": 21}, 19) is False
        assert await st.cas_put("strategy_trade_history", {"_id": "T", "day": D_, "net": 3.0, "_rev": 21}, 20)
        assert await st.cas_put("strategy_trade_history", {"_id": "T", "day": D_, "_rev": 22}, MISSING) is False

    run(go())


class RacingStore(MemoryStore):
    """Two writers read the same record before either writes (the read is held until both have read)."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = None
        self.reads = 0

    async def get(self, name, _id):
        got = await super().get(name, _id)
        if self.gate is not None and self.reads < 2:
            self.reads += 1
            if self.reads == 2:
                self.gate.set()
            await self.gate.wait()
        return got


def test_two_writers_of_one_trade_at_once_keep_both_parts():
    st = RacingStore()
    asyncio.run(st.put("strategy_trade_history", {"_id": "T", "day": D_, "open": True, "_rev": 1}))
    a = Recorder(None, st, None, settings=cfg())
    b = Recorder(None, st, None, settings=cfg())

    async def merge_in(rec, fields):
        async def m(cur):
            return {**(cur or {}), **fields}
        await rec._merge_write("strategy_trade_history", {"_id": "T", "_rev": 2}, m)

    async def go():
        st.gate = asyncio.Event()
        await asyncio.gather(merge_in(a, {"mfe": 10.0}), merge_in(b, {"signal_id": "S1"}))

    asyncio.run(go())
    t = st.d["strategy_trade_history"]["T"]
    assert t["mfe"] == 10.0 and t["signal_id"] == "S1" and t["_rev"] >= 3  # the second writer read again: nothing lost


def test_a_record_replayed_twice_or_out_of_order_ends_as_its_newest_version():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    old = {"_id": "e", "day": D_, "text": "first", "_rev": 100}
    new = {"_id": "e", "day": D_, "text": "second", "_rev": 200}
    for op in (new, old, new, old):  # a WAL replayed after the live writes, twice
        asyncio.run(rec._write("put", "trade_events", dict(op), time.time()))
    assert st.d["trade_events"]["e"]["text"] == "second" and rec.status["stale_skipped"] == 2


def test_a_line_cut_by_a_crash_is_skipped_and_counted_and_a_version_1_spool_is_read(tmp_path):
    w = D.WAL(str(tmp_path), "ti-cut")
    w.append(1, "ti-cut:1", 1.0, ("put", "trade_events", {"_id": "a", "day": D_}, 0))
    w.append(2, "ti-cut:2", 2.0, ("put", "trade_events", {"_id": "b", "day": D_}, 0))
    assert w.sync()
    seg = sorted(p for p in os.listdir(tmp_path / "ti-cut") if p.startswith("seg-"))[-1]
    with open(tmp_path / "ti-cut" / seg, "a", encoding="utf-8") as f:
        f.write('{"s":3,"e":"ti-cut:3","t":3.0,"i":["put","trade_')  # the process died mid-line
    recs, info = D.read_run(str(tmp_path / "ti-cut"))
    assert [r.item[2]["_id"] for r in recs] == ["a", "b"] and info["torn"] == 1
    w.close()
    with open(tmp_path / "ti-v1old.jsonl", "w", encoding="utf-8") as f:  # what version 1 left on the disk
        f.write(json.dumps(["put", "trade_events", {"_id": "v1", "day": D_}, 0]) + "\n")
    got = D.WAL(str(tmp_path), "ti-new").claim()
    ids = sorted(r.item[2]["_id"] for _o, recs_, _p, _i in got for r in recs_)
    assert ids == ["a", "b", "v1"] and any(i.get("v1") for _o, _r, _p, i in got)


# --- B: execution order -------------------------------------------------------------------------------------------------


class _Buy2(_BuyCall):
    sid = "t-buy-call-2"


def test_open_positions_are_looked_at_before_any_entry_and_again_between_slow_entries(monkeypatch):
    monkeypatch.setattr(O, "MONITOR_S", 0.05)
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    h1, h2 = _BuyCall(stop=F0 - 500), _Buy2(stop=F0 - 500)
    tr = trial_with(feed, SID, h1.sid, h2.sid, strategies={SID: opt_strats.ALL[SID], h1.sid: h1, h2.sid: h2})
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 29, 55))
    assert tr.books[SID]["position"] is not None and tr.books[h1.sid]["position"] is None
    calls = []
    real = tr.step

    async def step(sid, b, ctx):
        calls.append((sid, bool(b.get("position"))))
        if sid == h1.sid and not b.get("position"):
            await asyncio.sleep(0.1)  # a slow entry (Upstox's margin answer, a chain read)
        return await real(sid, b, ctx)

    tr.step = step
    run_day(tr, feed, frm=(9, 30, 0), to=(9, 30, 0))
    assert calls[0] == (SID, True)  # the open straddle first
    i1 = calls.index((h1.sid, False))
    assert (SID, True) in calls[i1 + 1:calls.index((h2.sid, False))]  # looked at again after the slow entry, before the next
    assert tr.status["monitors"] >= 1
    assert tr.books[h1.sid]["position"] is not None and tr.books[h2.sid]["position"] is not None  # the entries' own rules unchanged


def test_a_position_still_open_after_the_close_is_unresolved_said_once_and_never_priced_up():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    tr = trial_with(feed, SID)
    tr.intel = rec
    run_day(tr, feed, frm=(9, 19, 0), to=(15, 14, 55), every=30)
    b = tr.books[SID]
    feed.dead.update(l["key"] for l in b["position"]["legs"])  # no quote for either leg to the close
    run_day(tr, feed, frm=(15, 15, 0), to=(15, 33, 0), every=30)
    pos = b["position"]
    assert pos is not None and b["trades"] == [] and all(l.get("exit") is None for l in pos["legs"])
    assert pos["unresolved"]["status"] == "UNRESOLVED_EXIT" and pos["unresolved"]["day"] == D_
    assert len([e for e in b["events"] if e.get("kind") == "unresolved" or "UNRESOLVED_EXIT" in e.get("text", "")]) == 1
    asyncio.run(rec.flush(time.time()))
    assert any(v["kind"] == "unresolved_exit" for v in st.d["data_quality_events"].values())
    assert any(v.get("kind") == "unresolved" for v in st.d["trade_events"].values())


# --- C: point in time ---------------------------------------------------------------------------------------------------


def test_a_snapshot_taken_after_a_slow_flush_is_known_only_after_that_flush():
    feed, tr, rec, st = setup(switch=False, store=SlowStore(0.04))
    for i in range(5):
        rec._push("put", "trade_events", {"_id": f"q{i}", "day": D_, "at": 1.0})
    t = ep(DAY, 10, 0, 0)
    feed.now = t
    asyncio.run(rec.tick(t))
    snap = next(m for m in st.d["market_snapshots"].values() if m["kind"] == "periodic")
    assert snap["available_at"] >= t + 0.2  # the 5 slow writes before it are counted: never stamped at the tick's start
    assert snap["pit"]["v"] == 2 and snap["pit"]["tick_at"] == t


def test_a_dataset_row_leaves_out_each_feature_group_read_after_its_decision():
    base = {"sid": "s", "day": D_, "open": False, "result": "WIN", "market_complete": True, "net": 5.0, "entry_at": 1000.0, "decision_at": 999.0,
            "exit_at": 1100.0, "outcome_available_at": 1100.0, "m_snapshot_id": "a", "m_at": 900.0, "m_available_at": 950.0, "c_spread_pct": 1.2}
    rows = [confirmed({**base, "trade_id": "ok", "c_available_at": 990.0}), confirmed({**base, "trade_id": "late_chain", "c_available_at": 1001.0})]
    ds = A.dataset(rows, embargo_days=0)
    by = {r["trade_id"]: r for r in ds["rows"]}
    assert by["ok"]["pit_features"]["contract"] == "verified" and by["ok"]["c_spread_pct"] == 1.2
    assert by["late_chain"]["pit_features"]["contract"] == "after_decision" and by["late_chain"]["c_spread_pct"] is None
    assert "contract" in by["late_chain"]["pit_nulled"]
    assert by["ok"]["outcome_available_at"] == 1100.0 and by["ok"]["c_available_at"] == 990.0


def test_training_defaults_leave_out_unverified_and_manual_trades_and_fill_time_features():
    base = {"sid": "s", "day": D_, "open": False, "result": "WIN", "market_complete": True, "net": 1.0, "entry_at": 1000.0, "exit_at": 1100.0,
            "net_delta": 0.3, "rr_planned": 2.0}
    rows = [{**base, "trade_id": "ok", "m_snapshot_id": "a", "m_at": 900.0, "m_available_at": 950.0},
            {**base, "trade_id": "v1", "m_snapshot_id": "c", "m_at": 900.0},
            {**base, "trade_id": "manual", "m_snapshot_id": "f", "m_at": 900.0, "m_available_at": 910.0, "manual": True}]
    rows = [confirmed(r) for r in rows]  # each outcome confirmed at its exit (Phase 3.2)
    ds = A.dataset(rows, embargo_days=0)
    assert [r["trade_id"] for r in ds["rows"]] == ["ok"]
    assert "net_delta" not in ds["features"] and "rr_planned" not in ds["features"]  # known only at the fill
    assert "net_delta" in A.dataset(rows, embargo_days=0, feature_time="fill")["features"]
    assert [r["trade_id"] for r in A.dataset(rows, embargo_days=0, kind="manual")["rows"]] == ["manual"]


# --- D: what the trial evaluated and the opportunities ------------------------------------------------------------------


def test_every_look_of_a_strategy_is_counted_with_its_status_and_the_minutes_it_was_on():
    feed, tr, rec, st = setup()
    run_both(tr, rec, feed, (9, 14, 0), (9, 30, 0))
    rec._write_evals(time.time(), force=True)
    asyncio.run(rec.flush(time.time()))
    evs = [d for d in st.d["strategy_evaluations"].values() if d["kind"] == "evaluations" and d["sid"] == SID]
    assert len(evs) == 1 and evs[0]["mode"] == "paper"
    tot = R.eval_totals(evs)
    assert tot["looks"] == sum(tot["counts"].values()) > 0  # since 3.1 a signal's outcome is counted apart, not as a look
    assert tot["executions"] == 1 and tot["outcomes"] == {"TRADE_EXECUTED": 1} and tot["signals"] == tot["counts"].get("SIGNAL_GENERATED") == 1
    assert tot["counts"].get("POSITION_ALREADY_OPEN", 0) > 0
    assert set(tot["counts"]) <= {v for _k, v in O.SKIP_STATUS} | {"POSITION_ALREADY_OPEN", "STRATEGY_OFF", "BOOK_OUTDATED", "MISSING_DATA",
                                                               "MAX_TRADES_REACHED", "OUTSIDE_ENTRY_WINDOW", "STALE_DATA", "NO_SIGNAL",
                                                               "DAY_FILTERED", "DONE_FOR_DAY", "SIGNAL_GENERATED", "TRADE_EXECUTED", "SYSTEM_ERROR"}
    ch = [c for part in evs[0]["runs"].values() for c in part["changes"]]
    assert ch and all("snapshot_id" in c and "regime" in c for c in ch)
    av = [d for d in st.d["strategy_evaluations"].values() if d["kind"] == "availability" and d["sid"] == SID]
    assert av and R.avail_totals(av)["minutes_on"] > 0


class _S:
    sid, name, version, kind, category, verified, short = SID, "Straddle", 1, "x", "y", False, "S"

    def describe(self):
        return {"id": SID, "name": "Straddle", "version": 1}


def test_the_same_words_later_are_a_new_opportunity_and_a_retry_is_the_same():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    sig = {"why": "an uptrend on 15 and 5 minutes over VWAP", "plan": "buy the call"}  # no level in its words
    t = ep(DAY, 10, 0, 0)
    k1 = rec.note_signal(SID, _S(), sig, t, {"trades": 0}, 25000.0)
    assert rec.note_signal(SID, _S(), sig, t + 5, {"trades": 0}, 25000.0) == k1  # a retry 5 s later
    rec.note_signal_result(k1, None, "the margin is not enough", False, t + 6)
    k2 = rec.note_signal(SID, _S(), sig, t + 600, {"trades": 0}, 25000.0)  # the same words 10 minutes later
    assert k2 != k1
    rec.note_signal_result(k2, None, "the quote is stale", True, t + 601)  # decided: refused for good
    k3 = rec.note_signal(SID, _S(), sig, t + 610, {"trades": 0}, 25000.0)  # seen again right after its decision
    assert k3 not in (k1, k2)
    asyncio.run(rec.flush(time.time()))
    docs = st.d["strategy_signals"]
    assert len(docs) == 3 and docs[k1]["ended"] == "lapsed" and docs[k1]["attempts"] == 2
    assert docs[k2]["previous_id"] == k1 and docs[k2]["after_gap_s"] == pytest.approx(595.0) and docs[k3]["previous_id"] == k2
    assert all(d["opportunity_id"] == d["_id"] for d in docs.values()) and len({d["opportunity_base"] for d in docs.values()}) == 1
    # a different direction is another setup at once, even with the same words
    assert rec.note_signal(SID, _S(), {**sig, "dir": -1}, t + 612, {"trades": 0}, 25000.0) not in (k1, k2, k3)


def test_an_opportunity_open_at_a_restart_goes_on_under_its_id_and_an_old_one_does_not():
    st = MemoryStore()
    sig = {"why": "09:20 ATM straddle", "plan": "sell both"}
    t = ep(DAY, 9, 20, 0)
    a = Recorder(None, st, None, settings=cfg())
    k = a.note_signal(SID, _S(), sig, t, {"trades": 0}, 25000.0)
    a.note_signal_result(k, None, "the quote is stale", False, t + 1)
    asyncio.run(a.flush(time.time()))
    b = Recorder(None, st, None, settings=cfg())  # the restart, 30 s later
    asyncio.run(b._resume_signals(D_, t + 30))
    assert b.note_signal(SID, _S(), sig, t + 30, {"trades": 0}, 25000.0) == k
    b.note_signal_result(k, None, "the quote is stale", False, t + 31)
    asyncio.run(b.flush(time.time()))
    doc = st.d["strategy_signals"][k]
    assert doc["occurrences"] == 2 and doc["attempts"] == 2 and doc["resumed_by"] == b.owner
    c = Recorder(None, st, None, settings=cfg())  # a restart much later: a new opportunity, linked
    asyncio.run(c._resume_signals(D_, t + 900))
    k2 = c.note_signal(SID, _S(), sig, t + 900, {"trades": 0}, 25000.0)
    assert k2 != k and c._signals[k2]["previous_id"] == k


def test_shadow_opportunities_with_the_same_words_after_a_gap_are_apart():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    notes = ShadowNotes(rec)
    t = ep(DAY, 11, 0, 0)
    a = notes.note_signal(SID, _S(), {"why": "same"}, t, {"trades": 0}, 25000.0)
    b = notes.note_signal(SID, _S(), {"why": "same"}, t + 300, {"trades": 0}, 25000.0)
    asyncio.run(rec.flush(time.time()))
    assert a != b and set(st.d["shadow_signals"]) == {a, b} and st.d["shadow_signals"][a]["ended"] == "lapsed"


def test_a_book_s_trades_against_the_records_finds_a_missing_one():
    book = [{"id": "T1", "net": 100.0}, {"id": "T2", "net": -40.0}]
    rec = [{"_id": "T1", "open": False, "net": 100.0, "book_id": "b"}]
    out = R.reconcile_book(book, rec, "b")
    assert not out["ok"] and out["missing_in_records"] == ["T2"] and out["book_net"] == 60.0
    assert R.reconcile_book(book, rec + [{"_id": "T2", "open": False, "net": -40.0, "book_id": "b"}], "b")["ok"]
    bb = R.by_book([{"open": False, "net": 5.0, "book_id": "b1", "version_id": "v1"}, {"open": False, "net": -2.0, "book_id": "b2", "version_id": "v1"}])
    assert set(bb) == {"b1|v1", "b2|v1"}


# --- E / F: research and datasets ---------------------------------------------------------------------------------------


def _rows(n, sid="s", start=1, net=lambda i: 10.0 if i % 3 else -8.0, **kw):
    out = []
    for i in range(n):
        d = f"2026-11-{start + i % 26:02d}"
        at = 1.7e9 + i * 3600
        out.append({"trade_id": f"{sid}{i}", "sid": sid, "day": d, "open": False, "net": net(i), "result": "WIN" if net(i) > 0 else "LOSS",
                    "entry_at": at, "exit_at": at + 600, "decision_at": at - 1, "m_snapshot_id": f"m{i}", "m_at": at - 60, "m_available_at": at - 50,
                    "market_complete": True, "charges": 40.0, "r_volatility": "high" if i % 2 else "low", "version_id": "v1", "book_id": f"{sid}:b", **kw})
    return [confirmed(r) for r in out]  # each outcome confirmed at its exit (Phase 3.2)


def test_freezing_keeps_the_exact_rows_once_and_a_tampered_chunk_is_caught(monkeypatch):
    monkeypatch.setattr(A, "ROWS_CHUNK", 7)
    st = MemoryStore()
    ds = A.dataset(_rows(30), embargo_days=0)
    out = asyncio.run(A.freeze(st, ds, {"from": "x"}))
    assert out["new"] and out["chunks"] == 5 and asyncio.run(A.freeze(st, ds, {"from": "x"}))["new"] is False  # once
    got = asyncio.run(A.load_frozen(st, out["id"]))
    assert got["ok"] and [r["trade_id"] for r in got["rows"]] == [r["trade_id"] for r in ds["rows"]] and len(got["rows"]) == 30
    assert set(got["meta"]["row_ids"]) <= {"train", "valid", "test"} and got["meta"]["schema"]
    chunk = next(iter(st.d["dataset_rows"].values()))
    chunk["rows"][0]["net"] = 999.0  # changed afterwards
    bad = asyncio.run(A.load_frozen(st, out["id"]))
    assert not bad["ok"] and any("SHA-256" in p for p in bad["problems"])


def test_a_trade_recorded_later_for_a_kept_day_is_late_and_never_enters_a_kept_part():
    rows = _rows(30)
    ds = A.dataset(rows[:20], embargo_days=0)
    kept = A.dataset_meta(ds, {})
    late = {**rows[25], "trade_id": "late1", "day": rows[3]["day"]}  # recorded after the freeze, for a day inside it
    again = A.dataset(rows[:20] + [late], embargo_days=0, frozen=kept["split_of"])
    split = {r["trade_id"]: r["split"] for r in again["rows"]}
    assert "late1" in again["late"] and "late1" not in split  # listed apart, never in a kept part
    assert all(split[k] == v for k, v in kept["split_of"].items())
    assert A.rows_sha256([r for r in again["rows"] if r["trade_id"] in kept["split_of"]]) == kept["content_sha256"]


def test_walk_forward_folds_train_only_on_earlier_days_with_the_embargo_between():
    ds = A.dataset(_rows(60), embargo_days=1, folds=3)
    assert len(ds["folds"]) == 3
    for f in ds["folds"]:
        assert f["train_to"] < f["test_from"] and f["train_rows"] > 0 and f["test_rows"] > 0


def test_the_ranking_counts_unknown_records_as_incomplete_gates_on_point_in_time_and_scores_out_of_sample():
    good = RS.strategy_metrics(_rows(30), [], [], 500000.0)
    assert good["completeness"] == 1.0 and good["pit_verified"] == 1.0 and good["recent_period_trades"] == 9  # 3.1: was out_of_sample
    half = _rows(30, sid="h")
    for r in half[::2]:
        r["market_complete"] = None  # not known: counts as not complete
    mh = RS.strategy_metrics(half, [], [], 500000.0)
    assert mh["completeness"] == 0.5 and mh["completeness_known"] == 0.5
    nopit = RS.strategy_metrics([{**r, "m_available_at": None} for r in _rows(30, sid="p")], [], [], 500000.0)
    out = RS.rank({"s": good, "h": mh, "p": nopit}, {})
    why = {x["sid"]: " ".join(x["why"]) for x in out["not_ranked"]}
    assert [r["sid"] for r in out["ranked"]] == ["s"] and "complete market record" in why["h"] and "verified complete before" in why["p"]
    assert out["weights"]["net_expectancy"] == 25 and out["weights"]["win_rate"] == 5 and out["gates"]["min_pit_verified"] == RS.MIN_PIT
    # the recent period: the latest 30% by entry time, whatever order the trades come in
    rows = _rows(30, net=lambda i: 100.0 if i >= 21 else -1.0)
    assert RS.strategy_metrics(list(reversed(rows)), [], [], 500000.0)["recent_period"] == 100.0


def test_the_condition_matrix_shows_each_class_with_its_sample_and_never_a_verdict():
    rows = _rows(30) + _rows(4, sid="t", r_volatility=None)
    m = RS.matrix(rows, "volatility", names={"s": "S", "t": "T"})
    assert m["classes"][-1] == RS.UNKNOWN and m["validation"] == "NOT VALIDATED"
    s = next(r for r in m["rows"] if r["key"] == "s")
    assert s["cells"]["high"]["trades"] == 15 and s["cells"]["high"]["status"] == "INSUFFICIENT DATA"  # under 20
    t = next(r for r in m["rows"] if r["key"] == "t")
    assert t["cells"][RS.UNKNOWN]["trades"] == 4 and t["cells"]["high"]["status"] == "NO TRADES"
    assert "profitable" not in json.dumps(m["rows"]).lower()
    with pytest.raises(ValueError):
        RS.matrix(rows, "nope")
    by_ver = RS.matrix(rows, "volatility", RS.group_key("book"))
    assert {r["key"] for r in by_ver["rows"]} == {"s|v1|s:b", "t|v1|t:b"}
    rep = RS.period_report(rows, "week")
    assert rep and all("total" in p for p in rep)
    roll = RS.rolling(rows, 10)
    assert len(roll["s"]) == 30 and roll["s"][-1]["window"] == 10 and roll["s"][-1]["cum_net"] == pytest.approx(sum(r["net"] for r in _rows(30)))


def test_the_suitability_model_interface_answers_nothing_and_never_allows_execution():
    out = RS.suitability_output("s", "v1", {"volatility": "high"}, "INSUFFICIENT DATA")
    assert out["model_status"] == "INSUFFICIENT_DATA" and out["execution_allowed"] is False
    assert all(out[k] is None for k in ("win_probability", "expected_net_profit", "expected_drawdown", "suitability_score"))
    assert RS.suitability_output("s", "v1", None, "ok")["model_status"] == "NO_MODEL_TRAINED"


# --- the archive: never overwritten, restorable -------------------------------------------------------------------------


def _arc(st, tmp_path):
    s = AR.ArchiveSettings()
    s.spec, s.after_days, s.retention_days = "test", 2, None
    return AR.Archiver(st, s, AR.DirTarget(str(tmp_path)))


def test_a_changed_day_is_a_new_archive_version_beside_the_old_file_and_a_failed_one_never_replaces_it(tmp_path):
    pytest.importorskip("pyarrow")
    st = MemoryStore()
    for i in range(3):
        asyncio.run(st.put("sector_snapshots", {"_id": f"s{i}", "day": "2026-12-01", "at": 1e9 + i}))
    a = _arc(st, tmp_path)
    m1 = asyncio.run(a.archive("sector_snapshots", "2026-12-01", 1.0))
    f1 = tmp_path / m1["file_key"]
    assert m1["verified"] and f1.exists()
    assert asyncio.run(a.archive("sector_snapshots", "2026-12-01", 2.0))["version_id"] == m1["version_id"]  # the same records: nothing new
    asyncio.run(st.put("sector_snapshots", {"_id": "s3", "day": "2026-12-01", "at": 2e9}))
    m2 = asyncio.run(a.archive("sector_snapshots", "2026-12-01", 3.0))
    f2 = tmp_path / m2["file_key"]
    assert m2["verified"] and f2 != f1 and f1.exists() and f2.exists() and m2["previous"] == m1["version_id"]
    assert m2["versions"] == [m1["version_id"], m2["version_id"]]
    # a write whose read-back fails: the verified version stays the day's
    asyncio.run(st.put("sector_snapshots", {"_id": "s4", "day": "2026-12-01", "at": 3e9}))
    real_get = a.target.get

    async def broken(key):
        return b"garbage"

    a.target.get = broken
    m3 = asyncio.run(a.archive("sector_snapshots", "2026-12-01", 4.0))
    a.target.get = real_get
    assert not m3["verified"]
    ptr = st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"]
    assert ptr["verified"] and ptr["version_id"] == m2["version_id"] and ptr["last_failed"] == m3["_id"]
    docs, man = asyncio.run(a.read("sector_snapshots", "2026-12-01"))
    assert len(docs) == 4 and man["version_id"] == m2["version_id"]


def test_a_record_changed_inside_an_archive_file_fails_its_own_check(tmp_path):
    pytest.importorskip("pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq
    import io

    body, meta = AR.pack("sector_snapshots", "2026-12-01", [{"_id": "a", "day": "2026-12-01", "v": 1}, {"_id": "b", "day": "2026-12-01", "v": 2}])
    ok, why = AR.check(body, 2, meta["sha256"])
    assert ok and "every record" in why
    t = pq.read_table(io.BytesIO(body))
    docs = t.column("doc").to_pylist()
    docs[0] = docs[0].replace('"v":1', '"v":7')
    t2 = t.set_column(t.column_names.index("doc"), "doc", pa.array(docs, pa.string()))
    buf = io.BytesIO()
    pq.write_table(t2.replace_schema_metadata(t.schema.metadata), buf)
    ok, why = AR.check(buf.getvalue(), 2, meta["sha256"])
    assert not ok and "differ from their own SHA-256" in why


def test_a_restore_adds_only_the_missing_records_and_checks_the_day(tmp_path):
    pytest.importorskip("pyarrow")
    st = MemoryStore()
    for i in range(3):
        asyncio.run(st.put("sector_snapshots", {"_id": f"s{i}", "day": "2026-12-01", "at": 1e9 + i}))
    a = _arc(st, tmp_path)
    asyncio.run(a.archive("sector_snapshots", "2026-12-01", 1.0))
    del st.d["sector_snapshots"]["s1"]  # lost from the database
    st.d["sector_snapshots"]["s2"]["at"] = 5.0  # and one changed since
    dry = asyncio.run(a.restore("sector_snapshots", "2026-12-01", 2.0))
    assert dry["missing"] == 1 and dry["added"] == 0 and "s1" not in st.d["sector_snapshots"]
    done = asyncio.run(a.restore("sector_snapshots", "2026-12-01", 3.0, apply=True))
    assert done["added"] == 1 and "s1" in st.d["sector_snapshots"] and st.d["sector_snapshots"]["s2"]["at"] == 5.0  # never overwritten
    assert done["matches_manifest"] is False and done["note"]


def test_an_interrupted_deletion_leaves_its_checkpoint_and_goes_on_by_id(tmp_path):
    pytest.importorskip("pyarrow")
    st = MemoryStore()
    asyncio.run(st.put("data_quality_events", {"_id": "dq:day_summary:2026-12-01", "kind": "day_summary", "day": "2026-12-01", "at": 1.0}))
    for i in range(6):
        asyncio.run(st.put("sector_snapshots", {"_id": f"s{i}", "day": "2026-12-01", "at": 1e9 + i}))
    a = _arc(st, tmp_path)
    a.cfg.retention_collections = ("sector_snapshots",)
    asyncio.run(a.run(ep(DAY, 16, 0), limit=100))
    a.cfg.retention_days = 5
    real = st.delete_exact  # since 3.1 the retention deletes with a condition on each record's content
    calls = {"n": 0}

    async def dies(coll, docs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("the server stopped mid-deletion")
        return await real(coll, docs)

    st.delete_exact = dies
    old_chunk = AR.DELETE_CHUNK
    AR.DELETE_CHUNK = 3
    try:
        asyncio.run(a.retention(ep(DAY, 16, 0)))
        man = st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"]
        assert man["deleting"]["deleted"] == 3 and not man.get("deleted_at")  # the checkpoint says how far it got
        st.delete_exact = real
        asyncio.run(a.retention(ep(DAY, 16, 5)))
    finally:
        AR.DELETE_CHUNK = old_chunk
    man = st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"]
    assert man["deleted_at"] and man["deleted_rows"] == 6 and not st.d["sector_snapshots"] and "carried on" in man["recheck"]
    assert len([m for m in st.d["archive_manifests"].values() if m.get("kind") == "version" and m["collection"] == "sector_snapshots"]) == 1  # never archived again as a smaller day


# --- the routes -----------------------------------------------------------------------------------------------------------


def test_the_research_routes_answer_with_their_defaults_and_never_a_verdict():
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app()
    st = MemoryStore()
    app.state.trade_intel_store = st
    for r in _rows(25):
        doc = {"_id": r["trade_id"], "trade_id": r["trade_id"], "sid": SID, "day": r["day"], "open": False, "net": r["net"], "entry_at": r["entry_at"],
               "exit_at": r["exit_at"], "version_id": "v1", "book_id": f"{SID}:b"}
        asyncio.run(st.put("strategy_trade_history", doc))
    with TestClient(app) as c:
        q = "from=2026-11-01&to=2026-11-30"
        ds = c.get(f"/v1/tradeintel/dataset?{q}", headers=KEY).json()
        assert ds["filters"]["pit_strict"] is True and ds["filters"]["normal_only"] is True and ds["rows"] == 0  # none verified before its decision
        assert c.get(f"/v1/tradeintel/dataset?{q}&kind=nope", headers=KEY).status_code == 400
        assert c.get(f"/v1/tradeintel/dataset?{q}&source=backtest", headers=KEY).status_code == 400
        assert c.post(f"/v1/tradeintel/dataset/freeze?{q}", headers=KEY).status_code == 400  # needs confirm
        assert c.post(f"/v1/tradeintel/dataset/freeze?{q}&confirm=true", headers=KEY).status_code == 409  # no rows to freeze
        m = c.get(f"/v1/tradeintel/matrix?{q}&dim=weekday&by=version", headers=KEY).json()
        assert m["validation"] == "NOT VALIDATED" and m["rows"] and m["rows"][0]["key"] == f"{SID}|v1"
        assert c.get(f"/v1/tradeintel/matrix?{q}&dim=nope", headers=KEY).status_code == 400
        rep = c.get(f"/v1/tradeintel/report?{q}&period=week", headers=KEY).json()
        assert rep["periods"] and rep["validation"] == "NOT VALIDATED"
        roll = c.get(f"/v1/tradeintel/rolling?{q}&window=5", headers=KEY).json()
        assert len(roll["series"][SID]) == 25
        ev = c.get(f"/v1/tradeintel/evaluations?{q}", headers=KEY).json()
        assert ev["strategies"] == [] and "TRADE_EXECUTED" in ev["statuses"]
        mod = c.get("/v1/tradeintel/model/suitability", headers=KEY).json()
        assert mod["outputs"] and all(o["execution_allowed"] is False and o["win_probability"] is None for o in mod["outputs"])
        rk = c.get(f"/v1/tradeintel/ranking?{q}&by=book", headers=KEY).json()
        assert rk["by"] == "book" and rk["periods"][0]["ranked"] == []  # no record verified before its decision: none passes the gates
        st_ = c.get("/v1/tradeintel/status", headers=KEY).json()
        assert "wal" in st_["durability"]
        assert c.post("/v1/tradeintel/archive/restore", json={"collection": "sector_snapshots", "day": "2026-12-01", "apply": True},
                      headers=KEY).status_code == 400
