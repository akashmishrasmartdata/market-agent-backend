"""
Phase 3.1 (the owner's review of TradeIntel-Review-3, 25 Dec 2026): each remaining defect reproduced, then fixed.

P0 1 the WAL's acknowledgement is durable (sync True only when every record is on the disk; a refused line is held and
written again; claimed logs kept until then; dead runs' logs claimed while running). P0 2 no older event changes a
newer state (signals, merges, extremes, evaluations; compare-and-swap). P0 4 the observed times reach the records and
the dataset. P0 5 a strategy's history uses only outcomes available before the decision. P0 6 a frozen dataset is
content-addressed, BUILDING then VERIFIED, never "frozen" when it does not verify. P0 7 the retention deletes only a
record still as archived (id and revision), the object store is written only if absent. P1: the evaluation counters
written every minute, looks apart from signal outcomes, availability per version and book, downtime apart.
Nothing here changes a strategy's rules, stops, targets or sizing.
"""

from __future__ import annotations

import asyncio
import glob
import os
import time

import pytest

from app.tradeintel import durable as D
from app.tradeintel.recorder import Recorder
from app.tradeintel.store import MemoryStore

from .test_opt_trial import DAY, ep
from .test_tradeintel import cfg

D_ = DAY.isoformat()


def _rec(i: int, tag: str = "e") -> tuple:
    return ("put", "trade_events", {"_id": f"{tag}{i}", "day": D_, "at": float(i)}, 0)


class _Disk:
    """The state of a fake disk: full (writes refused, a piece of the line may land first), or fsync failing."""

    def __init__(self) -> None:
        self.full = False
        self.fsync_fails = False
        self.piece = False  # a full disk takes the first half of the line before refusing


class _File:
    def __init__(self, path: str, disk: _Disk) -> None:
        self.f = open(path, "a", encoding="utf-8")
        self.disk = disk

    def write(self, x: str):
        if self.disk.full:
            if self.disk.piece and len(x) > 4:
                self.f.write(x[: len(x) // 2])
                self.f.flush()
            raise OSError(28, "No space left on device")
        return self.f.write(x)

    def flush(self):
        if self.disk.full:
            raise OSError(28, "No space left on device")
        self.f.flush()

    def fileno(self):
        if self.disk.fsync_fails:
            raise OSError(5, "Input/output error")
        return self.f.fileno()

    def close(self):
        self.f.close()


def _flaky(wal: D.WAL, disk: _Disk) -> None:
    """The WAL's files from now on are on the fake disk (its current file reopened on it)."""
    wal.sync()
    wal._open_file = lambda path: _File(path, disk)
    old, wal._f = wal._f, wal._open_file(wal._seg_path(wal._cur))
    old.close()


def _age(path: str, secs: float) -> None:
    t = time.time() - secs
    os.utime(path, (t, t))


# --- P0 1: the WAL's durable acknowledgement ---------------------------------------------------------------------------


def test_sync_is_false_while_a_record_is_not_on_the_disk_and_true_once_it_is(tmp_path):
    disk = _Disk()
    w = D.WAL(str(tmp_path), "ti-a")
    _flaky(w, disk)
    w.append(1, "ti-a:1", 1.0, _rec(1))
    assert w.sync()
    disk.full = disk.piece = True  # the disk fills up half-way through the next line
    w.append(2, "ti-a:2", 2.0, _rec(2))
    assert w.sync() is False  # before: True (the record was dropped and only counted)
    st = w.status()
    assert st["held"] == 1 and st["durable"] is False and st["lost"] == 0 and not w.ok
    disk.full = False  # room again
    assert w.sync() is True
    recs, info = D.read_run(str(tmp_path / "ti-a"))
    assert [r.item[2]["_id"] for r in recs] == ["e1", "e2"]  # the held line written whole, after its cut piece
    assert info["torn"] == 1 and w.status()["held"] == 0 and w.ok
    w.close()


def test_a_failed_fsync_holds_the_lines_written_since_the_last_one_and_counts_each_once(tmp_path):
    disk = _Disk()
    w = D.WAL(str(tmp_path), "ti-b")
    _flaky(w, disk)
    disk.fsync_fails = True
    w.append(1, "ti-b:1", 1.0, _rec(1))
    assert w.sync() is False and w.status()["held"] == 1  # written to the OS, never fsynced: not durable
    disk.fsync_fails = False
    assert w.sync() is True
    st = w.status()
    assert st["unacked"] == 1 and st["written"] == 1  # a second copy in the file, counted once
    assert [r.item[2]["_id"] for r in D.read_run(str(tmp_path / "ti-b"))[0]] == ["e1"]
    w.ack([1])
    assert w.sync() and D.read_run(str(tmp_path / "ti-b"))[0] == []
    w.close()


def test_a_held_record_acked_by_the_database_is_not_written_any_more(tmp_path):
    disk = _Disk()
    w = D.WAL(str(tmp_path), "ti-c")
    _flaky(w, disk)
    disk.full = True
    w.append(1, "ti-c:1", 1.0, _rec(1))
    w.ack([1])  # the database took it meanwhile
    disk.full = False
    assert w.sync() and w.status()["held"] == 0 and D.read_run(str(tmp_path / "ti-c"))[0] == []
    w.close()


def _dead_run(folder: str, owner: str, ids, clean: bool = False) -> None:
    old = D.WAL(folder, owner)
    for i, x in enumerate(ids, 1):
        old.append(i, f"{owner}:{i}", float(i), ("put", "trade_events", {"_id": x, "day": D_, "at": float(i)}, 0))
    assert old.close(clean=clean)
    if not clean:
        _age(os.path.join(folder, owner, "alive"), 1000)


def test_claimed_logs_are_kept_until_their_records_are_on_this_run_s_disk(tmp_path):
    _dead_run(str(tmp_path), "ti-old", ["x1", "x2"], clean=True)
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    disk = _Disk()
    _flaky(rec.wal, disk)
    disk.full = True
    asyncio.run(rec.recover(time.time()))
    assert len(glob.glob(str(tmp_path / "ti-old.claimed-*"))) == 1  # before: released on a sync that "succeeded" while the copy failed
    assert rec.status["wal_recovery"]["claims_kept"] == 1
    assert [it[2]["_id"] for it in rec._q if it[1] == "trade_events"] == ["x1", "x2"]  # in memory, first in the queue
    assert any(c["check"] == "local log (WAL)" and c["state"] == "fail" for c in rec.health())
    disk.full = False
    asyncio.run(rec._claim_wal(time.time()))  # the next periodic look: synced now, released
    assert glob.glob(str(tmp_path / "ti-old.claimed-*")) == []
    assert [it[2]["_id"] for it in rec._q if it[1] == "trade_events"] == ["x1", "x2"]  # once each
    asyncio.run(rec.flush(time.time()))
    assert {"x1", "x2"} <= set(st.d["trade_events"])
    rec.wal.close()


def test_a_claim_held_by_a_live_run_is_heartbeated_and_never_taken_over(tmp_path):
    _dead_run(str(tmp_path), "ti-old", ["y1"], clean=True)
    a = D.WAL(str(tmp_path), "ti-a")
    got = a.claim()
    path = got[0][2]
    a.hold_claim(path)
    _age(os.path.join(path, "claim-alive"), 1000)
    a._hb_at = 0.0  # its next heartbeat now
    a._cmds.put(("retry", 0, 0))  # wakes the writer thread
    assert a.sync()
    deadline = time.time() + 3
    while time.time() < deadline and time.time() - os.path.getmtime(os.path.join(path, "claim-alive")) > 60:
        time.sleep(0.05)
    b = D.WAL(str(tmp_path), "ti-b")
    renamed = path.rsplit("-", 1)[0] + f"-{int((time.time() - 1000) * 1000)}"  # even with an old claim time in its name
    os.rename(path, renamed)
    a._claims = [renamed]
    os.utime(os.path.join(renamed, "claim-alive"), None)
    assert b.claim() == []  # its claimer's heartbeat is fresh
    assert a.release_claim(renamed) and not os.path.exists(renamed)
    a.close()
    b.close()


def test_a_run_that_dies_while_running_is_claimed_without_waiting_for_a_restart(tmp_path):
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    asyncio.run(rec.recover(time.time()))
    _dead_run(str(tmp_path), "ti-dead", ["d1"])  # a deploy's other instance dies after this one started
    rec._wal_claim_at = time.time() - D.WAL_RECLAIM_S - 1
    asyncio.run(rec.tick(time.time()))
    asyncio.run(rec.flush(time.time()))
    assert "d1" in st.d["trade_events"] and glob.glob(str(tmp_path / "ti-dead*")) == []
    rec.wal.close()


class _DownStore(MemoryStore):
    async def put(self, name, doc):
        raise ConnectionError("database unreachable")

    async def put_many(self, name, docs):
        raise ConnectionError("database unreachable")

    async def cas_put(self, name, doc, expect):
        raise ConnectionError("database unreachable")

    async def merge(self, name, _id, fields):
        raise ConnectionError("database unreachable")


def test_disk_full_with_the_database_down_and_a_crash_never_reports_success_and_keeps_what_was_on_disk(tmp_path):
    down = _DownStore()
    a = Recorder(None, down, None, settings=cfg(spool_dir=str(tmp_path)))
    disk = _Disk()
    _flaky(a.wal, disk)
    a._push("put", "trade_events", {"_id": "ok1", "day": D_, "at": 1.0})
    assert a.wal.sync()
    disk.full = True
    a._push("put", "trade_events", {"_id": "held1", "day": D_, "at": 2.0})
    assert a.wal.sync() is False  # no false success
    asyncio.run(a.flush(time.time()))  # the database is down too
    assert {it[2]["_id"] for it in a._q if it[1] == "trade_events"} == {"ok1", "held1"}
    a._wal_watch(time.time())
    assert a.status["wal"]["held"] >= 1 and a.status["wal"]["durable"] is False  # held1 (and the outage's own row)
    assert any(c["check"] == "local log (WAL)" and c["state"] == "fail" for c in a.health())
    # a crash now: no clean stop, its heartbeat goes stale
    a.wal._cmds.put(("close", False, __import__("threading").Event(), {"ok": False}))
    a.wal._thread.join(timeout=2)
    _age(str(tmp_path / a.owner / "alive"), 1000)
    st = MemoryStore()
    b = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    asyncio.run(b.recover(time.time()))
    asyncio.run(b.flush(time.time()))
    assert "ok1" in st.d["trade_events"]  # what was on the disk came back
    assert "held1" not in st.d["trade_events"]  # held in the dead process's memory only: the known remaining risk (said in the docs)
    b.wal.close()


# --- P0 2: no older event changes a newer state --------------------------------------------------------------------------

from app.tradeintel import records as R  # noqa: E402

from .test_tradeintel_phase3 import RacingStore  # noqa: E402


def _w(rec, op, coll, doc):
    asyncio.run(rec._write(op, coll, doc, time.time()))


def _rej(rev, final, reason, attempts, occ="run1:1"):
    return {"_id": "S1", "signal_id": "S1", "sid": "s", "day": D_, "at": 100.0, "final": final, "reason": reason, "attempts": attempts,
            "occurrence": occ, "_rev": rev}


def test_an_old_retrying_event_never_turns_a_rejected_signal_back():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    _w(rec, "signal", "rejected_signals", _rej(10, False, "insufficient capital", 1))
    _w(rec, "signal", "rejected_signals", _rej(30, True, "insufficient capital (final)", 3))
    _w(rec, "signal", "rejected_signals", _rej(20, False, "insufficient capital", 2))  # a retry written late (a WAL replayed)
    d = st.d["rejected_signals"]["S1"]
    assert d["final"] is True and d["reason"] == "insufficient capital (final)"  # before: RETRYING again
    assert R.signal_state(d) == (2, "rejected") and d["attempts"] == 3 and d["state_kept"]["ignored"] == "retrying"


def test_a_signal_s_state_moves_only_forward_whatever_the_order_or_repeats():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    base = {"_id": "G", "sid": "s", "day": D_, "at": 100.0, "occurrence": "run1:1"}
    pending = {**base, "outcome": "pending", "attempts": 1, "_rev": 1}
    retrying = {**base, "outcome": "retrying", "rejection": "no quote", "attempts": 2, "_rev": 2}
    traded = {**base, "outcome": "traded", "trade_id": "T1", "rejection": None, "attempts": 3, "_rev": 3}
    for d in (traded, retrying, pending, traded, retrying):  # out of order and replayed
        _w(rec, "signal", "strategy_signals", dict(d))
    g = st.d["strategy_signals"]["G"]
    assert g["outcome"] == "traded" and g["trade_id"] == "T1" and g["rejection"] is None and g["attempts"] == 3
    lapsed = {**base, "_id": "L", "outcome": "retrying", "ended": "lapsed", "ended_at": 150.0, "attempts": 2, "_rev": 5}
    _w(rec, "signal", "strategy_signals", dict(lapsed))
    _w(rec, "signal", "strategy_signals", {**base, "_id": "L", "outcome": "rejected", "rejection": "late", "attempts": 2, "_rev": 6})
    assert st.d["strategy_signals"]["L"]["ended"] == "lapsed" and st.d["strategy_signals"]["L"]["outcome"] == "retrying"  # two finals never flip


def test_two_writers_of_one_signal_at_once_keep_the_final_state_and_both_runs_attempts():
    st = RacingStore()
    a = Recorder(None, st, None, settings=cfg())
    b = Recorder(None, st, None, settings=cfg())
    asyncio.run(st.put("rejected_signals", R.signal_merged(_rej(5, False, "no quote", 1), None)))

    async def go():
        st.gate = asyncio.Event()
        await asyncio.gather(a._write("signal", "rejected_signals", _rej(30, True, "final", 4, "runA:1"), time.time()),
                             b._write("signal", "rejected_signals", _rej(20, False, "no quote", 2, "runB:1"), time.time()))

    asyncio.run(go())
    d = st.d["rejected_signals"]["S1"]
    assert d["final"] is True and d["attempts_by_run"] == {"run1:1": 1, "runA:1": 4, "runB:1": 2}


def test_a_field_merged_late_never_replaces_a_newer_write_of_it():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    _w(rec, "merge", "strategy_evaluations", ("ev:paper:b:d", {"kind": "evaluations", "runs.r1": {"looks": 50, "counts": {"NO_SIGNAL": 50}}}, 200))
    _w(rec, "merge", "strategy_evaluations", ("ev:paper:b:d", {"runs.r1": {"looks": 20, "counts": {"NO_SIGNAL": 20}}}, 100))  # an older snapshot replayed
    _w(rec, "merge", "strategy_evaluations", ("ev:paper:b:d", {"runs.r1": {"looks": 1}}))  # a merge from before revisions (an old WAL)
    _w(rec, "merge", "strategy_evaluations", ("ev:paper:b:d", {"runs.r2": {"looks": 7}}))  # a field never written with one: set
    ev = st.d["strategy_evaluations"]["ev:paper:b:d"]
    assert ev["runs"]["r1"]["looks"] == 50 and ev["runs"]["r2"]["looks"] == 7  # before: 1 (each merge set it blindly)
    rec._push("merge", "rejected_signals", ("S1", {"later": "traded"}))
    assert len(rec._q[-1][2]) == 3 and rec._q[-1][2][2] > 0  # a merge carries its revision from the moment it is noted


class _ExtremesMidway(MemoryStore):
    """While a trade record is being merged (between its read and its write), the marks' extremes are written."""

    def __init__(self) -> None:
        super().__init__()
        self.hook = None

    async def get(self, name, _id):
        got = await super().get(name, _id)
        if self.hook is not None and name == "strategy_trade_history":
            h, self.hook = self.hook, None
            await h()
        return got


def test_extremes_written_while_a_trade_is_merged_are_never_lost():
    st = _ExtremesMidway()
    rec = Recorder(None, st, None, settings=cfg())
    _w(rec, "trade", "strategy_trade_history", {"_id": "T", "day": D_, "open": True, "entry_at": 1.0, "_rev": 10})

    async def extremes():
        await rec._write("extremes", "strategy_trade_history", ("T", {"mfe": 900.0, "mfe_at": 5.0, "mae": -50.0, "mae_at": 6.0}, 12, "601"), time.time())

    st.hook = extremes
    _w(rec, "trade", "strategy_trade_history", {"_id": "T", "day": D_, "open": False, "entry_at": 1.0, "exit_at": 9.0, "net": 100.0, "_rev": 20})
    t = st.d["strategy_trade_history"]["T"]
    assert t["mfe_rs"] == 900.0 and t["mae_rs"] == -50.0 and t["marks"] == 12  # before: the trade's write (read before them) wiped them
    assert t["open"] is False and t["_trev"] == 20
    _w(rec, "trade", "strategy_trade_history", {"_id": "T", "day": D_, "open": False, "net": 1.0, "_rev": 15})  # an older close replayed
    assert st.d["strategy_trade_history"]["T"]["net"] == 100.0
    _w(rec, "extremes", "strategy_trade_history", ("T", {"mfe": 100.0, "mfe_at": 7.0, "mae": -10.0, "mae_at": 8.0}, 12, "601"))  # a replay: no change
    assert st.d["strategy_trade_history"]["T"]["mfe_rs"] == 900.0


# --- P0 4: the observed times reach the records and the dataset ------------------------------------------------------------

from app.tradeintel import analytics as A, archive as AR  # noqa: E402
from app.tradeintel.store import MISSING, MongoStore  # noqa: E402

from .conftest import confirmed, run  # noqa: E402


def _pos(**kw) -> dict:
    """A closed position as the trial keeps it: looks at 1000 (entry) and 2000 (exit); the clock saw the decision at
    1000.8, the fills at 1001.5 / 2000.7, on quotes of the exchange's 999.0 / 1999.5."""
    legs = [{"key": "K1", "symbol": "NIFTY 24000 CE", "type": "ce", "side": "sell", "strike": 24000, "qty": 75, "entry": 100.0, "entry_mid": 100.5,
             "entry_at": 1000.0, "filled_at": 1001.5, "quote_at": 999.0, "exit": 80.0, "exit_at": 2000.0, "exit_filled_at": 2000.7, "exit_quote_at": 1999.5,
             "exit_decided_at": 2000.2},
            {"key": "K2", "symbol": "NIFTY 24000 PE", "type": "pe", "side": "sell", "strike": 24000, "qty": 75, "entry": 90.0, "entry_mid": 90.0,
             "entry_at": 1000.0, "filled_at": 1001.2, "quote_at": 0.0, "exit": 70.0, "exit_at": 2000.0, "exit_filled_at": 2000.4, "exit_quote_at": 1999.8}]
    t = {"id": "T1", "day": D_, "opened_at": 1000.0, "decided_at": 1000.8, "closed_at": 2000.0, "net": 2900.0, "margin": 100000.0, "legs": legs,
         "exit_reason": "target", "expiry": D_}
    t.update(kw)
    return t


def test_a_trade_s_observed_times_are_kept_apart_from_its_look_times_in_its_record_and_legs():
    d = R.trade_doc(None, "s", _pos(), False, "b1", "e", {})
    assert d["entry_at"] == 1000.0 and d["exit_at"] == 2000.0 and d["logical_entry_at"] == 1000.0  # the rules' look times, unchanged
    assert d["decision_at"] == 1000.8 and d["decision_at_source"] == "observed"  # before: decision_at = opened_at (the look)
    assert d["fill_at"] == 1001.5 and d["fill_at_source"] == "observed" and d["fill_delay_s"] == 0.7
    assert d["quote_at"] == 999.0  # the oldest exchange time; a quote with no time (0) is unknown, never "1970"
    assert d["exit_decision_at"] == 2000.2 and d["exit_fill_at"] == 2000.7 and d["exit_quote_at"] == 1999.5
    legs = R.leg_docs("T1", "s", _pos())
    assert legs[0]["entry_filled_at"] == 1001.5 and legs[0]["entry_quote_at"] == 999.0 and legs[0]["exit_filled_at"] == 2000.7
    assert legs[0]["exit_decided_at"] == 2000.2 and legs[0]["entry_at"] == 1000.0
    old = R.trade_doc(None, "s", _pos(decided_at=None, legs=[{k: v for k, v in l.items() if "filled" not in k and "decided" not in k} for l in _pos()["legs"]]),
                      False, "b1", "e", {})
    assert old["decision_at"] == 1000.0 and old["decision_at_source"] == "look" and old["fill_at_source"] == "look" and old["fill_delay_s"] is None


def test_outcome_available_at_is_set_by_the_first_closed_write_and_kept_by_every_later_one():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    op = R.trade_doc(None, "s", _pos(), True, "b1", "e", {})
    _w(rec, "trade", "strategy_trade_history", {**op, "_rev": 1})
    t = st.d["strategy_trade_history"]["T1"]
    assert t["outcome_available_at"] is None and t["persisted_at"] and t["first_persisted_at"] == t["persisted_at"]
    before = time.time()
    _w(rec, "trade", "strategy_trade_history", {**R.trade_doc(None, "s", _pos(), False, "b1", "e", {}), "_rev": 2})
    t = st.d["strategy_trade_history"]["T1"]
    first = t["outcome_available_at"]
    assert first is not None and first >= before - 1 and t["first_persisted_at"] <= first  # when its result was first in the database
    time.sleep(0.01)
    _w(rec, "trade", "strategy_trade_history", {**R.trade_doc(None, "s", _pos(net=2950.0), False, "b1", "e", {}), "_rev": 3})  # a later write
    t = st.d["strategy_trade_history"]["T1"]
    assert t["outcome_available_at"] == first and t["persisted_at"] > first and t["net"] == 2950.0
    assert t["exit_at"] == 2000.0 and t["decision_at"] == 1000.8  # the logical and observed times stay apart in the record


# --- P0 5: a strategy's history only from outcomes known before the decision ---------------------------------------------


def _row(tid: str, day: str, dec: float, exit_: float, avail, net: float = 100.0, **kw) -> dict:
    r = {"trade_id": tid, "day": day, "sid": "s", "version_id": "v1", "book_id": "b1", "open": False, "net": net, "result": "WIN" if net > 0 else "LOSS",
         "exit_kind": "target", "entry_at": dec, "decision_at": dec, "exit_at": exit_, "outcome_available_at": avail, "m_snapshot_id": f"m-{tid}",
         "m_available_at": dec - 5, "m_at": dec - 10, "fill_at": dec + 1.5, "quote_at": dec - 0.5, "fill_at_source": "observed", "fill_delay_s": 1.5,
         "f_fill_delay_s": 1.5, "f_quote_age_s": 2.0, "f_entry_slippage_rs": 12.0}
    r.update(kw)
    return confirmed(r, avail) if avail is not None else r  # Phase 3.2: its outcome a version confirmed at avail (None: a record from before)


def _ds(rows, **kw):
    return A.dataset(rows, train=1.0, valid=0.0, embargo_days=0, **kw)


def test_an_outcome_reconciled_late_never_enters_the_history_of_a_decision_made_before_it_was_known():
    rows = [_row("A", "2026-11-02", 100.0, 200.0, 5000.0),  # ended at 200 but its result was written at 5000 (rebuilt after an outage)
            _row("B", "2026-11-03", 3000.0, 3100.0, 3100.0),
            _row("C", "2026-11-04", 6000.0, 6100.0, 6100.0)]
    h = A.strategy_history(rows)
    assert h["B"]["s_prev_trades"] == 0  # before: 1 (exit_at 200 < 3000 was enough)
    assert h["C"]["s_prev_trades"] == 2 and h["C"]["_prior_max_avail"] == 5000.0
    ds = _ds(rows)
    b = next(r for r in ds["rows"] if r["trade_id"] == "B")
    assert b["s_prev_trades"] == 0 and b["s_available_at"] is None and b["pit_features"]["strategy_history"] == "verified"


def test_an_outcome_whose_availability_is_unknown_leaves_the_history_empty_when_strict():
    rows = [_row("A", "2026-11-02", 100.0, 200.0, None),  # closed before outcome_available_at existed
            _row("B", "2026-11-03", 3000.0, 3100.0, 3100.0)]
    strict = _ds(rows)
    b = next(r for r in strict["rows"] if r["trade_id"] == "B")
    assert b["pit_features"]["strategy_history"] == "unknown" and "strategy_history" in b["pit_nulled"]
    assert all(b[k] is None for k in A.STRATEGY_FEATURES)  # never zero, never filled in
    loose = _ds(rows, pit_strict=False)
    b = next(r for r in loose["rows"] if r["trade_id"] == "B")
    assert b["s_prev_trades"] == 1 and b["pit_features"]["strategy_history"] == "assumed"


def test_abnormal_outcomes_and_other_books_or_versions_never_enter_a_strategy_s_history():
    rows = [_row("M", "2026-11-02", 100.0, 200.0, 200.0, manual=True),
            _row("R", "2026-11-02", 110.0, 210.0, 210.0, rebuilt=True),
            _row("U", "2026-11-02", 120.0, 220.0, 220.0, unresolved_exit=True),
            _row("I", "2026-11-02", 130.0, 230.0, 230.0, incomplete=True),
            _row("OB", "2026-11-02", 140.0, 240.0, 240.0, book_id="b2"),
            _row("OV", "2026-11-02", 150.0, 250.0, 250.0, version_id="v2"),
            _row("N", "2026-11-02", 160.0, 260.0, 260.0),
            _row("X", "2026-11-03", 3000.0, 3100.0, 3100.0)]
    assert A.strategy_history(rows)["X"]["s_prev_trades"] == 1  # only N: the same version, the same book, a normal outcome


def test_fill_time_features_are_only_in_a_dataset_made_for_after_the_fill():
    rows = [_row("A", "2026-11-02", 100.0, 200.0, 200.0), _row("B", "2026-11-03", 3000.0, 3100.0, 3100.0)]
    at_decision = _ds(rows)
    assert not set(A.FILL_FEATURES) & set(at_decision["features"]) and at_decision["for_training"]
    at_fill = _ds(rows, feature_time="fill")
    assert set(A.FILL_FEATURES) <= set(at_fill["features"]) and not at_fill["for_training"]
    assert {at_fill["schema"]["features"][k] for k in A.FILL_FEATURES} == {"contract_fill"}
    assert A.feature_pit(rows[0], {})["contract_fill"] == "at_fill"
    row = at_fill["rows"][0]
    assert row["fill_at"] == 101.5 and row["quote_at"] == 99.5 and row["decision_at"] == 100.0 and row["outcome_available_at"] == 200.0


def test_the_observed_times_reach_the_exported_dataset_rows():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    _w(rec, "trade", "strategy_trade_history", {**R.trade_doc(None, "s", _pos(), False, "b1", "e", {}), "_rev": 2})
    flat = A.flat_trade(st.d["strategy_trade_history"]["T1"], None)
    assert flat["decision_at"] == 1000.8 and flat["fill_at"] == 1001.5 and flat["exit_fill_at"] == 2000.7 and flat["outcome_available_at"]
    assert flat["f_fill_delay_s"] == 0.7 and flat["f_quote_age_s"] == 2.5 and flat["exit_decision_at_source"] == "observed"
    csv = A.to_csv([flat])
    for k in ("decision_at", "fill_at", "quote_at", "exit_decision_at", "exit_fill_at", "exit_quote_at", "outcome_available_at", "persisted_at"):
        assert k in csv.splitlines()[0]


# --- P0 6: a frozen dataset is its content, BUILDING then VERIFIED ---------------------------------------------------------


def _fz_rows(n: int = 5, net0: float = 100.0):
    return [_row(f"T{i}", f"2026-11-{2 + i:02d}", 1000.0 * (i + 1), 1000.0 * (i + 1) + 100, 1000.0 * (i + 1) + 100, net=net0 + i) for i in range(n)]


def test_a_frozen_dataset_s_id_is_its_content_and_changed_data_is_another_dataset():
    st = MemoryStore()
    ds = _ds(_fz_rows())
    out = run(A.freeze(st, ds, {"p": 1}))
    assert out["ok"] and out["state"] == "VERIFIED" and out["id"].startswith("fz:") and out["new"]
    again = run(A.freeze(st, _ds(_fz_rows()), {"p": 1}))
    assert again["id"] == out["id"] and again["ok"] and not again["new"]  # the same content: the same dataset, kept once
    changed = run(A.freeze(st, _ds(_fz_rows(net0=101.0)), {"p": 1}))  # one trade's result corrected
    assert changed["id"] != out["id"] and changed["ok"]
    other_params = run(A.freeze(st, _ds(_fz_rows()), {"p": 2}))
    assert other_params["id"] not in (out["id"], changed["id"])
    got = run(A.load_frozen(st, out["id"]))
    assert got["ok"] and got["meta"]["state"] == "VERIFIED" and len(got["rows"]) == 5


class _DiesAtChunk(MemoryStore):
    def __init__(self, at: int) -> None:
        super().__init__()
        self.at = at

    async def add_new(self, name, doc):
        if name == "dataset_rows" and doc.get("i") == self.at and self.at >= 0:
            raise RuntimeError("the server stopped while the dataset was written")
        return await super().add_new(name, doc)


def test_a_freeze_interrupted_half_way_is_never_served_and_the_same_freeze_again_completes_it(monkeypatch):
    monkeypatch.setattr(A, "ROWS_CHUNK", 2)
    st = _DiesAtChunk(1)
    ds = _ds(_fz_rows())
    with pytest.raises(RuntimeError):
        run(A.freeze(st, ds, {}))
    fid = A.frozen_identity(ds, {})
    assert st.d["ml_dataset_versions"][fid]["state"] == "BUILDING"
    got = run(A.load_frozen(st, fid))
    assert not got["ok"] and "BUILDING" in got["problems"][0]  # before: served as frozen with a chunk missing
    st.at = -1
    out = run(A.freeze(st, ds, {}))
    assert out["ok"] and out["state"] == "VERIFIED" and out["chunks"] == 3
    assert run(A.load_frozen(st, fid))["ok"]


def test_a_chunk_changed_or_left_by_an_earlier_write_is_never_reported_as_frozen(monkeypatch):
    monkeypatch.setattr(A, "ROWS_CHUNK", 2)
    st = MemoryStore()
    ds = _ds(_fz_rows())
    fid = A.frozen_identity(ds, {})
    bad = [dict(ds["rows"][0], net=-1.0), ds["rows"][1]]
    run(st.add_new("dataset_rows", {"_id": f"{fid}:00000", "dataset_id": fid, "i": 0, "n": 2, "sha256": A.rows_sha256(bad), "rows": bad}))
    out = run(A.freeze(st, ds, {}))
    assert not out["ok"] and out["state"] == "BUILDING" and any("chunk 0" in p for p in out["problems"])  # before: reported frozen
    assert st.d["dataset_rows"][f"{fid}:00000"]["rows"][0]["net"] == -1.0  # nothing replaced: kept for a look
    st2 = MemoryStore()
    ok = run(A.freeze(st2, ds, {}))
    assert ok["ok"]
    st2.d["dataset_rows"][f"{fid}:00001"]["rows"][0]["net"] = 999.0  # changed after it was verified
    assert not run(A.load_frozen(st2, fid))["ok"]
    again = run(A.freeze(st2, ds, {}))
    assert not again["ok"] and again["state"] == "CORRUPT"


def test_two_freezes_of_one_dataset_at_once_verify_it_once(monkeypatch):
    monkeypatch.setattr(A, "ROWS_CHUNK", 2)
    st = RacingStore()
    ds = _ds(_fz_rows())

    async def go():
        st.gate = asyncio.Event()
        return await asyncio.gather(A.freeze(st, ds, {}), A.freeze(st, ds, {}))

    a, b = run(go())
    assert a["ok"] and b["ok"] and a["id"] == b["id"]
    assert len([k for k in st.d["dataset_rows"] if k.startswith(a["id"])]) == 3
    assert st.d["ml_dataset_versions"][a["id"]]["state"] == "VERIFIED"


def test_the_freeze_route_answers_409_when_the_dataset_does_not_verify(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import create_app
    from app.routes import tradeintel as TI

    app = create_app()
    app.state.trade_intel_store = MemoryStore()

    async def rows(*_a, **_k):
        return _fz_rows()

    async def not_ok(_st, ds, _p):
        return {"id": "fz:x", "ok": False, "state": "BUILDING", "problems": ["chunk 0 differs from its own SHA-256"]}

    monkeypatch.setattr(TI.A, "trades_with_market", rows)
    monkeypatch.setattr(TI.A, "freeze", not_ok)
    from .conftest import KEY

    with TestClient(app) as c:
        r = c.post("/v1/tradeintel/dataset/freeze?confirm=true&from=2026-11-01&to=2026-11-30", headers=KEY)
    assert r.status_code == 409 and "not frozen" in r.text and "BUILDING" in r.text


# --- P0 7: the archive deletes only records still as archived; objects written once ---------------------------------------


def _arc_day(st, n=4, day="2026-12-01"):
    run(st.put("data_quality_events", {"_id": f"dq:day_summary:{day}", "kind": "day_summary", "day": day, "at": 1.0}))
    for i in range(n):
        run(st.put("sector_snapshots", {"_id": f"s{i}", "day": day, "at": 1e9 + i, "v": i}))


def _archiver(st, tmp_path, retention=None):
    s = AR.ArchiveSettings()
    s.spec, s.after_days, s.retention_days, s.retention_collections = "test", 2, retention, ("sector_snapshots",)
    return AR.Archiver(st, s, AR.DirTarget(str(tmp_path)))


class _ChangesBeforeDelete(MemoryStore):
    """A record is changed (same id) after the retention's check and before its deletion."""

    def __init__(self) -> None:
        super().__init__()
        self.change = None

    async def delete_exact(self, name, docs):
        if self.change and name == "sector_snapshots":
            _id, f = self.change
            self.change = None
            self.d[name][_id].update(f)
        return await super().delete_exact(name, docs)


def test_the_retention_never_deletes_a_record_changed_after_its_check(tmp_path):
    pytest.importorskip("pyarrow")
    st = _ChangesBeforeDelete()
    _arc_day(st)
    a = _archiver(st, tmp_path)
    run(a.run(ep(DAY, 16, 0), limit=100))
    a.cfg.retention_days = 5
    st.change = ("s2", {"v": 99})  # before: deleted by id, the change lost
    out = run(a.retention(ep(DAY, 16, 0)))
    assert out[0]["deleted"] == 3 and list(st.d["sector_snapshots"]) == ["s2"] and st.d["sector_snapshots"]["s2"]["v"] == 99
    assert any(v["kind"] == "archive_delete_partial" for v in st.d["data_quality_events"].values())


def test_delete_exact_on_mongodb_deletes_only_records_still_as_read():
    async def go():
        st = MongoStore()
        await st.ensure()
        for i in range(4):
            await st.put("sector_snapshots", {"_id": f"m{i}", "day": D_, "at": 1e9 + i, "nested": {"a": i, "b": [1, 2]}})
        read = await st.find("sector_snapshots", {"day": D_})
        await st.merge("sector_snapshots", "m1", {"nested.a": 50})  # changed inside a nested field
        await st.merge("sector_snapshots", "m2", {"extra": True})  # a field added
        await st.put("sector_snapshots", {"_id": "m3", "day": D_, "at": 1e9 + 3, "nested": {"a": 3, "b": [1, 2]}, "_rev": 2})  # rewritten
        n = await st.delete_exact("sector_snapshots", read)
        left = sorted(d["_id"] for d in await st.find("sector_snapshots", {"day": D_}))
        return n, left

    n, left = run(go())
    assert n == 1 and left == ["m1", "m2", "m3"]


def test_one_archive_run_at_a_time_and_a_run_that_loses_its_lease_deletes_nothing_more(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    st = MemoryStore()
    _arc_day(st, n=6)
    a, b = _archiver(st, tmp_path), _archiver(st, tmp_path)
    t0 = ep(DAY, 16, 0)
    assert run(a._acquire(t0)) is True
    assert run(b.run(t0, limit=100)) == [] and "another archive run" in b.status["lease"]  # before: both archived and moved pointers
    run(a._release())
    run(b.run(t0, limit=100))
    assert st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"]["verified"]
    monkeypatch.setattr(AR, "DELETE_CHUNK", 2)
    a.cfg.retention_days = b.cfg.retention_days = 5
    real = st.delete_exact
    calls = {"n": 0}

    async def stolen_after_first(name, docs):  # b takes the lease over (a's ran out) while a deletes
        calls["n"] += 1
        got = await real(name, docs)
        if calls["n"] == 1:
            lease = st.d["archive_manifests"][AR.LEASE_ID]
            lease["until"] = 0
            assert await b._acquire(t0) is True
        return got

    st.delete_exact = stolen_after_first
    run(a.retention(t0))
    assert len(st.d["sector_snapshots"]) == 4 and calls["n"] == 1  # a stopped after its first chunk
    man = st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"]
    assert man["deleting"]["deleted"] == 2 and not man.get("deleted_at") and "lost" in a.status["last_error"]
    st.delete_exact = real
    run(b._release())
    run(b.retention(t0 + 60))
    man = st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"]
    assert man["deleted_at"] and man["deleted_rows"] == 6 and not st.d["sector_snapshots"]


class _PointerRace(MemoryStore):
    """Another run writes the day's pointer between this run's read of it and its own write."""

    def __init__(self) -> None:
        super().__init__()
        self.other = None

    async def cas_put(self, name, doc, expect):
        if self.other is not None and name == "archive_manifests" and doc["_id"] == self.other["_id"]:
            o, self.other = self.other, None
            await super().cas_put(name, o, MISSING if expect is MISSING else expect)
        return await super().cas_put(name, doc, expect)


def test_a_day_s_pointer_written_first_by_another_run_is_never_written_over(tmp_path):
    pytest.importorskip("pyarrow")
    st = _PointerRace()
    _arc_day(st, n=3)
    a = _archiver(st, tmp_path)
    st.other = {"_id": "arc:sector_snapshots:2026-12-01", "kind": "day", "collection": "sector_snapshots", "day": "2026-12-01", "verified": True,
                "version_id": "arc:sector_snapshots:2026-12-01:other", "versions": ["arc:sector_snapshots:2026-12-01:other"], "sha256": "x" * 64,
                "rows": 3, "_rev": 1}
    man = run(a.archive("sector_snapshots", "2026-12-01", 1.0))
    p = st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"]
    assert p["version_id"] == "arc:sector_snapshots:2026-12-01:other" and p["versions"] == ["arc:sector_snapshots:2026-12-01:other"]
    assert man["kind"] == "version" and "kept apart" in a.status["last_error"]  # before: add_new refused silently, reported as the day's
    assert st.d["archive_manifests"][man["_id"]]["verified"]  # this run's version is kept, listed in its own manifest


def test_a_failed_try_is_listed_without_overwriting_a_pointer_another_run_moved(tmp_path):
    pytest.importorskip("pyarrow")
    st = _PointerRace()
    _arc_day(st, n=3)
    a = _archiver(st, tmp_path)
    run(a.archive("sector_snapshots", "2026-12-01", 1.0))
    cur = dict(st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"])
    run(st.put("sector_snapshots", {"_id": "s9", "day": "2026-12-01", "at": 2e9}))

    async def broken(key, body):
        raise OSError(5, "I/O error")

    a.target.put = broken
    st.other = {**cur, "versions": cur["versions"] + ["arc:sector_snapshots:2026-12-01:other"], "version_id": "arc:sector_snapshots:2026-12-01:other",
                "_rev": cur["_rev"] + 1}
    man = run(a.archive("sector_snapshots", "2026-12-01", 2.0))
    p = st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"]
    assert not man["verified"] and p["version_id"] == "arc:sector_snapshots:2026-12-01:other"  # the other run's move kept
    assert "arc:sector_snapshots:2026-12-01:other" in p["versions"] and man["_id"] in p["versions"] and p["last_failed"] == man["_id"]


class _FakeS3:
    def __init__(self, conditional: bool = True) -> None:
        self.objs = {}
        self.calls = []
        self.conditional = conditional

    def put_object(self, Bucket, Key, Body, Metadata=None, **kw):
        self.calls.append(kw)
        if not self.conditional:
            e = RuntimeError("NotImplemented: A header you provided implies functionality that is not implemented (If-None-Match)")
            e.response = {"Error": {"Code": "NotImplemented"}, "ResponseMetadata": {"HTTPStatusCode": 501}}
            raise e
        if kw.get("IfNoneMatch") == "*" and Key in self.objs:
            e = RuntimeError("PreconditionFailed")
            e.response = {"Error": {"Code": "PreconditionFailed"}, "ResponseMetadata": {"HTTPStatusCode": 412}}
            raise e
        self.objs[Key] = Body

    def get_object(self, Bucket, Key):
        import io

        return {"Body": io.BytesIO(self.objs[Key])}


def test_s3_objects_are_created_only_if_absent_and_a_store_that_cannot_is_refused():
    t = AR.S3Target("b", "p", None)
    t._client = _FakeS3()
    run(t.put("k/1.parquet", b"first"))
    run(t.put("k/1.parquet", b"other bytes"))  # before: put_object replaced it
    assert t._client.objs["p/k/1.parquet"] == b"first" and all(c.get("IfNoneMatch") == "*" for c in t._client.calls)
    t2 = AR.S3Target("b", "p", None)
    t2._client = _FakeS3(conditional=False)
    with pytest.raises(RuntimeError, match="cannot create an object only if it is absent"):
        run(t2.put("k/1.parquet", b"x"))
    assert not t2._client.objs


def test_archive_files_chunks_in_atlas_are_never_replaced():
    st = MemoryStore()
    t = AR.AtlasTarget(st)
    run(st.add_new("archive_files", {"_id": "k#0", "key": "k", "i": 0, "n": 2, "data": b"old"}))  # an earlier, unfinished write
    with pytest.raises(FileExistsError):
        run(t.put("k", b"new bytes"))
    assert st.d["archive_files"]["k#0"]["data"] == b"old"
    run(t.put("k2", b"abc"))
    run(t.put("k2", b"abc"))  # the same file again: fine
    assert run(t.get("k2")) == b"abc"


def test_the_retention_stays_off_unless_the_owner_sets_it(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.delenv("TI_RETENTION_DAYS", raising=False)
    s = AR.ArchiveSettings()
    assert s.retention_days is None and s.out()["deletes"] is False
    st = MemoryStore()
    _arc_day(st)
    a = AR.Archiver(st, s, AR.DirTarget(str(tmp_path)))
    run(a.run(ep(DAY, 16, 0) + 30 * 86400, limit=100))
    assert len(st.d["sector_snapshots"]) == 4 and run(a.retention(ep(DAY, 16, 0) + 30 * 86400)) == []


# --- P1: counters, opportunities, availability, metrics, sessions ---------------------------------------------------------

from app.tradeintel import research as RS  # noqa: E402
from app.tradeintel import recorder as RC  # noqa: E402


def test_the_evaluation_counters_are_written_every_minute_with_how_far_they_count():
    assert RC.EVAL_WRITE_S == 60.0  # before: 300 (a crash lost up to 5 minutes of no-trade looks)
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    t0 = ep(DAY, 10, 0)
    rec.note_evaluation("s", "b1", "NO_SIGNAL", "no entry", t0)
    rec._write_evals(t0)
    run(rec.flush(t0))
    rec.note_evaluation("s", "b1", "NO_SIGNAL", "no entry", t0 + 61)
    rec._write_evals(t0 + 61)
    run(rec.flush(t0 + 61))
    part = st.d["strategy_evaluations"][f"ev:paper:b1:{D_}"]["runs"][rec.owner]
    assert part["looks"] == 2 and part["counted_until"] == t0 + 61


def test_a_signal_s_outcome_is_counted_apart_and_never_as_a_second_look():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    t0 = ep(DAY, 10, 0)
    for i in range(3):
        rec.note_evaluation("s", "b1", "NO_SIGNAL", "no entry", t0 + i)
    rec.note_evaluation("s", "b1", "SIGNAL_GENERATED", "a 5-minute close above the range", t0 + 3, {"signal_key": "k1"})
    rec.note_evaluation("s", "b1", "TRADE_EXECUTED", "T1", t0 + 3, {"signal_key": "k1"})
    rec.note_evaluation("s", "b1", "SIGNAL_GENERATED", "a 5-minute close above the range", t0 + 4, {"signal_key": "k2"})
    rec.note_evaluation("s", "b1", "INSUFFICIENT_MARGIN", "insufficient capital", t0 + 4, {"signal_key": "k2", "final": False})
    rec._write_evals(t0 + 5, force=True)
    run(rec.flush(t0 + 5))
    tot = R.eval_totals([st.d["strategy_evaluations"][f"ev:paper:b1:{D_}"]])
    assert tot["looks"] == 5 and tot["signals"] == 2 and tot["executions"] == 1  # before: 7 looks (each outcome a second look)
    assert tot["outcomes"] == {"TRADE_EXECUTED": 1, "INSUFFICIENT_MARGIN": 1} and "TRADE_EXECUTED" not in tot["counts"]
    old = {"runs": {"r0": {"looks": 7, "counts": {"NO_SIGNAL": 3, "SIGNAL_GENERATED": 2, "TRADE_EXECUTED": 1, "INSUFFICIENT_MARGIN": 1}}}}
    o = R.eval_totals([old])  # a run recorded before 3.1: corrected (one outcome a signal)
    assert o["looks"] == 5 and o["signals"] == 2 and o["executions"] == 1 and o["outcomes_unknown_runs"] == 1


def test_one_setup_seen_at_several_looks_is_one_opportunity_whatever_the_price_then():
    sig = {"why": "a 5-minute close 24012.35 above the opening range", "dir": 1, "expiry": "min_dte:2", "plan": {"under_stop": 23950.5}}
    a = R.opportunity_base(None, "s", "b1", D_, {"trades": 0}, sig)
    b = R.opportunity_base(None, "s", "b1", D_, {"trades": 0}, {**sig, "why": "a 5-minute close 24018.10 above the opening range",
                                                               "plan": {"under_stop": 23955.0}})
    assert a == b  # before: two opportunities (the close moved between the looks)
    assert a != R.opportunity_base(None, "s", "b1", D_, {"trades": 0}, {**sig, "dir": -1, "why": "a 5-minute close 23900.00 below the opening range"})
    assert a != R.opportunity_base(None, "s", "b1", D_, {"trades": 1}, sig)  # after a trade: a new one
    assert a != R.opportunity_base(None, "s", "b2", D_, {"trades": 0}, sig)  # another book


class _Strat:
    def __init__(self, sid, version=1):
        self.sid, self.version = sid, version

    def describe(self):
        return {"id": self.sid, "version": self.version}


class _Trial:
    def __init__(self):
        self.strats = {"s": _Strat("s")}
        self.book = "s:2026-12-01:aa"

    def is_on(self, sid):
        return True

    def book_id(self, sid):
        return self.book


def test_availability_is_per_version_and_book_and_minutes_nobody_watched_are_unobserved():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    rec.trial = _Trial()
    t0 = ep(DAY, 9, 15)
    for i in range(100):
        rec._sample_availability(t0 + 60 * i)
    rec.trial.book = "s:2026-12-01:bb"  # the book reset that day
    for i in range(100, 150):
        rec._sample_availability(t0 + 60 * i)
    rec._write_evals(t0 + 9000, force=True)
    run(rec.flush(t0 + 9000))
    av = [d for d in st.d["strategy_evaluations"].values() if d["kind"] == "availability"]
    assert len(av) == 2 and {d["book_id"] for d in av} == {"s:2026-12-01:aa", "s:2026-12-01:bb"}  # before: one record for the strategy
    tot = R.avail_totals(av, R.SESSION_MINUTES)
    assert tot["minutes_on"] == 150 and tot["minutes_unobserved"] == 225  # the recorder was down for the rest: never no-trade time
    assert [b["minutes_on"] for b in tot["by_book"]] == [100, 50]


def test_a_switched_on_session_without_a_trade_is_no_trade_only_when_it_was_watched_with_its_data():
    from app.routes import tradeintel as TI

    watched = {"availability": {"minutes_unobserved": 3}, "evaluations": {"looks": 375, "counts": {"NO_SIGNAL": 370, "STALE_DATA": 5}}}
    assert TI.session_class(watched, False, False) == "no_trade"
    assert TI.session_class({**watched, "availability": {"minutes_unobserved": 120}}, False, False) == "downtime"  # before: a no-trade session
    assert TI.session_class(watched, True, False) == "downtime"
    stale = {**watched, "evaluations": {"looks": 375, "counts": {"NO_SIGNAL": 300, "STALE_DATA": 75}}}
    assert TI.session_class(stale, False, False) == "missing_data"
    assert TI.session_class(watched, False, True) == "missing_data"


def _m(day, net, book="b1", ver="v1", mae=None, entry=None, complete=True):
    return {"trade_id": f"{book}{day}{net}", "day": day, "sid": "s", "version_id": ver, "book_id": book, "open": False, "net": net,
            "result": "WIN" if net > 0 else "LOSS", "entry_at": entry or 0, "exit_at": (entry or 0) + 100, "mae_rs": mae, "market_complete": complete}


def test_completeness_counts_unknown_apart_and_the_win_rate_interval_is_by_session():
    rows = []
    for i in range(6):  # each day: four trades with the same result (one market a day)
        rows += [_m(f"2026-11-{i + 2:02d}", 100.0 if i % 2 == 0 else -100.0, entry=1000.0 * i + j) for j in range(4)]
    rows[0]["market_complete"] = None
    rows[1]["market_complete"] = False
    m = RS.strategy_metrics(rows, [], [], 500000.0)
    assert m["completeness_counts"] == {"complete": 22, "incomplete": 1, "unknown": 1, "of": 24}
    lo, hi = m["win_rate_95"]
    wlo, whi = m["win_rate_95_trades"]
    assert hi - lo > whi - wlo  # the trades of a day are one observation: the interval is wider than the trade-level one


def test_the_mark_to_market_drawdown_is_per_book_never_summed_across_books():
    a = [_m("2026-11-02", -100.0, "b1", mae=-500.0, entry=10.0), _m("2026-11-02", 50.0, "b1", mae=-200.0, entry=200.0)]
    b = [_m("2026-11-02", -100.0, "b2", mae=-950.0, entry=20.0)]  # open while b1's first trade was: two books, two positions
    assert RS.mtm_drawdown(a) == -500.0 and RS.mtm_drawdown(b) == -950.0
    assert RS.mtm_drawdown(a + b) == -950.0  # before: -1050 (b1's closed loss plus b2's open loss as one book's equity)
    m = RS.strategy_metrics(a + b, [], [], 500000.0)
    assert m["mtm_drawdown"] == -950.0 and m["mtm_drawdown_basis"] == "per book (the worst book)"


def test_the_recent_period_is_never_called_out_of_sample():
    rows = [_m(f"2026-11-{i + 2:02d}", 100.0, entry=float(i)) for i in range(12)]
    m = RS.strategy_metrics(rows, [], [], 500000.0)
    assert "out_of_sample" not in m and m["recent_period"] == 100.0 and m["recent_period_trades"] == 4
    assert "NOT untouched out-of-sample" in RS.METRIC_DEFS["recent_period"] and "out_of_sample" not in RS.DEFAULT_WEIGHTS
    assert RS.parse_weights("out_of_sample:20")["recent_period"] == 20.0  # the old name still read


def test_a_version_s_risk_adjusted_return_uses_only_that_version_s_own_sessions():
    from fastapi.testclient import TestClient

    from app.main import create_app

    from .conftest import KEY

    st = MemoryStore()
    # Phase 3.2: a session counts as a 0 only when it was watched with its data (its looks and availability recorded)
    _watched = {"evaluations": {"looks": 375, "counts": {"NO_SIGNAL": 375}}, "availability": {"minutes_on": 375, "minutes_unobserved": 0}}
    days1 = [f"2026-11-{d:02d}" for d in (2, 3, 4, 5, 6, 9)]
    days2 = [f"2026-11-{d:02d}" for d in (10, 11, 12, 13, 16, 17, 18, 19, 20, 23)]
    for i, d in enumerate(days1[:5]):
        run(st.put("strategy_trade_history", {**_m(d, 100.0 + i, ver="v1", entry=1e9 + i), "_id": f"t1{i}", "trade_id": f"t1{i}"}))
    for d in days1:
        run(st.put("strategy_evaluations", {"_id": f"av:s:{d}:1", "kind": "availability", "sid": "s", "day": d, "version_id": "v1", "book_id": "b1",
                                            "runs": {"r": {"minutes_on": 375, "minutes_off": 0}}}))
        run(st.put("daily_strategy_metrics", {"_id": f"{d}:s", "day": d, "sid": "s", "on": True, "version_id": "v1", **_watched}))
    for d in days2:  # the next version's sessions (switched on, its own trades or none)
        run(st.put("strategy_evaluations", {"_id": f"av:s:{d}:2", "kind": "availability", "sid": "s", "day": d, "version_id": "v2", "book_id": "b1",
                                            "runs": {"r": {"minutes_on": 375, "minutes_off": 0}}}))
        run(st.put("daily_strategy_metrics", {"_id": f"{d}:s", "day": d, "sid": "s", "on": True, "version_id": "v2", **_watched}))
    app = create_app()
    app.state.trade_intel_store = st
    with TestClient(app) as c:
        r = c.get("/v1/tradeintel/ranking?from=2026-11-01&to=2026-11-30&by=version", headers=KEY)
    assert r.status_code == 200
    rows = r.json()["periods"][0]
    allm = {x["sid"]: x for x in rows.get("ranked", []) + rows.get("not_ranked", [])}
    v1 = allm["s|v1"]
    assert v1["risk_adjusted_days"] == 6 and v1["risk_adjusted_basis"].startswith("days with trades and the no-trade sessions")  # before: 16 (the other version's sessions as zeros)
