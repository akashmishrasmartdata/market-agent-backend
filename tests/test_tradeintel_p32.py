"""
Phase 3.2 (the review of TradeIntel-Review-4, 25 Dec 2026): each remaining defect of the recording and research side
reproduced, then fixed. The options trial's and the engine's items have their own tests (tests/test_opt_trial_p32.py
or tests/test_opt_trial_safety.py, tests/test_p0_engine_safety.py).

P0 1 the WAL never answers "durable" while a record it had no room for is not in the database (sync, close, claimed
logs); spilled records held in memory are read back, never counted as lost. P0 3 a newer write of the same value
moves the field's revision; a full trade write keeps the fields merged after it. P0 5 a trade's outcome is versioned
(each version available only once its write is confirmed): a strategy's history at a decision uses the version known
then; strict datasets quarantine rows whose label availability is unknown and purge by the label's own availability;
unknown contract times and unresolved exits are kept apart. P1: unknown sessions, every period classified, drawdown
per book, risk-adjusted return over watched sessions only. Reconciliation compares prices, charges and P&L.
Nothing here changes a strategy's rules, stops, targets or sizing.
"""

from __future__ import annotations

import asyncio
import copy
import glob
import os
import time
from datetime import datetime, timezone

from app.tradeintel import analytics as A, durable as D, records as R, research as RS
from app.tradeintel.recorder import Recorder
from app.tradeintel.store import MemoryStore

from .conftest import run
from .test_opt_trial import DAY
from .test_tradeintel import cfg
from .test_tradeintel_p31 import _Disk, _File, _age, _dead_run, _flaky, _pos, _rec, _w

D_ = DAY.isoformat()
B = datetime(2026, 11, 2, 4, 0, tzinfo=timezone.utc).timestamp()  # 09:30 IST on 2 Nov 2026: day i is B + 86400 * i


# --- P0 1: a record the WAL had no room for ------------------------------------------------------------------------------


def test_a_record_the_wal_had_no_room_for_keeps_sync_false_until_the_database_has_it(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "WAL_HELD_MAX", 1)
    disk = _Disk()
    w = D.WAL(str(tmp_path), "ti-a")
    _flaky(w, disk)
    disk.full = True
    w.append(1, "ti-a:1", 1.0, _rec(1))
    w.append(2, "ti-a:2", 2.0, _rec(2))  # no room left in memory: not kept in the WAL
    assert w.sync() is False
    disk.full = False  # the disk recovers
    assert w.sync() is False  # before: True, with record 2 on no disk
    st = w.status()
    assert st["missing"] == 1 and st["durable"] is False and not w.ok
    assert [r.item[2]["_id"] for r in D.read_run(str(tmp_path / "ti-a"))[0]] == ["e1"]
    w.ack([2])  # the database has it now
    assert w.sync() is True and w.status()["missing"] == 0 and w.ok
    assert w.close() is True


def test_close_is_not_clean_while_a_record_is_neither_on_the_disk_nor_in_the_database(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "WAL_HELD_MAX", 1)
    disk = _Disk()
    w = D.WAL(str(tmp_path), "ti-b")
    _flaky(w, disk)
    disk.full = True
    w.append(1, "ti-b:1", 1.0, _rec(1))
    w.append(2, "ti-b:2", 2.0, _rec(2))
    assert w.sync() is False  # both handed to the writer while the disk is full: record 2 found no room
    disk.full = False
    assert w.close() is False  # before: True (record 1 written, record 2 on no disk nor in the database)


def _claiming(tmp_path, monkeypatch):
    """A dead run's log of two records claimed by a run whose disk is full and whose memory has room for one line."""
    _dead_run(str(tmp_path), "ti-old", ["x1", "x2"], clean=True)
    monkeypatch.setattr(D, "WAL_HELD_MAX", 1)
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    disk = _Disk()
    _flaky(rec.wal, disk)
    disk.full = True
    asyncio.run(rec.recover(time.time()))
    disk.full = False  # the disk recovers before the records reach the database
    asyncio.run(rec._claim_wal(time.time()))  # the next periodic look
    return st, rec


def test_a_claimed_log_is_kept_while_one_of_its_records_is_only_in_memory(tmp_path, monkeypatch):
    st, rec = _claiming(tmp_path, monkeypatch)
    assert len(glob.glob(str(tmp_path / "ti-old.claimed-*"))) == 1  # before: released (sync said True)
    asyncio.run(rec.flush(time.time()))  # in the database now
    assert {"x1", "x2"} <= set(st.d["trade_events"])
    asyncio.run(rec._claim_wal(time.time()))
    assert glob.glob(str(tmp_path / "ti-old.claimed-*")) == []  # released once every record is safe
    rec.wal.close()


def test_disk_full_then_recovery_then_a_crash_before_the_database_loses_nothing(tmp_path, monkeypatch):
    st, a = _claiming(tmp_path, monkeypatch)
    # the process dies now, before any database write: no clean stop, its heartbeats go stale
    a.wal._cmds.put(("close", False, __import__("threading").Event(), {"ok": False}))
    a.wal._thread.join(timeout=2)
    _age(str(tmp_path / a.owner / "alive"), 1000)
    for p in glob.glob(str(tmp_path / "ti-old.claimed-*")):  # its claim is as old as its claimer's last heartbeat
        _age(os.path.join(p, "claim-alive"), 1000)
        os.rename(p, p.rsplit("-", 1)[0] + f"-{int((time.time() - 1000) * 1000)}")
    st2 = MemoryStore()
    monkeypatch.setattr(D, "WAL_HELD_MAX", 50000)
    b = Recorder(None, st2, None, settings=cfg(spool_dir=str(tmp_path)))
    asyncio.run(b.recover(time.time()))
    asyncio.run(b.flush(time.time()))
    assert {"x1", "x2"} <= set(st2.d["trade_events"])  # before: x2 lost (the claimed log was deleted on a false "durable")
    b.wal.close()


def test_spilled_records_held_in_memory_are_read_back_never_counted_lost(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CRITICAL_MAX", 2)
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    disk = _Disk()
    _flaky(rec.wal, disk)
    rec._push("put", "trade_events", {"_id": "q1", "day": D_, "at": 1.0})
    rec._push("put", "trade_events", {"_id": "q2", "day": D_, "at": 2.0})
    assert rec.wal.sync()
    disk.full = True
    with monkeypatch.context() as m:  # the WAL looked fine when the record was spilled; the disk refused it just after
        m.setattr(D.WAL, "ok", property(lambda self: True))
        rec._push("put", "trade_events", {"_id": "q3", "day": D_, "at": 3.0})
    assert rec._spill_n == 1 and rec.wal.sync() is False and rec.wal.status()["held"] == 1
    rec._q.clear()  # room again in the queue (the first two written)
    asyncio.run(rec._refill(time.time()))
    assert [it[2]["_id"] for it in rec._q if it[1] == "trade_events"] == ["q3"]  # before: counted lost (records_lost row), never written
    assert not [x for x in (st.d.get("data_quality_events") or {}).values() if x.get("kind") == "records_lost"]
    disk.full = False
    asyncio.run(rec.flush(time.time()))
    assert "q3" in st.d["trade_events"]
    rec.wal.close()


def test_a_line_on_its_way_to_the_wal_writer_is_not_a_wal_failure(tmp_path):
    # found by the candidate's full run: the status read while the writer thread held a fresh line made a false
    # wal_unavailable row (a recorder-down kind: the day's sessions became downtime)
    rec = Recorder(None, MemoryStore(), None, settings=cfg(spool_dir=str(tmp_path)))
    real = rec.wal.status
    rec.wal.status = lambda: {**real(), "on": True, "failed_since": None, "held": 3, "missing": 0}
    rec._wal_watch(time.time())
    assert not [it for it in rec._q if it[1] == "data_quality_events"]  # before: a wal_unavailable row
    rec.wal.status = lambda: {**real(), "on": True, "failed_since": time.time(), "held": 3, "missing": 0}  # the disk refused them
    rec._wal_watch(time.time())
    assert [it[2]["kind"] for it in rec._q if it[1] == "data_quality_events"] == ["wal_unavailable"]
    rec.wal.status = real
    rec.wal.close()


# --- P0 3: revisions --------------------------------------------------------------------------------------------------


def test_a_newer_write_of_the_same_value_moves_the_field_s_revision():
    cur = R.fields_merged(None, "X", {"f": "same"}, 10)
    cur = R.fields_merged(cur, "X", {"f": "same"}, 20) or cur  # nothing to change in the value, but a newer write of it
    cur = R.fields_merged(cur, "X", {"f": "stale"}, 15) or cur  # an older write replayed
    assert cur["f"] == "same" and cur["_frev"]["f"] == 20  # before: "stale", revision 15
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    for v, rev in (("same", 10), ("same", 20), ("stale", 15)):
        _w(rec, "merge", "strategy_signals", ("S1", {"outcome": v}, rev))
    assert st.d["strategy_signals"]["S1"]["outcome"] == "same" and st.d["strategy_signals"]["S1"]["_frev"]["outcome"] == 20


def test_a_full_trade_write_keeps_the_references_merged_after_it_and_records_its_own():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    base = {"_id": "T", "day": D_, "open": True, "entry_at": 1.0}
    _w(rec, "trade", "strategy_trade_history", {**base, "_rev": 100, "signal_snapshot_id": None})
    _w(rec, "merge", "strategy_trade_history", ("T", {"signal_id": "S-new", "signal_snapshot_id": "M-new", "entry_snapshot_id": "E-new"}, 150))
    # a trade snapshot made before that merge reached it (its own copy of the references is older) arrives now
    _w(rec, "trade", "strategy_trade_history", {**base, "_rev": 120, "signal_id": "S-old", "signal_snapshot_id": "M-old", "entry_snapshot_id": None})
    t = st.d["strategy_trade_history"]["T"]
    assert (t["signal_id"], t["signal_snapshot_id"], t["entry_snapshot_id"]) == ("S-new", "M-new", "E-new")  # before: S-old / M-old
    assert t["_frev"]["signal_id"] == 150
    _w(rec, "trade", "strategy_trade_history", {**base, "_rev": 200, "signal_id": "S-200"})  # a later snapshot with its own value
    t = st.d["strategy_trade_history"]["T"]
    assert t["signal_id"] == "S-200" and t["_frev"]["signal_id"] == 200 and t["signal_snapshot_id"] == "M-new"  # kept: not in that snapshot


# --- P0 5: versioned outcomes and strict datasets ----------------------------------------------------------------------


class _SlowCommit(MemoryStore):
    """A trade's write takes a moment to commit; when each committed is noted."""

    def __init__(self) -> None:
        super().__init__()
        self.commits = []

    async def cas_put(self, name, doc, expect):
        await asyncio.sleep(0.02)
        ok = await super().cas_put(name, doc, expect)
        if ok and name == "strategy_trade_history":
            self.commits.append((time.time(), copy.deepcopy(doc)))
        return ok


def test_each_outcome_is_a_version_available_only_once_its_write_is_confirmed():
    st = _SlowCommit()
    rec = Recorder(None, st, None, settings=cfg())
    _w(rec, "trade", "strategy_trade_history", {**R.trade_doc(None, "s", _pos(), True, "b1", "e", {}), "_rev": 1})
    _w(rec, "trade", "strategy_trade_history", {**R.trade_doc(None, "s", _pos(), False, "b1", "e", {}), "_rev": 2})
    _w(rec, "trade", "strategy_trade_history", {**R.trade_doc(None, "s", _pos(), False, "b1", "e", {}), "_rev": 3})  # the same outcome again
    _w(rec, "trade", "strategy_trade_history", {**R.trade_doc(None, "s", _pos(net=-250.0), False, "b1", "e", {}), "_rev": 4})  # corrected
    t = st.d["strategy_trade_history"]["T1"]
    vs = t["outcome_versions"]  # before: no versions (only the first availability, kept whatever the correction)
    assert sorted(vs) == ["1", "2"] and vs["1"]["net"] == 2900.0 and vs["2"]["net"] == -250.0
    first_close = next(c for c, d in st.commits if d.get("open") is False and d.get("net") == 2900.0)
    correction = next(c for c, d in st.commits if d.get("net") == -250.0)
    assert vs["1"]["available_at"] >= first_close and vs["2"]["available_at"] >= correction  # stamped after the commit, never before
    assert t["outcome_available_at"] == vs["1"]["available_at"] and t["net"] == -250.0
    row = A.flat_trade(t, None)
    assert row["outcome_versions"] == vs


def _row(tid, dec, exit_, versions=None, net=100.0, day="2026-11-02", **kw):
    r = {"trade_id": tid, "day": day, "sid": "s", "version_id": "v1", "book_id": "b1", "open": False, "net": net, "result": "WIN" if net > 0 else "LOSS",
         "exit_kind": "target", "entry_at": dec, "decision_at": dec, "exit_at": exit_, "m_snapshot_id": f"m-{tid}", "m_available_at": dec - 5,
         "m_at": dec - 10, "outcome_available_at": None if not versions else min((v["available_at"] for v in versions.values() if v.get("available_at")), default=None),
         "outcome_versions": versions}
    r.update(kw)
    return r


def _v(n, net, exit_, avail, **kw):
    return {"v": n, "net": net, "exit_at": exit_, "available_at": avail, "written_at": avail, **kw}


def test_a_corrected_outcome_never_enters_the_history_of_a_decision_made_before_the_correction():
    a = _row("A", 50.0, 90.0, {"1": _v(1, 100.0, 90.0, 100.0), "2": _v(2, -250.0, 90.0, 200.0)}, net=-250.0)
    b = _row("B", 150.0, 160.0, {"1": _v(1, 10.0, 160.0, 170.0)}, net=10.0)
    c = _row("C", 250.0, 260.0, {"1": _v(1, 10.0, 260.0, 270.0)}, net=10.0)
    h = A.strategy_history([a, b, c], strict=True)
    assert h["B"]["s_drawdown_rs"] == 0.0 and h["B"]["_state"] == "verified"  # before: -250 (the correction made at 200, verified)
    assert h["C"]["s_drawdown_rs"] == -250.0  # after the correction it is known
    pend = _row("P", 50.0, 90.0, {"1": {"v": 1, "net": 100.0, "exit_at": 90.0, "available_at": None, "written_at": 95.0}})
    assert A.strategy_history([pend, b], strict=True)["B"]["_state"] == "unknown_availability"  # written, never confirmed: not assumed


def test_a_strict_dataset_quarantines_rows_whose_label_availability_is_unknown_and_purges_by_the_label_s_own():
    rows = [_row(f"t{i}", B + 86400 * i, B + 86400 * i + 100, {"1": _v(1, 100.0, B + 86400 * i + 100, B + 86400 * i + 200)},
                 day=f"2026-11-{i + 2:02d}") for i in range(6)]
    rows.append(_row("old", B + 86400 * 7, B + 86400 * 7 + 100, None, day="2026-11-09"))  # no availability recorded at all
    ds = A.dataset(rows, train=1.0, valid=0.0, embargo_days=0)
    assert "old" not in {x["trade_id"] for x in ds["rows"]} and ds["left_out"]["label_availability_unknown"] == ["old"]  # before: in the train part
    late = _row("late", B, B + 100, {"1": _v(1, 100.0, B + 100, B + 200), "2": _v(2, -50.0, B + 100, B + 86400 * 4)}, net=-50.0)
    ds = A.dataset([late] + rows[1:6], train=0.5, valid=0.5, embargo_days=0)  # corrected on a validation day: its label reaches into it
    assert "late" in ds["purged"]  # before: kept (its first availability was on its own day)


def test_contract_features_of_an_unknown_chain_time_are_left_empty_in_a_strict_dataset():
    t = {"entry_at": 1000.0, "entry_contract": [{"premium_chg_5m_pct": 1.5, "spread_pct": 0.4}, {"premium_chg_5m_pct": 0.5, "spread_pct": 0.6}]}
    c = A.contract_fields(t)
    rows = [_row(f"t{i}", B + 86400 * i, B + 86400 * i + 100, {"1": _v(1, 100.0, B + 86400 * i + 100, B + 86400 * i + 200)},
                 day=f"2026-11-{i + 2:02d}", **c) for i in range(3)]
    ds = A.dataset(rows, train=1.0, valid=0.0, embargo_days=0)
    assert ds["rows"] and all(x["c_spread_pct"] is None for x in ds["rows"])  # before: 0.6 (when the chain was read is not known)
    assert all("contract" in (x["pit_nulled"] or []) for x in ds["rows"])


def test_unresolved_exits_are_kept_apart_from_the_normal_dataset():
    rows = [_row(f"t{i}", B + 86400 * i, B + 86400 * i + 100, {"1": _v(1, 100.0, B + 86400 * i + 100, B + 86400 * i + 200)},
                 day=f"2026-11-{i + 2:02d}", unresolved_exit=(i == 1)) for i in range(3)]
    ds = A.dataset(rows, train=1.0, valid=0.0, embargo_days=0)
    assert "t1" not in {x["trade_id"] for x in ds["rows"]} and ds["left_out"]["not_normal"] == ["t1"]  # before: a normal label
    assert [x["trade_id"] for x in A.dataset(rows, train=1.0, valid=0.0, embargo_days=0, kind="unresolved")["rows"]] == ["t1"]


# --- P0 4 (the records' side): reconciliation compares prices, charges and P&L --------------------------------------------


def test_reconciliation_compares_each_trade_s_prices_charges_and_net_with_the_book():
    book = [{"id": "T1", "day": D_, "net": 900.0, "gross": 1000.0, "charges": 100.0, "legs": [{"entry": 100.0, "exit": 80.0}, {"entry": 90.0, "exit": 70.0}]}]
    rec_ = [{"_id": "T1", "open": False, "book_id": "b1", "net": 900.0, "gross": 1000.0, "charges": 100.0,
             "legs": [{"entry": 100.0, "exit": 80.0}, {"entry": 90.0, "exit": 70.0}]}]
    assert R.reconcile_book(book, rec_, "b1")["ok"]
    bad = copy.deepcopy(rec_)
    bad[0]["legs"][1]["exit"], bad[0]["charges"], bad[0]["net"], bad[0]["gross"] = 75.0, 110.0, 900.0, 1010.0  # the same net, other fills
    r = R.reconcile_book(book, bad, "b1")
    assert r["ok"] is False and {d["field"] for d in r["differs"]} == {"legs.1.exit", "charges", "gross"}  # before: ok (count and net only)


class _BookTrial:
    def __init__(self, books):
        self.books, self.strats, self.loaded, self._lease_until = books, {}, True, time.time() + 600

    def book_id(self, sid):
        return "b1"


def test_a_record_whose_figures_differ_from_its_book_is_written_again_from_the_book():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    now = time.time()
    tr = _pos(closed_at=now - 300, opened_at=now - 900, day=D_, gross=3000.0, charges=100.0)
    rec.trial = _BookTrial({"s": {"trades": [tr], "position": None}})
    _w(rec, "trade", "strategy_trade_history", {**R.trade_doc(None, "s", {**tr, "net": 2500.0, "charges": 500.0}, False, "b1", "e", {}), "_rev": 5})
    assert run(rec.reconcile(now)) == ["T1"]  # before: [] (only a missing or still-open record was written again)
    asyncio.run(rec.flush(now))
    t = st.d["strategy_trade_history"]["T1"]
    assert t["net"] == 2900.0 and t["charges"] == 100.0 and t["corrected"]["fields"] and not t.get("rebuilt")
    assert sorted(t["outcome_versions"]) == ["1", "2"]  # the wrong figures stay as the version known until the correction


# --- P1: research ---------------------------------------------------------------------------------------------------------


def test_a_session_with_no_look_or_no_availability_recorded_is_unknown_never_no_trade():
    from app.routes import tradeintel as TI

    watched = {"availability": {"minutes_on": 372, "minutes_unobserved": 3}, "evaluations": {"looks": 375, "counts": {"NO_SIGNAL": 375}}}
    assert TI.session_class(watched, False, False) == "no_trade"
    assert TI.session_class({**watched, "evaluations": {"looks": 0}}, False, False) == "unknown"  # before: no_trade
    assert TI.session_class({"evaluations": watched["evaluations"]}, False, False) == "unknown"  # before: no_trade
    assert TI.session_class({**watched, "evaluations": {"looks": 0}}, True, False) == "downtime"


def _client(st):
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app()
    app.state.trade_intel_store = st
    return TestClient(app)


def _on_day(st, d, sid="s", looks=375, ver="v1", unobserved=0):
    run(st.put("daily_strategy_metrics", {"_id": f"{d}:{sid}", "day": d, "sid": sid, "on": True, "version_id": ver,
                                          "evaluations": {"looks": looks, "counts": {"NO_SIGNAL": looks}},
                                          "availability": {"minutes_on": 375 - unobserved, "minutes_unobserved": unobserved}}))


def test_a_period_without_any_trade_still_classifies_its_sessions():
    from .conftest import KEY

    st = MemoryStore()
    _on_day(st, "2026-11-02")
    _on_day(st, "2026-11-03", unobserved=100)
    with _client(st) as c:
        r = c.get("/v1/tradeintel/report?period=day&from=2026-11-01&to=2026-11-30", headers=KEY).json()
    by = {p["period"]: p for p in r["periods"]}
    assert by["2026-11-02"]["no_trade_sessions"] == {"s": 1}  # before: {} (a period with no trade at all was listed empty)
    assert by["2026-11-03"]["downtime_sessions"] == {"s": 1}


def test_the_ranking_s_drawdown_is_per_book_never_pooled_across_books():
    def t(day, net, book, at):
        return {"trade_id": f"{book}{at}", "day": day, "sid": "s", "version_id": "v1", "book_id": book, "open": False, "net": net,
                "result": "WIN" if net > 0 else "LOSS", "entry_at": at, "exit_at": at + 10}

    rows = [t("2026-11-02", -100.0, "b1", 1.0), t("2026-11-02", 50.0, "b1", 2.0), t("2026-11-03", -100.0, "b2", 3.0)]
    m = RS.strategy_metrics(rows, [], [], 500000.0)
    assert m["max_drawdown"] == -100.0 and m["max_drawdown_basis"] == "per book (the worst book)"  # before: -150 (two books as one equity)


def test_downtime_and_unknown_sessions_are_not_zero_return_sessions_in_the_risk_adjusted_return():
    from .conftest import KEY

    st = MemoryStore()
    days = [f"2026-11-{d:02d}" for d in (2, 3, 4, 5, 6, 9, 10, 11)]
    for i, d in enumerate(days[:5]):
        run(st.put("strategy_trade_history", {"_id": f"t{i}", "trade_id": f"t{i}", "day": d, "sid": "s", "version_id": "v1", "book_id": "b1",
                                              "open": False, "net": 100.0 + i, "result": "WIN", "entry_at": 1e9 + i, "exit_at": 1e9 + i + 10}))
    for d in days[:5]:
        _on_day(st, d)
    _on_day(st, days[5])  # watched, no trade: a 0
    _on_day(st, days[6], unobserved=200)  # the recorder down most of it: not a 0
    _on_day(st, days[7], looks=0)  # nothing recorded: not a 0
    with _client(st) as c:
        r = c.get("/v1/tradeintel/ranking?from=2026-11-01&to=2026-11-30&by=strategy", headers=KEY).json()
    rows = r["periods"][0]
    m = {x["sid"]: x for x in rows.get("ranked", []) + rows.get("not_ranked", [])}["s"]
    assert m["risk_adjusted_days"] == 6  # before: 8 (downtime and unknown sessions counted as zero-return sessions)
