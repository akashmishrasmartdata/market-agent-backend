"""
Trade intelligence: the reliability fixes of the outside review of 24 Dec 2026, each with a failure injected.

P0: point in time (available_at), the write-ahead log kept until its records are safe (and read back past the queue's
room), unique ids across a same-day book reset, signal ids that survive a restart, premium marks counted once, the
retention deleting only the archived ids, option contracts matched by expiry and instrument key. P1: the day before's
caches, the age of referenced parts, provisional day numbers, OI with missing values, the dataset's point-in-time check
and frozen splits, the ranking's two levels.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

import pytest

from app.tradeintel import analytics as A, archive as AR, durable as D, features as F, records as R, research as RS, snapshot as S
from app.tradeintel.recorder import Recorder
from app.tradeintel.shadow import ShadowNotes
from app.tradeintel.store import RAW, MemoryStore
from app.trading import opt_trial as O

from .conftest import confirmed
from .test_opt_trial import DAY, ep
from .test_tradeintel import ID, SID, UID, a_day, cfg, run_both, setup

D_ = DAY.isoformat()


# --- P0 1: point in time ------------------------------------------------------------------------------------------------


class SlowQuotes:
    """Wraps a feed: its quotes take `delay` seconds (a slow Upstox answer)."""

    def __init__(self, feed, delay: float) -> None:
        self._f, self.delay = feed, delay

    def __getattr__(self, k):
        return getattr(self._f, k)

    async def quotes(self, keys):
        await asyncio.sleep(self.delay)
        return await self._f.quotes(keys)


def test_a_snapshot_is_known_only_once_complete_and_says_when_each_part_was_read():
    feed, tr, rec, st = setup(switch=False)
    rec.feed = SlowQuotes(feed, 0.3)
    t = ep(DAY, 10, 0, 0)
    feed.now = t
    asyncio.run(rec.tick(t))
    snap = next(m for m in st.d["market_snapshots"].values() if m["kind"] == "periodic")
    assert snap["requested_at"] == snap["at"] == t and snap["available_at"] >= t + 0.3 and snap["pit"]["v"] == 2
    q = snap["sources"]["quotes"]
    assert q["requested_at"] <= q["received_at"] <= snap["available_at"] and q["received_at"] >= t + 0.3
    assert q["future_exchange_ts"] and q["future_age_s"] is not None  # the exchange's trade time, apart from when it was read
    assert snap["sources"]["chain"]["received_at"] >= q["received_at"]
    # a decision 0.1 s after the snapshot began: it was not complete yet, so it is not the decision's snapshot
    assert rec.decision_snapshot(t + 0.1) is None
    assert rec.decision_snapshot(snap["available_at"]) == snap["_id"]


def test_the_database_lookup_uses_available_at_and_a_v1_snapshot_only_well_before():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    t = ep(DAY, 11, 0, 0)

    async def go():
        await st.put("market_snapshots", {"_id": "v1-early", "day": D_, "kind": "periodic", "at": t - 90})
        await st.put("market_snapshots", {"_id": "v1-late", "day": D_, "kind": "periodic", "at": t - 10})  # may have been read after t
        assert await rec._snapshot_before(t) == "v1-early"
        await st.put("market_snapshots", {"_id": "v2-done", "day": D_, "kind": "periodic", "at": t - 60, "available_at": t - 50})
        await st.put("market_snapshots", {"_id": "v2-slow", "day": D_, "kind": "periodic", "at": t - 5, "available_at": t + 3})  # complete after t
        return await rec._snapshot_before(t)

    assert asyncio.run(go()) == "v2-done"


def test_the_dataset_leaves_out_a_snapshot_completed_after_the_decision():
    d = D_
    base = {"sid": "s", "day": d, "open": False, "result": "WIN", "market_complete": True, "m_regime": "x"}
    rows = [
        {**base, "trade_id": "ok", "net": 10.0, "entry_at": 1000.0, "exit_at": 1100.0, "m_snapshot_id": "a", "m_at": 940.0, "m_available_at": 950.0},
        {**base, "trade_id": "late", "net": 10.0, "entry_at": 1000.0, "exit_at": 1100.0, "m_snapshot_id": "b", "m_at": 995.0, "m_available_at": 1003.0},
        {**base, "trade_id": "v1", "net": 10.0, "entry_at": 1000.0, "exit_at": 1100.0, "m_snapshot_id": "c", "m_at": 940.0},
        {**base, "trade_id": "v1-near", "net": 10.0, "entry_at": 1000.0, "exit_at": 1100.0, "m_snapshot_id": "e", "m_at": 990.0},
        {**base, "trade_id": "manual", "net": -5.0, "entry_at": 1000.0, "exit_at": 1100.0, "m_snapshot_id": "f", "m_at": 900.0, "m_available_at": 910.0,
         "manual": True},
    ]
    rows = [confirmed(r) for r in rows]  # each outcome confirmed at its exit (Phase 3.2)
    assert [A.pit_state(r) for r in rows] == ["verified", "after_decision", "unverified_v1", "after_decision", "verified"]
    ds = A.dataset(rows, embargo_days=0, pit_strict=False, normal_only=False)  # research: every trade
    kept = {r["trade_id"]: r["pit"] for r in ds["rows"]}
    assert kept == {"ok": "verified", "v1": "unverified_v1", "manual": "verified"}
    assert sorted(ds["left_out"]["snapshot_after_decision"]) == ["late", "v1-near"]
    assert {r["trade_id"] for r in A.dataset(rows, embargo_days=0, pit_strict=True, normal_only=False)["rows"]} == {"ok", "manual"}
    assert {r["trade_id"] for r in A.dataset(rows, embargo_days=0, pit_strict=False, normal_only=True)["rows"]} == {"ok", "v1"}
    training = A.dataset(rows, embargo_days=0)  # the defaults (Phase 3): for training, both
    assert {r["trade_id"] for r in training["rows"]} == {"ok"} and training["for_training"] is True
    assert training["left_out"]["pit_unverified_v1"] == ["v1"] and training["left_out"]["not_normal"] == ["manual"]
    one = next(r for r in ds["rows"] if r["trade_id"] == "manual")
    assert one["is_manual"] is True and one["y_net_positive"] is False and "y_target_exit" in one


# --- P0 2: the write-ahead log (the spool of version 1) ----------------------------------------------------------------


def _age(path, secs: float) -> None:
    t = time.time() - secs
    os.utime(path, (t, t))


def test_a_dead_run_s_wal_is_claimed_once_and_removed_only_after_its_records_are_safe(tmp_path):
    old = D.WAL(str(tmp_path), "ti-old")
    for i in (1, 2, 3):
        old.append(i, f"ti-old:{i}", float(i), ("put", "trade_events", {"_id": f"e{i}", "day": D_}, 0))
    old.ack([1])
    assert old.close(clean=False)  # a crash: not marked closed, and its heartbeat stops
    a = D.WAL(str(tmp_path), "ti-a")
    assert a.claim() == []  # its heartbeat is still fresh: a live run is never claimed
    _age(tmp_path / "ti-old" / "alive", 1000)
    got = a.claim()
    assert [(o, [r.item[2]["_id"] for r in recs]) for o, recs, _p, _i in got] == [("ti-old", ["e2", "e3"])]  # e1 was acked
    path = got[0][2]
    # A dies before releasing: B never takes A's fresh claim (its time is in the claim's name: the bug of version 1)
    b = D.WAL(str(tmp_path), "ti-b")
    assert b.claim() == []
    # once A's claim is stale B takes it over, and A's late release refuses (the claim is no longer A's: fencing)
    aged = path.rsplit("-", 1)[0] + f"-{int((time.time() - 1000) * 1000)}"
    os.rename(path, aged)
    _age(os.path.join(aged, "claim-alive"), 1000)
    got_b = b.claim()
    assert [len(r) for _o, r, _p, _i in got_b] == [2]
    assert D.WAL.release(aged) is False and D.WAL.release(got_b[0][2]) is True
    for w in (a, b):
        w.close()


def test_a_recorder_start_puts_a_dead_run_s_records_in_its_own_log_first_then_writes_them_once(tmp_path):
    old = D.WAL(str(tmp_path), "ti-old")
    old.append(1, "ti-old:1", 1.0, ("put", "trade_events", {"_id": "e3", "day": D_, "_rev": 5}, 0))
    assert old.close(clean=True)  # a clean stop: taken at once
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    asyncio.run(rec.recover(time.time()))
    assert sorted(os.listdir(tmp_path)) == [rec.owner]  # the old log gone only now
    assert rec.wal.sync()
    mine, _ = D.read_run(str(tmp_path / rec.owner))
    got = [(r.ev, r.item[2]["_id"]) for r in mine]
    assert got[0] == ("ti-old:1", "e3")  # in this run's log first, under its own event id
    assert got[1:] == [(f"{rec.owner}:2", f"dq:spool:{rec.owner}")]  # then this run's own row saying what it read back
    asyncio.run(rec.flush(time.time()))
    assert rec.wal.sync() and D.read_run(str(tmp_path / rec.owner))[0] == []  # acked once written
    assert st.d["trade_events"]["e3"]["_rev"] == 5
    rec.wal.close()


def test_past_the_memory_s_room_critical_records_stay_in_the_wal_and_come_back_in_order(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CRITICAL_MAX", 5)
    monkeypatch.setattr(D, "QUEUE_MAX", 3)
    monkeypatch.setattr(D, "REFILL_AT", 4)
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg(spool_dir=str(tmp_path)))
    for i in range(12):
        rec._push("put", "trade_events", {"_id": f"e{i:02d}", "day": D_, "at": float(i)})
    assert len(rec._q) == 5 and rec._spill_n == 7 and rec.status["dropped"] == 0 and rec.status["spilled"] == 7
    order = []
    real_put = st.put

    async def put(coll, doc):
        order.append(doc["_id"])
        return await real_put(coll, doc)

    st.put = put
    for _ in range(8):
        asyncio.run(rec.flush(time.time()))
    assert order == [f"e{i:02d}" for i in range(12)] and rec._spill_n == 0
    assert rec.wal.sync() and D.read_run(str(tmp_path / rec.owner))[0] == []
    rec.wal.close()


def test_without_a_spool_folder_a_record_past_the_room_is_counted_never_silent(monkeypatch):
    monkeypatch.setattr(D, "CRITICAL_MAX", 2)
    rec = Recorder(None, MemoryStore(), None, settings=cfg(spool_dir=None))
    for i in range(4):
        rec._push("put", "trade_events", {"_id": f"e{i}", "day": D_, "at": float(i)})
    assert len(rec._q) == 2 and rec.status["dropped"] == 2 and rec._room["trade_events"]["n"] == 2


# --- P0 3 and 4: ids -----------------------------------------------------------------------------------------------------


def test_a_book_reset_on_the_same_day_never_reuses_a_trade_id_and_an_old_book_keeps_its_ids():
    b1 = O.new_book(SID, "x", ep(DAY, 9, 0), 1)
    b2 = O.new_book(SID, "x", ep(DAY, 12, 0), 1)
    assert b1["uid"] != b2["uid"] and O.trade_id(SID, b1, D_, 1) != O.trade_id(SID, b2, D_, 1)
    legacy = {k: v for k, v in b1.items() if k != "uid"}  # a book made before the uid
    assert O.trade_id(SID, legacy, D_, 1) == f"{SID}:{D_}:1"
    tr = O.OptionsTrial(None, None)
    tr.books = {SID: legacy}
    assert tr.book_id(SID) == f"{SID}:{legacy['started_day']}"
    tr.books = {SID: b2}
    assert tr.book_id(SID) == f"{SID}:{b2['started_day']}:{b2['uid']}"


class _S:
    sid, name, version, kind, category, verified, short = SID, "Straddle", 1, "x", "y", False, "S"

    def describe(self):
        return {"id": SID, "name": "Straddle", "version": 1}


def test_a_signal_is_the_same_record_after_a_restart_and_its_attempts_add_up():
    st = MemoryStore()
    sig = {"why": "09:20 ATM straddle", "plan": "sell both"}
    now = ep(DAY, 9, 20, 0)
    ids = []
    for run in range(2):  # two runs of the server: the same signal retried
        rec = Recorder(None, st, None, settings=cfg())
        asyncio.run(rec._resume_signals(D_, now + run * 60))  # as its tick does first (records.Episodes.resume)
        key = rec.note_signal(SID, _S(), sig, now + run * 60, {"trades": 0}, 25000.0)
        for i in range(3):
            rec.note_signal(SID, _S(), sig, now + run * 60 + 5 * (i + 1), {"trades": 0}, 25000.0)
        rec.note_signal_result(key, None, "the quote is stale", False, now + run * 60 + 20)
        asyncio.run(rec.flush(time.time()))
        ids.append(rec._signals[key]["_id"])
    assert ids[0] == ids[1] and len(st.d["strategy_signals"]) == 1
    doc = st.d["strategy_signals"][ids[0]]
    assert doc["attempts"] == 8 and doc["occurrences"] == 2 and doc["at"] == now  # 4 tries a run; the first sighting kept
    # traded in the end, then an older retry record written late: it stays traded
    rec.note_signal_result(key, "T1", None, True, now + 200)
    asyncio.run(rec.flush(time.time()))
    late = dict(doc, outcome="retrying", trade_id=None, occurrence="ti-x:1")
    assert R.signal_merged(late, st.d["strategy_signals"][ids[0]])["outcome"] == "traded"


def test_shadow_signals_of_two_runs_never_overwrite_each_other():
    st = MemoryStore()
    now = ep(DAY, 10, 0, 0)
    for run, why in enumerate(("first setup", "second setup")):
        rec = Recorder(None, st, None, settings=cfg())
        notes = ShadowNotes(rec)
        notes.note_signal(SID, _S(), {"why": why}, now + run * 600, {"trades": run}, 25000.0)
        asyncio.run(rec.flush(time.time()))
    assert len(st.d["shadow_signals"]) == 2 and {d["why"] for d in st.d["shadow_signals"].values()} == {"first setup", "second setup"}


def test_a_minute_of_premium_marks_written_twice_counts_once():
    st = MemoryStore()
    rec = Recorder(None, st, None, settings=cfg())
    asyncio.run(st.put("strategy_trade_history", {"_id": "T", "open": True}))
    op = ("T", {"mfe": 10.0, "mfe_at": 1.0, "mae": -5.0, "mae_at": 2.0}, 12, "29000000")
    for _ in range(2):  # a retry, or the spool replayed
        asyncio.run(rec._write("extremes", "strategy_trade_history", op, time.time()))
    asyncio.run(rec._write("extremes", "strategy_trade_history", ("T", {"mfe": None, "mfe_at": None, "mae": None, "mae_at": None}, 11, "29000001"), 0))
    t = st.d["strategy_trade_history"]["T"]
    assert t["marks"] == 23 and t["marks_by_min"] == {"29000000": 12, "29000001": 11}


# --- P0 5: retention ---------------------------------------------------------------------------------------------------


def test_the_retention_deletes_only_the_archived_ids_and_keeps_a_record_written_after(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    st = MemoryStore()
    day = "2026-12-01"

    async def seed():
        await st.put("data_quality_events", {"_id": f"dq:day_summary:{day}", "kind": "day_summary", "day": day, "at": 1.0})
        for i in range(4):
            await st.put("sector_snapshots", {"_id": f"s{i}", "day": day, "at": 1e9 + i})

    asyncio.run(seed())
    s = AR.ArchiveSettings()
    s.spec, s.after_days, s.retention_days, s.retention_collections = "test", 2, None, ("sector_snapshots",)
    a = AR.Archiver(st, s, AR.DirTarget(str(tmp_path)))
    asyncio.run(a.run(ep(DAY, 16, 0), limit=1000))
    a.cfg.retention_days = 5
    real_delete = st.delete_exact  # since 3.1 the retention deletes with a condition on each record's content

    async def delete_exact(coll, docs):  # a record of that day written between the check and the delete
        if coll == "sector_snapshots" and "late" not in st.d[coll]:
            await st.put(coll, {"_id": "late", "day": day, "at": 2e9})
        return await real_delete(coll, docs)

    st.delete_exact = delete_exact
    out = asyncio.run(a.retention(ep(DAY, 16, 0)))
    assert out and out[0]["deleted"] == 4 and list(st.d["sector_snapshots"]) == ["late"]
    man = st.d["archive_manifests"][f"arc:sector_snapshots:{day}"]
    assert man["deleted_rows"] == 4 and man["left_in_db"] == 1
    assert any(v["kind"] == "archive_delete_partial" for v in st.d["data_quality_events"].values())


# --- P0 6: contracts --------------------------------------------------------------------------------------------------------


def test_a_leg_is_matched_to_its_own_expiry_and_instrument_key():
    at = 10_000.0

    def chain(t, exp, ce_ltp, key):
        return {"at": t, "expiry": exp, "strikes": [25000.0], "keys": {"ce": [key], "pe": [None]},
                "ce": {"ltp": [ce_ltp], "bid": [ce_ltp - 1], "ask": [ce_ltp + 1]}, "pe": {"ltp": [None], "bid": [None], "ask": [None]}}

    ring = [chain(at - 300, "2026-12-29", 100.0, "NEAR"), chain(at - 300, "2027-01-05", 200.0, "NEXT"),
            chain(at - 30, "2026-12-29", 110.0, "NEAR"), chain(at - 30, "2027-01-05", 260.0, "NEXT")]
    leg = [{"strike": 25000.0, "type": "CE", "key": "NEXT", "symbol": "NIFTY 05 JAN 27 25000 CE"}]
    row = F.contract_features(ring, leg, at, expiry="2027-01-05")[0]
    assert row["premium_chg_5m_pct"] == pytest.approx(30.0) and row["matched_by"] == "instrument key"
    other = F.contract_features(ring, [dict(leg[0], key="ELSE")], at, expiry="2027-01-05")[0]
    assert other["premium_chg_5m_pct"] is None and "not in the recorded" in other["missing_reason"]
    none = F.contract_features(ring, leg, at, expiry="2027-01-12")[0]
    assert none["premium_chg_5m_pct"] is None and "no chain of this expiry" in none["missing_reason"]


# --- P1 -------------------------------------------------------------------------------------------------------------------


def test_a_new_day_never_uses_the_day_before_s_reads():
    rec = Recorder(None, MemoryStore(), None, settings=cfg())
    rec._ind, rec._chain, rec._chain_at, rec._glob, rec._news = {"5m": {}}, {"rows": []}, 1.0, {"at": 1.0}, {"read_at": 1.0}
    rec._latest = {"indicator_snapshots": (1.0, "ind:old")}
    rec._new_day("2026-12-24")
    assert rec._ind == {} and rec._chain is None and rec._glob is None and rec._news is None and rec._latest == {}
    rec._latest = {"indicator_snapshots": (100.0, "ind:a")}
    assert rec._latest_id("indicator_snapshots", 100.0 + 60) == "ind:a"
    assert rec._latest_id("indicator_snapshots", 100.0 + 3 * rec.cfg.indicators_s + 61) is None  # too old: missing, never an old read
    assert rec._latest_id("indicator_snapshots", 99.0) is None  # written after the moment


def test_the_oi_buildup_and_the_highest_oi_never_count_a_missing_value_as_zero():
    rows = [{"strike": 25000.0, "ce": {"oi": None}, "pe": {"oi": 50.0}}, {"strike": 25100.0, "ce": {"oi": 10.0}, "pe": {"oi": None}}]
    chain = {"summary": {"atm_strike": 25000.0}, "rows": rows, "expiry": "2026-12-29"}
    out = S.options_part(chain, 1.0, None, [], 2.0, {"oi": 1200.0, "change": None}, 1000.0)
    assert out["fut_oi_buildup"] is None and out["fut_oi_change"] == 200
    assert out["highest_call_oi"]["strike"] == 25100.0 and out["highest_put_oi"]["strike"] == 25000.0
    assert out["oi_coverage"]["ce_with_oi"] == 1 and out["oi_coverage"]["pe_with_oi"] == 1
    assert S.options_part(chain, 1.0, None, [], 2.0, {"oi": 1200.0, "change": 0.0}, 1000.0)["fut_oi_buildup"] == "short buildup"


@pytest.fixture(scope="module")
def day():
    return a_day()


def test_a_close_with_records_still_waiting_is_provisional_and_done_again_once_they_are_in(day):
    feed, tr, rec, st = day
    s = st.d["data_quality_events"][f"dq:day_summary:{D_}"]
    assert s["data"]["provisional"] is False and s["data"]["revision"] == 1
    # the database refused writes at the close: the numbers are provisional
    feed2, tr2, rec2, st2 = setup()
    run_both(tr2, rec2, feed2, (9, 4, 0), (12, 0, 0), every=30)
    real = st2.put_many
    calls = {"n": 0}

    async def down(coll, docs):
        calls["n"] += 1
        raise ConnectionError("the database is unreachable")

    st2.put_many = down
    rec2._push("put_many", "trade_legs", [{"_id": "x:0", "trade_id": "x", "day": D_}])
    asyncio.run(rec2.close_day(ep(DAY, 15, 31)))
    p = st2.d["data_quality_events"][f"dq:day_summary:{D_}"]
    assert p["data"]["provisional"] is True and p["text"].startswith("PROVISIONAL")
    assert all(m["provisional"] for m in st2.d["daily_strategy_metrics"].values())
    st2.put_many = real
    rec2._flush_wait_until = 0.0
    run_both(tr2, rec2, feed2, (15, 33, 0), (15, 36, 0), every=30)
    r = st2.d["data_quality_events"][f"dq:day_summary:{D_}"]
    assert r["data"]["provisional"] is False and r["data"]["revision"] == 2 and r["text"].startswith("REVISED")


def test_a_frozen_split_keeps_its_trades_in_their_parts_and_puts_newer_ones_apart():
    days = [f"2026-11-{d:02d}" for d in range(2, 12)]
    rows = [{"trade_id": f"t{i}", "sid": "s", "day": d, "open": False, "net": 1.0, "result": "WIN", "entry_at": 1e9 + i * 86400,
             "exit_at": 1e9 + i * 86400 + 60, "m_snapshot_id": f"m{i}", "m_at": 1e9 + i * 86400 - 60, "m_available_at": 1e9 + i * 86400 - 50,
             "market_complete": True} for i, d in enumerate(days)]
    rows = [confirmed(r) for r in rows]  # each outcome confirmed at its exit (Phase 3.2)
    ds = A.dataset(rows[:8], embargo_days=0)
    kept = A.dataset_meta(ds, {})
    again = A.dataset(rows, embargo_days=0, frozen=kept["split_of"])
    now = {r["trade_id"]: r["split"] for r in again["rows"]}
    assert all(now[k] == v for k, v in kept["split_of"].items()) and now["t8"] == "new" and now["t9"] == "new"
    assert A.rows_sha256([r for r in again["rows"] if r["trade_id"] in kept["split_of"]]) == kept["content_sha256"]


def test_the_ranking_s_gates_and_its_missing_metrics():
    def trades(sid, n, net, **kw):
        return [{"trade_id": f"{sid}{i}", "sid": sid, "day": f"2026-11-{1 + i % 25:02d}", "open": False, "net": net(i), "entry_at": 1e9 + i,
                 "exit_at": 1e9 + i + 60, "market_complete": kw.get("complete", True), "mae_rs": kw.get("mae"),
                 "m_snapshot_id": f"m{sid}{i}", "m_at": 1e9 + i - 60, "m_available_at": 1e9 + i - 50} for i in range(n)]

    m = {"a": RS.strategy_metrics(trades("a", 25, lambda i: 100.0 if i % 3 else -60.0), [], [], 500000.0),
         "wins": RS.strategy_metrics(trades("wins", 25, lambda i: 50.0 + i), [], [], 500000.0),
         "unknown": RS.strategy_metrics(trades("unknown", 25, lambda i: 10.0, complete=None), [], [], 500000.0)}
    assert m["wins"]["profit_factor"] == RS.PF_CAP  # no loss: not ranked as the worst profit factor
    out = RS.rank(m, {})
    assert [r["sid"] for r in out["not_ranked"]] == ["unknown"] and "not known" in out["not_ranked"][0]["why"][0]
    for r in out["ranked"]:
        assert r["validation"] == "NOT VALIDATED" and r["approved_for_real_trading"] is False
        assert set(r["missing_metrics"]) == {k for k in RS.DEFAULT_WEIGHTS if r.get(k) is None}
    # a day switched on without a trade is a 0 in the daily returns
    on = [f"2026-11-{d:02d}" for d in range(1, 29)]
    with_zero = RS.strategy_metrics(trades("a", 25, lambda i: 100.0 if i % 3 else -60.0), [], [], 500000.0, sessions_on=on)
    assert with_zero["risk_adjusted_days"] == 28 and m["a"]["risk_adjusted_days"] == 25 and with_zero["risk_adjusted"] != m["a"]["risk_adjusted"]
    # the worst point inside a trade counts in the drawdown
    deep = RS.strategy_metrics(trades("d", 25, lambda i: 10.0, mae=-400.0), [], [], 500000.0)
    assert deep["max_drawdown"] == 0.0 and deep["mtm_drawdown"] == -400.0 and deep["worst_open_loss"] == -400.0


def test_the_trial_s_status_says_how_long_its_looks_and_the_margin_calculator_took(day):
    feed, tr, rec, st = day
    assert tr.status["look_s"] is not None and tr.status["look_s_max_today"] >= tr.status["look_s"]
    t = st.d["strategy_trade_history"][ID]
    # since 3.1 the decision's own (observed) time, apart from the look's (logical) entry time
    assert t["logical_entry_at"] == t["entry_at"] and t["decision_at_source"] == "observed" and t["entry_at"] <= t["decision_at"] <= t["fill_at"]
    assert t["book_id"].endswith(UID) and t["_id"] == ID


def test_trades_made_before_the_recorder_ran_are_written_after_the_close_and_their_day_is_done_again():
    # the trial trades a day without the recorder (as on 24 Dec, before it was deployed)
    feed, tr, _rec, _ = setup(intel=False)
    run_both(tr, None, feed, (9, 4, 0), (9, 30, 0))
    run_both(tr, None, feed, (9, 30, 5), (15, 25, 0), every=30)
    assert len(tr.books[SID]["trades"]) == 1
    st = MemoryStore()
    rec = Recorder(feed, st, tr.cache, tr, settings=cfg())
    # that day's close was written with no trade (the recorder started after them)
    asyncio.run(st.put("data_quality_events", {"_id": f"dq:day_summary:{D_}", "kind": "day_summary", "day": D_, "at": 1.0,
                                               "text": "0 trades", "data": {"trades": 0}}))
    for t in (ep(DAY, 15, 45, 0), ep(DAY, 15, 50, 5), ep(DAY, 15, 50, 35)):
        feed.now = t
        asyncio.run(rec.tick(t))
    tid = tr.books[SID]["trades"][0]["id"]
    t = st.d["strategy_trade_history"][tid]
    assert t["rebuilt"] and t["market_complete"] is False and t["open"] is False
    s = st.d["data_quality_events"][f"dq:day_summary:{D_}"]
    assert s["data"]["trades"] == 1 and s["data"]["provisional"] is False and s["text"].startswith("REVISED")
    assert st.d["daily_strategy_metrics"][f"{D_}:{SID}"]["trades"] == 1
