"""Trade intelligence research (the owner's review of 24 Dec 2026, 11.1 and 11.6-11.9): the features and regime classes
are point in time, the retrospective day stays out of the dataset, the dataset's strategy history, contract features,
purging and embargo leak nothing, each model family's preparation is fitted on the train part only, the judging
metrics, the preliminary ranking's gates and weights, the Parquet metadata, and the archive's integrity (nothing is
deleted without a verified file that matches the database)."""

from __future__ import annotations

import asyncio
import math
from datetime import date

import pytest

from app.tradeintel import analytics as A, archive as AR, features as F, research as RS
from app.tradeintel.durable import CRITICAL
from app.tradeintel.store import RAW, MemoryStore

from .conftest import confirmed
from .test_opt_trial import DAY, ep


def bars(day=DAY, n=375, start=25000.0, step=1.0) -> list:
    """1-minute bars [t, o, h, l, c, v] of a day from 09:15."""
    out = []
    for i in range(n):
        t = ep(day, 9, 15) + 60 * i
        c = start + step * i
        out.append([t, c - step, c + 0.5, c - step - 0.5, c, 1000])
    return out


def core(**kw) -> dict:
    c = {"nifty": {"future": {"ltp": 25050.0, "vs_vwap_pct": 0.1, "high": 25100.0, "low": 24990.0, "gap_pct": 0.5, "change_pct": 0.4},
                   "spot": {"ltp": 25000.0, "change_pct": 0.4}, "vix": {"ltp": 12.0}, "spot_levels": {"pdh": 24900.0, "pdl": 24700.0}},
         "breadth": {"pct_up": 0.2, "concentration": 0.75}, "options": {"pcr_oi": 0.9, "expiry": "2026-12-29", "calendar_days_to_expiry": 0},
         "sectors": {"change_pct": {"bank": 0.5, "it": -0.2}}, "news": {"score": 0.3}}
    c.update(kw)
    return c


# --- features and regimes: point in time ----------------------------------------------------------------------------------


def test_features_use_only_finished_bars_and_earlier_minutes_and_missing_stays_missing():
    now = ep(DAY, 10, 0, 30)
    rows = bars()
    hist = [{"at": ep(DAY, 9, 50, 5), "pct_up": 0.1, "pcr": 0.8, "oi": 1000.0, "atm_iv": 12.0, "straddle": 200.0, "spread_pct": 0.5},
            {"at": ep(DAY, 9, 55, 5), "pct_up": 0.15, "pcr": 0.85, "oi": 1100.0, "atm_iv": 12.5, "straddle": 210.0, "spread_pct": 0.4}]
    f1 = F.market_features(core(at=now), rows, {}, [], hist, None, [], [], now)
    # a later bar or a later minute changed: nothing at 10:00:30 moves
    rows2 = [list(r) for r in rows]
    for r in rows2:
        if r[0] >= ep(DAY, 10, 0):
            r[4] = 99999.0
    hist2 = hist + [{"at": ep(DAY, 10, 5, 5), "pct_up": 0.99, "pcr": 9.0, "oi": 9e9, "atm_iv": 99.0, "straddle": 999.0, "spread_pct": 9.0}]
    f2 = F.market_features(core(at=now), rows2, {}, [], hist2, None, [], [], now)
    assert f1 == f2
    # the last finished bar is 09:59's: its close against 09:58's
    assert f1["ret_1m"] == pytest.approx(round(100 * ((25000 + 44) / (25000 + 43) - 1), 4))
    assert f1["breadth_chg_5m"] == pytest.approx(0.05) and f1["minutes_open"] == 45
    # no constituents, no chain, no daily history: missing, never zero
    for k in ("heavyweight_chg_pct", "heavyweight_align", "atr14_d_pctile", "vix_pctile", "atm_spread_pct"):
        assert f1[k] is None, k
    # a percentile needs 20 earlier sessions; today's own daily bar never counts
    vix_daily = [[ep(DAY, 15, 29) - 86400 * (30 - i), 0, 0, 0, 10.0 + i * 0.1, 0] for i in range(30)] + [[ep(DAY, 15, 29), 0, 0, 0, 99.0, 0]]
    f3 = F.market_features(core(at=now), rows, {}, [], hist, None, [], vix_daily, now)
    assert f3["vix_pctile"] == pytest.approx(100.0 * sum(1 for i in range(30) if 10.0 + i * 0.1 < 12.0) / 30, abs=0.1)


def test_the_regime_classes_follow_their_rules_and_say_unknown_as_none():
    now = ep(DAY, 9, 40)
    feats = {"vix_pctile": None, "iv_chg_open": -1.5, "atm_spread_pct": 0.2}
    rg = F.regime(core(), feats, bars(n=20), {"5m": {"ema20": 25100.0, "ema50": 25000.0, "adx14_adx": 30.0, "close": 25050.0, "vwap_vwap": 25000.0}},
                  now, "RBI policy")
    assert set(rg) == set(F.REGIME_RULES) == set(F.REGIME_CLASSES)
    assert all(v["class"] in F.REGIME_CLASSES[k] for k, v in rg.items() if v["class"] is not None)
    assert rg["trend_direction"]["class"] == "bullish" and rg["trend_strength"]["class"] == "strong"
    assert rg["volatility"]["class"] == "low" and rg["opening"]["class"] == "gap up" and rg["breadth"]["class"] == "broad bearish"
    assert rg["concentration"]["class"] == "heavyweight driven" and rg["iv_change"]["class"] == "IV crush" and rg["liquidity"]["class"] == "high"
    assert rg["sentiment"]["class"] == "positive" and rg["session"]["class"] == "opening" and rg["expiry"]["class"] == "expiry"
    assert rg["event"]["class"] == "economic event" and rg["iv_level"]["class"] is None  # no IV rank recorded: unknown, not made up
    bare = F.regime({}, {}, [], {}, now, None)
    assert all(v["class"] is None for k, v in bare.items() if k not in ("session", "event")) and bare["event"]["class"] == "normal"


def test_the_retrospective_day_is_never_a_feature():
    retro = F.retro_day(bars(), DAY.isoformat(), 0.6)
    assert retro["retrospective"] is True and retro["direction"] == "bullish"
    assert not [k for k in A.FEATURES if "retro" in k] and not [k for k in A.CATEGORIES if "retro" in k]
    row = {"trade_id": "t", "day": DAY.isoformat(), "open": False, "net": 10.0, "result": "WIN", "entry_at": ep(DAY, 10, 0), "m_snapshot_id": "m",
           "m_at": ep(DAY, 9, 59, 30), "m_available_at": ep(DAY, 9, 59, 35), "retro_day": retro, "retro_direction": "bullish"}
    ds = A.dataset([confirmed(row)])
    assert not [k for k in ds["rows"][0] if "retro" in k]


def test_a_contract_s_features_come_from_chains_recorded_before_the_entry():
    at = ep(DAY, 10, 0)

    def chain(t, mid):
        return {"at": t, "strikes": [25000], "ce": {"bid": [mid - 1], "ask": [mid + 1], "ltp": [mid]}}

    chains = [chain(at - 900, 100.0), chain(at - 300, 110.0), chain(at - 30, 121.0), chain(at + 60, 500.0)]
    leg = [{"symbol": "N", "strike": 25000, "type": "ce"}]
    c = F.contract_features(chains, leg, at)[0]
    assert c["chain_at"] == at - 30 and c["chain_at"] <= at
    assert c["premium_chg_5m_pct"] == pytest.approx(100 * (121 / 110 - 1), abs=0.01) and c["premium_chg_15m_pct"] == pytest.approx(21.0, abs=0.01)
    assert F.contract_features(chains[-1:], leg, at)[0]["premium_chg_5m_pct"] is None  # only a later chain: nothing


# --- the dataset ----------------------------------------------------------------------------------------------------------


def trow(i, day, entry, exit_, net, sid="s", **kw):
    r = {"trade_id": f"t{i}", "sid": sid, "day": day, "open": False, "net": net, "result": "WIN" if net > 0 else "LOSS", "entry_at": entry,
         "exit_at": exit_, "m_snapshot_id": f"m{i}", "m_at": entry - 30, "m_available_at": entry - 25, "m_regime": "sideways", "market_complete": True}
    r.update(kw)
    return confirmed(r)  # its outcome confirmed in the database at its exit (Phase 3.2: a strict dataset needs that)


def test_the_strategy_s_history_counts_only_trades_closed_before_the_entry():
    d = DAY.isoformat()
    rows = [trow(1, d, ep(DAY, 10, 0), ep(DAY, 11, 0), 100.0), trow(2, d, ep(DAY, 10, 30), ep(DAY, 12, 0), -50.0),
            trow(3, d, ep(DAY, 11, 30), ep(DAY, 13, 0), 20.0), trow(4, d, ep(DAY, 12, 30), ep(DAY, 13, 30), 5.0)]
    for r in rows:  # its result was in the database at its exit (3.1: the history needs that time; unknown leaves it empty)
        r["outcome_available_at"] = r["exit_at"]
    h = A.strategy_history(rows)
    assert h["t1"]["s_prev_trades"] == 0 and h["t2"]["s_prev_trades"] == 0  # t1 was still open at t2's entry
    assert h["t3"]["s_prev_trades"] == 1 and h["t4"]["s_prev_trades"] == 2
    assert h["t3"]["s_drawdown_rs"] == 0.0 and h["t4"]["s_drawdown_rs"] == -50.0 and h["t1"]["s_drawdown_rs"] is None
    assert h["t3"]["s_expectancy_20"] is None  # under 5 earlier trades: not computed, never zero


def test_rows_whose_outcome_reaches_the_next_part_are_purged_and_embargoed_days_left_out():
    days = [f"2026-11-{d:02d}" for d in range(2, 22)]
    rows = []
    for i, d in enumerate(days):
        from datetime import date as _d

        e = ep(_d.fromisoformat(d), 10, 0)
        rows.append(trow(i, d, e, e + 3600, 10.0 if i % 2 else -5.0))
    # a trade held overnight from the last train day into the next one
    last_train = days[11]
    from datetime import date as _d

    e = ep(_d.fromisoformat(last_train), 15, 0)
    rows.append(trow(99, last_train, e, e + 86400 * 2, 30.0))
    ds = A.dataset(rows, 0.6, 0.2, 1)
    assert "t99" in ds["purged"] and "t99" not in {r["trade_id"] for r in ds["rows"]}
    assert len(ds["embargoed_days"]) == 2 and not set(ds["embargoed_days"]) & {r["day"] for r in ds["rows"]}
    tr = [r["day"] for r in ds["rows"] if r["split"] == "train"]
    te = [r["day"] for r in ds["rows"] if r["split"] == "test"]
    assert max(tr) < min(te)
    # filters: one dimension's class, or a bare class in any dimension
    rows[1]["r_volatility"], rows[2]["r_iv_level"] = "high", "high IV"
    rows[3]["r_liquidity"] = "high"
    assert {r["trade_id"] for r in rows if A.regime_ok(r, "volatility:high")} == {"t1"}
    assert {r["trade_id"] for r in rows if A.regime_ok(r, "high")} == {"t1", "t3"}
    assert A.dataset(rows, regime="volatility:high")["filters"]["regime"] == "volatility:high"
    # a market record with gaps is left out with complete_only
    rows[0]["market_complete"] = False
    assert "t0" in A.dataset(rows, complete_only=True)["left_out"]["market_incomplete"]
    assert "t0" in {r["trade_id"] for r in A.dataset(rows)["rows"]} and "t0" in A.dataset(rows)["market_incomplete"]


def test_each_family_s_preparation_is_fitted_on_the_train_part_only():
    ds = {"id": "ds:x", "status": "INSUFFICIENT DATA", "features": ["x_vix"], "categories": ["sid"],
          "rows": [{"trade_id": "a", "split": "train", "x_vix": 1.0, "sid": "p", "y_win": True},
                   {"trade_id": "b", "split": "train", "x_vix": 3.0, "sid": "q", "y_win": False},
                   {"trade_id": "c", "split": "train", "x_vix": None, "sid": "p", "y_win": True},
                   {"trade_id": "d", "split": "test", "x_vix": 1000.0, "sid": "zz", "y_win": False},
                   {"trade_id": "e", "split": "test", "x_vix": None, "sid": "q", "y_win": None}]}
    lr = RS.model_matrix(ds, "logistic_regression")
    assert lr["prep"]["median"]["x_vix"] == 2.0 and lr["prep"]["mean"]["x_vix"] == 2.0 and lr["prep"]["vocabulary"]["sid"] == ["p", "q"]
    e = next(r for r in lr["rows"] if r["trade_id"] == "e")
    assert e["x_vix__missing"] == 1.0 and e["x_vix"] == 0.0 and e["y"] is None  # the train median, standardized
    d = next(r for r in lr["rows"] if r["trade_id"] == "d")
    assert d["sid=p"] == 0.0 and d["sid=q"] == 0.0  # a category unseen in train: no column of its own
    lg = RS.model_matrix(ds, "lightgbm")
    assert next(r for r in lg["rows"] if r["trade_id"] == "d")["sid"] == -1
    assert math.isnan(next(r for r in lg["rows"] if r["trade_id"] == "e")["x_vix"])
    cb = RS.model_matrix(ds, "catboost")
    assert next(r for r in cb["rows"] if r["trade_id"] == "d")["sid"] == "zz" and cb["categorical_columns"] == ["sid"]
    with pytest.raises(ValueError):
        RS.model_matrix(ds, "deep_net")


def test_the_judging_metrics():
    assert RS.brier([1.0, 0.0], [1, 0]) == 0.0 and RS.brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)
    assert RS.log_loss([0.5, 0.5], [1, 0]) == pytest.approx(math.log(2), abs=1e-6)
    cal = RS.calibration([0.1, 0.15, 0.9, 0.95], [0, 0, 1, 1], bins=10)
    assert all(c["observed"] in (0.0, 1.0) for c in cal) and sum(c["n"] for c in cal) == 4
    ex = RS.expected_net([0.9, 0.2, 0.7], [100.0, -50.0, -10.0], 0.5)
    assert ex["taken"] == 2 and ex["per_trade"] == pytest.approx(45.0)
    same = [float(i % 10) for i in range(200)]
    assert RS.psi(same, same) == pytest.approx(0.0, abs=1e-6)
    assert RS.psi(same, [x + 20 for x in same]) > 0.25
    r = RS.readiness({"sessions": 3, "rows": [], "independence": {}})
    assert r["prediction"] == "DISABLED" and r["stage"].startswith("collecting") and r["next_stage"]["sessions"] == 5
    assert RS.readiness({"sessions": 600, "rows": []})["prediction"] == "DISABLED"  # never on by itself, however much data


def test_the_ranking_gates_and_weights():
    def trades(sid, n, net):
        return [trow(i, f"2026-11-{1 + i % 25:02d}", 1e9 + i, 1e9 + i + 60, net(i), sid=sid) for i in range(n)]

    t = {"a": trades("a", 30, lambda i: 100.0 if i % 3 else -60.0), "b": trades("b", 30, lambda i: 40.0 if i % 2 else -20.0),
         "few": trades("few", 5, lambda i: 1000.0)}
    m = {sid: RS.strategy_metrics(rows, [], [], 500000.0) for sid, rows in t.items()}
    out = RS.rank(m, {"a": "A", "b": "B", "few": "Few"})
    assert out["status"] == "PRELIMINARY" and [r["sid"] for r in out["not_ranked"]] == ["few"]
    assert "closed trades" in out["not_ranked"][0]["why"][0] and {r["sid"] for r in out["ranked"]} == {"a", "b"}
    only_wr = RS.rank(m, {}, RS.parse_weights(",".join(f"{k}:0" for k in RS.DEFAULT_WEIGHTS if k != "win_rate")))
    assert only_wr["ranked"][0]["sid"] == ("a" if m["a"]["win_rate"] > m["b"]["win_rate"] else "b")
    for bad in ("nope:1", "win_rate:-1", ",".join(f"{k}:0" for k in RS.DEFAULT_WEIGHTS)):
        with pytest.raises(ValueError):
            RS.parse_weights(bad)
    assert m["a"]["expectancy_95"] is not None and m["a"]["trades"] == 30
    assert RS.period_key("2026-12-24", "week") == "2026-W52" and RS.period_key("2026-12-24", "month") == "2026-12"


def test_a_parquet_file_carries_its_metadata():
    pytest.importorskip("pyarrow")
    rows = [{"trade_id": "a", "net": 10.5, "x_vix": None, "legs": [{"k": 1}]}, {"trade_id": "b", "net": -3.0, "x_vix": 13.2, "legs": []}]
    meta = {"schema_version": A.DATASET_VERSION, "feature_definitions": {"x_vix": {"category": "volatility"}}, "strategy_versions": [{"_id": "s:v1:abc"}]}
    back, md = A.read_parquet(A.to_parquet(rows, meta))
    assert md == meta and back[0]["x_vix"] is None and back[1]["x_vix"] == 13.2 and back[0]["legs"] == '[{"k": 1}]'


# --- the archive ----------------------------------------------------------------------------------------------------------


def _seed(st: MemoryStore, days=("2026-12-01", "2026-12-02", "2026-12-03")) -> None:
    async def go():
        for d in days:
            await st.put("data_quality_events", {"_id": f"dq:day_summary:{d}", "kind": "day_summary", "day": d, "at": 1.0})
            for coll in RAW:
                for i in range(3):
                    await st.put(coll, {"_id": f"{coll}:{d}:{i}", "day": d, "at": 1e9 + i, "v": [i, 1.5, None], "t": "x"})
            await st.put("market_snapshots", {"_id": f"m:{d}", "day": d, "at": 1e9, "kind": "periodic"})
            await st.put("strategy_trade_history", {"_id": f"t:{d}", "day": d, "sid": "s"})
    asyncio.run(go())


def _settings(retention=None, cols=None) -> AR.ArchiveSettings:
    s = AR.ArchiveSettings()
    s.spec, s.after_days, s.retention_days = "test", 2, retention
    if cols is not None:
        s.retention_collections = tuple(c for c in cols if c in AR.ARCHIVABLE and c not in CRITICAL)
    return s


NOW = ep(DAY, 16, 0)  # the days of 1-3 Dec are older than 2 days


@pytest.mark.parametrize("kind", ["dir", "atlas"])
def test_a_day_s_archive_is_read_back_and_checked_and_nothing_is_deleted_by_default(tmp_path, kind):
    pytest.importorskip("pyarrow")
    st = MemoryStore()
    _seed(st)
    target = AR.DirTarget(str(tmp_path)) if kind == "dir" else AR.AtlasTarget(st)
    a = AR.Archiver(st, _settings(), target)
    done = asyncio.run(a.run(NOW, limit=1000))
    assert len(done) == 3 * len(AR.ARCHIVABLE) and all(m["verified"] for m in done), [m for m in done if not m["verified"]][:1]
    docs, man = asyncio.run(a.read("constituent_snapshots", "2026-12-02"))
    assert sorted(d["_id"] for d in docs) == [f"constituent_snapshots:2026-12-02:{i}" for i in range(3)]
    assert docs[0]["v"] == [0, 1.5, None] and man["rows"] == 3 and man["sha256"] == AR.digest(docs)
    assert asyncio.run(a.run(NOW + 60)) == []  # archived once
    # no retention set: everything is still in the database
    assert len(st.d["constituent_snapshots"]) == 9 and len(st.d["market_snapshots"]) == 3
    assert not [k for k in st.d["data_quality_events"] if "archive_deleted" in k]


def test_retention_deletes_only_verified_matching_raw_days_and_never_the_critical_ones(tmp_path):
    pytest.importorskip("pyarrow")
    st = MemoryStore()
    _seed(st)
    a = AR.Archiver(st, _settings(retention=21, cols=list(AR.RETENTION_DEFAULT) + ["strategy_trade_history", "trade_events"]), AR.DirTarget(str(tmp_path)))
    assert "strategy_trade_history" not in a.cfg.retention_collections and "trade_events" not in a.cfg.retention_collections
    assert AR.ArchiveSettings().retention_collections == AR.RETENTION_DEFAULT and "option_quote_history" not in AR.RETENTION_DEFAULT
    a.cfg.retention_days = None  # archived first, the retention after (as the owner would set it)
    asyncio.run(a.run(NOW, limit=1000))
    assert len(st.d["sector_snapshots"]) == 9
    a.cfg.retention_days = (DAY - date(2026, 12, 3)).days  # the days before 3 Dec
    # corrupt the file of one day, add a record the archive lacks to another
    p = tmp_path / AR.Archiver.file_of(st.d["archive_manifests"]["arc:sector_snapshots:2026-12-01"])
    p.write_bytes(b"not a parquet file")
    asyncio.run(st.put("indicator_snapshots", {"_id": "late", "day": "2026-12-02", "at": 2e9}))
    asyncio.run(a.retention(NOW))
    left = {c: sorted({d["day"] for d in st.d[c].values()}) for c in RAW + ("market_snapshots", "strategy_trade_history")}
    assert "2026-12-01" in left["sector_snapshots"]  # its file failed the check: kept
    assert "2026-12-02" in left["indicator_snapshots"] and "late" in st.d["indicator_snapshots"]  # the database had more: kept, archived again
    assert left["market_breadth_snapshots"] == ["2026-12-03"] and left["constituent_snapshots"] == ["2026-12-03"]  # verified, matching: deleted
    assert left["option_quote_history"] == ["2026-12-01", "2026-12-02", "2026-12-03"]  # not a retention collection
    assert left["market_snapshots"] == ["2026-12-01", "2026-12-02", "2026-12-03"] and len(st.d["strategy_trade_history"]) == 3
    kinds = sorted({v["kind"] for v in st.d["data_quality_events"].values()})
    assert "archive_check_failed" in kinds and "archive_stale" in kinds and "archive_deleted" in kinds
    man = st.d["archive_manifests"]["arc:indicator_snapshots:2026-12-02"]
    assert man["rows"] == 4 and man["verified"] and not man.get("deleted_at")
