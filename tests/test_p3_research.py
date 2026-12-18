"""P3 research engines (app/research): data import and its checks, the forward-test lock, causal features, triple-barrier
labels, the statistics, the hypothesis library, discovery on synthetic markets (a planted edge is found, pure noise
yields nothing), the outcome models' plumbing, freezing, and that nothing in the research can trade."""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import re
import zipfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from app.research import edge as E
from app.research import features as F
from app.research import forward as FW
from app.research import hypotheses as HY
from app.research import labels as L
from app.research import stats as St
from app.research import store as S
from app.trading import costs

# --- synthetic market ---------------------------------------------------------------------------------------------------


def _sessions(first: str, n: int):
    d = date.fromisoformat(first)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _bars_for(rng, sessions, start, mret, plant: bool, mkt_open_close=None, vol=0.0006, beta=1.0):
    """1-minute bars of one instrument over sessions; mret: market minute returns (sessions x 375)."""
    rows, daily = [], []
    p = start
    for k, d in enumerate(sessions):
        t0 = S.ist_midnight(d.isoformat()) + S.OPEN_MIN * 60
        p *= math.exp(rng.normal(0, 0.003))
        o_day = p
        r = beta * mret[k] + rng.normal(0, vol, 375)
        closes = np.empty(375)
        drift = False  # the planted edge: up 0.5%+ at 14:45 with the market up -> a steady rise into 15:20
        for i in range(375):
            if drift and 330 <= i < 365:
                r[i] += 0.0004
            closes[i] = p * math.exp(r[i])
            if plant and i == 329:
                mk_up = mkt_open_close is None or mkt_open_close[k][1][329] > mkt_open_close[k][0]
                drift = closes[i] / o_day - 1 >= 0.005 and mk_up
            o = p
            c = closes[i]
            h = max(o, c) * (1 + abs(rng.normal(0, 0.0002)))
            lo = min(o, c) * (1 - abs(rng.normal(0, 0.0002)))
            v = float(rng.lognormal(9, 0.5) * (1.5 if i < 30 or i > 345 else 1.0))
            rows.append([t0 + i * 60, round(o, 2), round(h, 2), round(lo, 2), round(c, 2), round(v)])
            p = c
        day = np.asarray(rows[-375:])
        daily.append([S.ist_midnight(d.isoformat()), day[0, 1], day[:, 2].max(), day[:, 3].min(), day[-1, 4], day[:, 5].sum()])
    return rows, daily


def _pre_daily(rng, sessions_first: date, start: float, n: int = 260):
    out, p = [], start
    d = sessions_first - timedelta(days=1)
    days = []
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d -= timedelta(days=1)
    for x in reversed(days):
        o = p
        c = o * math.exp(rng.normal(0, 0.012))
        out.append([S.ist_midnight(x.isoformat()), round(o, 2), round(max(o, c) * 1.005, 2), round(min(o, c) * 0.995, 2), round(c, 2), 1e6])
        p = c
    # the series ends where the first session starts
    scale = start / out[-1][4]
    return [[r[0], r[1] * scale, r[2] * scale, r[3] * scale, r[4] * scale, r[5]] for r in out]


def _write_kit(folder: Path, sym: str, key: str, rows, daily):
    months = {}
    for r in rows:
        d = S.day_text(S.day_of(int(r[0])))
        months.setdefault(d[:7], []).append(r)
    (folder / sym).mkdir(parents=True, exist_ok=True)
    for m, rs in months.items():
        with gzip.open(folder / sym / f"{m}.json.gz", "wt") as f:
            json.dump({"symbol": sym, "key": key, "unit": "1m", "from": m + "-01", "to": m + "-28", "refused": False, "bars": rs}, f)
    with gzip.open(folder / sym / "1d.json.gz", "wt") as f:
        json.dump({"symbol": sym, "key": key, "unit": "1d", "from": "2018-01-01", "to": "2026-12-17", "refused": False, "bars": daily}, f)


def synth(tmp: Path, n_stocks: int, n_sess: int, plant: bool, seed: int) -> S.Store:
    rng = np.random.default_rng(seed)
    sess = _sessions("2024-01-01", n_sess)
    mret = rng.normal(0, 0.0005, (n_sess, 375))
    kit = tmp / "kit" / "data"
    todo = {}
    mrows, mdaily = _bars_for(rng, sess, 20000.0, mret, False, vol=0.0, beta=1.0)
    m = np.asarray(mrows).reshape(n_sess, 375, 6)
    mkt_oc = [(m[k, 0, 1], m[k, :, 4]) for k in range(n_sess)]
    _write_kit(kit, "^NSEI", "NSE_INDEX|Nifty 50", [r[:5] + [0] for r in mrows], _pre_daily(rng, sess[0], 20000.0) + mdaily)
    todo["^NSEI"] = "NSE_INDEX|Nifty 50"
    vix = [[r[0], 14.0, 15.0, 13.0, 14.0 + rng.normal(0, 1), 0] for r in _pre_daily(rng, sess[0], 1.0) + mdaily]
    _write_kit(kit, "^INDIAVIX", "NSE_INDEX|India VIX", [], vix)
    todo["^INDIAVIX"] = "NSE_INDEX|India VIX"
    for i in range(n_stocks):
        sym = f"STK{i:02d}"
        start = float(rng.uniform(200, 2000))
        rows, daily = _bars_for(rng, sess, start, mret, plant, mkt_oc)
        _write_kit(kit, sym, f"NSE_EQ|INE{i:06d}", rows, _pre_daily(rng, sess[0], start) + daily)
        todo[sym] = f"NSE_EQ|INE{i:06d}"
    z = tmp / "p3_data.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for p in sorted(kit.rglob("*.gz")):
            zf.write(p, p.relative_to(tmp / "kit").as_posix())
    S.import_p3(str(z), str(tmp / "store"), todo)
    return S.Store(str(tmp / "store"))


@pytest.fixture(scope="module")
def planted_store(tmp_path_factory):
    return synth(tmp_path_factory.mktemp("planted"), 10, 150, True, 3)


@pytest.fixture(scope="module")
def noise_store(tmp_path_factory):
    return synth(tmp_path_factory.mktemp("noise"), 6, 150, False, 5)


SYN_PLAN = E.Plan(("2024-01-01", "2024-04-30"), ("2024-05-01", "2024-06-15"), ("2024-06-16", "2024-08-31"))


def _uni(store):
    return E.Universe("stocks", store.symbols("stocks"), 5)


# --- store ---------------------------------------------------------------------------------------------------------------

def _gz(rec) -> bytes:
    b = io.BytesIO()
    with gzip.GzipFile(fileobj=b, mode="wb") as g:
        g.write(json.dumps(rec).encode())
    return b.getvalue()


def _month_rec(sym="AAA", key="NSE_EQ|X", bars=None):
    t0 = S.ist_midnight("2024-03-04") + S.OPEN_MIN * 60
    bars = bars if bars is not None else [[t0 + i * 60, 100, 101, 99, 100.5, 10] for i in range(5)]
    return {"symbol": sym, "key": key, "unit": "1m", "from": "2024-03-01", "to": "2024-03-31", "refused": False, "bars": bars}


def test_import_checks_untrusted_files(tmp_path):
    t0 = S.ist_midnight("2024-03-04") + S.OPEN_MIN * 60
    good = _month_rec()
    messy = _month_rec("BBB", bars=[[t0 + 60, 100, 99, 101, 100, 5], [t0, 100, 101, 99, 100, 5], [t0, 100, 101, 99, 100.2, 6],
                                    [t0 - 3600, 100, 101, 99, 100, 5], [t0 + 120, -1, 101, 99, 100, 5]])
    wrong_symbol = _month_rec("CCC")
    wrong_symbol["symbol"] = "DDD"
    outside = _month_rec("EEE", bars=[[S.ist_midnight("2024-04-02") + 600 * 60, 1, 1, 1, 1, 1]])
    z = tmp_path / "in.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("data/AAA/2024-03.json.gz", _gz(good))
        zf.writestr("data/BBB/2024-03.json.gz", _gz(messy))
        zf.writestr("data/CCC/2024-03.json.gz", _gz(wrong_symbol))
        zf.writestr("data/EEE/2024-03.json.gz", _gz(outside))
        zf.writestr("data/ZZZ/2024-03.json.gz", _gz(_month_rec("ZZZ")))  # not expected: ignored
        zf.writestr("fetch_upstox_p3.py", b"print('never run')")
        zf.writestr("data/AAA/notes.txt", b"x")
    todo = {"AAA": "NSE_EQ|X", "BBB": "NSE_EQ|X", "CCC": "NSE_EQ|X", "EEE": "NSE_EQ|X"}
    summary = S.import_p3(str(z), str(tmp_path / "st"), todo)
    assert summary["symbols"] == 2  # AAA, BBB
    assert summary["ignored_files"] == 3
    assert any("CCC" in p and "symbol" in p for p in summary["problems"])
    assert any("EEE" in p and "month" in p for p in summary["problems"])
    q = json.loads((tmp_path / "st" / "quality.json").read_text())["symbols"]["BBB"]["intraday"]
    assert q["duplicates"] == 1 and q["out_of_order"] >= 1 and q["outside_session"] == 1 and q["bad_price"] == 1 and q["repaired_ohlc"] == 1
    st = S.Store(str(tmp_path / "st"))
    b = st.bars("BBB", "train")
    assert b.n == 2 and b.c[0] == 100.2  # the later copy of a duplicate is kept
    assert (b.h >= np.maximum(b.o, b.c)).all() and (b.l <= np.minimum(b.o, b.c)).all()


@pytest.mark.parametrize("name", ["../evil/2024-03.json.gz", "/abs/AAA/2024-03.json.gz"])
def test_import_refuses_unsafe_paths(tmp_path, name):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr(name, _gz(_month_rec()))
    with pytest.raises(S.DataError):
        S.import_p3(str(z), str(tmp_path / "st"), {"AAA": "NSE_EQ|X"})


def test_import_refuses_links_and_huge_files(tmp_path):
    src = tmp_path / "src" / "data" / "AAA"
    src.mkdir(parents=True)
    os.symlink("/etc/passwd", src / "2024-03.json.gz")
    with pytest.raises(S.DataError):
        S.import_p3(str(tmp_path / "src"), str(tmp_path / "st"), {"AAA": "NSE_EQ|X"})
    bomb = tmp_path / "b.zip"
    with zipfile.ZipFile(bomb, "w") as zf:
        rec = _month_rec()
        rec["pad"] = "x" * (S.MAX_JSON + 10)
        zf.writestr("data/AAA/2024-03.json.gz", _gz(rec))
    s = S.import_p3(str(bomb), str(tmp_path / "st2"), {"AAA": "NSE_EQ|X"})
    assert s["symbols"] == 0 and "too large" in s["problems"][0]


def test_splits_found_by_price_and_volume_not_crashes():
    days = [S.ist_midnight(d.isoformat()) for d in _sessions("2024-01-01", 60)]
    rows = []
    for i, t in enumerate(days):
        split = i >= 30
        px, vol = (500.0 if split else 1000.0), (2e6 if split else 1e6)
        rows.append([t, px, px * 1.01, px * 0.99, px, vol])
    d = np.asarray(rows)
    sp, gaps = S.detect_splits(d)
    assert len(sp) == 1 and sp[0]["ratio"] == 2.0 and not gaps
    adj = S.adjust(d, sp)
    assert np.allclose(adj[:, 4], 500.0) and np.allclose(adj[:, 5], 2e6)
    crash = d.copy()
    crash[30:, 5] = 1e6  # same volume: a crash, not a split
    sp2, gaps2 = S.detect_splits(crash)
    assert not sp2 and len(gaps2) == 1


def test_one_minute_bars_scaled_to_adjusted_daily():
    days = _sessions("2024-01-01", 4)
    m1, d1 = [], []
    for k, d in enumerate(days):
        t0 = S.ist_midnight(d.isoformat()) + S.OPEN_MIN * 60
        raw = 2000.0 if k < 2 else 1000.0  # before the 1:1 bonus the 1-minute bars are not adjusted
        m1 += [[t0 + i * 60, raw, raw, raw, raw, 100] for i in range(3)]
        d1.append([S.ist_midnight(d.isoformat()), 1000.0, 1000.0, 1000.0, 1000.0, 600])
    a, notes, odd = S.align_to_daily(np.asarray(m1, float), np.asarray(d1, float))
    assert np.allclose(a[:, 4], 1000.0) and np.allclose(a[:6, 5], 200) and notes[0]["ratio"] == 2.0 and not odd


def test_forward_bars_are_locked(planted_store, tmp_path):
    st = planted_store
    with pytest.raises(S.ForwardDataError):
        st.bars("STK00", "forward")
    with pytest.raises(S.ForwardDataError):
        st.sessions("forward")
    b = st.bars("STK00", "research")
    assert b.n and b.t.max() < S.FORWARD_START_TS
    assert st.daily("STK00").t.max() < S.FORWARD_START_TS
    fz = FW.freeze(str(tmp_path / "frozen"), {"rule": "orb_L", "barrier": "B"})
    st.forward_bars("STK00", fz)  # verified: allowed
    spec = json.loads((tmp_path / "frozen" / "spec.json").read_text())
    spec["barrier"] = "C"
    (tmp_path / "frozen" / "spec.json").write_text(json.dumps(spec))
    with pytest.raises(FW.FrozenError):
        st.forward_bars("STK00", FW.Frozen(str(tmp_path / "frozen")))


def test_resample_aligns_to_the_open():
    t0 = S.ist_midnight("2024-03-04") + S.OPEN_MIN * 60
    rows = [[t0 + i * 60, 100 + i, 100.5 + i, 99.5 + i, 100.2 + i, 10 + i] for i in range(12)]
    b = S.resample(S.Bars.from_rows("X", rows), 5)
    assert b.n == 3 and list(b.minute) == [555, 560, 565]
    assert b.o[0] == 100 and b.c[0] == 104.2 and b.h[0] == 104.5 and b.l[0] == 99.5 and b.v[0] == sum(10 + i for i in range(5))
    assert b.o[2] == 110 and b.v[2] == 21 + 20


def test_futures_roll_is_back_adjusted():
    days = _sessions("2026-09-01", 10)
    def contract(name, base):
        rows = []
        for k, d in enumerate(days):
            t0 = S.ist_midnight(d.isoformat()) + S.OPEN_MIN * 60
            rows += [[t0 + i * 60, base + k, base + k, base + k, base + k, 100 if name == "A" else 50] for i in range(3)]
        return S.Bars.from_rows(name, rows)
    a, b = contract("A", 100.0), contract("B", 110.0)
    exp_a = S.ist_midnight(days[5].isoformat()) + 15 * 3600
    series, which, rolls = S.continuous([(a, exp_a), (b, exp_a + 30 * 86400)], roll_sessions=2)
    assert len(rolls) == 1 and rolls[0]["gap"] == pytest.approx(10.0)
    closes = series.c
    assert np.all(np.diff(closes) >= 0) and np.max(np.diff(closes)) <= 1.0 + 1e-9  # no jump at the roll
    assert set(which.tolist()) == {0, 1}


def test_point_in_time_universe_uses_only_the_past(planted_store):
    st = planted_store
    days = st.sessions("research")[:5]
    u = S.pit_universe(st, days, min_value_cr=0.0001)
    assert all(len(v) == len(st.symbols("stocks")) for v in u.values())
    u2 = S.pit_universe(st, days, min_value_cr=1e9)
    assert all(not v for v in u2.values())


# --- features --------------------------------------------------------------------------------------------------------

def test_every_feature_is_causal(planted_store):
    st = planted_store
    b = st.bars("STK01", "research", 5)
    d, m, md, vx = st.daily("STK01"), st.bars("^NSEI", "research", 5), st.daily("^NSEI"), st.daily("^INDIAVIX")
    full = F.compute(b, d, m, md, vx, st.calendar)
    for cut in (1200, 4567, b.n - 7):
        last = int(b.t[cut - 1])
        cutd = lambda x: S.Bars.from_rows(x.symbol, x.rows()[x.t <= last], 1440)  # noqa: E731
        part = F.compute(b.take(slice(0, cut)), cutd(d), m.take(m.t <= last), cutd(md), cutd(vx), st.calendar)
        for k in full.x:
            a, z = full.x[k][:cut], part.x[k]
            same = (np.isnan(a) & np.isnan(z)) | np.isclose(a, z, rtol=1e-9, atol=1e-12)
            assert same.all(), f"{k} changed when later bars were removed (cut {cut})"


def test_cross_section_excludes_the_stock_itself():
    t = np.arange(3, dtype=np.int64)
    cols = {s: np.column_stack([np.full(3, v), np.full(3, v), np.full(3, 1.0 if v > 0 else -1.0)]).astype(np.float32)
            for s, v in (("A", 1.0), ("B", 3.0), ("C", -2.0))}
    cs = F.cross_section({s: t for s in cols}, cols, {"A": "Banks", "B": "Banks", "C": "IT"})
    assert cs["A"]["sector_ret_open"][0] == pytest.approx(3.0) and cs["B"]["sector_ret_open"][0] == pytest.approx(1.0)
    assert np.isnan(cs["C"]["sector_ret_open"][0])
    assert cs["B"]["rs_rank"][0] == 1.0 and cs["C"]["rs_rank"][0] == 0.0 and cs["A"]["breadth_vwap"][0] == pytest.approx(2 / 3)


# --- labels ----------------------------------------------------------------------------------------------------------

def _flat_features(rows):
    t0 = S.ist_midnight("2026-03-02") + S.OPEN_MIN * 60
    b = S.Bars.from_rows("X", [[t0 + i * 300, *r] for i, r in enumerate(rows)], 5)
    return F.Features("X", b, np.full(b.n, 1.0), np.full(b.n, 5.0), (b.minute - S.OPEN_MIN) // 5, np.zeros(b.n, int)), b


QUIET = [[100, 100.5, 99.5, 100, 1000]] * 30


def test_target_before_stop_net_of_charges():
    f, b = _flat_features(QUIET + [[100, 101, 99, 100, 1], [100, 100.2, 99.9, 100.1, 1], [100.1, 103, 100, 102.9, 1]] + [[102.5, 102.6, 102.4, 102.5, 1]] * 5)
    out = L.label(f, b, np.array([30]), 1, L.Barrier("T", 1.0, 2.0, None), slip_bps=np.zeros(b.n))
    assert out["label"][0] == 1 and out["exit"][0] == 102.0 and out["bars"][0] == 2
    qty = out["qty"][0]
    ch = costs.charges("equity_intraday", "buy", 100 * qty)["total"] + costs.charges("equity_intraday", "sell", 102 * qty)["total"]
    assert out["charges"][0] == pytest.approx(ch) and out["net"][0] == pytest.approx(2 * qty - ch)
    assert out["r"][0] == pytest.approx((2 * qty - ch) / qty) and out["mfe_r"][0] == pytest.approx(3.0)


def test_a_bar_reaching_both_counts_as_the_stop_and_gaps_fill_at_the_open():
    f, b = _flat_features(QUIET + [[100, 100, 100, 100, 1], [100, 103, 98, 100, 1]] + [[100, 100.1, 99.9, 100, 1]] * 5)
    assert L.label(f, b, np.array([29]), 1, L.Barrier("T", 1.0, 2.0, None), slip_bps=np.zeros(b.n))["label"][0] == -1
    f, b = _flat_features(QUIET + [[100, 100, 100, 100, 1], [100, 100.2, 99.8, 100, 1], [97, 97.5, 96.5, 97, 1]] + [[97, 97.1, 96.9, 97, 1]] * 5)
    out = L.label(f, b, np.array([29]), 1, L.Barrier("T", 1.0, 2.0, None), slip_bps=np.zeros(b.n))
    assert out["label"][0] == -1 and out["exit"][0] == 97.0 and out["mae_r"][0] >= 3.0


def test_time_exit_short_and_slippage():
    f, b = _flat_features(QUIET + [[100, 100, 100, 100, 1], [100, 100.2, 99.8, 100, 1], [97, 97.5, 96.5, 97, 1]] + [[97, 97.1, 96.9, 97, 1]] * 5)
    out = L.label(f, b, np.array([29]), -1, L.Barrier("T", 5, 10, 3), slip_bps=np.full(b.n, 10.0))
    assert out["label"][0] == 0 and out["bars"][0] == 3
    assert out["entry"][0] == pytest.approx(100 * (1 - 0.001)) and out["exit"][0] == pytest.approx(97 * (1 + 0.001))


def test_sequential_skips_signals_while_a_trade_is_open_and_entries_keep_the_window():
    f, b = _flat_features(QUIET * 3)
    out = L.label(f, b, np.arange(10, 40), 1, L.Barrier("T", 50, 100, 6), slip_bps=np.zeros(b.n))
    gaps = np.diff(out["t_entry"])
    assert (gaps >= 6 * 300).all()
    mins = ((out["t_entry"].astype(np.int64) + S.IST_OFFSET) % 86400) // 60
    assert mins.min() >= L.ENTRY_FROM and mins.max() <= L.ENTRY_UNTIL


# --- statistics -------------------------------------------------------------------------------------------------------

def test_bh_matches_the_textbook():
    p = [0.01, 0.04, 0.03, 0.005, 0.5]
    r = St.bh(p, 0.05)
    assert r["reject"].tolist() == [True, True, True, True, False]
    assert r["q"][3] == pytest.approx(0.025)
    assert St.bh([0.04, 0.5, 0.6], 0.05)["reject"].sum() == 0


def test_clustered_t_from_sums_equals_from_trades():
    rng = np.random.default_rng(2)
    days = rng.integers(0, 50, 400)
    x = rng.normal(0.05, 1, 400)
    a = St.day_t(x, days)
    S_, N_ = np.bincount(days, weights=x, minlength=50), np.bincount(days, minlength=50)
    b = St.day_t_agg(S_, N_)
    assert a["t"] == pytest.approx(b["t"]) and a["p"] == pytest.approx(b["p"])


def test_snooping_tests_on_noise_and_on_an_edge():
    rng = np.random.default_rng(1)
    false_alarms = sum(St.spa(rng.normal(0, 1, (120, 20)), n=300, seed=i)["spa_p"] < 0.05 for i in range(20))
    assert false_alarms <= 3  # about 1 in 20 expected
    R = rng.normal(0, 1, (300, 80))
    assert 0.25 < St.pbo(R)["pbo"] < 0.75
    R[:, 3] += 0.35
    assert St.spa(R)["spa_p"] < 0.05 and St.spa(R)["rc_p"] < 0.05


# --- the hypothesis library ---------------------------------------------------------------------------------------------

def test_library_is_pre_registered_and_covers_every_area():
    assert len(HY.H) == 58 and len(HY.LIBRARY) == 58
    assert {h.area for h in HY.H} == set(F.AREAS)
    assert len(E.tests_for("stocks")) == 174
    assert all(not HY.LIBRARY[r].stocks_only for r, _ in E.tests_for("index"))
    assert re.fullmatch(r"[0-9a-f]{64}", HY.LIBRARY_HASH)
    assert set(HY.ABLATION_17) <= set(HY.LIBRARY)


# --- discovery on synthetic markets ------------------------------------------------------------------------------------

def _discover(store, tmp):
    uni = _uni(store)
    days = store.sessions("research")
    cross = str(tmp / "cross")
    E.build_cross(str(store.root), False, uni, days, 1, cross, {s: "Banks" if i % 2 else "IT" for i, s in enumerate(uni.symbols)}, log=lambda *_: None)
    sc = E.scan(str(store.root), False, uni, days, 1, cross)
    return sc, E.analyse(sc, SYN_PLAN, E.regimes_of(store))


def test_a_planted_edge_is_found(planted_store, tmp_path):
    sc, rep = _discover(planted_store, tmp_path)
    late = {r["test"]: r for r in rep["rows"] if r["rule"] == "late_mom_L"}
    assert late["late_mom_L|A"]["train"]["avg_r"] > 0.3
    assert "late_mom_L|A" in rep["survivors_train"], rep["survivors_train"]
    assert "late_mom_L|A" in rep["survivors_valid"]
    assert [a["period"] for a in rep["audit"]] == ["train", "valid", "dev"]
    # sums: every labelled trade belongs to a research session
    assert sc["agg"][:, :, E.A["n"]].sum() > 1000


def test_noise_yields_no_survivor_and_opens_validation_only_as_a_decay_check(noise_store, tmp_path):
    sc, rep = _discover(noise_store, tmp_path)
    assert rep["survivors_train"] == [] and rep["survivors_valid"] == [] and rep["survivors_dev"] == []
    assert "nothing is chosen" in rep["audit"][1]["why"]
    from app.research import candidates as C
    assert C.verdict(None, [])["verdict"] == "NO VALID STRATEGY"


# --- models -------------------------------------------------------------------------------------------------------------

def test_walk_forward_folds_are_purged():
    from app.research import models as MD
    days = np.repeat(np.arange(100), 3)
    for fit, test in MD.folds(days):
        assert days[fit].max() < days[test].min() - MD.EMBARGO + 1


def test_hmm_filter_never_reads_later_days(planted_store):
    pytest.importorskip("hmmlearn")
    from app.research import models as MD
    probs, info = MD.hmm_filtered(planted_store, int(S.day_of(S.ist_midnight("2024-04-30") + 3600)))
    X, days = MD._hmm_inputs(planted_store.daily("^NSEI"))
    p_all = MD.hmm_apply(info["params"], X)
    p_cut = MD.hmm_apply(info["params"], X[:200])
    assert np.allclose(p_all[:200], p_cut)
    assert set(probs) == {int(d) for d in days}


def test_models_learn_nothing_from_noise(noise_store, tmp_path):
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    from app.research import models as MD
    uni = _uni(noise_store)
    days = noise_store.sessions("research")
    ds = E.extract(str(noise_store.root), False, uni, days, 1, None, [], 1.0)
    ddays = S.day_of(ds["t_entry"].astype(np.int64))
    tr = SYN_PLAN.mask(ddays, "train") & (ds["barrier"] == "B")
    fit = MD.train(ds, tr, threads=2, log=lambda *_: None)
    auc = fit["oof_scores"]["ensemble"]["auc"]
    assert 0.4 < auc < 0.62
    c = MD.contribution(fit, ds, SYN_PLAN.mask(ddays, "valid") & (ds["barrier"] == "B"), "valid")
    assert c["trades"] > 50 and "ensemble" in c["models"]


# --- freezing and safety -------------------------------------------------------------------------------------------------

def test_freeze_detects_any_change(tmp_path):
    fz = FW.freeze(str(tmp_path / "f"), {"rule": "orb_L", "barrier": "B"}, {"a": 1})
    fz.verify()
    assert fz.models() == {"a": 1}
    (tmp_path / "f" / "models.pkl").write_bytes(b"changed")
    with pytest.raises(FW.FrozenError):
        fz.verify()
    fz2 = FW.freeze(str(tmp_path / "g"), {"rule": "orb_L", "barrier": "B"})
    fz2.spec["library_hash"] = "0" * 64
    with pytest.raises(FW.FrozenError):
        fz2.verify()
    assert FW.score([])["status"] == "running"


def test_research_cannot_trade():
    """Nothing in app/research reaches a broker, an order, the paper trader or the agent's strategy settings."""
    root = Path(__file__).resolve().parents[1] / "app" / "research"
    banned = re.compile(r"from app(\.trading)? import [^\n]*\b(broker|execution|engine|engines|manager|paper|paperrun|scheduler|store|db)\b|"
                        r"import app\.(paper|db|trading\.(broker|execution|engine|manager|paperrun|store))|app\.trading\.store|place_order|"
                        r"REQUIRE_VALIDATED_STRATEGY\s*=|LIVE_TRADING_ENABLED\s*=|discovery\.(approve|_save|save)|APPROVED_KEY|PIPE_KEY|\.put_json")
    for p in root.glob("*.py"):
        src = p.read_text()
        code = "\n".join(line for line in src.splitlines() if not line.strip().startswith("#"))
        code = re.sub(r'"""[\s\S]*?"""', "", code)
        assert not banned.search(code), f"{p.name}: {banned.search(code).group()}"
