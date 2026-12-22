"""History per timeframe and candle checks (owner's review of 22 Dec 2026, P1): every chart gets its minimum sessions
(computed from what its indicators and engines need), bad bars are counted and dropped, missing bars are counted and
never filled, and unfinished longer-timeframe bars are never read."""

import numpy as np

from app.intelligence import candles, snapshot, warmup
from app.trading import strategy as strategies
from app.trading.engine import MAX_KEEP_BARS, keep_bars
from app.trading.indicators import IST_OFFSET, Frame

from tests.test_intelligence import bars


def _t(day: int, minute: int) -> int:
    return day * 86400 + (555 + minute) * 60 - IST_OFFSET


def _row(t, px=100.0):
    return [t, px, px + 1, px - 1, px + 0.5, 1000.0]


def test_clean_bars_pass_and_every_problem_is_counted():
    good = bars(days=3, tf=5)
    rep = candles.check(good, 5)
    assert rep["status"] == "VALID" and rep["problems"] == [] and rep["sessions"] == 3 and rep["missing"] == 0

    day = 20000
    b = [_row(_t(day, m)) for m in range(0, 375, 5)]
    b.append(_row(_t(day, 10), 101.0))            # a duplicate time (a corrected bar: the last copy is kept)
    b.append(_row(_t(day, 7)))                    # off the 5-minute grid
    b.append(_row(_t(day, -30)))                  # before the open
    b.append(_row(_t(day + 1, 0)))                # the next day ...
    b.append(_row(_t(day + 1, 10)))               # ... with the 09:20 bar missing
    b.append(_row(_t(day + 9, 0)))                # from the future (relative to `now`)
    now = _t(day + 1, 15) + 5  # 09:30:05: the 09:30 bar is in progress
    rep = candles.check(b, 5, now=now)
    assert rep["duplicates"] == 1 and rep["misaligned"] == 1 and rep["outside_session"] == 1 and rep["future"] == 1
    assert rep["out_of_order"] >= 1 and rep["status"] == "PROBLEMS"
    assert rep["missing"] == 1  # 09:20 of the second day; 09:30 is the bar in progress at `now`, not missing yet

    arr, rep2 = candles.clean(b, 5, now=now)
    assert rep2["dropped"] == 4  # duplicate, off-grid, before the open, future
    assert np.all(np.diff(arr[:, 0]) > 0)
    assert len(arr) == 75 + 2  # nothing was filled in
    kept = arr[arr[:, 0] == _t(day, 10)]
    assert len(kept) == 1 and kept[0][1] == 101.0  # the last copy

    broken = [_row(_t(day, 0)), [_t(day, 5), 100, 99, 101, 100, 10]]  # high under low
    assert candles.check(broken, 5)["status"] == "INVALID"


def test_a_finished_session_counts_its_missing_end_and_an_old_last_bar_is_stale():
    day = 20000
    b = [_row(_t(day, m)) for m in range(0, 300, 5)]  # stops at 14:10
    b += [_row(_t(day + 1, m)) for m in range(0, 30, 5)]
    rep = candles.check(b, 5, now=_t(day + 1, 30) + 10)
    assert rep["missing"] == (375 - 300) // 5 and rep["missing_days"] == 1 and rep["stale"] is False
    rep = candles.check(b, 5, now=_t(day + 1, 60))
    assert rep["stale"] is True and "stale" in " ".join(rep["problems"])


def test_minimum_sessions_per_timeframe_and_warmup():
    assert warmup.MIN_SESSIONS == {"1m": 10, "3m": 15, "5m": 20, "10m": 25, "15m": 30, "30m": 45, "1h": 90, "1d": 300}
    assert warmup.sessions_for("5m") == 20
    assert warmup.sessions_for("5m", warm_bars=75 * 30) == 31  # more when the indicators need more
    assert warmup.sessions_for("1d", warm_bars=900) == warmup.MAX_DAILY_SESSIONS
    sd = strategies.StrategyDef(**{**strategies.BUILTINS["ema-crossover"], "id": "t-h", "timeframe": "5m", "intelligence_tf": "15m"})
    p = warmup.plan(sd)
    assert p["5m"]["sessions"] >= 20 and p["15m"]["sessions"] >= 30
    assert warmup.own_bars(sd) == max(v["sessions"] for v in p.values()) * 75
    assert keep_bars(sd) >= min(MAX_KEEP_BARS, warmup.own_bars(sd))


def test_history_of_says_short_charts_and_fills_nothing():
    sd = strategies.StrategyDef(**{**strategies.BUILTINS["ema-crossover"], "id": "t-h2", "timeframe": "5m"})
    f = Frame(np.array(bars(days=5, tf=5), dtype=float), 5, "X")
    h = warmup.history_of(sd, f)
    assert h["sessions"] == 5 and not h["ok"] and h["short"]["5m"][0] == 5 and "not filled" in h["why"]
    f2 = Frame(np.array(bars(days=25, tf=5), dtype=float), 5, "X")
    assert warmup.history_of(sd, f2)["ok"]


def test_snapshot_reads_each_timeframe_from_its_own_bars_and_reports_coverage():
    base = Frame(np.array(bars(days=3, tf=1), dtype=float), 1, "X")
    own15 = Frame(np.array(bars(days=32, tf=15, seed=3), dtype=float), 15, "X")
    snap = snapshot.build(base, "X", tf="5m", tfs=("1m", "5m", "15m"), now=None, use_cache=False, charts={"15m": own15},
                          checks={"15m": candles.check(own15.bars if hasattr(own15, "bars") else bars(days=32, tf=15, seed=3), 15)})
    tfq = snap["data_quality"]["timeframes"]
    assert tfq["15m"]["source"] == "own bars" and tfq["15m"]["history"]["ok"] and tfq["15m"]["bars"] == own15.n
    assert tfq["5m"]["source"].startswith("built from") and not tfq["5m"]["history"]["ok"]
    assert "5m" in snap["data_quality"]["history_short"] and "15m" not in snap["data_quality"]["history_short"]
    assert tfq["1m"]["history"]["sessions"] == 3


def test_a_longer_chart_built_from_shorter_bars_stops_at_its_last_finished_bar():
    b = bars(days=2, tf=1)[: 375 + 37]  # the second session stops at 09:51: its 09:45 15-minute bar is not finished
    base = Frame(np.array(b, dtype=float), 1, "X")
    g, j = snapshot.frames(base, ("15m",))["15m"]
    last_end = int(g.t[j]) + 15 * 60
    assert last_end <= int(base.t[-1]) + 60
    assert g.n - 1 > j  # the unfinished bar exists in the built chart, and is not the one read
