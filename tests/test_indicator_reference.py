"""Every one of the 104 indicators checked against a reference calculation (the outside review's phase 5).

- TA-Lib, the C library most trading tools build on: its values on the reference bars, recorded at checkpoints in
  tests/data/talib_reference.json (43 series, 1,810 values; no TA-Lib needed to run these tests).
- TradingView's formulas (the Pine reference and its built-in scripts) and, for the indicators defined by their own
  description, that description: written again bar by bar in tests/indicator_refs.py, sharing no code with
  app/trading/indicators.py.
- Every indicator and output: no value changes when later bars arrive, none is infinite, the bounded ones stay in their
  range; each candlestick pattern on textbook bars; the longer charts built from 1-minute bars against a plain regrouping.
Run as well (16 Dec) on 13 real NSE instruments, 3 months of Upstox 5-minute and a week of 1-minute bars: no difference.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.analysis import indicators as analysis
from app.trading import backtest as bt
from app.trading import lab
from app.trading import strategy as strategies
from app.trading.indicators import IST_OFFSET, REGISTRY, Frame

from . import fakes
from . import indicator_refs as R

FIX = json.loads((Path(__file__).parent / "data" / "talib_reference.json").read_text())
BARS5 = FIX["bars"]  # 12 sessions of 5-minute bars
BARS1 = R.nse_bars(seed=11, sessions=4, minutes=1)  # 4 sessions of 1-minute bars


def frame(bars, minutes):
    return Frame(bars, minutes, "REF")


def cols(f: Frame):
    return f.t.tolist(), f.open.tolist(), f.high.tolist(), f.low.tolist(), f.close.tolist(), f.volume.tolist()


def same(ours, ref, what, rel=1e-9):
    """Equal wherever either is known (known by one only is a difference too), within rel of the series' size."""
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    assert ours.shape == ref.shape, what
    known = np.isfinite(ref)
    only = np.flatnonzero(np.isfinite(ours) != known)
    assert not len(only), f"{what}: known by one only at bar {only[0]} (ours {ours[only[0]]}, reference {ref[only[0]]})"
    if known.any():
        scale = max(float(np.max(np.abs(ref[known]))), 1e-12)
        bad = np.flatnonzero(known & (np.abs(ours - ref) > rel * scale))
        assert not len(bad), f"{what}: bar {bad[0]}: ours {ours[bad[0]]}, reference {ref[bad[0]]}"


# --- TA-Lib -----------------------------------------------------------------------------------------------------------------

# Recorded series -> ours: (indicator, params, output, how ours maps onto TA-Lib's).
TALIB = {
    "SMA(close, 20)": ("sma", {}, "value", None), "EMA(close, 20)": ("ema", {}, "value", None),
    "EMA(close, 200)": ("ema", {"period": 200}, "value", None), "WMA(close, 20)": ("wma", {}, "value", None),
    "DEMA(close, 20)": ("dema", {}, "value", None), "TEMA(close, 20)": ("tema", {}, "value", None),
    "KAMA(close, 10)": ("kama", {}, "value", None), "SAR(high, low, 0.02, 0.2)": ("psar", {}, "value", None),
    "AROON(high, low, 25) up": ("aroon", {}, "up", None), "AROON(high, low, 25) down": ("aroon", {}, "down", None),
    "AROONOSC(high, low, 25)": ("aroon", {}, "oscillator", None), "LINEARREG(close, 20)": ("linreg", {}, "value", None),
    "LINEARREG_SLOPE(close, 20)": ("linreg", {}, "slope_pct", lambda x, f: x * f.close / 100),  # ours: % of the price
    "CORREL(bar number, close, 20) squared": ("linreg", {}, "r2", None),
    "RSI(close, 14)": ("rsi", {}, "value", None), "STOCH(14, 3, 3) slowk": ("stoch", {}, "k", None), "STOCH(14, 3, 3) slowd": ("stoch", {}, "d", None),
    "STOCHRSI(close, 14, 14, 3) fastd": ("stochrsi", {}, "k", None), "SMA(STOCHRSI fastd, 3)": ("stochrsi", {}, "d", None),
    "PPO(close, 12, 26, EMA)": ("ppo", {}, "ppo", None), "CCI(20)": ("cci", {}, "value", None), "WILLR(14)": ("willr", {}, "value", None),
    "ROC(close, 10)": ("roc", {}, "value", None), "MOM(close, 10)": ("momentum", {}, "value", None), "ULTOSC(7, 14, 28)": ("uo", {}, "value", None),
    "TRIX(close, 15)": ("trix", {}, "value", lambda x, f: x / 100),  # ours in TradingView's units (x 10,000), TA-Lib's in %
    "SMA(volume, 20)": ("volume_sma", {}, "value", None), "EMA(volume, 20)": ("volume_ema", {}, "value", None),
    "OBV(close, volume) less the first bar's volume": ("obv", {}, "value", None), "AD(high, low, close, volume)": ("ad", {}, "value", None),
    "MFI(14)": ("mfi", {}, "value", None), "BBANDS(close, 20, 2) upper": ("bbands", {}, "upper", None),
    "BBANDS(close, 20, 2) middle": ("bbands", {}, "middle", None), "BBANDS(close, 20, 2) lower": ("bbands", {}, "lower", None),
    "STDDEV(bar returns %, 20)": ("stdev", {}, "value", None),
    # From bar 300 (TA-Lib starts these from other bars than TradingView, which these follow: ATR from bars 1-14
    # instead of 0-13, ADX and DI with its own running sums, MACD's fast EMA from the slow one's start).
    "ATR(14)": ("atr", {}, "value", None), "NATR(14)": ("natr", {}, "value", None), "ADX(14)": ("adx", {}, "adx", None),
    "PLUS_DI(14)": ("adx", {}, "plus_di", None), "MINUS_DI(14)": ("adx", {}, "minus_di", None),
    "MACD(12, 26, 9) macd": ("macd", {}, "macd", None), "MACD(12, 26, 9) signal": ("macd", {}, "signal", None),
    "MACD(12, 26, 9) hist": ("macd", {}, "hist", None),
}
STARTS_EARLIER = {"STOCH(14, 3, 3) slowk": 2}  # %K is shown as soon as it is known; TA-Lib waits for %D


def test_the_recorded_talib_series_are_the_ones_checked():
    assert set(FIX["series"]) == set(TALIB)
    assert FIX["bars"] == R.nse_bars()  # the reference bars are still the ones TA-Lib ran on


@pytest.mark.parametrize("name", sorted(TALIB))
def test_matches_talib(name):
    rec = FIX["series"][name]
    ind, params, out, how = TALIB[name]
    f = frame(BARS5, 5)
    x = f.get(ind, params, out)
    x = how(x, f) if how else x
    got = x[rec["at"]]
    want = np.asarray(rec["values"])
    scale = float(np.max(np.abs(want))) or 1.0
    bad = np.flatnonzero(~(np.abs(got - want) <= 1e-9 * scale))
    assert not len(bad), f"{name} at bar {rec['at'][bad[0]]}: ours {got[bad[0]]}, TA-Lib {want[bad[0]]}"
    if rec["from"] == rec["first"]:  # the same first value: the same start
        first = int(np.flatnonzero(np.isfinite(x))[0])
        assert first == rec["first"] - STARTS_EARLIER.get(name, 0), (name, first, rec["first"])


# --- TradingView's formulas and the indicators' definitions -------------------------------------------------------------------


def _cases(f: Frame):
    """(what, ours, reference) for one frame."""
    t, o, h, l, c, v = cols(f)
    g = lambda ind, p=None, out=None: f.get(ind, p or {}, out)  # noqa: E731
    vol = f.has_volume
    a14 = R.atr14(h, l, c)
    st_line, st_dir = R.supertrend(h, l, c, 10, 3.0)
    conv, base, span_a, span_b = R.ichimoku(h, l, 9, 26, 52)
    vp, vm = R.vortex(h, l, c, 14)
    pdi, mdi, adx = R.dmi(h, l, c, 14)
    m, s = R.macd(c, 12, 26, 9)
    ku, km = R.keltner(h, l, c, 20, 2.0, 10)
    prev = R.prev_day(t, o, h, l, c)
    since, to, bar = R.session(t, f.interval)
    pr = R.price(o, h, l, c)
    ds = R.day_so_far(t, o, h, l, c, prev)
    oh, ol = R.orb(t, h, l, f.interval, 15)
    du, dl = R.donchian(h, l, 20)
    ann, today, rank = R.hv(t, c, f.interval, 20)
    sp, sa = R.ema_slope(c, a14, 20, 5)
    al, wd, cp, ex = R.ribbon(c, a14, 8, 55, 6)
    sh, sl = R.swing(h, l, 5)
    fb = R.fib(h, l, 5)
    swl, swh = R.sweep(h, l, c, 20)
    fv = R.fvg(h, l, a14, 0.1)
    ob = R.order_block(o, h, l, c, a14, 1.5)
    stc = R.structure(h, l, c, 3)
    dt, db = R.double_top_bottom(h, l, c, 5, 0.3)
    eb, er = R.elder(h, l, c, 13)
    hl2 = [(x + y) / 2 for x, y in zip(h, l)]
    e20, s20 = R.ema(c, 20), R.sma(c, 20)
    m12 = [x - y if R.ok(x, y) else math.nan for x, y in zip(R.ema(c, 12), R.ema(c, 26))]
    out = [
        ("supertrend line", g("supertrend", None, "value"), st_line), ("supertrend direction", g("supertrend", None, "direction"), st_dir),
        ("ichimoku tenkan", g("ichimoku", None, "tenkan"), conv), ("ichimoku kijun", g("ichimoku", None, "kijun"), base),
        ("ichimoku span A", g("ichimoku", None, "span_a"), span_a), ("ichimoku span B", g("ichimoku", None, "span_b"), span_b),
        ("hma", g("hma"), R.hma(c, 21)), ("zlema", g("zlema"), R.zlema(c, 20)),
        ("vortex +", g("vortex", None, "plus"), vp), ("vortex -", g("vortex", None, "minus"), vm),
        ("aroon up (TA-Lib's ties)", g("aroon", None, "up"), R.aroon(h, l, 25)[0]),
        ("+DI", g("adx", None, "plus_di"), pdi), ("-DI", g("adx", None, "minus_di"), mdi), ("ADX", g("adx", None, "adx"), adx),
        ("rsi", g("rsi"), R.rsi(c, 14)), ("macd", g("macd", None, "macd"), m), ("macd signal", g("macd", None, "signal"), s),
        ("tsi", g("tsi", None, "tsi"), R.tsi(c, 25, 13)), ("cmo (Chande's sums)", g("cmo"), R.cmo(c, 14)), ("uo", g("uo"), R.uo(h, l, c, 7, 14, 28)),
        ("trix", g("trix"), R.trix_tv_units(c, 15)), ("squeeze momentum", g("squeeze", None, "momentum"), R.squeeze_momentum(h, l, c, 20)),
        ("atr (TradingView's start)", g("atr"), R.rma(R.tr(h, l, c), 14)), ("keltner upper", g("keltner", None, "upper"), ku),
        ("keltner middle", g("keltner", None, "middle"), km), ("chop", g("chop"), R.chop(h, l, c, 14)),
        ("bbands upper", g("bbands", None, "upper"), R.bbands(c, 20, 2.0)[0]), ("bbands lower", g("bbands", None, "lower"), R.bbands(c, 20, 2.0)[2]),
        ("ao", g("ao"), [x - y if R.ok(x, y) else math.nan for x, y in zip(R.sma(hl2, 5), R.sma(hl2, 34))]),
        ("elder bull", g("elder_ray", None, "bull"), eb), ("elder bear", g("elder_ray", None, "bear"), er),
        ("prev_day close", g("prev_day", None, "close"), [p[3] if p else math.nan for p in prev]),
        ("prev_day open", g("prev_day", None, "open"), [p[0] if p else math.nan for p in prev]),
        ("prev_day high", g("prev_day", None, "high"), [p[1] if p else math.nan for p in prev]),
        ("prev_day low", g("prev_day", None, "low"), [p[2] if p else math.nan for p in prev]),
        ("session since open", g("session", None, "minutes_since_open"), since), ("session to close", g("session", None, "minutes_to_close"), to),
        ("session bar", g("session", None, "bar_of_day"), bar),
        *[(f"price {k}", g("price", None, k), pr[k]) for k in pr],
        ("price close", g("price", None, "close"), c), ("price hlc3", g("price", None, "hlc3"), [(x + y + z) / 3 for x, y, z in zip(h, l, c)]),
        ("orb high", g("orb", None, "high"), oh), ("orb low", g("orb", None, "low"), ol),
        *[(f"day {k}", g("day", None, k), ds[k]) for k in ("open", "high", "low", "change_pct", "range_position")],
        ("gap", g("gap"), ds["gap"]), ("donchian upper", g("donchian", None, "upper"), du), ("donchian lower", g("donchian", None, "lower"), dl),
        ("ma_dist in ATR", g("ma_dist", None, "atr"), [(x - y) / z if R.ok(y, z) else math.nan for x, y, z in zip(c, e20, a14)]),
        ("ma_dist sma %", g("ma_dist", {"kind": "sma"}, "pct"), [(x / y - 1) * 100 if R.ok(y) else math.nan for x, y in zip(c, s20)]),
        ("ema_slope %", g("ema_slope", None, "pct"), sp), ("ema_slope in ATR", g("ema_slope", None, "atr"), sa),
        ("ribbon aligned", g("ema_ribbon", None, "aligned"), al), ("ribbon width", g("ema_ribbon", None, "width_atr"), wd),
        ("ribbon compressed", g("ema_ribbon", None, "compressed"), cp), ("ribbon expanding", g("ema_ribbon", None, "expanding"), ex),
        ("swing high", g("swing", None, "high"), sh), ("swing low", g("swing", None, "low"), sl),
        *[(f"fib {k}", g("fib", None, k), fb[k]) for k in fb],
        ("sweep lows", g("sweep", None, "low_swept"), swl), ("sweep highs", g("sweep", None, "high_swept"), swh),
        *[(f"fvg {k}", g("fvg", None, k), fv[k]) for k in fv],
        *[(f"order_block {k}", g("order_block", None, k), ob[k]) for k in ob],
        *[(f"structure {k}", g("structure", None, k), stc[k]) for k in stc],
        ("double top", g("double_top_bottom", None, "double_top"), dt), ("double bottom", g("double_top_bottom", None, "double_bottom"), db),
        ("hv annualized", g("hv", None, "annualized"), ann), ("hv today", g("hv", None, "today"), today), ("hv rank", g("hv", None, "rank"), rank),
        ("divergence rsi bearish", g("divergence", None, "bearish"), R.divergence(h, l, R.rsi(c, 14), 20)[0]),
        ("divergence rsi bullish", g("divergence", None, "bullish"), R.divergence(h, l, R.rsi(c, 14), 20)[1]),
        ("divergence macd bearish", g("divergence", {"against": "macd"}, "bearish"), R.divergence(h, l, m12, 20)[0]),
        ("pivots classic r1", g("pivots", None, "r1"), [R.pivots(p, "classic")["r1"] if p else math.nan for p in prev]),
    ]
    for kind in ("classic", "fibonacci", "camarilla", "woodie"):
        piv = [R.pivots(p, kind) for p in prev]
        out += [(f"pivots {kind} {k}", g("pivots", {"kind": kind}, k), [x[k] if x else math.nan for x in piv]) for k in ("p", "r1", "r2", "r3", "s1", "s2", "s3")]
    if vol:
        vw, vu = R.vwap_bands(t, h, l, c, v, 1.0)
        poc, vah, val = R.volume_profile(t, o, h, l, v, 70)
        day_v, vs_avg = R.day_volume(t, v)
        out += [
            ("vwma", g("vwma"), R.vwma(c, v, 20)), ("mfi", g("mfi"), R.mfi(h, l, c, v, 14)), ("cmf", g("cmf"), R.cmf(h, l, c, v, 20)),
            ("force index", g("force_index"), R.efi(c, v, 13)), ("vpt", g("vpt"), R.pvt(c, v)), ("pvo", g("pvo", None, "pvo"), R.pvo(v, 12, 26)),
            ("eom (x 1,000,000)", g("eom"), R.eom(h, l, v, 14, 1e6)), ("obv", g("obv", None, "value"), R.obv(c, v)),
            ("vwap", g("vwap", None, "vwap"), vw), ("vwap upper band 1", g("vwap", None, "upper1"), vu),
            ("vwap_dist %", g("vwap_dist", None, "pct"), [(x / y - 1) * 100 if R.ok(y) else math.nan for x, y in zip(c, vw)]),
            ("rvol", g("rvol"), R.rvol(v, 20)), ("rvol at this time of day", g("rvol_tod"), R.rvol_tod(t, v, 10)),
            ("volume z-score", g("volume_z"), R.volume_z(v, 20)), ("volume today", g("day_volume", None, "value"), day_v),
            ("volume today vs usual", g("day_volume", None, "vs_avg"), vs_avg), ("volume roc", g("volume_roc"), R.vroc(v, 10)),
            ("divergence obv bullish", g("divergence", {"against": "obv"}, "bullish"), R.divergence(h, l, R.obv_from_second(c, v), 20)[1]),
            ("anchored vwap swing low", g("anchored_vwap"), R.anchored_vwap(t, o, h, l, c, v, "swing_low", 5)),
            ("anchored vwap swing high", g("anchored_vwap", {"anchor": "swing_high"}), R.anchored_vwap(t, o, h, l, c, v, "swing_high", 5)),
            ("anchored vwap week", g("anchored_vwap", {"anchor": "week"}), R.anchored_vwap(t, o, h, l, c, v, "week", 5)),
            ("anchored vwap gap", g("anchored_vwap", {"anchor": "gap"}), R.anchored_vwap(t, o, h, l, c, v, "gap", 5)),
            ("volume profile poc", g("volume_profile", None, "poc"), poc), ("volume profile vah", g("volume_profile", None, "vah"), vah),
            ("volume profile val", g("volume_profile", None, "val"), val),
            ("volume sma", g("volume_sma"), R.sma(v, 20)), ("volume ema", g("volume_ema"), R.ema(v, 20)),
        ]
    return out


@pytest.mark.parametrize("bars,minutes", [(BARS5, 5), (BARS1, 1)], ids=["5-minute", "1-minute"])
def test_matches_the_reference_calculations(bars, minutes):
    f = frame(bars, minutes)
    cases = _cases(f)
    assert len(cases) > 150
    for what, ours, ref in cases:
        same(ours, ref, f"{minutes}m {what}")


# Shapes, not formulas: checked on drawn head-and-shoulders, triangles, wedges, ranges, flags and zones in test_patterns.py.
SCENARIO_TESTED = {"head_shoulders", "triangle", "wedge", "rectangle", "flag", "supply_demand"}
# The market intelligence engines' detectors (22 Dec): rules, not textbook formulas, checked on exact inputs in
# tests/test_intelligence.py (two-sided sweeps, conflicting events, regime precedence, the chart pattern life with its
# frozen ATR, overlapping candles, support / resistance against the trade's levels, warm-up) and for no look-ahead here
# and there. Its five new candle patterns are textbook-checked below with the others.
from app.intelligence.registry import DETECTORS  # noqa: E402

ENGINE_TESTED = {d for d in DETECTORS if REGISTRY[d].category != "patterns" or d == "candle_bias"}
# A pattern is one bar shape with one "signal" output (candle_bias sums them: an engine detector, tested with the engines).
PATTERNS = sorted(k for k, s in REGISTRY.items() if s.category == "patterns" and k not in ENGINE_TESTED)
_REF_IDS = {"supertrend", "ichimoku", "hma", "zlema", "vortex", "aroon", "adx", "rsi", "macd", "tsi", "cmo", "uo", "trix", "squeeze", "atr", "keltner",
            "chop", "bbands", "ao", "elder_ray", "prev_day", "session", "price", "orb", "day", "gap", "donchian", "ma_dist", "ema_slope", "ema_ribbon",
            "swing", "fib", "sweep", "fvg", "order_block", "structure", "double_top_bottom", "hv", "divergence", "pivots", "vwma", "mfi", "cmf",
            "force_index", "vpt", "pvo", "eom", "obv", "vwap", "vwap_dist", "rvol", "rvol_tod", "volume_z", "day_volume", "volume_roc",
            "anchored_vwap", "volume_profile", "volume_sma", "volume_ema"}


def test_the_flag_list_names_real_outputs():
    assert all(o in dict(REGISTRY[k].outputs) for k, o in FLAGS | set(RANGES) | set(SIGNS))


def test_every_indicator_is_checked_against_something():
    talib = {v[0] for v in TALIB.values()}
    checked = talib | _REF_IDS | set(PATTERNS) | SCENARIO_TESTED | ENGINE_TESTED
    assert len(REGISTRY) == 104 + len(DETECTORS) == 121
    assert set(REGISTRY) - checked == set(), "an indicator without a reference check"
    assert checked - set(REGISTRY) == set()


# --- every indicator: no look-ahead, nothing infinite, in range ---------------------------------------------------------------


@pytest.mark.parametrize("ind", sorted(REGISTRY))
def test_no_value_changes_when_later_bars_arrive(ind):
    """The module's promise: a value at bar t uses only bars up to t. Computed on the bars up to t, every output equals
    the one computed on all the bars."""
    full = frame(BARS5, 5)
    for t in (160, 333, 517, 761):
        part = frame(BARS5[: t + 1], 5)
        for o, _ in REGISTRY[ind].outputs:
            x, y = part.get(ind, None, o), full.get(ind, None, o)[: t + 1]
            assert np.allclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True), (ind, o, t, np.flatnonzero(~np.isclose(x, y, rtol=1e-9, atol=1e-9, equal_nan=True))[:5])


RANGES = {
    ("rsi", "value"): (0, 100), ("stoch", "k"): (0, 100), ("stoch", "d"): (0, 100), ("stochrsi", "k"): (0, 100), ("stochrsi", "d"): (0, 100),
    ("willr", "value"): (-100, 0), ("mfi", "value"): (0, 100), ("cmf", "value"): (-1, 1), ("aroon", "up"): (0, 100), ("aroon", "down"): (0, 100),
    ("aroon", "oscillator"): (-100, 100), ("adx", "adx"): (0, 100), ("adx", "plus_di"): (0, 100), ("adx", "minus_di"): (0, 100),
    ("uo", "value"): (0, 100), ("cmo", "value"): (-100, 100), ("chop", "value"): (0, 100), ("day", "range_position"): (0, 1),
    ("hv", "rank"): (0, 100), ("linreg", "r2"): (0, 1), ("price", "body_pct"): (0, 100), ("price", "upper_wick_pct"): (0, 100),
    ("price", "lower_wick_pct"): (0, 100), ("vortex", "plus"): (0, 10), ("vortex", "minus"): (0, 10),
}
SIGNS = {("supertrend", "direction"): {-1, 1}, ("psar", "direction"): {-1, 1}, ("ema_ribbon", "aligned"): {-1, 0, 1},
         ("structure", "trend"): {-1, 0, 1}, ("fib", "direction"): {-1, 1}, ("triangle", "type"): {0, 1, 2, 3}, ("wedge", "type"): {-1, 0, 1},
         ("head_shoulders", "pattern"): {-1, 0, 1}, ("flag", "pattern"): {-1, 0, 1}}
FLAGS = {(k, "signal") for k in REGISTRY if REGISTRY[k].signal} | {  # 1 = yes, 0 = no
    ("squeeze", "on"), ("squeeze", "fired"), ("fvg", "bull"), ("fvg", "bear"), ("fvg", "in_bull"), ("fvg", "in_bear"),
    ("order_block", "in_bull"), ("order_block", "in_bear"), ("sweep", "low_swept"), ("sweep", "high_swept"),
    ("divergence", "bearish"), ("divergence", "bullish"), ("double_top_bottom", "double_top"), ("double_top_bottom", "double_bottom"),
    ("ema_ribbon", "compressed"), ("ema_ribbon", "expanding"), ("rectangle", "active"),
    ("head_shoulders", "break_down"), ("head_shoulders", "break_up"), ("supply_demand", "in_demand"), ("supply_demand", "in_supply"),
    ("supply_demand", "demand_fresh"), ("supply_demand", "supply_fresh"),
    *[(k, f"{o}_{d}") for k, o in (("structure", "bos"), ("structure", "choch")) for d in ("up", "down")],
    *[(k, f"breakout_{d}") for k in ("triangle", "wedge", "rectangle", "flag") for d in ("up", "down")],
}


@pytest.mark.parametrize("bars,minutes", [(BARS5, 5), (BARS1, 1)], ids=["5-minute", "1-minute"])
def test_no_output_is_infinite_and_bounded_ones_stay_in_range(bars, minutes):
    f = frame(bars, minutes)
    for ind, spec in REGISTRY.items():
        for o, _ in spec.outputs:
            x = f.get(ind, None, o)
            assert not np.isinf(x).any(), (ind, o, np.flatnonzero(np.isinf(x))[:3])
            k = x[np.isfinite(x)]
            if (ind, o) in RANGES:
                lo, hi = RANGES[(ind, o)]
                assert ((k >= lo - 1e-9) & (k <= hi + 1e-9)).all(), (ind, o, k.min(), k.max())
            if (ind, o) in SIGNS:
                assert set(np.unique(k)) <= SIGNS[(ind, o)], (ind, o, np.unique(k))
            if (ind, o) in FLAGS:
                assert set(np.unique(k)) <= {0.0, 1.0}, (ind, o, np.unique(k))
    g = lambda ind, o: f.get(ind, None, o)  # noqa: E731
    with np.errstate(invalid="ignore"):
        assert (g("bbands", "lower") <= g("bbands", "middle") + 1e-9)[np.isfinite(g("bbands", "lower"))].all()
        assert (g("vwap", "lower2") <= g("vwap", "vwap") + 1e-9)[np.isfinite(g("vwap", "vwap"))].all()
        vp = [g("volume_profile", k) for k in ("val", "poc", "vah")]
        ok = np.isfinite(vp[1])
        assert ((vp[0] <= vp[1]) & (vp[1] <= vp[2]))[ok].all()
        assert (g("day", "low") <= f.close).all() and (f.close <= g("day", "high")).all()


# --- the candlestick patterns on textbook bars --------------------------------------------------------------------------------


def _candles(rows, trend=0):
    """12 small quiet bars, then 4 bars moving down (trend -1) or up (+1) or none, then `rows` ((open, high, low, close)):
    the pattern is read at the last bar."""
    out, t0 = [], int(pd.Timestamp("2026-11-03 09:15", tz="Asia/Kolkata").timestamp())
    seq = [(100.0, 100.4, 99.8, 100.3) if k % 2 == 0 else (100.3, 100.5, 99.9, 100.0) for k in range(12)]
    p = 100.0
    for _ in range(4 if trend else 0):
        q = p + 0.5 * trend
        seq.append((p, max(p, q) + 0.1, min(p, q) - 0.1, q))
        p = q
    seq += [tuple(r) for r in rows]
    for k, (o, h, l, c) in enumerate(seq):
        out.append([t0 + 300 * k, o, h, l, c, 1000.0])
    return Frame(out, 5, "CANDLES")


def _at_last(pattern, rows, trend=0):
    return float(np.nan_to_num(_candles(rows, trend).get(pattern)[-1]))


TEXTBOOK = {  # pattern: (the pattern, the trend before it; a near miss, its trend)
    "doji": (([100.0, 101.0, 99.0, 100.05],), 0, ([100.0, 101.0, 99.0, 100.5],), 0),
    "hammer": (([98.0, 98.35, 96.9, 98.3],), -1, ([98.0, 98.35, 96.9, 98.3],), 1),
    "hanging_man": (([102.0, 102.35, 100.9, 102.3],), 1, ([102.0, 102.35, 100.9, 102.3],), -1),
    "inverted_hammer": (([98.0, 99.4, 97.95, 98.3],), -1, ([98.0, 99.4, 97.95, 98.3],), 1),
    "shooting_star": (([102.0, 103.4, 101.95, 101.7],), 1, ([102.0, 102.2, 101.95, 101.7],), 1),
    "bullish_engulfing": (([101.0, 101.1, 99.9, 100.0], [99.95, 101.3, 99.9, 101.2]), 0, ([101.0, 101.1, 99.9, 100.0], [99.95, 101.0, 99.9, 100.9]), 0),
    "bearish_engulfing": (([100.0, 101.1, 99.9, 101.0], [101.05, 101.1, 99.7, 99.8]), 0, ([100.0, 101.1, 99.9, 101.0], [101.05, 101.1, 99.9, 100.1]), 0),
    "bullish_harami": (([103.0, 103.1, 99.9, 100.0], [100.5, 101.6, 100.4, 101.5]), 0, ([103.0, 103.1, 99.9, 100.0], [100.5, 103.6, 100.4, 103.5]), 0),
    "bearish_harami": (([100.0, 103.1, 99.9, 103.0], [102.5, 102.6, 101.4, 101.5]), 0, ([100.0, 103.1, 99.9, 103.0], [102.5, 102.6, 99.4, 99.5]), 0),
    "piercing": (([102.0, 102.1, 99.9, 100.0], [99.8, 101.3, 99.7, 101.2]), 0, ([102.0, 102.1, 99.9, 100.0], [99.8, 100.9, 99.7, 100.8]), 0),
    "dark_cloud": (([100.0, 102.1, 99.9, 102.0], [102.2, 102.3, 100.7, 100.8]), 0, ([100.0, 102.1, 99.9, 102.0], [102.2, 102.3, 101.1, 101.2]), 0),
    "morning_star": (([103.0, 103.1, 99.9, 100.0], [99.9, 100.2, 99.7, 100.1], [100.2, 102.1, 100.1, 102.0]), 0,
                     ([103.0, 103.1, 99.9, 100.0], [99.9, 100.2, 99.7, 100.1], [100.2, 101.1, 100.1, 101.0]), 0),
    "evening_star": (([100.0, 103.1, 99.9, 103.0], [103.1, 103.3, 102.8, 102.9], [102.8, 102.9, 100.9, 101.0]), 0,
                     ([100.0, 103.1, 99.9, 103.0], [103.1, 103.3, 102.8, 102.9], [102.8, 102.9, 101.9, 102.0]), 0),
    "three_white_soldiers": (([100.0, 101.1, 99.9, 101.0], [100.8, 102.1, 100.7, 102.0], [101.5, 103.2, 101.4, 103.0]), 0,
                             ([100.0, 102.0, 99.9, 101.0], [100.8, 102.1, 100.7, 102.0], [101.5, 103.2, 101.4, 103.0]), 0),  # first bar closed far off its high
    "three_black_crows": (([103.0, 103.1, 101.9, 102.0], [102.2, 102.3, 100.9, 101.0], [101.5, 101.6, 99.8, 100.0]), 0,
                          ([103.0, 103.1, 101.0, 102.0], [102.2, 102.3, 100.9, 101.0], [101.5, 101.6, 99.8, 100.0]), 0),  # first bar closed far off its low
    "inside_bar": (([99.0, 102.0, 98.0, 101.0], [100.0, 101.5, 98.5, 100.5]), 0, ([99.0, 102.0, 98.0, 101.0], [100.0, 102.5, 98.5, 100.5]), 0),
    "outside_bar": (([100.0, 101.0, 99.0, 100.5], [100.5, 101.5, 98.5, 99.0]), 0, ([100.0, 101.0, 99.0, 100.5], [100.5, 101.0, 98.5, 99.0]), 0),
    "marubozu_bull": (([100.0, 102.05, 99.95, 102.0],), 0, ([100.0, 102.6, 99.4, 102.0],), 0),
    "marubozu_bear": (([102.0, 102.05, 99.95, 100.0],), 0, ([102.0, 102.6, 99.4, 100.0],), 0),
    "tweezer_bottom": (([101.0, 101.1, 99.0, 99.5], [99.5, 100.8, 99.02, 100.6]), 0, ([101.0, 101.1, 99.0, 99.5], [99.5, 100.8, 99.3, 100.6]), 0),
    "tweezer_top": (([99.0, 101.0, 98.9, 100.5], [100.5, 100.98, 99.4, 99.6]), 0, ([99.0, 101.0, 98.9, 100.5], [100.5, 100.7, 99.4, 99.6]), 0),
    # 22 Dec (app/intelligence/candlestick.py)
    "pin_bar_bull": (([100.0, 100.3, 98.0, 100.2],), 0, ([100.0, 100.8, 99.2, 100.2],), 0),  # lower wick 87% of the range / 50%
    "pin_bar_bear": (([100.0, 102.0, 99.7, 99.8],), 0, ([100.0, 100.8, 99.2, 99.8],), 0),
    "spinning_top": (([100.0, 101.0, 99.0, 100.4],), 0, ([100.0, 101.0, 99.0, 100.1],), 0),  # body 20% of the range / 5% (a doji)
    "dragonfly_doji": (([100.0, 100.1, 98.0, 100.05],), 0, ([100.0, 101.0, 98.5, 100.05],), 0),  # lower wick 95% / 60%
    "gravestone_doji": (([100.0, 102.0, 99.9, 99.95],), 0, ([100.0, 101.5, 99.0, 99.95],), 0),
}


def test_every_candlestick_pattern_has_a_textbook_case():
    assert set(TEXTBOOK) == set(PATTERNS)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_candlestick_pattern_on_textbook_bars(pattern):
    rows, trend, miss, miss_trend = TEXTBOOK[pattern]
    assert _at_last(pattern, rows, trend) == 1.0, f"{pattern}: not seen in its textbook bars"
    assert _at_last(pattern, miss, miss_trend) == 0.0, f"{pattern}: seen in a near miss"


# --- the longer charts made from 1-minute bars ------------------------------------------------------------------------------------


@pytest.mark.parametrize("minutes", [3, 5, 10, 15, 30, 60, 375])
def test_longer_charts_from_one_minute_bars(minutes):
    """Grouped again by hand: bars from 09:15 in steps of `minutes` (375 = the whole day); each 1-minute bar reads the
    last longer bar that had closed by its own close. (On 16 Dec this grouping matched Upstox's own 5-, 15-, 30- and
    60-minute candles, OHLC and volume, on 13 instruments over 6 days: 9,594 candles, no difference.)"""
    one = frame(BARS1, 1)
    hf, idx = one.higher(minutes)
    t, o, h, l, c, v = cols(one)
    groups: dict = {}
    for i in range(len(t)):
        day, m = R.ist_day(t[i]), R.ist_minute(t[i])
        k = (day, 0 if minutes >= 375 else (m - R.OPEN) // minutes)
        groups.setdefault(k, []).append(i)
    keys = sorted(groups)
    want = []
    for day, k in keys:
        g = groups[(day, k)]
        start = R.OPEN + (0 if minutes >= 375 else k * minutes)
        ts = int(pd.Timestamp(f"{day} 00:00", tz="Asia/Kolkata").timestamp()) + start * 60
        want.append([ts, o[g[0]], max(h[i] for i in g), min(l[i] for i in g), c[g[-1]], sum(v[i] for i in g)])
    got = np.column_stack([hf.t, hf.open, hf.high, hf.low, hf.close, hf.volume])
    assert np.allclose(got, np.asarray(want, float))
    for i in range(len(t)):
        day, m = R.ist_day(t[i]), R.ist_minute(t[i])
        done = [j for j, (d, k) in enumerate(keys) if (d, k) <= (day, 99999)
                and (d < day or min(R.OPEN + (0 if minutes >= 375 else k * minutes) + minutes, R.CLOSE) <= m + 1)]
        assert idx[i] == (done[-1] if done else -1), (minutes, i)


# --- the fixes found on the way ----------------------------------------------------------------------------------------------------


def test_exponential_averages_start_from_their_simple_average():
    """The first EMA (RSI, ATR) value is the simple average of the first N; started from the first bar instead, RSI's
    first values were up to 38 points off TA-Lib's on real bars."""
    x = np.array([10.0, 11, 12, 13, 14, 15, 16])
    f = Frame([[i * 60, v, v, v, v, 1.0] for i, v in enumerate(x)], 1)
    e = f.get("ema", {"period": 3})
    assert np.isnan(e[:2]).all() and e[2] == pytest.approx(11.0) and e[3] == pytest.approx(0.5 * 13 + 0.5 * 11)


def test_mfi_unchanged_typical_price_is_no_flow():
    """RELIANCE, 5-minute bars: (H+L+C)/3 the same on two bars, but 2e-13 lower in floating point. That bar's whole
    money flow went to the sellers: MFI 32.7 against TA-Lib's 33.8."""
    a = (1242.4 + 1240.3 + 1240.8) / 3
    b = (1241.6 + 1240.8 + 1241.1) / 3
    assert b - a < 0  # the rounding the fix is about
    rows = [[i * 300, 1240.0 + i, 1241.0 + i, 1239.0 + i, 1240.5 + i, 1000.0] for i in range(15)]
    rows += [[15 * 300, 1241.0, 1242.4, 1240.3, 1240.8, 5000.0], [16 * 300, 1241.0, 1241.6, 1240.8, 1241.1, 9000.0]]
    f = Frame(rows, 5)
    tp = (f.high + f.low + f.close) / 3
    pos = sum(tp[k] * f.volume[k] for k in range(3, 17) if tp[k] > tp[k - 1] + 1e-9)
    neg = sum(tp[k] * f.volume[k] for k in range(3, 17) if tp[k] < tp[k - 1] - 1e-9)
    assert f.get("mfi")[-1] == pytest.approx(100 * pos / (pos + neg))


def test_parabolic_sar_turns_from_beyond_the_turning_bar():
    """A bar that makes a new high and then falls through the SAR: the new (falling) SAR starts at least at that bar's
    high, as Wilder, TA-Lib and TradingView have it; it used to start at the old extreme, below the bar's high."""
    rows = [[i * 300, 100 + i, 100.5 + i, 99.5 + i, 100.3 + i, 1.0] for i in range(12)]
    rows.append([12 * 300, 111.5, 114.0, 105.0, 105.5, 1.0])  # new high 114, then through the SAR
    f = Frame(rows, 5)
    sar, d = f.get("psar", None, "value"), f.get("psar", None, "direction")
    assert d[-2] == 1 and d[-1] == -1
    assert sar[-1] == pytest.approx(114.0)


def test_volume_ratios_are_unknown_when_the_past_traded_nothing():
    """In Upstox's past 1-minute bars from about August to 4 December 2026, 15:15-15:29 held no trades but one closing
    print (a closing auction). RVOL at that time of day was infinite on the first normal days after."""
    rows = []
    for d in range(4):
        t0 = int(pd.Timestamp(f"2026-12-0{d + 1} 15:15", tz="Asia/Kolkata").timestamp())
        rows += [[t0 + 60 * k, 100.0, 100.0, 100.0, 100.0, 0.0 if d < 3 else 500.0] for k in range(5)]
    f = Frame(rows, 1)
    r = f.get("rvol_tod", {"days": 3})
    assert not np.isinf(r).any() and np.isnan(r[-5:]).all()
    assert not np.isinf(f.get("rvol", {"period": 3})).any() and not np.isinf(f.get("volume_z", {"period": 3})).any()


def test_indicators_say_how_many_bars_they_need():
    """Wilder's smoothing settles slowly: RSI 14 read from 3x its length was up to 6.6 points off on real bars (ADX 32);
    at 10x under 0.07. A strategy fetches (and a backtest warms up on) what its indicators need."""
    sd = lambda op: strategies.parse({"name": "t", "timeframe": "5m", "direction": "long", "long_entry": {"all": [{"left": op, "op": "gt", "right": 0}]}})  # noqa: E731
    assert sd({"ind": "rsi", "params": {"period": 14}}).bars_needed() == 140
    assert sd({"ind": "ema", "params": {"period": 200}}).bars_needed() == 600
    assert sd({"ind": "psar"}).bars_needed() == 200
    assert sd({"ind": "ma_dist", "params": {"period": 5}}).bars_needed() == 140  # its ATR 14
    assert sd({"ind": "adx", "params": {"period": 14}, "tf": "15m"}).bars_needed() == 420
    # Phase 6: lengths in sessions, in this chart's bars (75 five-minute bars a session).
    assert sd({"ind": "rvol_tod", "params": {"days": 10}}).bars_needed() == 750
    assert sd({"ind": "pivots", "out": "s1"}).bars_needed() == 75
    assert sd({"ind": "day", "out": "change_pct"}).bars_needed() == 75
    m15 = strategies.parse({"name": "t", "timeframe": "15m", "direction": "long",
                            "long_entry": {"all": [{"left": {"ind": "rvol_tod", "params": {"days": 4}}, "op": "gt", "right": 1}]}})
    assert m15.bars_needed() == 4 * 25
    from app.trading.engine import keep_bars

    # Live keeps at least the review's minimum history of its chart (22 Dec 2026: 20 sessions of 5-minute bars), more than
    # its own 10 sessions of RVOL (600 bars held 8).
    assert keep_bars(strategies.builtin("opening-range-breakout")) == 20 * 75


def test_a_backtest_warms_up_before_its_own_days():
    """The bars start warm_up_days earlier; trades and sessions count only from the test's first day."""
    sd = strategies.parse({"name": "t", "timeframe": "5m", "direction": "long",
                           "long_entry": {"all": [{"left": {"ind": "rsi", "params": {"period": 14}}, "op": "gt", "right": 0}]},
                           "stop": {"type": "pct", "value": 0.5}, "target": {"type": "rr", "value": 2}})
    warm = lab.warm_up_days(sd)
    assert warm > 0
    bars = R.nse_bars(seed=3, sessions=20)

    class Market:
        def __init__(self) -> None:
            self.asked: list = []

        async def intraday_bars(self, sym, tf, days):
            self.asked.append(days)
            from types import SimpleNamespace
            return SimpleNamespace(exchange="NSE", key=sym), bars

        async def key_bars(self, key, tf, days, name=""):
            return bars

        async def index_future(self, u):
            return None

        async def candles(self, sym):
            return fakes.make_candles(sym, 60)

    import asyncio

    m = Market()
    frames, mk, lots, problems = asyncio.run(lab.frames_for(m, sd, ["AAA"], 10))
    assert set(m.asked) == {10 + warm}
    last = int(frames["AAA.NS"].day[-1])
    assert mk["start_ts"] == (last - 10) * 86400 - IST_OFFSET
    res = lab.run_on(sd, frames, mk, lots)
    assert res["_trades"] and min(t["entry_time"] for t in res["_trades"]) >= mk["start_ts"]
    assert bt.sessions_of(frames, mk["start_ts"])[0] >= last - 10
    whole = lab.run_on(sd, frames, {**mk, "start_ts": 0}, lots)
    assert len(whole["_trades"]) > len(res["_trades"])  # the warm-up days were not traded


def test_a_swing_backtest_warms_up_too():
    """A swing test's EMA 200 once started on the test's first day (live it reads years of daily bars): the daily bars
    now start warm_up_days earlier, as far as the history goes, and only the test's own days trade and count."""
    from datetime import date

    from app.trading.swing import daily_bars

    sd = strategies.parse({"name": "t", "timeframe": "1d", "holding": "swing", "max_hold_days": 20, "direction": "long",
                           "long_entry": {"all": [{"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 200}}}]},
                           "stop": {"type": "pct", "value": 3}, "target": {"type": "rr", "value": 2}})
    assert sd.bars_needed() == 0 and sd.settle_bars() == 600  # the live trader's fetch is unchanged
    warm = lab.warm_up_days(sd)
    assert warm == -(-600 * 365 // 245) + 7

    class Market:
        async def candles(self, sym):
            return fakes.make_candles(sym, 1600, end=date.today())

    import asyncio

    frames, mk, lots, problems = asyncio.run(lab.frames_for(Market(), sd, ["AAA", "BBB"], 500))
    assert not problems and mk["warm_up_days"] == warm and mk["regime"] is not None
    f = frames["AAA.NS"]
    start = mk["start_ts"]
    first = int(np.searchsorted(f.t, start))
    assert first >= 600  # 600 daily bars before the test's first day
    whole = Frame(daily_bars(fakes.make_candles("AAA.NS", 1600, end=date.today())), strategies.DAY_MINUTES, "AAA.NS")
    at = int(np.searchsorted(whole.t, f.t[first]))
    ema, settled = f.get("ema", {"period": 200})[first], whole.get("ema", {"period": 200})[at]
    assert abs(ema - settled) / settled < 1e-3  # settled as live, where the history goes back years
    res = lab.run_on(sd, frames, mk, lots)
    assert res["_trades"] and min(t["entry_time"] for t in res["_trades"]) >= start
    assert min(bt.sessions_of(frames, start)) * 86400 - IST_OFFSET >= start - 86400
    short = asyncio.run(lab.frames_for(Market(), sd, ["AAA"], 1400))[0]["AAA.NS"]
    assert short.n == 1600  # the warm-up goes back as far as the history does


def test_the_research_analysis_reads_as_the_trading_engine():
    """The dashboard's daily analysis (RSI, MACD, ATR, Bollinger) gives the trading engine's (and TA-Lib's) numbers."""
    f = frame(BARS5, 5)
    c, h, l = pd.Series(f.close), pd.Series(f.high), pd.Series(f.low)
    same(analysis.rsi(c).to_numpy(), np.where(np.isfinite(f.get("rsi")), f.get("rsi"), np.nan), "rsi")
    same(analysis.macd(c)["hist"].to_numpy(), f.get("macd", None, "hist"), "macd")
    same(analysis.atr(h, l, c).to_numpy(), f.get("atr"), "atr")
    out = analysis.analyze(f.close, f.high, f.low, f.volume)
    assert out["bollinger"]["upper"] == pytest.approx(round(float(f.get("bbands", None, "upper")[-1]), 2), abs=0.011)
    short = analysis.analyze(f.close[:30], f.high[:30], f.low[:30], f.volume[:30])
    assert short["macd"] is None and not any("MACD" in r for r in short["reasons"])


def test_reference_checks_are_quick():
    t0 = time.perf_counter()
    f = frame(BARS5, 5)
    for ind in REGISTRY:
        f.get(ind)
    assert time.perf_counter() - t0 < 5
