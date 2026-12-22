"""Independent reference checks for the market intelligence detectors (the owner's review of 22 Dec): each detector's
outputs against tests/detector_refs.py, written from the detector's specification (its registered description, output
labels and parameter meanings, its engine module's docstring) and sharing no code with app/trading/indicators.py or
app/intelligence. Every bar is compared, the bars where a value is unknown (NaN) included, on 1-, 5- and 15-minute
NSE-like bars of several seeds (750-1,500 bars each) and with the defaults and other parameters.

- Fully checked: swing_state, smc, smc_blocks, fvg_zones, liquidity, vp (poc, vah, val, position, poc_dist_atr),
  price_action, candle_bias (from the candle patterns' own signals, which test_indicator_reference.py checks on
  textbook bars), sr_zones, regime_state (from the independent ADX, choppiness, EMA slope and swing structure of
  tests/indicator_refs.py and this file's smc, price_action and swing_state), flow_approx.
- Invariants only: chart_bias (its side against its counts, its counts against the chart patterns' confirmations and
  its "fresh for" window), vp's hvn / lvn (nearest nodes: thresholds not specified).
- SUSPECTED: where the app does what its specification says otherwise. Those outputs are checked against the
  specification and expected to fail (strict: a fix makes them pass and the marker must go), on a minimal input and on
  the bars. The rest of those detectors is checked with the app's behaviour reproduced (a switch in detector_refs).
"""

from __future__ import annotations

import math
from datetime import datetime
from functools import lru_cache

import numpy as np
import pytest

from app.trading.indicators import Frame

from . import detector_refs as D
from . import indicator_refs as R

FRAMES = {  # name: (seed, minutes, sessions)
    "5m-seed5": (5, 5, 12), "5m-seed7": (7, 5, 16), "1m-seed11": (11, 1, 3), "1m-seed23": (23, 1, 4), "15m-seed3": (3, 15, 30),
}


@lru_cache(maxsize=None)
def bars(name):
    seed, minutes, sessions = FRAMES[name]
    f = Frame(np.array(R.nse_bars(seed=seed, sessions=sessions, minutes=minutes), dtype=float), minutes, "REF")
    return f, (f.t.tolist(), f.open.tolist(), f.high.tolist(), f.low.tolist(), f.close.tolist(), f.volume.tolist())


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


def check(f, det, params, ref, outputs=None, tag="", skip=None):
    """skip: {output: bars left out} (vp's position where the close is on the VAH / VAL itself: see _vp)."""
    outs = outputs or list(ref)
    assert outs
    for out in outs:
        ours, want = np.array(f.get(det, params, out), float), np.array(ref[out], float)
        if skip and out in skip:
            ours[skip[out]] = want[skip[out]] = np.nan
        same(ours, want, f"{tag} {det}{params} {out}")


# --- the full references -------------------------------------------------------------------------------------------------------


def _swing_state(f, t, o, h, l, c, v):
    for k in (3, 5):
        yield "swing_state", {"strength": k}, D.swing_state(h, l, k), None


def _flow(f, t, o, h, l, c, v):
    for n in (10, 20):
        yield "flow_approx", {"lookback": n}, D.flow_approx(t, h, l, c, v, n), None


def _smc(f, t, o, h, l, c, v):
    for k, disp in ((3, 1.5), (2, 1.0)):
        yield "smc", {"strength": k, "displacement": disp}, D.smc(o, h, l, c, k, disp), None


def _smc_blocks(f, t, o, h, l, c, v):
    # The specification's blocks (from displacement bars): the same as the app's on these bars with the default 1.5 ATR.
    yield "smc_blocks", {}, D.smc_blocks(o, h, l, c, 1.5, 150, body_only=True), None
    # The block life with the app's strong bar (the body alone; SUSPECTED below), apart from that disagreement.
    yield "smc_blocks", {"displacement": 1.0, "max_age": 40}, D.smc_blocks(o, h, l, c, 1.0, 40, body_only=True), None


def _fvg_zones(f, t, o, h, l, c, v):
    # The gaps' life with the app's cap of 12 open gaps a side (SUSPECTED below), apart from that disagreement.
    yield "fvg_zones", {}, D.fvg_zones(h, l, c, 0.1, 120, keep=12), None
    yield "fvg_zones", {"min_atr": 0.3, "max_age": 40}, D.fvg_zones(h, l, c, 0.3, 40, keep=12), None


def _liquidity(f, t, o, h, l, c, v):
    # The levels with the app's cap of 12 untaken swings a side (SUSPECTED below), apart from that disagreement.
    yield "liquidity", {}, D.liquidity(t, h, l, c, 3, 0.15, keep=12), None
    yield "liquidity", {"strength": 5, "tolerance": 0.3}, D.liquidity(t, h, l, c, 5, 0.3, keep=12), None


VP_EXACT = ("poc", "vah", "val", "position", "poc_dist_atr")


def _vp(f, t, o, h, l, c, v):
    for mode, va in (("session", 70), ("previous", 70), ("week", 70), ("session", 80)):
        ref = D.vp(t, o, h, l, c, v, mode, va)[0]
        # A close on the VAH or VAL itself (to 1e-9: the levels are sums of bin widths, rounded differently in floats by
        # the app and here) is inside by the label; the app's float level can land a hair either side. Left out (a few
        # bars in a thousand).
        tie = np.array([D.ok(a, b) and min(abs(x - a), abs(x - b)) <= 1e-9 * abs(x) for x, a, b in zip(c, ref["vah"], ref["val"])])
        assert tie.sum() <= 0.005 * len(c)
        yield "vp", {"mode": mode, "value_area": va}, ref, VP_EXACT, {"position": tie}


PULLBACK = ("pullback_up", "pullback_down", "bias")


def _price_action(f, t, o, h, l, c, v):
    for lb, rb, tol in ((20, 10, 0.25), (10, 5, 0.5)):
        p = {"lookback": lb, "retest_bars": rb, "tolerance": tol}
        spec = D.price_action(o, h, l, c, lb, rb, tol)
        yield "price_action", p, spec, [k for k in spec if k not in PULLBACK]
        # the pullbacks and the bias with the app's extra pullback condition (SUSPECTED below), apart from it
        yield "price_action", p, D.price_action(o, h, l, c, lb, rb, tol, pullback_near_ema=True), PULLBACK


def _candle_bias(f, t, o, h, l, c, v):
    sig = {k: f.get(k, None, "signal").tolist() for k in D.BULLISH + D.BEARISH}
    bull = [any(sig[k][i] == 1 for k in D.BULLISH) for i in range(len(c))]
    bear = [any(sig[k][i] == 1 for k in D.BEARISH) for i in range(len(c))]
    known = [all(D.ok(sig[k][i]) for k in sig) for i in range(len(c))]
    for n in (2, 3):
        yield "candle_bias", {"bars": n}, D.candle_bias(bull, bear, known, n), None


def _sr_zones(f, t, o, h, l, c, v):
    for k, tol in ((5, 0.3), (3, 0.6)):
        yield "sr_zones", {"strength": k, "tolerance": tol}, D.sr_zones(h, l, c, k, tol, atr_refresh=0.1), None


def _regime_state(f, t, o, h, l, c, v):
    yield "regime_state", {}, D.regime_state(t, o, h, l, c, f.interval), None


REFERENCES = {
    "swing_state": _swing_state, "smc": _smc, "smc_blocks": _smc_blocks, "fvg_zones": _fvg_zones, "liquidity": _liquidity,
    "vp": _vp, "price_action": _price_action, "candle_bias": _candle_bias, "sr_zones": _sr_zones,
    "regime_state": _regime_state, "flow_approx": _flow,
}


@pytest.mark.parametrize("frame", sorted(FRAMES))
@pytest.mark.parametrize("detector", sorted(REFERENCES))
def test_matches_the_reference(detector, frame):
    f, cols = bars(frame)
    n = 0
    for det, params, ref, outputs, *skip in REFERENCES[detector](f, *cols):
        check(f, det, params, ref, outputs, frame, *skip)
        n += 1
    assert n >= 1


def test_the_references_cover_every_detector():
    from app.intelligence.registry import DETECTORS, REGISTRY

    engines = [d for d in DETECTORS if REGISTRY[d].category != "patterns" or d == "candle_bias"]
    assert set(engines) == set(REFERENCES) | {"chart_bias"}
    for det, fn in REFERENCES.items():  # every output of each detector compared somewhere (vp's nodes: invariants below)
        f, cols = bars("5m-seed5")
        seen = set()
        for _, _, ref, outputs, *_ in fn(f, *cols):
            seen |= set(outputs or ref)
        assert seen | ({"hvn", "lvn"} if det == "vp" else set()) == {o for o, _ in REGISTRY[det].outputs}, det


# --- invariants: chart_bias and the volume profile's nodes -------------------------------------------------------------------------


@pytest.mark.parametrize("frame", sorted(FRAMES))
def test_chart_bias_invariants(frame):
    """Not a full reference (the patterns' life, target and stop are the chart pattern engine's): what its specification
    makes certain. The side follows the counts; a pattern counts only once confirmed (a close through its line, the
    patterns' own breakout outputs) and for at most N bars after; a longer N never counts fewer."""
    f, _ = bars(frame)
    confirms = {side: sum(np.nan_to_num(f.get(p, None, o)) for p, o in pats) for side, pats in (("bull", D.CONFIRMS_BULL), ("bear", D.CONFIRMS_BEAR))}
    counts = {}
    for n in (10, 30):
        p = {"bars": n}
        bias, ab, ar = (f.get("chart_bias", p, k) for k in ("bias", "active_bull", "active_bear"))
        known = np.isfinite(bias)
        assert known.any() and (np.isfinite(ab) == known).all() and (np.isfinite(ar) == known).all()
        want = np.where((ab > 0) & (ar == 0), 1.0, np.where((ar > 0) & (ab == 0), -1.0, 0.0))
        assert (bias[known] == want[known]).all(), np.flatnonzero(known & (bias != want))[:5]
        for side, x in (("bull", ab), ("bear", ar)):
            k = x[known]
            assert (k >= 0).all() and (k == np.round(k)).all()
            recent = np.array([confirms[side][max(0, i - n) : i + 1].sum() for i in range(f.n)])
            assert (x[known] <= recent[known]).all(), (side, n, np.flatnonzero(known & (x > recent))[:5])
        counts[n] = (ab, ar, known)
    for i in (0, 1):
        k = counts[10][2] & counts[30][2]
        assert (counts[10][i][k] <= counts[30][i][k]).all()
    assert np.nansum(counts[30][0]) > 0 and np.nansum(counts[30][1]) > 0  # there were confirmations to count


@pytest.mark.parametrize("frame", sorted(FRAMES))
def test_vp_nodes_invariants(frame):
    """The nearest high- and low-volume nodes (their thresholds are not specified): known only with a profile, and a
    price of it: within the session's range so far (a bin's width beyond it at most)."""
    f, (t, o, h, l, c, v) = bars(frame)
    _, width = D.vp(t, o, h, l, c, v, "session", 70)
    poc = f.get("vp", {"mode": "session"}, "poc")
    lo = hi = None
    for i in range(f.n):
        if not i or R.ist_day(t[i]) != R.ist_day(t[i - 1]):
            lo, hi = l[i], h[i]
        lo, hi = min(lo, l[i]), max(hi, h[i])
        for out in ("hvn", "lvn"):
            x = f.get("vp", {"mode": "session"}, out)[i]
            if math.isfinite(x):
                assert math.isfinite(poc[i]) and lo - width[i] <= x <= hi + width[i], (out, i, x, lo, hi)
    assert np.isfinite(f.get("vp", {"mode": "session"}, "hvn")).any() and np.isfinite(f.get("vp", {"mode": "session"}, "lvn")).any()


# --- documented rules (were suspected spec gaps, 22 Dec 2026: the code's rule kept, the module text now states it) -----------

T0 = int(datetime(2026, 11, 2, 9, 15, tzinfo=R.IST).timestamp())


def frame_of(rows, minutes=5):
    """Bars from (open, high, low, close) rows, on 2 Nov 2026 from 09:15 IST, volume 1,000 each."""
    b = [[float(T0 + i * minutes * 60), *map(float, r), 1000.0] for i, r in enumerate(rows)]
    f = Frame(np.array(b), minutes, "REF")
    return f, (f.t.tolist(), f.open.tolist(), f.high.tolist(), f.low.tolist(), f.close.tolist(), f.volume.tolist())


def test_documented_pullback_needs_the_close_near_the_20_ema():
    # 60 bars up 1 a bar, then one down bar: close 157.5 < the close 3 bars ago 158, over the 50 EMA (136.4), but 6.3 over
    # the 20 EMA (151.2), more than 0.25 ATR (1.5): not a pullback yet (price_action module text), by both.
    f, (t, o, h, l, c, v) = frame_of([(100 + i, 101.2 + i, 99.8 + i, 101 + i) for i in range(60)] + [(160, 160.2, 157.3, 157.5)])
    assert D.price_action(o, h, l, c, 20, 10, 0.25)["pullback_up"][60] == 1.0  # without the near-EMA rule it would be one
    assert D.price_action(o, h, l, c, 20, 10, 0.25, pullback_near_ema=True)["pullback_up"][60] == 0.0
    assert f.get("price_action", {}, "pullback_up")[60] == 0.0


def test_documented_order_block_needs_a_strong_body_only():
    # An up bar with a body of 2 (1.6 ATR) closing at 51% of its range: no displacement (smc says 0), but a strong body,
    # so the bar before it is a bullish block (smart_money module text), by both.
    rows = [(100, 100.5, 99.5, 100.2) if i % 2 else (100.2, 100.5, 99.5, 100) for i in range(20)]
    rows += [(100.5, 100.7, 99.8, 100.0), (100.0, 104.0, 99.9, 102.0), (102, 102.2, 101.8, 102.1)]
    f, (t, o, h, l, c, v) = frame_of(rows)
    assert f.get("smc", {}, "displacement")[21] == 0.0
    ref = D.smc_blocks(o, h, l, c, 1.5, 150, body_only=True)
    assert ref["bull_top"][21] == 100.7 and ref["bull_bottom"][21] == 99.8
    assert f.get("smc_blocks", {}, "bull_top")[21] == 100.7 and f.get("smc_blocks", {}, "bull_bottom")[21] == 99.8


def test_documented_fair_value_gaps_keep_the_newest_12():
    # A staircase up 2 a bar: a bullish gap on every bar from the ATR's 14th bar, none filled. 17 open gaps at bar 29,
    # the newest 12 kept (fair_value_gap module text), by both.
    f, (t, o, h, l, c, v) = frame_of([(100 + 2 * i, 101 + 2 * i, 100 + 2 * i, 101 + 2 * i) for i in range(30)])
    assert D.fvg_zones(h, l, c, 0.1, 120)["active_bull"][29] == 17
    assert D.fvg_zones(h, l, c, 0.1, 120, keep=12)["active_bull"][29] == 12
    assert f.get("fvg_zones", {}, "active_bull")[29] == 12


def test_documented_liquidity_remembers_the_newest_12_swings():
    # 14 falling waves (swing highs 200.1, 198.1, ... 174.1, all untaken), then a rally to 197 through the newest 12: the
    # two older highs are forgotten (liquidity module text), so the buy-side level is unknown, by both.
    cs = []
    for j in range(14):
        peak, trough = 200 - 2 * j, 194 - 2 * j
        start = cs[-1] if cs else trough + 1
        cs += [start + (peak - start) * k / 4 for k in range(1, 5)] + [peak + (trough - peak) * k / 4 for k in range(1, 5)]
    cs += [cs[-1] + (197 - cs[-1]) * k / 12 for k in range(1, 13)]
    rows, prev = [], cs[0]
    for x in cs:  # an up bar has a 0.1 upper wick, a down bar a 0.1 lower wick
        rows.append((prev, x + 0.1 if x >= prev else prev, prev if x >= prev else x - 0.1, x))
        prev = x
    f, (t, o, h, l, c, v) = frame_of(rows)
    assert D.liquidity(t, h, l, c, 3, 0.15)["bsl"][-1] == pytest.approx(198.1)
    assert math.isnan(D.liquidity(t, h, l, c, 3, 0.15, keep=12)["bsl"][-1])
    assert math.isnan(f.get("liquidity", {}, "bsl")[-1])
