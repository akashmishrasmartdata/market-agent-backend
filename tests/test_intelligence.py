"""The market intelligence layer (app/intelligence): no look-ahead and no repainting in every detector, finished bars
only on longer charts, unknown never read as neutral, mandatory engines failing closed, the same verdict in a backtest
and live, the snapshot's cache keyed by the data itself, ambiguous events left unpicked, the chart pattern life with
its ATR frozen, support / resistance judged against the trade's own levels, and option contracts failing closed."""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.intelligence import chart_patterns, library, options_intelligence as oi, registry, snapshot
from app.intelligence.base import AMBIGUOUS, CONFIRMATION, CONTEXT, MANDATORY, RESEARCH_ONLY
from app.trading import strategy as strategies
from app.trading.indicators import IST_OFFSET, REGISTRY, Frame


def bars(days: int = 20, tf: int = 5, seed: int = 1, start_px: float = 1000.0, vol: float = 0.004, volume: bool = True):
    """Synthetic session bars (09:15-15:30 IST, weekends skipped)."""
    rng = np.random.default_rng(seed)
    out, px = [], start_px
    d0 = 20000
    for d in range(days):
        day = d0 + d + (d // 5) * 2
        for m in range(0, 375, tf):
            t = day * 86400 + (555 + m) * 60 - IST_OFFSET
            o = px
            c = o * (1 + rng.normal(0, vol))
            h = max(o, c) * (1 + abs(rng.normal(0, vol / 2)))
            lo = min(o, c) * (1 - abs(rng.normal(0, vol / 2)))
            out.append([t, o, h, lo, c, float(rng.integers(1000, 50000)) if volume else 0.0])
            px = c
    return out


def same(a: float, b: float) -> bool:
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) <= 1e-6 * max(1.0, abs(a))


def inject(f: Frame, ind: str, params: dict, **outs) -> None:
    """Set an indicator's values on a frame by hand (the rest of its outputs zero), to test a reader on exact inputs."""
    spec = REGISTRY[ind]
    p = spec.resolve(params or {})
    full = {name: np.zeros(f.n) for name, _ in spec.outputs}
    full.update({k: np.asarray(v, float) for k, v in outs.items()})
    f._cache[(ind, tuple(sorted(p.items())))] = full


B5 = bars()


# --- no look-ahead / no repainting --------------------------------------------------------------------------------------


@pytest.mark.parametrize("det", registry.DETECTORS)
def test_detector_is_causal_and_never_repaints(det):
    """A detector's value at bar i is the same whether the bars after i exist or not: computed on the bars up to i
    (live, at i's close) and on the whole history (a backtest, later), at many points across sessions."""
    full = Frame(B5, 5, "X")
    spec = REGISTRY[det]
    outs = [o for o, _ in spec.outputs]
    res = {o: full.get(det, None, o) for o in outs}
    cuts = (20, 75, 140, 141, 300, 524, 777, 1100, 1301, full.n - 1)
    bad = []
    for cut in cuts:
        g = Frame(B5[: cut + 1], 5, "X")
        for o in outs:
            a, b = res[o][cut], g.get(det, None, o)[cut]
            if not same(a, b):
                bad.append((o, cut, a, b))
    assert not bad, f"{det} changes with later bars: {bad[:5]}"


def test_chart_pattern_life_is_causal():
    full = Frame(B5, 5, "X")
    for name in chart_patterns.CONFIRMS:
        tr = chart_patterns.track(full, name)
        for cut in (300, 777, full.n - 1):
            g = Frame(B5[: cut + 1], 5, "X")
            tg = chart_patterns.track(g, name)
            for k in ("status", "bar", "line", "target", "stop"):
                assert same(tr[k][cut], tg[k][cut]), (name, k, cut)


def test_snapshot_features_are_causal():
    """The snapshot's numbers at a bar, from the 1-minute bars up to it, equal those read later on the full history."""
    b1 = bars(days=8, tf=1, seed=3)
    full = Frame(b1, 1, "X")
    f5_full, idx = full.higher(5)
    for cut in (1500, 2222, full.n - 1):
        part = Frame(b1[: cut + 1], 1, "X")
        g, gi = part.higher(5)
        j = int(gi[-1])
        assert j == int(idx[cut])
        a = registry.features(f5_full, j)
        b = registry.features(g, j)
        assert a.keys() == b.keys()
        for k in a:
            assert (a[k] is None and b[k] is None) or same(a[k], b[k]), (k, cut, a[k], b[k])


# --- longer charts: finished bars only ---------------------------------------------------------------------------------


def test_longer_chart_reads_only_its_finished_bars():
    """Every 1-minute bar inside an unfinished 15-minute bar sees the same 15-minute values; the next value appears only
    once that 15-minute bar has closed."""
    b1 = bars(days=6, tf=1, seed=5)
    day_start = 4 * 375  # the fifth session's first 1-minute bar (09:15)
    seen = []
    for k in range(day_start + 15, day_start + 30):  # 09:30 .. 09:44: the 09:30 bar is forming
        snap = snapshot.build(Frame(b1[: k + 1], 1, "X"), "X", tf="15m", tfs=("15m",), use_cache=False)
        seen.append((snap["timestamp"], snap["market_structure"]["15m"], snap["market_regime"],
                     tuple((x["feature"], x["value"]) for x in snap["features"])))
    assert all(s == seen[0] for s in seen[:-1]), "a forming 15-minute bar changed the 15-minute values"
    assert seen[-1][0] != seen[0][0], "the closed 09:30 bar should be read once its last minute is in"


def test_intelligence_tf_rule_uses_finished_higher_bars_only():
    b1 = bars(days=6, tf=1, seed=7)
    sd = strategies.StrategyDef(**{**strategies.BUILTINS["ema-crossover"], "id": "t-mtf", "timeframe": "5m",
                                  "intelligence": {"market_structure": MANDATORY}, "intelligence_tf": "15m"})
    b5 = Frame(b1, 1, "X").higher(5)[0]
    bars5 = np.column_stack([b5.t, b5.open, b5.high, b5.low, b5.close, b5.volume]).tolist()
    full = Frame(bars5, 5, "X")
    sig = sd.signals(full)
    for cut in (200, 333, full.n - 2):
        part = Frame(bars5[: cut + 1], 5, "X")
        ps = sd.signals(part)
        for side in sig:
            assert sig[side][cut] == ps[side][cut], (side, cut)


# --- unknown is not neutral -------------------------------------------------------------------------------------------


def test_warming_up_is_unknown_not_zero():
    f = Frame(B5[:40], 5, "X")
    vals, st = registry.features(f, f.n - 1, with_status=True)
    for mid in ("smart_money_concepts", "fair_value_gap", "liquidity", "price_action", "chart_patterns", "support_resistance", "market_regime"):
        assert st[mid]["status"] == registry.WARMING_UP, mid
    owned = {k: v for k, v in vals.items() if snapshot.owner(k) == "market_regime"}
    assert owned and all(v is None for v in owned.values())


def test_no_volume_engines_report_unavailable():
    f = Frame(bars(days=3, volume=False), 5, "X")
    vals, st = registry.features(f, f.n - 1, with_status=True)
    for mid in ("volume_profile", "order_flow"):
        assert st[mid]["status"] == registry.NO_DATA
        assert all(v is None for k, v in vals.items() if snapshot.owner(k) == mid)


def test_modules_empty_means_none_and_none_means_all():
    f = Frame(B5, 5, "X")
    assert registry.features(f, f.n - 1, modules=[]) == {}
    every = registry.features(f, f.n - 1)
    assert {snapshot.owner(k) for k in every} == set(registry.PER_BAR)
    one = registry.features(f, f.n - 1, modules=["market_structure"])
    assert one and {snapshot.owner(k) for k in one} == {"market_structure"}


def test_features_keep_full_precision():
    f = Frame(B5, 5, "X")
    vals = registry.features(f, f.n - 1)
    room = vals["mi_sr_room_up_atr"]
    raw = float(f.get("sr_zones", {"strength": 5, "tolerance": 0.3}, "room_up_atr")[f.n - 1])
    assert room == raw


def test_an_engine_error_is_reported_and_logged(monkeypatch, caplog):
    f = Frame(B5, 5, "X")
    m = registry.MODULES["market_structure"]

    def boom(f, i):
        raise RuntimeError("bad input")

    monkeypatch.setattr(m, "features", boom)
    registry._logged.clear()
    with caplog.at_level("WARNING", logger="intelligence"):
        vals, st = registry.features(f, f.n - 1, with_status=True)
    assert st["market_structure"]["status"] == registry.ERROR
    assert not any(snapshot.owner(k) == "market_structure" for k in vals)
    assert any("engine=market_structure" in r.getMessage() for r in caplog.records)


# --- modes ------------------------------------------------------------------------------------------------------------


def test_modes_are_checked():
    assert registry.check_modes({"market_structure": "mandatory", "fair_value_gap": "research_only"}) == {"market_structure": MANDATORY}
    for bad in ({"order_flow": MANDATORY}, {"options_intelligence": MANDATORY}, {"no_such": CONTEXT}, {"liquidity": "sometimes"}):
        with pytest.raises(registry.IntelError):
            registry.check_modes(bad)
    with pytest.raises(ValueError):
        strategies.StrategyDef(**{**strategies.BUILTINS["ema-crossover"], "id": "t-bad", "intelligence": {"order_flow": MANDATORY}})


def test_research_preset_is_valid_and_has_nothing_mandatory():
    assert registry.check_modes(registry.RESEARCH_PRESET)
    assert MANDATORY not in registry.RESEARCH_PRESET.values()


def test_context_and_research_only_never_change_the_inputs():
    """Only confirmation engines' numbers reach the trade-outcome model; context gives words, research only nothing."""
    f = Frame(B5, 5, "X")
    base = strategies.BUILTINS["ema-crossover"]
    plain = registry.evaluate_signal(strategies.StrategyDef(**{**base, "id": "t-a"}), f, "long")
    assert plain["confirmation"] == {} and plain["context"] == [] and plain["failed"] == []
    sd = strategies.StrategyDef(**{**base, "id": "t-b", "intelligence": {"market_structure": CONTEXT, "liquidity": CONFIRMATION,
                                                                          "fair_value_gap": RESEARCH_ONLY}})
    r = registry.evaluate_signal(sd, f, "long")
    assert r["confirmation"] and {snapshot.owner(k) for k in r["confirmation"]} == {"liquidity"}
    assert r["context"] and r["context"][0].startswith("market structure")
    assert r["failed"] == []
    assert r["record"]["features"] == plain["record"]["features"]  # every engine recorded either way, for research


# --- mandatory: fail closed, the same in a backtest and live -----------------------------------------------------------


def _mandatory(**kw):
    return strategies.StrategyDef(**{**strategies.BUILTINS["ema-crossover"], "id": "t-m", **kw})


def test_mandatory_fails_closed_while_warming_up():
    sd = _mandatory(intelligence={"market_regime": MANDATORY})
    f = Frame(B5, 5, "X")
    sig = sd.signals(f)
    w = registry.MODULES["market_regime"].warmup
    for side in sig:
        assert not sig[side][: w - 1].any()
    short = Frame(B5[:120], 5, "X")
    failed = sd.mandatory_failed(short, "long", short.n - 1)
    assert failed and "unavailable" in failed[0] and "warming up" in failed[0]


def test_mandatory_cuts_signals_and_backtest_matches_live():
    """At every bar the rules alone fire, the backtest's signal (whole history) and the live verdict (the bars up to
    that bar, as decide() reads them) agree."""
    sd = _mandatory(intelligence={"market_structure": MANDATORY, "price_action": MANDATORY})
    f = Frame(B5, 5, "X")
    loose, strict = sd.signals(f, mandatory=False), sd.signals(f)
    for side in loose:
        assert strict[side].sum() <= loose[side].sum()
        idx = np.flatnonzero(loose[side])[:25]
        assert len(idx)
        for i in idx:
            part = Frame(B5[: i + 1], 5, "X")
            live_ok = not sd.mandatory_failed(part, side, part.n - 1)
            assert live_ok == bool(strict[side][i]), (side, i)
            ev = registry.evaluate_signal(sd, part, side)
            assert (not ev["failed"]) == bool(strict[side][i])


def test_support_resistance_judges_the_trades_own_levels():
    f = Frame(B5, 5, "X")
    p = {"strength": 5, "tolerance": 0.3}
    res, room = f.get("sr_zones", p, "resistance"), f.get("sr_zones", p, "room_up_atr")
    i = next(i for i in range(f.n - 1, 0, -1) if np.isfinite(res[i]) and room[i] < 99 and res[i] > f.close[i] * 1.0005)
    c, r = float(f.close[i]), float(res[i])
    m = registry.MODULES["support_resistance"]
    assert "before the target" in m.level_check(f, i, "long", c, c - 5, r + 5)
    assert m.level_check(f, i, "long", c, c - 5, (c + r) / 2) is None
    sd = _mandatory(intelligence={"support_resistance": MANDATORY})
    assert sd.level_block(f, i, "long", c, c - 5, r + 5)
    assert sd.level_block(f, i, "long", c, c - 5, (c + r) / 2) == []
    early = Frame(B5[:30], 5, "X")
    assert "not known" in m.level_check(early, early.n - 1, "long", c, c - 5, c + 5)


# --- ambiguity, precedence, overlap -------------------------------------------------------------------------------------


def _ohlc(rows):
    t0 = 20000 * 86400 + 555 * 60 - IST_OFFSET
    return [[t0 + k * 300, o, h, lo, c, 1000.0] for k, (o, h, lo, c) in enumerate(rows)]


def _sweep_rows(last):
    flat = (100, 100.5, 99.5, 100)
    rows = [flat] * 20 + [(100, 110, 99.5, 100)] + [flat] * 4 + [(100, 100.5, 90, 100)] + [flat] * 5 + [last]
    return rows


def test_two_sided_sweep_is_ambiguous_not_a_side():
    f = Frame(_ohlc(_sweep_rows((100, 111, 89, 100))), 5, "X")
    i = f.n - 1
    get = lambda o: f.get("liquidity", None, o)[i]  # noqa: E731
    assert get("ambiguous") == 1 and get("ssl_swept") == 0 and get("bsl_swept") == 0
    one = Frame(_ohlc(_sweep_rows((100, 100.5, 89, 100))), 5, "X")
    assert one.get("liquidity", None, "ssl_swept")[i] == 1 and one.get("liquidity", None, "ambiguous")[i] == 0


def test_conflicting_price_action_is_neutral():
    found = 0
    for seed in range(1, 6):
        b = bars(days=20, seed=seed, vol=0.006)
        f = Frame(b, 5, "X")
        p = {"lookback": 20, "retest_bars": 10, "tolerance": 0.25}
        g = lambda o: np.nan_to_num(f.get("price_action", p, o)) > 0  # noqa: E731
        from app.intelligence.price_action import BEAR_EVENTS, BULL_EVENTS
        bull = np.any([g(o) for o in BULL_EVENTS], axis=0)
        bear = np.any([g(o) for o in BEAR_EVENTS], axis=0)
        both = np.flatnonzero(bull & bear)
        bias = f.get("price_action", p, "bias")
        for i in both:
            assert bias[i] == 0, (seed, i)
        found += len(both)
    assert found, "no bar with conflicting events in the samples (pick other seeds)"


def test_same_bar_events_of_both_sides_read_as_ambiguous():
    from app.intelligence.base import latest, side_of

    f = Frame(B5[:200], 5, "X")
    up = np.zeros(f.n)
    dn = np.zeros(f.n)
    up[-3] = dn[-3] = 1
    inject(f, "hammer", {}, signal=up)
    inject(f, "shooting_star", {}, signal=dn)
    ev = {"BULL_HAMMER": ("hammer", {}, "signal"), "BEAR_STAR": ("shooting_star", {}, "signal")}
    assert latest(f, f.n - 1, 10, ev, side=side_of) == (AMBIGUOUS, 2)
    dn[-3], dn[-6] = 0, 1  # the bearish one earlier: the bullish one is the latest event
    inject(f, "shooting_star", {}, signal=dn)
    assert latest(f, f.n - 1, 10, ev, side=side_of) == ("BULL_HAMMER", 2)


def test_overlapping_candle_patterns_count_once():
    from app.intelligence.candlestick import BULLISH, _bars_with

    f = Frame(B5, 5, "X")
    hits = np.sum([np.nan_to_num(f.get(k, {}, "signal")) > 0 for k in BULLISH], axis=0)
    multi = np.flatnonzero(hits >= 2)
    assert len(multi), "no bar with two bullish patterns in the sample"
    one, _ = _bars_with(f, BULLISH)
    assert set(np.unique(one)) <= {0.0, 1.0}
    bull = f.get("candle_bias", {"bars": 1}, "bull")
    for i in multi[:20]:
        if np.isfinite(bull[i]):
            assert bull[i] == 1


def test_regime_precedence_choppy_before_trending():
    f = Frame(B5[:400], 5, "X")
    n = f.n
    ones, zeros = np.ones(n), np.zeros(n)
    inject(f, "swing_state", {"strength": 3}, state=ones)
    inject(f, "structure", {"strength": 3}, trend=ones)
    inject(f, "ema_slope", {"period": 20, "bars": 5}, atr=ones)
    inject(f, "adx", {"period": 14}, adx=np.full(n, 35.0))
    inject(f, "chop", {"period": 14}, value=np.full(n, 70.0))  # choppy and trending at once
    inject(f, "smc", {"strength": 3, "displacement": 1.5})
    inject(f, "price_action", {"lookback": 20, "retest_bars": 10, "tolerance": 0.25})
    r = f.get("regime_state", {}, "regime")
    assert r[-1] == 4  # CHOPPY, not BULLISH_TRENDING
    g = Frame(B5[:400], 5, "X")
    for args in (("swing_state", {"strength": 3}, {"state": ones}), ("structure", {"strength": 3}, {"trend": ones}),
                 ("ema_slope", {"period": 20, "bars": 5}, {"atr": ones}), ("adx", {"period": 14}, {"adx": np.full(n, 35.0)}),
                 ("chop", {"period": 14}, {"value": np.full(n, 40.0)}), ("smc", {"strength": 3, "displacement": 1.5}, {}),
                 ("price_action", {"lookback": 20, "retest_bars": 10, "tolerance": 0.25}, {})):
        inject(g, args[0], args[1], **args[2])
    assert g.get("regime_state", {}, "regime")[-1] == 1  # trending once it is not choppy
    # A breakout needs the breaking bar itself to expand the range.
    h = Frame(B5[:400], 5, "X")
    bo, ex = zeros.copy(), zeros.copy()
    bo[-2], ex[-5] = 1, 1  # a breakout and an expansion on different bars: no breakout regime
    for args in (("swing_state", {"strength": 3}, {"state": zeros}), ("structure", {"strength": 3}, {"trend": zeros}),
                 ("ema_slope", {"period": 20, "bars": 5}, {"atr": zeros}), ("adx", {"period": 14}, {"adx": np.full(n, 15.0)}),
                 ("chop", {"period": 14}, {"value": np.full(n, 40.0)}), ("smc", {"strength": 3, "displacement": 1.5}, {}),
                 ("price_action", {"lookback": 20, "retest_bars": 10, "tolerance": 0.25}, {"breakout": bo, "expansion": ex})):
        inject(h, args[0], args[1], **args[2])
    assert h.get("regime_state", {}, "regime")[-1] == 3  # sideways, not breakout


# --- chart pattern life: invalidation with the ATR frozen at the confirmation -------------------------------------------


def _pattern_frame(closes, atr):
    rows = [(c, c + 0.2, c - 0.2, c) for c in closes]
    f = Frame(_ohlc(rows), 5, "X")
    n = f.n
    db = np.zeros(n)
    db[150] = 1
    inject(f, "double_top_bottom", {"strength": 5, "tolerance": 0.3}, double_bottom=db)
    inject(f, "atr", {"period": 14}, value=np.asarray(atr, float))
    return f


def test_pattern_invalidated_by_a_close_back_through_its_line():
    closes = [100.0] * 151 + [101.0, 99.4, 101.0]  # confirmed at 100 (bar 150), closes 0.6 under: ATR 1 -> half is 0.5
    f = _pattern_frame(closes, [1.0] * len(closes))
    tr = chart_patterns.track(f, "DOUBLE_BOTTOM")
    assert tr["status"][150] == chart_patterns.CONFIRMED
    assert tr["status"][152] == chart_patterns.INVALIDATED
    assert tr["status"][153] == chart_patterns.INVALIDATED  # stays invalidated: not re-confirmed by a later close
    bias = f.get("chart_bias", {"bars": chart_patterns.EXPIRE}, "active_bull")
    assert bias[151] == 1 and bias[152] == 0


def test_pattern_atr_is_frozen_at_the_confirmation():
    """A later ATR jump does not make an invalidating close acceptable after the fact."""
    closes = [100.0] * 151 + [101.0, 99.4]
    atr = [1.0] * 152 + [10.0]  # ATR jumps on the invalidating bar; half of 10 would forgive the 0.6 drop
    f = _pattern_frame(closes, atr)
    assert chart_patterns.track(f, "DOUBLE_BOTTOM")["status"][152] == chart_patterns.INVALIDATED


def test_pattern_expires_and_detected_never_confirms():
    closes = [100.0] * 151 + [100.3] * (chart_patterns.EXPIRE + 5)
    f = _pattern_frame(closes, [1.0] * len(closes))
    tr = chart_patterns.track(f, "DOUBLE_BOTTOM")
    assert tr["status"][150 + chart_patterns.EXPIRE + 1] == chart_patterns.EXPIRED
    life = chart_patterns._life(f, f.n - 1, "DOUBLE_BOTTOM")
    assert life["status"] == "EXPIRED" and life["confirms_entry"] is False


# --- snapshot -----------------------------------------------------------------------------------------------------------


def test_snapshot_cache_follows_the_data():
    b1 = bars(days=6, tf=1, seed=11)
    s1 = snapshot.build(Frame(b1, 1, "X"), "X")
    assert s1["available"] and s1["engine_version"] == snapshot.ENGINE_VERSION
    again = snapshot.build(Frame(b1, 1, "X"), "X")
    assert again["features"] == s1["features"]
    fixed = [list(r) for r in b1]
    fixed[-1][4] = fixed[-1][4] * 1.01  # the same last bar, corrected
    fixed[-1][2] = max(fixed[-1][2], fixed[-1][4])
    s2 = snapshot.build(Frame(fixed, 1, "X"), "X")
    assert s2["price"] != s1["price"], "a corrected bar must not be served from the cache"
    s3 = snapshot.build(Frame(b1, 1, "X"), "X", volume_from="FUT")
    assert s3["data_quality"]["volume"] == "FROM FUT"
    assert s1["data_quality"]["volume"] == "VALID"


def test_snapshot_reports_engine_status_and_freshness():
    b1 = bars(days=6, tf=1, seed=13)
    f = Frame(b1, 1, "X")
    last_close = int(f.t[-1]) + 60
    s = snapshot.build(f, "X", now=last_close + 30)
    assert set(s["engine_status"]) == set(registry.PER_BAR)
    assert all(v["status"] in (registry.AVAILABLE, registry.WARMING_UP, registry.NO_DATA, registry.ERROR) for v in s["engine_status"].values())
    for name in ("smc", "fvg", "liquidity", "price_action"):
        meta = s[name]["_meta"]
        assert meta["timeframe"] == "5m" and "status" in meta and "quality" in meta
    assert s["data_quality"]["order_flow_exact"] == "UNAVAILABLE"
    assert s["order_flow"]["_meta"]["quality"] == "APPROXIMATE"


def test_snapshot_refuses_bad_bars():
    b = [list(r) for r in bars(days=3, tf=1, seed=2)]
    b[100][2] = b[100][3] - 1  # high under low
    s = snapshot.build(Frame(b, 1, "X"), "X")
    assert s["available"] is False and s["status"] == "INVALID_DATA"
    b = [list(r) for r in bars(days=3, tf=1, seed=2)]
    b[50][0], b[51][0] = b[51][0], b[50][0]
    assert snapshot.build(Frame(b, 1, "X"), "X")["status"] == "INVALID_DATA"


def test_snapshot_options_attached_not_cached():
    s = snapshot.build(Frame(bars(days=6, tf=1, seed=17), 1, "X"), "X")
    with_o = snapshot.with_options(s, {"pcr": 1.1})
    assert with_o["options"] == {"pcr": 1.1} and with_o["data_quality"]["options"] == "LIVE_ONLY"
    assert "options" not in snapshot.build(Frame(bars(days=6, tf=1, seed=17), 1, "X"), "X")


# --- options: contracts fail closed ------------------------------------------------------------------------------------


def _leg(**kw):
    now = time.time()
    leg = {"key": "NSE_FO|1", "ltp": 100.0, "bid": 99.5, "ask": 100.5, "oi": 750000, "volume": 12000, "time": now - 5}
    leg.update(kw)
    return leg, now


def test_contract_check_passes_a_good_contract():
    leg, now = _leg()
    r = oi.check_contract(leg, lot_size=75, expiry=time.strftime("%Y-%m-%d", time.gmtime(now + 5 * 86400)), now=now)
    assert r["ok"], r


@pytest.mark.parametrize("change, why", [
    ({"key": None}, "instrument key"), ({"ltp": None}, "price"), ({"bid": None}, "bid"), ({"ask": 0}, "ask"), ({"bid": 101, "ask": 100}, "crossed"),
    ({"bid": 90, "ask": 110}, "spread"), ({"oi": None}, "open interest"), ({"oi": 75 * 50}, "open interest"), ({"volume": 0}, "traded today"), ({"volume": None}, "volume"),
    ({"time": None}, "time"), ({"time": -1000}, "stale"),
])
def test_contract_check_fails_closed(change, why):
    leg, now = _leg()
    if change.get("time") == -1000:
        change = {"time": now - 1000}
    leg.update(change)
    r = oi.check_contract(leg, lot_size=75, expiry=time.strftime("%Y-%m-%d", time.gmtime(now + 5 * 86400)), now=now)
    assert not r["ok"]
    assert any(why in x.lower() for x in r["failed"]), r["failed"]


def test_contract_check_refuses_bad_lot_and_expiry():
    leg, now = _leg()
    for lot, exp in ((None, "2099-01-01"), (0, "2099-01-01"), (75, None), (75, "2000-01-01"), (75, "not a date")):
        assert not oi.check_contract(dict(leg), lot_size=lot, expiry=exp, now=now)["ok"], (lot, exp)


# --- library and frozen strategies -------------------------------------------------------------------------------------


def test_library_templates_are_built_ins_switched_off_and_research_only():
    assert len(library.TEMPLATES) == 19
    for sid in library.TEMPLATES:
        sd = strategies.StrategyDef(**strategies.BUILTINS[sid])
        assert sd.intelligence == {}, sid  # every engine research only until a study says otherwise
        assert sid not in strategies.DEFAULT_INTRADAY
    for code, entry in library.LIBRARY.items():
        assert entry[0] in strategies.BUILTINS, code


def test_frozen_atps_versions_untouched():
    for sid in ("atps-stocks", "atps-index"):
        assert "intelligence" not in strategies.BUILTINS[sid] and "intelligence_tf" not in strategies.BUILTINS[sid]
        sd = strategies.StrategyDef(**strategies.BUILTINS[sid])
        assert sd.intelligence == {} and sd.intelligence_tf is None


# --- approximate engines: studied, never mandatory (review of 22 Dec 2026) -------------------------------------------------


def test_approximate_engines_cannot_be_mandatory_but_are_studied():
    for mid in ("volume_profile", "order_flow"):
        m = registry.MODULES[mid]
        assert m.quality == "APPROXIMATE" and not m.can_be_mandatory and m.rule is not None
        assert MANDATORY not in m.describe()["modes"] and m.describe()["studied"] is True
        with pytest.raises(registry.IntelError, match="cannot be mandatory"):
            registry.check_modes({mid: MANDATORY})
        assert registry.check_modes({mid: CONFIRMATION}) == {mid: CONFIRMATION}
    # Every approximate engine is study-only; the exact ones with a rule may be mandatory.
    for k, m in registry.MODULES.items():
        if m.quality == "APPROXIMATE":
            assert not m.can_be_mandatory, k
    sd = strategies.parse(strategies.BUILTINS["ema-crossover"])
    from app.intelligence.research import with_mandatory

    copy = with_mandatory(sd, "volume_profile")  # the throwaway ablation copy may (never saved)
    assert copy.intelligence["volume_profile"] == MANDATORY
    with pytest.raises(ValueError):
        strategies.parse({**strategies.BUILTINS["ema-crossover"], "intelligence": {"volume_profile": MANDATORY}})
    f = Frame(bars(10), 5, "X")
    ag = registry.agree(f, "long", ["order_flow", "volume_profile"])
    assert set(ag) == {"order_flow", "volume_profile"} and all(len(v) == f.n for v in ag.values())


# --- stop placement against the structure (report only) ------------------------------------------------------------------------


def _swing_frame():
    """Bars with rising lows and falling highs (no swing of their own) but one clear swing low at 990 (bar 20) and one
    swing high at 1010 (bar 40)."""
    n, t0 = 80, 1_700_000_000
    rows = []
    for k in range(n):
        mid = 1000.0
        lo, hi = 995.0 + 0.01 * k, 1005.0 - 0.01 * k
        if k == 20:
            lo = 990.0
        if k == 40:
            hi = 1010.0
        rows.append([t0 + k * 300, mid, hi, lo, mid, 1000.0])
    return Frame(np.array(rows), 5, "X")


def test_the_stop_check_reports_and_never_moves_the_stop():
    from app.intelligence import stop_check as sc

    f = _swing_frame()
    i = f.n - 1
    atr = float(f.get("atr", {"period": 14})[i])
    assert sc.invalidation(f, i, "long", 1000.0) == 990.0 and sc.invalidation(f, i, "short", 1000.0) == 1010.0
    inside = sc.check(f, i, "long", 1000.0, 995.0)
    at = sc.check(f, i, "long", 1000.0, 990.0 - 0.5 * atr)
    far = sc.check(f, i, "long", 1000.0, 990.0 - 3 * atr)
    assert (inside["verdict"], at["verdict"], far["verdict"]) == ("inside_structure", "at_structure", "beyond_structure")
    assert inside["stop"] == 995.0 and inside["invalidation"] == 990.0 and inside["inside_atr"] > 0
    assert sc.check(f, i, "short", 1000.0, 1005.0)["verdict"] == "inside_structure"
    # Causal: the swing low at bar 20 is confirmed only 3 bars later; before that, nothing is known (not "fine").
    assert sc.check(f, 21, "long", 1000.0, 995.0)["verdict"] == "unknown"
    assert sc.check(f, 23, "long", 1000.0, 995.0)["invalidation"] == 990.0
    # No swing above a sale's entry yet: unknown.
    assert sc.check(f, 30, "short", 1000.0, 1001.0)["verdict"] == "unknown"


def test_backtest_trades_carry_the_stop_check():
    from app.trading import backtest as bt

    sd = strategies.parse(strategies.BUILTINS["ema-crossover"])
    f = Frame(bars(20, seed=3), sd.minutes, "X")
    trades = bt.simulate(sd, f, bt.BtConfig())
    trades = trades[0] if isinstance(trades, tuple) else trades
    assert trades and all(t["stop_check"]["verdict"] in ("inside_structure", "at_structure", "beyond_structure", "unknown") for t in trades)
