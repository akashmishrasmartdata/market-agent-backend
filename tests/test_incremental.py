"""The incremental engines (intelligence/incremental.py): a frame that continues an earlier one (same first bar, the same
bars, more of them) continues the engines' walks from the bar after, and gets exactly the numbers a batch run over its
bars gives; anything else starts a fresh walk."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from app.intelligence import incremental, registry
from app.trading import strategy as strategies
from app.trading.indicators import Frame

from .test_intelligence import bars

WALKED = [
    ("fvg_zones", {"min_atr": 0.1, "max_age": 120}),
    ("liquidity", {"strength": 3, "tolerance": 0.1}),
    ("sr_zones", {"strength": 5, "tolerance": 0.3}),
    ("vp", {"mode": "session", "value_area": 70}),
    ("vp", {"mode": "previous", "value_area": 70}),
    ("vp", {"mode": "week", "value_area": 70}),
    ("chart_bias", {"bars": 30}),
    ("structure", {"strength": 3}),
    ("swing_state", {"strength": 3}),
    ("smc", {"strength": 3, "displacement": 1.5}),
    ("smc_blocks", {"displacement": 1.5, "max_age": 150}),
    ("smc_blocks", {"displacement": 0.8, "max_age": 40}),
    ("price_action", {"lookback": 20, "retest_bars": 10, "tolerance": 0.25}),
    ("price_action", {"lookback": 8, "retest_bars": 3, "tolerance": 0.5}),
]


@pytest.fixture(autouse=True)
def clean():
    incremental.drop()
    incremental.STATS.clear()
    yield
    incremental.drop()


def _all(f: Frame, ind: str, params: dict) -> dict:
    spec = registry.REGISTRY[ind]
    return {k: f.get(ind, params, k) for k, _ in spec.outputs}


def _same(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=True), k


def _grow(b, start: int, stop: int, step: int = 1, ns: str = "test"):
    for n in range(start, stop + 1, step):
        f = Frame(b[:n], 5, "X")
        f.incremental = ns
        yield f


@pytest.mark.parametrize("ind,params", WALKED, ids=[f"{i}-{'-'.join(str(v) for v in p.values())}" for i, p in WALKED])
def test_bar_by_bar_frames_match_one_batch_run(ind, params):
    b = bars(days=12, tf=5, seed=11)
    seen = 0
    for f in _grow(b, 420, 600, 1):
        got = _all(f, ind, params)
        if f.n % 30 == 0 or f.n == 600:  # every few frames, against a fresh batch of the same bars
            _same(got, _all(Frame(b[:f.n], 5, "X"), ind, params))
            seen += 1
    assert seen >= 6
    assert incremental.STATS["continued"] >= 170 and incremental.STATS["restarted"] == 0


def test_every_engine_at_the_signal_is_the_same_incrementally():
    sd = strategies.parse({**strategies.BUILTINS["ema-crossover"], "intelligence": registry.RESEARCH_PRESET})
    b = bars(days=12, tf=5, seed=5)
    last = None
    for f in _grow(b, 500, 600, 1):
        last = registry.evaluate_signal(sd, f, "long")
    fresh = registry.evaluate_signal(sd, Frame(b[:600], 5, "X"), "long")
    assert last["features"] == fresh["features"] and last["failed"] == fresh["failed"]


def test_a_changed_bar_or_a_moved_first_bar_starts_afresh():
    b = bars(days=12, tf=5, seed=3)
    for f in _grow(b, 500, 520):
        _all(f, "fvg_zones", {"min_atr": 0.1, "max_age": 120})
    # A corrected bar inside what the walk read: a fresh walk, the batch numbers.
    c = np.array(b, dtype=float)
    c[510, 2] += 25.0
    f = Frame(c[:521], 5, "X")
    f.incremental = "test"
    _same(_all(f, "fvg_zones", {"min_atr": 0.1, "max_age": 120}), _all(Frame(c[:521], 5, "X"), "fvg_zones", {"min_atr": 0.1, "max_age": 120}))
    assert incremental.STATS["restarted"] == 1
    # A sliding window (first bar dropped): a fresh walk again.
    g = Frame(b[1:522], 5, "X")
    g.incremental = "test"
    _same(_all(g, "fvg_zones", {"min_atr": 0.1, "max_age": 120}), _all(Frame(b[1:522], 5, "X"), "fvg_zones", {"min_atr": 0.1, "max_age": 120}))
    assert incremental.STATS["restarted"] == 2


def test_earlier_outputs_are_never_changed_by_a_later_frame():
    b = bars(days=12, tf=5, seed=8)
    f1 = Frame(b[:500], 5, "X")
    f1.incremental = "test"
    first = {k: v.copy() for k, v in _all(f1, "liquidity", {"strength": 3, "tolerance": 0.1}).items()}
    f2 = Frame(b[:540], 5, "X")
    f2.incremental = "test"
    _all(f2, "liquidity", {"strength": 3, "tolerance": 0.1})
    _same(_all(f1, "liquidity", {"strength": 3, "tolerance": 0.1}), first)


def test_batch_frames_keep_nothing_and_namespaces_are_apart():
    b = bars(days=10, tf=5, seed=2)
    _all(Frame(b, 5, "X"), "sr_zones", {"strength": 5, "tolerance": 0.3})
    assert incremental.status()["walks"] == 0  # a backtest's frame: no walk kept
    for ns in ("a", "b"):
        f = Frame(b, 5, "X")
        f.incremental = ns
        _all(f, "sr_zones", {"strength": 5, "tolerance": 0.3})
    assert incremental.status()["walks"] == 2
    assert incremental.drop(namespace="a") == 1 and incremental.status()["walks"] == 1


def test_two_threads_on_one_instrument_get_the_same_numbers():
    b = bars(days=12, tf=5, seed=4)
    frames = list(_grow(b, 480, 600, 2))
    out: dict = {}

    def work(name):
        for f in frames:
            out[name] = _all(f, "fvg_zones", {"min_atr": 0.1, "max_age": 120})

    ts = [threading.Thread(target=work, args=(k,)) for k in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    want = _all(Frame(b[:600], 5, "X"), "fvg_zones", {"min_atr": 0.1, "max_age": 120})
    for k in range(3):
        _same(out[k], want)


def test_the_store_is_bounded(monkeypatch):
    monkeypatch.setattr(incremental, "MAX_ENTRIES", 5)
    b = bars(days=8, tf=5, seed=1)
    for k in range(12):
        f = Frame(b, 5, f"S{k}")
        f.incremental = "test"
        f.get("fvg_zones", {"min_atr": 0.1, "max_age": 120})
    assert incremental.status()["walks"] == 5 and incremental.STATS["evicted"] >= 7
