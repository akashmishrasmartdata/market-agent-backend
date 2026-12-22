"""
Incremental engines (the owner's review of 22 Dec 2026, performance P0): the loop-based detectors (fair value gaps,
liquidity, support / resistance, the volume profile, the chart patterns' life) walk the bars one at a time and keep
their state. Live, a new bar used to mean a new frame and every bar walked again (100-250 ms an instrument with every
engine on). Here each walk is a generator that stops after the frame's last bar and keeps its state; the next frame of
the same instrument, chart and first bar continues it from the bar after, so a new bar costs one step.

Exactness: the batch path is the same generator run from the first bar (one code path), and a frame continues a walk
only when it starts at the same bar and every bar the walk read is unchanged (first bar time, length, and the whole
open / high / low / close / volume prefix compared). Anything else (a corrected bar, a frame that dropped its first
bars, an older frame) starts a fresh walk. tests/test_incremental.py checks that bar-by-bar frames give the same numbers
as one batch, for every output.

Only frames marked `incremental` (the trader's live and replay frames, engine._frame; the mark is the trader's own
namespace, and a trader's walks go when it does) keep walks; backtests and research use the batch path and keep nothing. The store is bounded (MAX_ENTRIES, least recently used first out) and a
lock per walk keeps two worker threads from stepping the same one.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, OrderedDict
from typing import Any, Callable, Dict, Generator, Optional, Tuple

import numpy as np

from ..trading.indicators import Frame, _swings

MAX_ENTRIES = 12000  # about 18 walks per instrument and chart: some 650 instrument-charts
IDLE_S = 2 * 3600  # a walk not continued for this long is dropped (an hourly chart continues every hour)

STATS: Counter = Counter()  # fresh / continued / restarted (a frame that could not continue) / evicted
_LOCK = threading.Lock()
_STORE: "OrderedDict[tuple, _Walk]" = OrderedDict()


class Src:
    """The bars a walk reads, pointed at the newest frame before each step (the arrays of an older frame are kept
    so the next frame's prefix can be compared with them)."""

    def __init__(self, f: Frame, n: Optional[int] = None) -> None:
        self.state: Any = None
        self.bind(f, n)

    def bind(self, f: Frame, n: Optional[int] = None) -> None:
        self.f = f
        self.n = f.n if n is None else min(f.n, n)
        self.t, self.open, self.high, self.low, self.close, self.volume = f.t, f.open, f.high, f.low, f.close, f.volume
        self.atr = f.get("atr", {"period": 14})
        self.has_volume = f.has_volume
        self._sw: Dict[int, list] = {}

    def swings(self, strength: int) -> list:
        """indicators._swings of the current frame (its confirmed swings in order; a longer frame only adds later ones)."""
        if strength not in self._sw:
            self._sw[strength] = _swings(self.f, int(strength))
        return self._sw[strength]


class _Walk:
    __slots__ = ("gen", "src", "outs", "n", "t0", "lock", "used", "fills")

    def __init__(self, gen, src: Src, outs: Dict[str, np.ndarray], fills: Dict[str, float]) -> None:
        self.gen, self.src, self.outs, self.fills = gen, src, outs, fills
        self.n = src.n
        self.t0 = int(src.t[0]) if src.n else None
        self.lock = threading.Lock()
        self.used = time.time()

    def continues(self, f: Frame) -> bool:
        """Whether frame f starts where this walk started and has every bar it read, unchanged."""
        s, n = self.src, self.n
        if not n or f.n < n or int(f.t[0]) != self.t0 or int(f.t[n - 1]) != int(s.t[n - 1]):
            return False
        for a, b in ((f.t, s.t), (f.open, s.open), (f.high, s.high), (f.low, s.low), (f.close, s.close), (f.volume, s.volume)):
            if not np.array_equal(a[:n], b[:n], equal_nan=True):
                return False
        return True


def _new_outs(n: int, fills: Dict[str, float], upto: Optional[int] = None) -> Dict[str, np.ndarray]:
    out = {}
    for k, v in fills.items():
        a = np.full(n, np.nan)
        a[: n if upto is None else upto] = v
        out[k] = a
    return out


def batch(f: Frame, factory: Callable[[Src, Dict[str, np.ndarray]], Generator], fills: Dict[str, float],
          stop: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], Any]:
    """The walk over the bars up to `stop` (default all), from the first bar: (outputs, its state at the last bar)."""
    n = f.n if stop is None else min(f.n, stop + 1)
    src = Src(f, n)
    outs = _new_outs(f.n, fills, n)
    gen = factory(src, outs)
    next(gen)
    return outs, src.state


def run(f: Frame, name: tuple, factory: Callable[[Src, Dict[str, np.ndarray]], Generator], fills: Dict[str, float]) -> Tuple[Dict[str, np.ndarray], Any]:
    """The walk's outputs for every bar of f and its state at the last bar, continued from the walk of this
    instrument's earlier frame when f continues it (see the module text)."""
    if not getattr(f, "incremental", False) or not f.symbol or not f.n:
        STATS["batch"] += 1
        return batch(f, factory, fills)
    key = (str(f.incremental), f.symbol, f.interval, name)  # incremental: the trader's own namespace
    with _LOCK:
        w = _STORE.get(key)
        if w is not None:
            _STORE.move_to_end(key)
    if w is not None:
        with w.lock:
            if w.n == f.n and w.src.f is f:
                return w.outs, w.src.state
            if w.continues(f):
                grown = {}
                for k, a in w.outs.items():  # new arrays: the outputs an earlier frame was given stay as they were
                    b = np.empty(f.n)
                    b[: w.n] = a[: w.n]
                    b[w.n:] = w.fills[k]
                    grown[k] = b
                w.outs.clear()
                w.outs.update(grown)
                w.src.bind(f)
                next(w.gen)
                w.n, w.used = f.n, time.time()
                STATS["continued"] += 1
                return dict(w.outs), w.src.state
        STATS["restarted"] += 1
    src = Src(f)
    outs = _new_outs(f.n, fills)
    gen = factory(src, outs)
    next(gen)
    w = _Walk(gen, src, outs, fills)
    with _LOCK:
        old = _STORE.get(key)
        if old is None or old.n <= w.n:  # never replace a longer walk with an older frame's
            _STORE[key] = w
            _STORE.move_to_end(key)
        _prune()
    STATS["fresh"] += 1
    return dict(outs), src.state


def _prune() -> None:
    now = time.time()
    while len(_STORE) > MAX_ENTRIES:
        _STORE.popitem(last=False)
        STATS["evicted"] += 1
    for k in [k for k, w in list(_STORE.items())[:50] if now - w.used > IDLE_S]:
        _STORE.pop(k, None)
        STATS["evicted"] += 1


def drop(symbol: Optional[str] = None, namespace: Optional[str] = None) -> int:
    """Forgets walks: of one instrument, of one trader (its namespace: a trader that is gone, engine.Trader), or all."""
    with _LOCK:
        keys = [k for k in _STORE if (symbol is None or k[1] == symbol) and (namespace is None or k[0] == namespace)]
        for k in keys:
            del _STORE[k]
    return len(keys)


def status() -> dict:
    with _LOCK:
        n = len(_STORE)
    return {"walks": n, "max": MAX_ENTRIES, **dict(STATS)}
