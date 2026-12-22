"""
A bounded pool for the intelligence engines (the owner's review of 22 Dec 2026, performance P0). Before, each signal
started its own thread (asyncio.to_thread) with a 3-second timeout that only stopped the waiting, not the thread: a slow
spell could pile up threads. Here:

* a fixed number of worker threads (INTEL_WORKERS, default 2): never more, whatever happens;
* a bounded queue (INTEL_QUEUE, default 32): a job beyond it is refused at once (backpressure; the caller treats the
  engines as unreadable, so a MANDATORY engine fails closed) instead of waiting behind the others;
* priorities: index signals (NIFTY, BANKNIFTY...) before stock signals; within one class, first come first served;
* a job that times out while still queued is cancelled; one already running finishes in its thread and holds its slot
  until then (so the count of busy threads stays true and bounded);
* the same work asked twice (the same frame, bar, side and engine modes) runs once; a finished result is kept a while
  (cached retrieval) and handed out as a copy;
* figures: queue depth, busy workers, refused, timed out, shared, cache hits, errors, each class's wait and run times
  (p50 / p95 / p99), and the process's memory, CPU time and threads.

The engines are Python and numpy: threads share one core for the Python parts, so the pool bounds and orders the work
rather than multiplying it (intelligence/incremental.py is what makes each job small).
"""

from __future__ import annotations

import asyncio
import concurrent.futures as cf
import copy
import itertools
import os
import queue
import resource
import threading
import time
from collections import Counter, OrderedDict, deque
from typing import Any, Callable, Deque, Dict, Hashable, Optional

PRIORITY = {"index": 0, "position": 0, "stock": 1}
CACHE_MAX = 4000
SAMPLES = 2000


class Busy(RuntimeError):
    """The pool's queue is full: the job was not taken (backpressure)."""


def _q(xs, p: float) -> Optional[float]:
    if not xs:
        return None
    s = sorted(xs)
    return round(1000 * s[min(len(s) - 1, int(round(p * (len(s) - 1))))], 2)


class Pool:
    def __init__(self, workers: Optional[int] = None, queue_max: Optional[int] = None) -> None:
        self.workers = max(1, int(workers if workers is not None else os.getenv("INTEL_WORKERS", "2") or 2))
        self.queue_max = max(1, int(queue_max if queue_max is not None else os.getenv("INTEL_QUEUE", "32") or 32))
        self._q: "queue.PriorityQueue" = queue.PriorityQueue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._pending = 0  # queued + running (a timed-out running job still counts until it ends)
        self._running = 0
        self._inflight: Dict[Hashable, cf.Future] = {}
        self._waiters: Counter = Counter()
        self._cache: "OrderedDict[Hashable, Any]" = OrderedDict()
        self.counts: Counter = Counter()
        self.wait_s: Dict[str, Deque[float]] = {}
        self.run_s: Dict[str, Deque[float]] = {}
        self.total_s: Dict[str, Deque[float]] = {}
        self._threads: list = []
        self._started = False

    # --- the workers ---------------------------------------------------------------------------------------------------

    def _start(self) -> None:
        with self._lock:
            if self._started:
                return
            self._started = True
            for k in range(self.workers):
                t = threading.Thread(target=self._loop, name=f"intel-{k}", daemon=True)
                t.start()
                self._threads.append(t)

    def _loop(self) -> None:
        while True:
            _, _, job = self._q.get()
            fut, fn, args, key, kind, queued = job
            if not fut.set_running_or_notify_cancel():  # cancelled while it waited
                self._done(key, fut)
                continue
            with self._lock:
                self._running += 1
            t0 = time.perf_counter()
            self._sample(self.wait_s, kind, t0 - queued)
            try:
                res = fn(*args)
            except BaseException as exc:  # noqa: BLE001 - handed to the waiter
                self.counts["errors"] += 1
                fut.set_exception(exc)
            else:
                if key is not None:
                    kept = copy.deepcopy(res)  # the cache's own copy: what the first caller does with its answer stays its own
                    with self._lock:
                        self._cache[key] = kept
                        self._cache.move_to_end(key)
                        while len(self._cache) > CACHE_MAX:
                            self._cache.popitem(last=False)
                fut.set_result(res)
            finally:
                self._sample(self.run_s, kind, time.perf_counter() - t0)
                with self._lock:
                    self._running -= 1
                self._done(key, fut)

    def _done(self, key, fut) -> None:
        with self._lock:
            self._pending -= 1
            if key is not None and self._inflight.get(key) is fut:  # not a newer run of the same key
                del self._inflight[key]

    def _sample(self, where: Dict[str, Deque[float]], kind: str, s: float) -> None:
        where.setdefault(kind, deque(maxlen=SAMPLES)).append(s)

    # --- asking --------------------------------------------------------------------------------------------------------

    async def run(self, fn: Callable, *args, key: Optional[Hashable] = None, kind: str = "stock", timeout: float = 3.0) -> Any:
        """fn(*args) on a worker, at most `timeout` seconds of waiting (asyncio.TimeoutError after it), Busy when the
        queue is full. The same `key` asked again while it runs shares that run; once done, a copy of its result."""
        t0 = time.perf_counter()
        if key is not None:
            with self._lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    self.counts["cache_hits"] += 1
                    res = self._cache[key]
                    hit = True
                else:
                    hit = False
            if hit:
                self._sample(self.total_s, kind, time.perf_counter() - t0)
                return copy.deepcopy(res)
        self._start()
        shared = False
        with self._lock:
            fut = self._inflight.get(key) if key is not None else None
            if fut is not None and fut.cancelled():
                fut = None  # dropped while queued (its waiters timed out): this one runs anew
            if fut is not None:
                shared = True
                self.counts["shared"] += 1
            else:
                if self._pending >= self.workers + self.queue_max:
                    self.counts["refused"] += 1
                    raise Busy(f"the engines are busy ({self._pending} jobs, at most {self.workers + self.queue_max})")
                self._pending += 1
                fut = cf.Future()
                if key is not None:
                    self._inflight[key] = fut
                self.counts["submitted"] += 1
                self._q.put((PRIORITY.get(kind, 1), next(self._seq), (fut, fn, args, key, kind, time.perf_counter())))
            if key is not None:
                self._waiters[key] += 1
        wrapped = asyncio.wrap_future(fut)
        try:
            done, _ = await asyncio.wait({wrapped}, timeout=timeout)  # waiting stops; the job is not cancelled by this
            if not done:
                self.counts["timeouts"] += 1
                with self._lock:
                    last = key is None or self._waiters[key] <= 1
                if last:
                    fut.cancel()  # still queued: it is dropped (a running one finishes and frees its slot)
                raise asyncio.TimeoutError(f"the engines took longer than {timeout:g} s")
            res = wrapped.result()
            self._sample(self.total_s, kind, time.perf_counter() - t0)
            return copy.deepcopy(res) if shared else res
        finally:
            if key is not None:
                with self._lock:
                    self._waiters[key] -= 1
                    if self._waiters[key] <= 0:
                        del self._waiters[key]

    # --- figures -------------------------------------------------------------------------------------------------------

    def status(self) -> dict:
        with self._lock:
            pending, running, cached = self._pending, self._running, len(self._cache)
        ru = resource.getrusage(resource.RUSAGE_SELF)
        rss = None
        try:
            with open("/proc/self/statm") as fh:
                rss = round(int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20, 1)
        except (OSError, ValueError, IndexError):
            rss = round(ru.ru_maxrss / 1024, 1)
        stats = {}
        for kind in sorted(set(self.run_s) | set(self.total_s)):
            w, r, t = list(self.wait_s.get(kind, ())), list(self.run_s.get(kind, ())), list(self.total_s.get(kind, ()))
            stats[kind] = {"jobs": len(r), "wait_ms": {"p50": _q(w, .5), "p95": _q(w, .95), "p99": _q(w, .99)},
                           "run_ms": {"p50": _q(r, .5), "p95": _q(r, .95), "p99": _q(r, .99)},
                           "answer_ms": {"p50": _q(t, .5), "p95": _q(t, .95), "p99": _q(t, .99)}}
        try:
            load = [round(x, 2) for x in os.getloadavg()]
        except OSError:
            load = None
        return {"workers": self.workers, "queue_max": self.queue_max, "queued": max(0, pending - running), "running": running,
                "cached": cached, **{k: self.counts.get(k, 0) for k in ("submitted", "refused", "timeouts", "shared", "cache_hits", "errors")},
                "by_kind": stats, "process": {"rss_mb": rss, "cpu_s": round(ru.ru_utime + ru.ru_stime, 1), "threads": threading.active_count(),
                                               "load_avg": load, "cpus": os.cpu_count()}}


POOL = Pool()
