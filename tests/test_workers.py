"""The intelligence engines' bounded pool (owner's review of 22 Dec 2026, performance P0): fixed threads, a bounded
queue (refused beyond it), index work before stock work, timeouts that drop queued jobs, the same work run once, and
cached answers handed out as copies."""

import asyncio
import threading
import time

import pytest

from app.intelligence.workers import Busy, Pool


def _slow(s, out=None, tag=None):
    time.sleep(s)
    if out is not None:
        out.append(tag)
    return {"tag": tag, "list": [1]}


def test_index_work_runs_before_queued_stock_work():
    pool, order = Pool(workers=1, queue_max=10), []
    gate = threading.Event()

    async def go():
        first = asyncio.create_task(pool.run(lambda: gate.wait(2) and order.append("blocker"), kind="stock", timeout=5))
        await asyncio.sleep(0.05)
        jobs = [asyncio.create_task(pool.run(_slow, 0.0, order, f"s{k}", kind="stock", timeout=5)) for k in range(3)]
        jobs.append(asyncio.create_task(pool.run(_slow, 0.0, order, "nifty", kind="index", timeout=5)))
        await asyncio.sleep(0.05)
        gate.set()
        await asyncio.gather(first, *jobs)

    asyncio.run(go())
    assert order[0] == "blocker" and order[1] == "nifty" and order[2:] == ["s0", "s1", "s2"]


def test_a_full_queue_refuses_at_once_and_threads_stay_bounded():
    pool = Pool(workers=2, queue_max=2)
    before = threading.active_count()

    async def go():
        tasks = [asyncio.create_task(pool.run(_slow, 0.3, timeout=5)) for _ in range(4)]
        await asyncio.sleep(0.05)
        t0 = time.perf_counter()
        with pytest.raises(Busy):
            await pool.run(_slow, 0.3, timeout=5)
        assert time.perf_counter() - t0 < 0.05
        await asyncio.gather(*tasks)

    asyncio.run(go())
    assert pool.counts["refused"] == 1 and threading.active_count() <= before + 2
    assert pool.status()["workers"] == 2 and pool.status()["queued"] == 0


def test_a_timed_out_queued_job_is_dropped_and_the_same_key_runs_again():
    pool, ran = Pool(workers=1, queue_max=5), []

    async def go():
        blocker = asyncio.create_task(pool.run(_slow, 0.4, timeout=5))
        await asyncio.sleep(0.02)
        with pytest.raises(asyncio.TimeoutError):
            await pool.run(_slow, 0.0, ran, "dropped", key="k", timeout=0.05)
        again = await pool.run(_slow, 0.0, ran, "again", key="k", timeout=5)  # not the cancelled run's future
        await blocker
        return again

    again = asyncio.run(go())
    assert again["tag"] == "again" and ran == ["again"] and pool.counts["timeouts"] == 1


def test_the_same_work_runs_once_and_answers_are_copies():
    pool, ran = Pool(workers=2, queue_max=5), []

    async def go():
        a, b = await asyncio.gather(pool.run(_slow, 0.1, ran, "x", key="same", timeout=5), pool.run(_slow, 0.1, ran, "x", key="same", timeout=5))
        a["list"].append(2)  # the first caller changes its answer ...
        c = await pool.run(_slow, 0.1, ran, "x", key="same", timeout=5)  # ... the cached one is untouched
        return a, b, c

    a, b, c = asyncio.run(go())
    assert ran == ["x"] and pool.counts["shared"] == 1 and pool.counts["cache_hits"] == 1
    assert b is not a and c["list"] == [1] and b["list"] == [1]
    st = pool.status()
    assert st["by_kind"]["stock"]["run_ms"]["p50"] is not None and st["process"]["threads"] >= 1
