"""Schedules (claim, run, missed runs) and the track record of past predictions."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone

import numpy as np
from sqlalchemy import select

from app import db, predictions
from app.agent.runtime import Runtime
from app.agent.types import next_run
from app.market.data import Candles
from app.scheduler import Scheduler

from . import fakes
from .conftest import run
from .test_runtime import make_agent

NOW = datetime(2026, 12, 14, 3, 20, tzinfo=timezone.utc)  # Monday 08:50 IST


async def add_schedule(agent_id: str, next_at, enabled=True, claimed_until=None, label="Pre-market") -> str:
    async with db.sessions()() as s:
        row = db.Schedule(agent_id=agent_id, label=label, cron="45 8 * * 1-5", timezone="Asia/Kolkata", task="Nifty outlook", enabled=enabled, next_run_at=next_at, claimed_until=claimed_until)
        s.add(row)
        await s.commit()
        return row.id


async def schedule(sid: str) -> db.Schedule:
    async with db.sessions()() as s:
        return await s.get(db.Schedule, sid)


def test_next_run_is_in_the_schedules_timezone():
    # 08:45 IST on weekdays = 03:15 UTC; after Friday's run comes Monday's.
    assert next_run("45 8 * * 1-5", "Asia/Kolkata", datetime(2026, 12, 11, 3, 16, tzinfo=timezone.utc)) == datetime(2026, 12, 14, 3, 15, tzinfo=timezone.utc)


def test_due_runs_once_late_ones_are_missed_claimed_and_disabled_are_left():
    llm = fakes.ScriptLLM(["Nifty outlook: see the report."])

    async def go():
        a = await make_agent()
        due = await add_schedule(a.id, NOW - timedelta(minutes=5), label="due")
        late = await add_schedule(a.id, NOW - timedelta(hours=3), label="late")
        busy = await add_schedule(a.id, NOW - timedelta(minutes=5), claimed_until=NOW + timedelta(minutes=10), label="busy")
        off = await add_schedule(a.id, NOW - timedelta(minutes=5), enabled=False, label="off")
        sched = Scheduler(Runtime(fakes.services(llm=llm)), fakes.FakeMarket())
        claimed = await sched.tick(NOW)
        await asyncio.gather(*list(sched._runs))
        again = await sched.claim_due(NOW + timedelta(seconds=30))
        return claimed, again, due, late, busy, off

    async def check():
        claimed, again, due, late, busy, off = await go()
        d, l, b, o = [await schedule(x) for x in (due, late, busy, off)]
        return claimed, again, due, d, l, b, o

    claimed, again, due_id, d, l, b, o = run(check())
    assert claimed == [due_id] and again == []
    assert d.last_status == "ok" and d.last_conversation_id and d.claimed_until is None
    assert db.aware(d.next_run_at) == datetime(2026, 12, 15, 3, 15, tzinfo=timezone.utc)
    assert l.last_status == "missed" and db.aware(l.next_run_at) > NOW
    assert b.last_status is None and o.last_status is None
    assert len(llm.seen) == 1


def test_a_schedule_whose_turn_fails_is_marked_failed():
    llm = fakes.ScriptLLM([RuntimeError("boom")])

    async def go():
        a = await make_agent()
        sid = await add_schedule(a.id, NOW - timedelta(minutes=1))
        sched = Scheduler(Runtime(fakes.services(llm=llm)), fakes.FakeMarket())
        await sched.tick(NOW)
        await asyncio.gather(*list(sched._runs))
        return await schedule(sid)

    assert run(go()).last_status == "failed"


# --- the track record ---------------------------------------------------------------------------------------------

DATES = [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9), date(2026, 12, 10)]


def fixed(symbol: str, closes) -> Candles:
    a = np.array(closes, dtype=float)
    return Candles(symbol, DATES, a, a, a, a, np.ones(4), "INR", symbol)


def pred(symbol: str, target: date, direction="bullish", likely=101.0, prob_up=0.7, confidence="high") -> dict:
    return {
        "symbol": symbol, "as_of": date(2026, 12, 4), "horizon_days": 1, "target_date": target, "last_close": 100.0, "likely": likely,
        "low": 99.0, "high": 103.0, "prob_up": prob_up, "direction": direction, "confidence": confidence, "signal": "-", "models": {},
    }


def test_predictions_are_checked_against_the_first_close_on_or_after_their_date():
    market = fakes.FakeMarket(overrides={"A.NS": fixed("A.NS", [100, 102, 104, 98]), "B.NS": fixed("B.NS", [100, 100, 100, 97])})

    async def go():
        await predictions.save("agent-1", pred("A.NS", date(2026, 12, 8)))  # hit: 102 > 100
        await predictions.save("agent-1", pred("B.NS", date(2026, 12, 6), direction="bullish", confidence="medium"))  # Sunday -> Monday's 100: miss
        await predictions.save("agent-1", pred("A.NS", date(2026, 12, 11)))  # not yet
        await predictions.save(None, pred("A.NS", date(2026, 12, 10), direction="bearish", likely=97.0, prob_up=0.3))  # hit: 98 < 100
        out = await predictions.evaluate(market, today=date(2026, 12, 11))
        return out, await predictions.track_record(None, 30), await predictions.track_record("A.NS", 30)

    out, all_, a_only = run(go())
    assert out == {"evaluated": 3, "waiting_for_data": 0}
    assert all_["predictions"] == 4 and all_["checked"] == 3 and all_["waiting"] == 1
    assert all_["direction_calls"] == 3 and all_["direction_hit_rate"] == round(2 / 3, 3)
    assert all_["hit_rate_by_confidence"]["high"] == {"calls": 2, "hit_rate": 1.0}
    assert all_["hit_rate_by_confidence"]["medium"] == {"calls": 1, "hit_rate": 0.0}
    assert a_only["checked"] == 2 and a_only["direction_hit_rate"] == 1.0


def test_outcome_numbers():
    row = db.Prediction(**pred("A.NS", date(2026, 12, 8)))
    o = predictions.outcome(row, 102.0, date(2026, 12, 8))
    assert o == {"actual_date": "2026-12-08", "actual_move_pct": 2.0, "error_pct": 0.98, "inside_range": True, "direction_hit": True, "brier": 0.09}


def test_track_record_with_nothing_checked_says_so():
    out = run(predictions.track_record("X.NS", 30))
    assert out["checked"] == 0 and "fills as days pass" in out["note"]
