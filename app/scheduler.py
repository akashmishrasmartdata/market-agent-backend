"""
Schedules (e.g. the daily pre-market report) and the regular check of past predictions, in the backend's own process.

- Every SCHEDULER_TICK_SECONDS the due schedules are claimed in one transaction (FOR UPDATE SKIP LOCKED on
  PostgreSQL), so two backends sharing a database never run the same schedule twice.
- Its next time is set when it is claimed: a crash during the run never makes it run twice.
- A run that was due while the backend was down is run only if it is at most SCHEDULE_GRACE_MINUTES late; older ones
  are marked "missed" (a pre-market report is no use at noon).
- A run is an ordinary agent turn on the "schedule" channel: same budget, guardrails and saved conversation.
- A schedule with `notify` set (e.g. the daily pre-market report) also puts its answer in the dashboard's alerts and
  sends it to those channels (Telegram, email, WhatsApp: app/notify.py).
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta
from typing import List, Optional, Set

from sqlalchemy import or_, select

from . import alerts, config, db, predictions
from .agent.runtime import Runtime, TurnResult
from .agent.types import next_run

logger = logging.getLogger("scheduler")

STATUS = {"reply": "ok"}  # every other TurnResult.stopped value is kept as it is (budget, paused, llm_error, ...)


async def run_schedule(runtime: Runtime, schedule_id: str, notifier=None) -> Optional[TurnResult]:
    """Runs one schedule's task now and records how it went (and sends its answer where `notify` says). None when the
    schedule or its agent is gone."""
    async with db.sessions()() as s:
        sch = await s.get(db.Schedule, schedule_id)
        agent = await s.get(db.Agent, sch.agent_id) if sch else None
    if sch is None:
        return None
    started = db.now()
    status, conv_id, result = "failed", None, None
    try:
        if agent is None:
            status = "agent_missing"
        else:
            result = await runtime.turn(agent, sch.task, channel="schedule")
            status, conv_id = STATUS.get(result.stopped, result.stopped), result.conversation_id
    except Exception:  # noqa: BLE001 - recorded on the schedule; the loop goes on
        logger.exception("schedule %s failed", schedule_id)
    async with db.sessions()() as s:
        row = await s.get(db.Schedule, schedule_id)
        if row is not None:
            row.last_status, row.last_conversation_id, row.claimed_until, row.last_run_at = status, conv_id, None, started
            await s.commit()
    if sch.notify is not None and notifier is not None and agent is not None:
        try:
            await _send_report(notifier, sch, agent, status, result)
        except Exception:  # noqa: BLE001 - the run itself is recorded; a failed send is in the logs
            logger.exception("sending schedule %s's answer failed", schedule_id)
    return result


async def _send_report(notifier, sch: db.Schedule, agent: db.Agent, status: str, result: Optional[TurnResult]) -> None:
    day = db.now().astimezone(alerts.IST).strftime("%d %b %Y")
    if result is not None and status == "ok" and result.reply.strip():
        title, body = f"{sch.label}, {day}", result.reply.strip()
    else:
        title = f"{sch.label}, {day}: not ready"
        body = f"The {agent.name} agent could not finish this run ({status}). Open the dashboard to run it again."
    await alerts.record(notifier, "report", title, body, list(sch.notify or []), rule_id=sch.id)


class Scheduler:
    def __init__(self, runtime: Runtime, market, tick_seconds: int = config.SCHEDULER_TICK_SECONDS, parallel: int = 2, notifier=None) -> None:
        self.runtime = runtime
        self.market = market
        self.notifier = notifier
        self.tick_seconds = max(5, tick_seconds)
        self._task: Optional[asyncio.Task] = None
        self._runs: Set[asyncio.Task] = set()
        self._sem = asyncio.Semaphore(parallel)
        self._last_evaluation = 0.0

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="scheduler")

    async def stop(self) -> None:
        tasks = [t for t in [self._task, *self._runs] if t is not None]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._task = None
        self._runs.clear()

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a database blip must not end the scheduler
                logger.exception("scheduler tick failed")
            await asyncio.sleep(self.tick_seconds)

    async def tick(self, now: Optional[datetime] = None) -> List[str]:
        now = now or db.now()
        claimed = await self.claim_due(now)
        for sid in claimed:
            task = asyncio.create_task(self._run(sid), name=f"schedule-{sid}")
            self._runs.add(task)
            task.add_done_callback(self._runs.discard)
        if time.monotonic() - self._last_evaluation >= config.EVALUATE_EVERY_MINUTES * 60:
            self._last_evaluation = time.monotonic()
            try:
                out = await predictions.evaluate(self.market)
                if out["evaluated"]:
                    logger.info("predictions checked: %s", out)
            except Exception:  # noqa: BLE001
                logger.exception("checking past predictions failed")
        return claimed

    async def _run(self, schedule_id: str) -> None:
        async with self._sem:
            await run_schedule(self.runtime, schedule_id, self.notifier)

    async def claim_due(self, now: datetime) -> List[str]:
        grace = timedelta(minutes=config.SCHEDULE_GRACE_MINUTES)
        claimed: List[str] = []
        async with db.sessions()() as s:
            rows = (
                await s.execute(
                    select(db.Schedule)
                    .where(
                        db.Schedule.enabled.is_(True),
                        db.Schedule.next_run_at.is_not(None),
                        db.Schedule.next_run_at <= now,
                        or_(db.Schedule.claimed_until.is_(None), db.Schedule.claimed_until < now),
                    )
                    .order_by(db.Schedule.next_run_at)
                    .limit(20)
                    .with_for_update(skip_locked=True)
                )
            ).scalars().all()
            for r in rows:
                due_at = db.aware(r.next_run_at)
                r.next_run_at = next_run(r.cron, r.timezone, now)
                if now - due_at > grace:
                    r.last_status = "missed"
                    continue
                r.claimed_until = now + timedelta(minutes=config.SCHEDULE_CLAIM_MINUTES)
                r.last_status, r.last_run_at = "running", now
                claimed.append(r.id)
            await s.commit()
        return claimed
