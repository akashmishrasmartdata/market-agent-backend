"""
Agents: design (the builder), create, change, pause, delete; chat with an agent; its conversations, spend and
schedules. Every route needs X-API-Key.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import delete, func, select

from .. import db
from ..agent import budget as budget_mod
from ..agent import builder
from ..agent.runtime import Runtime
from ..agent.types import AgentDefinition, ScheduleSpec, next_run
from ..llm import LlmError
from ..llm.pricing import cost_usd
from ..scheduler import run_schedule
from ..security import require_api_key

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)], tags=["agents"])


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime


# --- shapes -------------------------------------------------------------------------------------------------------


class Answer(BaseModel):
    question: str = Field(max_length=1000)
    answer: str = Field(max_length=2000)


class DesignBody(BaseModel):
    requirement: str = Field(min_length=3, max_length=20000, description="What the agent should do, in plain words")
    agent_id: Optional[str] = Field(default=None, description="Change this agent instead of designing a new one")
    answers: List[Answer] = Field(default_factory=list, description="Answers to the builder's earlier questions")


class AgentBody(BaseModel):
    definition: AgentDefinition
    schedules: List[ScheduleSpec] = Field(default_factory=list)


class AgentUpdate(BaseModel):
    definition: Optional[AgentDefinition] = None
    status: Optional[Literal["active", "paused"]] = None


class ChatBody(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    conversation_id: Optional[str] = None


class ScheduleUpdate(BaseModel):
    label: Optional[str] = Field(default=None, min_length=1, max_length=200)
    cron: Optional[str] = None
    timezone: Optional[str] = None
    task: Optional[str] = Field(default=None, min_length=1, max_length=2000)
    enabled: Optional[bool] = None
    # Where each run's answer is also sent (telegram | email | whatsapp); [] = the dashboard only; null = no change.
    notify: Optional[List[Literal["telegram", "email", "whatsapp"]]] = None


# --- helpers ------------------------------------------------------------------------------------------------------


def _iso(dt) -> Optional[str]:
    dt = db.aware(dt)
    return dt.isoformat() if dt else None


def agent_out(a: db.Agent, schedules: Optional[List[db.Schedule]] = None) -> dict:
    out = {"id": a.id, "name": a.name, "status": a.status, "definition": a.definition, "created_at": _iso(a.created_at), "updated_at": _iso(a.updated_at)}
    if schedules is not None:
        out["schedules"] = [schedule_out(s) for s in schedules]
    return out


def schedule_out(s: db.Schedule) -> dict:
    return {
        "id": s.id, "agent_id": s.agent_id, "label": s.label, "cron": s.cron, "timezone": s.timezone, "task": s.task, "enabled": s.enabled,
        "next_run_at": _iso(s.next_run_at), "last_run_at": _iso(s.last_run_at), "last_status": s.last_status,
        "last_conversation_id": s.last_conversation_id, "notify": s.notify,
    }


def new_schedule(agent_id: str, spec: ScheduleSpec) -> db.Schedule:
    return db.Schedule(
        agent_id=agent_id, label=spec.label, cron=spec.cron, timezone=spec.timezone, task=spec.task, enabled=spec.enabled,
        next_run_at=next_run(spec.cron, spec.timezone) if spec.enabled else None,
    )


async def _agent(s, agent_id: str) -> db.Agent:
    a = await s.get(db.Agent, agent_id)
    if a is None:
        raise HTTPException(404, "No agent with this id. List the agents with GET /v1/agents.")
    return a


async def _schedules(s, agent_id: str) -> List[db.Schedule]:
    return list((await s.execute(select(db.Schedule).where(db.Schedule.agent_id == agent_id).order_by(db.Schedule.label))).scalars().all())


# --- the builder --------------------------------------------------------------------------------------------------


@router.post("/agents/design")
async def design_agent(body: DesignBody, request: Request) -> dict:
    """A plain-language requirement -> numbered requirements, a full design and schedules (nothing is saved). Save it
    with POST /v1/agents, or PUT /v1/agents/{id} when changing an agent."""
    current = None
    if body.agent_id:
        async with db.sessions()() as s:
            current = AgentDefinition.model_validate((await _agent(s, body.agent_id)).definition)
    rt = runtime(request)
    try:
        llm = rt.s.llm_factory()
        out, res = await builder.design(llm, body.requirement, current, [a.model_dump() for a in body.answers])
    except LlmError as exc:
        raise HTTPException(503, f"The agent builder could not use its AI model: {exc}.") from exc
    await rt._spend(body.agent_id, None, "builder", llm.provider, res.model, res.usage)
    out["spend_usd"] = round(cost_usd(llm.provider, res.model, res.usage), 4)
    return out


# --- agents -------------------------------------------------------------------------------------------------------


@router.get("/agents")
async def list_agents() -> dict:
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.Agent).order_by(db.Agent.created_at))).scalars().all()
        return {"agents": [{"id": a.id, "name": a.name, "status": a.status, "goal": a.definition.get("goal", ""), "updated_at": _iso(a.updated_at)} for a in rows]}


@router.post("/agents", status_code=201)
async def create_agent(body: AgentBody) -> dict:
    async with db.sessions()() as s:
        a = db.Agent(name=body.definition.name, definition=body.definition.model_dump())
        s.add(a)
        await s.flush()
        for spec in body.schedules:
            s.add(new_schedule(a.id, spec))
        await s.commit()
        return agent_out(a, await _schedules(s, a.id))


@router.get("/agents/{agent_id}")
async def get_agent(agent_id: str) -> dict:
    async with db.sessions()() as s:
        a = await _agent(s, agent_id)
        return agent_out(a, await _schedules(s, a.id))


@router.put("/agents/{agent_id}")
async def update_agent(agent_id: str, body: AgentUpdate) -> dict:
    async with db.sessions()() as s:
        a = await _agent(s, agent_id)
        if body.definition is not None:
            a.definition, a.name = body.definition.model_dump(), body.definition.name
        if body.status is not None:
            a.status = body.status
        a.updated_at = db.now()
        await s.commit()
        return agent_out(a, await _schedules(s, a.id))


@router.delete("/agents/{agent_id}", status_code=204, response_class=Response)
async def delete_agent(agent_id: str) -> Response:
    """Deletes the agent, its schedules and conversations. Its predictions stay (the track record)."""
    async with db.sessions()() as s:
        a = await _agent(s, agent_id)
        conv_ids = select(db.Conversation.id).where(db.Conversation.agent_id == agent_id)
        await s.execute(delete(db.Message).where(db.Message.conversation_id.in_(conv_ids)))
        await s.execute(delete(db.Conversation).where(db.Conversation.agent_id == agent_id))
        await s.execute(delete(db.Schedule).where(db.Schedule.agent_id == agent_id))
        await s.delete(a)
        await s.commit()
    return Response(status_code=204)


# --- chat ---------------------------------------------------------------------------------------------------------


@router.post("/agents/{agent_id}/chat")
async def chat(agent_id: str, body: ChatBody, request: Request) -> dict:
    """One turn: the agent's answer, the steps it ran (which specialist, inputs, ok, time), the prediction report
    when one was made, why it stopped and what it cost."""
    async with db.sessions()() as s:
        a = await _agent(s, agent_id)
    try:
        r = await runtime(request).turn(a, body.message, body.conversation_id, channel="api")
    except LookupError as exc:
        raise HTTPException(404, "No conversation with this id for this agent. Leave conversation_id out to start a new one.") from exc
    return {
        "reply": r.reply, "conversation_id": r.conversation_id, "stopped": r.stopped, "rounds": r.rounds, "steps": r.steps,
        "report": r.report, "spend_usd": round(r.spend_usd, 4), "removed_numbers": r.removed_numbers,
    }


@router.get("/agents/{agent_id}/conversations")
async def conversations(agent_id: str, limit: int = 50) -> dict:
    async with db.sessions()() as s:
        await _agent(s, agent_id)
        rows = (
            await s.execute(
                select(db.Conversation).where(db.Conversation.agent_id == agent_id).order_by(db.Conversation.created_at.desc()).limit(max(1, min(limit, 500)))
            )
        ).scalars().all()
        return {"conversations": [{"id": c.id, "title": c.title, "channel": c.channel, "created_at": _iso(c.created_at)} for c in rows]}


@router.get("/conversations/{conversation_id}")
async def conversation(conversation_id: str) -> dict:
    async with db.sessions()() as s:
        c = await s.get(db.Conversation, conversation_id)
        if c is None:
            raise HTTPException(404, "No conversation with this id.")
        msgs = (await s.execute(select(db.Message).where(db.Message.conversation_id == c.id).order_by(db.Message.created_at))).scalars().all()
        return {
            "id": c.id, "agent_id": c.agent_id, "title": c.title, "channel": c.channel, "created_at": _iso(c.created_at),
            "messages": [{"role": m.role, "content": m.content, "steps": m.trace, "report": m.report, "created_at": _iso(m.created_at)} for m in msgs],
        }


@router.delete("/conversations/{conversation_id}", status_code=204, response_class=Response)
async def delete_conversation(conversation_id: str) -> Response:
    async with db.sessions()() as s:
        c = await s.get(db.Conversation, conversation_id)
        if c is None:
            raise HTTPException(404, "No conversation with this id.")
        await s.execute(delete(db.Message).where(db.Message.conversation_id == c.id))
        await s.delete(c)
        await s.commit()
    return Response(status_code=204)


# --- spend --------------------------------------------------------------------------------------------------------


@router.get("/agents/{agent_id}/spend")
async def spend(agent_id: str) -> dict:
    async with db.sessions()() as s:
        a = await _agent(s, agent_id)
    d = AgentDefinition.model_validate(a.definition)
    state = await budget_mod.check(agent_id, d.budget)
    since = budget_mod.period_start(d.budget)
    async with db.sessions()() as s:
        rows = (
            await s.execute(
                select(db.Spend.purpose, db.Spend.model, func.count(), func.sum(db.Spend.input_tokens), func.sum(db.Spend.output_tokens), func.sum(db.Spend.cost_usd))
                .where(db.Spend.agent_id == agent_id, db.Spend.created_at >= since)
                .group_by(db.Spend.purpose, db.Spend.model)
            )
        ).all()
    return {
        "period": d.budget.period, "since": since.isoformat(), "limit_usd": d.budget.limit_usd, "spent_usd": round(state.spent_usd, 4),
        "left_usd": round(max(0.0, d.budget.limit_usd - state.spent_usd), 4), "allowed": state.allowed,
        "by_use": [{"purpose": p, "model": m, "calls": n, "input_tokens": int(i or 0), "output_tokens": int(o or 0), "cost_usd": round(float(c or 0), 4)} for p, m, n, i, o, c in rows],
    }


# --- schedules ----------------------------------------------------------------------------------------------------


@router.get("/agents/{agent_id}/schedules")
async def list_schedules(agent_id: str) -> dict:
    async with db.sessions()() as s:
        await _agent(s, agent_id)
        return {"schedules": [schedule_out(x) for x in await _schedules(s, agent_id)]}


@router.post("/agents/{agent_id}/schedules", status_code=201)
async def create_schedule(agent_id: str, spec: ScheduleSpec) -> dict:
    async with db.sessions()() as s:
        await _agent(s, agent_id)
        row = new_schedule(agent_id, spec)
        s.add(row)
        await s.commit()
        return schedule_out(row)


async def _schedule(s, schedule_id: str) -> db.Schedule:
    row = await s.get(db.Schedule, schedule_id)
    if row is None:
        raise HTTPException(404, "No schedule with this id.")
    return row


@router.put("/schedules/{schedule_id}")
async def update_schedule(schedule_id: str, body: ScheduleUpdate) -> dict:
    async with db.sessions()() as s:
        row = await _schedule(s, schedule_id)
        merged = {"label": row.label, "cron": row.cron, "timezone": row.timezone, "task": row.task, "enabled": row.enabled}
        merged.update({k: v for k, v in body.model_dump().items() if v is not None})
        try:
            spec = ScheduleSpec.model_validate(merged)
        except ValidationError as exc:
            raise HTTPException(422, f"The schedule was not changed: {exc.errors()[0]['msg']}") from exc
        timing_changed = (spec.cron, spec.timezone, spec.enabled) != (row.cron, row.timezone, row.enabled)
        row.label, row.cron, row.timezone, row.task, row.enabled = spec.label, spec.cron, spec.timezone, spec.task, spec.enabled
        if timing_changed:
            row.next_run_at = next_run(spec.cron, spec.timezone) if spec.enabled else None
        if body.notify is not None:
            row.notify = list(dict.fromkeys(body.notify))
        await s.commit()
        return schedule_out(row)


@router.delete("/schedules/{schedule_id}", status_code=204, response_class=Response)
async def delete_schedule(schedule_id: str) -> Response:
    async with db.sessions()() as s:
        await s.delete(await _schedule(s, schedule_id))
        await s.commit()
    return Response(status_code=204)


@router.post("/schedules/{schedule_id}/run")
async def run_now(schedule_id: str, request: Request) -> dict:
    """Runs the schedule's task now (its next regular time stays as it is) and gives the agent's answer."""
    async with db.sessions()() as s:
        await _schedule(s, schedule_id)
    r = await run_schedule(runtime(request), schedule_id, getattr(request.app.state, "notifier", None))
    async with db.sessions()() as s:
        row = await _schedule(s, schedule_id)
        out = schedule_out(row)
    if r is not None:
        out["run"] = {"reply": r.reply, "conversation_id": r.conversation_id, "stopped": r.stopped, "steps": r.steps, "report": r.report, "spend_usd": round(r.spend_usd, 4)}
    return out
