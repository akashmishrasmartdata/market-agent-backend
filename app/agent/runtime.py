"""
One turn of an agent, the same loop as a SmartAgentic staff agent:

  1. paused? budget left?                                  (code)
  2. the Supervisor (LLM) reads the request and the history, and calls skills (tools), several at once if independent
  3. the skills run (each with a timeout, never raising); results go back; up to AGENT_MAX_ROUNDS rounds
  4. the budget is checked again before every LLM call
  5. the answer's numbers are traced to the tool results; untraceable ones are rewritten once, else removed
  6. the disclaimer is added to any answer built on a prediction; messages, steps, report and spend are saved
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional

from sqlalchemy import select

from .. import config, db, predictions, validation
from ..llm import LLM, LlmError
from ..llm.base import ToolResult, ToolSpec, Usage
from ..llm.pricing import cost_usd
from . import budget as budget_mod
from . import prompt as prompt_mod
from . import tracer
from .skills import GROUPS, SKILLS, Skill, SkillContext, SkillResult, run_skill, skill_id_of
from .types import AgentDefinition

PREDICTION_SKILLS = {"prediction.price_forecast", "prediction.direction", "prediction.ai_signal", "report.market_prediction", "report.watchlist_scan"}


@dataclass
class TurnResult:
    reply: str
    conversation_id: str
    steps: List[dict] = field(default_factory=list)
    report: Optional[dict] = None
    stopped: str = "reply"  # reply | max_rounds | budget | paused | llm_error | refusal
    spend_usd: float = 0.0
    rounds: int = 0
    removed_numbers: List[str] = field(default_factory=list)


@dataclass
class Services:
    market: Any
    news: Any
    ml: Any
    llm_factory: Callable[[], LLM]
    feed: Any = None  # live trades pushed to dashboards (market.feed.UpstoxFeed), with Upstox only
    notifier: Any = None  # app/notify.py: Telegram, email, WhatsApp (alerts and scheduled reports)
    options: Any = None  # market.options.OptionChains, with Upstox only
    # Built on the clients above by services.with_engines() when not given (create_app does it):
    events: Any = None  # market.events.EventsCalendar: restriction(symbol, instrument_kind, now) for the trading engine
    fundamentals: Any = None  # analysis.fundamentals.FundamentalHealth: score(symbol) 0-100
    sentiment: Any = None  # market.sentiment.NewsSentiment: score(symbol) -1..1, shock(symbol)


def offered_skills(d: AgentDefinition) -> List[Skill]:
    return [SKILLS[s] for s in d.role.skills if s in SKILLS]


class Runtime:
    def __init__(self, services: Services) -> None:
        self.s = services

    # --- database helpers (short sessions: never held open during an LLM call) ------------------------------------

    async def _conversation(self, agent_id: str, conversation_id: Optional[str], channel: str, first: str) -> str:
        async with db.sessions()() as s:
            if conversation_id:
                conv = await s.get(db.Conversation, conversation_id)
                if conv is None or conv.agent_id != agent_id:
                    raise LookupError("conversation not found for this agent")
                return conv.id
            conv = db.Conversation(agent_id=agent_id, channel=channel, title=first[:120])
            s.add(conv)
            await s.commit()
            return conv.id

    async def _history(self, conversation_id: str) -> List[db.Message]:
        async with db.sessions()() as s:
            rows = (
                await s.execute(
                    select(db.Message).where(db.Message.conversation_id == conversation_id).order_by(db.Message.created_at.desc()).limit(config.HISTORY_MESSAGES)
                )
            ).scalars().all()
        return list(reversed(rows))

    async def _save(self, conversation_id: str, user: str, result: TurnResult) -> None:
        async with db.sessions()() as s:
            s.add(db.Message(conversation_id=conversation_id, role="user", content=user))
            await s.flush()
            s.add(db.Message(conversation_id=conversation_id, role="assistant", content=result.reply, trace=result.steps, report=result.report, created_at=db.now()))
            await s.commit()

    async def _spend(self, agent_id: Optional[str], conversation_id: Optional[str], purpose: str, provider: str, model: str, usage: Usage) -> float:
        cost = cost_usd(provider, model, usage)
        async with db.sessions()() as s:
            s.add(
                db.Spend(
                    agent_id=agent_id, conversation_id=conversation_id, purpose=purpose, provider=provider, model=model,
                    input_tokens=usage.input_tokens, output_tokens=usage.output_tokens, cache_read_tokens=usage.cache_read_tokens,
                    cache_write_tokens=usage.cache_write_tokens, cost_usd=cost,
                )
            )
            await s.commit()
        return cost

    # --- the turn ---------------------------------------------------------------------------------------------------

    async def turn(self, agent: db.Agent, message: str, conversation_id: Optional[str] = None, channel: str = "web") -> TurnResult:
        d = AgentDefinition.model_validate(agent.definition)
        conv_id = await self._conversation(agent.id, conversation_id, channel, message)
        result = TurnResult(reply="", conversation_id=conv_id)
        try:
            await self._run(agent, d, message, channel, result)
        finally:
            await self._save(conv_id, message, result)
        return result

    async def _run(self, agent: db.Agent, d: AgentDefinition, message: str, channel: str, result: TurnResult) -> None:
        if agent.status != "active":
            result.reply, result.stopped = "This agent is paused. Its owner can switch it back on.", "paused"
            return
        state = await budget_mod.check(agent.id, d.budget)
        if not state.allowed:
            result.reply, result.stopped = state.message(), "budget"
            return
        try:
            llm = self.s.llm_factory()
        except LlmError as exc:
            result.reply, result.stopped = f"I can't think right now: {exc}.", "llm_error"
            return

        async def record(purpose: str, provider: str, model: str, usage: Usage) -> None:
            result.spend_usd += await self._spend(agent.id, result.conversation_id, purpose, provider, model, usage)

        async def save_prediction(p: dict) -> None:
            await predictions.save(agent.id, p)

        ctx = SkillContext(
            market=self.s.market, news=self.s.news, ml=self.s.ml, llm=llm, agent_id=agent.id, watchlist=d.watchlist,
            min_confidence=d.guardrails.min_confidence_for_signal, save_prediction=save_prediction,
            track_record=predictions.track_record, record_spend=record, validation_report=validation.latest_report, options=self.s.options,
        )
        skills = offered_skills(d)
        by_tool = {s.tool_name: s for s in skills}
        tools = [ToolSpec(name=s.tool_name, description=f"[{s.group}] {s.description}", input_schema=s.input_schema) for s in skills]
        system = prompt_mod.system_prompt(d, skills)

        # Earlier turns as plain text (their tool calls and thinking are not replayed); it must start with the person.
        messages: List[Any] = [{"role": m.role, "content": m.content} for m in await self._history(result.conversation_id) if m.role in ("user", "assistant")]
        while messages and messages[0]["role"] != "user":
            messages.pop(0)
        asked = prompt_mod.turn_text(message, channel)
        messages.append(llm.user_message(asked))
        # Numbers the answer may use: the request (with its time line), earlier turns (already traced), tool results.
        sources: List[str] = [asked] + [m["content"] for m in messages[:-1]]
        used: set = set()
        step_no = 0
        semaphore = asyncio.Semaphore(max(1, config.MAX_PARALLEL_CALLS))

        async def call(c) -> tuple:
            nonlocal step_no
            step_no += 1
            n = step_no
            skill: Optional[Skill] = by_tool.get(c.name)
            t0 = time.monotonic()
            if c.error:
                res = SkillResult(False, {"error": c.error}, f"ERROR: {c.error}")
            elif skill is None:
                res = SkillResult(False, {"error": "unknown skill"}, f"ERROR: {skill_id_of(c.name)} is not one of this agent's skills")
            else:
                async with semaphore:
                    res = await run_skill(skill, ctx, c.args)
            step = {
                "n": n, "skill": skill.id if skill else skill_id_of(c.name), "agent": GROUPS[skill.group] if skill else None, "args": c.args,
                "ok": res.ok, "ms": int((time.monotonic() - t0) * 1000), "summary": res.text[:300],
            }
            return c, res, step

        final_text = ""
        for round_no in range(config.MAX_ROUNDS + 1):
            if round_no > 0:
                state = await budget_mod.check(agent.id, d.budget)
                if not state.allowed:
                    result.stopped = "budget"
                    final_text = state.message()
                    break
            try:
                step = await llm.step(system, messages, tools)
            except LlmError as exc:
                result.stopped = "llm_error"
                final_text = f"I could not finish: {exc}."
                break
            result.rounds = round_no + 1
            await record("turn", llm.provider, step.model, step.usage)
            messages.append(step.assistant_message)
            if step.refused:
                result.stopped, final_text = "refusal", step.text
                break
            if not step.calls:
                final_text = step.text
                break
            if round_no == config.MAX_ROUNDS:
                # The model still wants tools after its last round: answer with what it said, or stop.
                result.stopped = "max_rounds"
                final_text = step.text or "I could not finish this within my step limit."
                break
            outcomes = await asyncio.gather(*(call(c) for c in step.calls))
            results = []
            for c, res, st in outcomes:
                result.steps.append({**st, "round": round_no + 1})
                results.append(ToolResult(call_id=c.id, text=res.text, is_error=not res.ok))
                sources.append(res.text)
                if res.ok and st["skill"] in PREDICTION_SKILLS:
                    used.add(st["skill"])
                if res.report is not None:
                    result.report = res.report
            note = prompt_mod.NO_STEPS_LEFT if round_no == config.MAX_ROUNDS - 1 else None
            messages.append(llm.tool_results_message(results, note))

        if result.stopped in ("llm_error", "budget") and result.report:
            # The numbers were already computed in code: give them even without the LLM's words.
            final_text += "\n\n" + "\n".join(f"- {k}: {v}" for k, v in result.report["table"])
        if result.stopped == "reply" and final_text:
            final_text = await self._traced(llm, system, messages, tools, final_text, sources, result, record)
        if used and "not investment advice" not in final_text.lower():
            final_text = final_text.rstrip() + f"\n\n_{d.guardrails.disclaimer}_"
        result.reply = final_text.strip() or "I have no answer for that."

    async def _traced(self, llm: LLM, system: str, messages: List[Any], tools: List[ToolSpec], text: str, sources: List[str], result: TurnResult, record) -> str:
        bad = tracer.untraced(text, sources)
        if not bad:
            return text
        messages.append(llm.user_message(prompt_mod.repair_text(bad)))
        try:
            step = await llm.step(system, messages, tools)
            await record("turn", llm.provider, step.model, step.usage)
            messages.append(step.assistant_message)
            if step.text and not step.calls and not step.refused:
                still = tracer.untraced(step.text, sources)
                if not still:
                    return step.text
                result.removed_numbers = still
                return tracer.drop_sentences(step.text, still) + "\n\n(Some figures were removed because no tool produced them.)"
        except LlmError:
            pass
        result.removed_numbers = bad
        return tracer.drop_sentences(text, bad) + "\n\n(Some figures were removed because no tool produced them.)"
