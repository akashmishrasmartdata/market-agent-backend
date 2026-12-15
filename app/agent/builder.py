"""
The agent builder, like the SmartAgentic "smartAgentic AI agent": a plain-language requirement in, numbered
requirements (R1, R2, ...) with what covers each, a full agent design and its schedules out, plus questions only where
it cannot decide (its own options, one recommended). The LLM proposes; code checks every part (skills exist, cron and
timezones are valid, symbols are well-formed, budget positive) and drops what does not hold, saying why.
"""

from __future__ import annotations

import json
from typing import List, Optional

from pydantic import ValidationError

from ..llm.base import LLM
from ..market import symbols
from .skills import GROUPS, SKILLS
from .types import AgentDefinition, Requirement, ScheduleSpec

DESIGN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["understanding", "design", "questions"],
    "properties": {
        "understanding": {
            "type": "object",
            "additionalProperties": False,
            "required": ["summary", "requirements"],
            "properties": {
                "summary": {"type": "string"},
                "requirements": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["id", "text", "covered_by", "status", "how"],
                        "properties": {
                            "id": {"type": "string"},
                            "text": {"type": "string"},
                            "covered_by": {"type": "array", "items": {"type": "string"}},
                            "status": {"type": "string", "enum": ["done", "partial", "cannot", "needs_answer"]},
                            "how": {"type": "string"},
                        },
                    },
                },
            },
        },
        "design": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "name", "goal", "role_title", "skills", "instructions", "min_confidence", "denied_topics", "budget_period",
                "budget_limit_usd", "rules", "watchlist", "default_horizon_days", "schedules",
            ],
            "properties": {
                "name": {"type": "string"},
                "goal": {"type": "string"},
                "role_title": {"type": "string"},
                "skills": {"type": "array", "items": {"type": "string"}},
                "instructions": {"type": "array", "items": {"type": "string"}},
                "min_confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "denied_topics": {"type": "array", "items": {"type": "string"}},
                "budget_period": {"type": "string", "enum": ["day", "week", "month"]},
                "budget_limit_usd": {"type": "number"},
                "rules": {
                    "type": "array",
                    "items": {"type": "object", "additionalProperties": False, "required": ["title", "text"], "properties": {"title": {"type": "string"}, "text": {"type": "string"}}},
                },
                "watchlist": {"type": "array", "items": {"type": "string"}},
                "default_horizon_days": {"type": "integer"},
                "schedules": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["label", "cron", "timezone", "task"],
                        "properties": {"label": {"type": "string"}, "cron": {"type": "string"}, "timezone": {"type": "string"}, "task": {"type": "string"}},
                    },
                },
            },
        },
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["question", "options", "recommended"],
                "properties": {"question": {"type": "string"}, "options": {"type": "array", "items": {"type": "string"}}, "recommended": {"type": "string"}},
            },
        },
    },
}


def builder_system() -> str:
    catalog = "\n".join(f"- {s.id} [{GROUPS[s.group]}]: {s.description}" for s in SKILLS.values())
    return (
        "You design stock market AI agents for the owner of this platform. An agent is a Supervisor that uses specialist "
        "agents through skills. You may only use these skills (exact ids):\n"
        f"{catalog}\n\n"
        "Rules:\n"
        "- Split the owner's requirement into numbered requirements R1, R2, ... For each, list what covers it "
        '("skill:<id>", "schedule:<label>", "guardrail:min_confidence_for_signal", "goal") and set status: done, partial, '
        "cannot (no skill can do it: say so in 'how', never pretend), or needs_answer (you need the owner's choice).\n"
        "- Give the agent only the skills its requirements need (report.market_prediction for any prediction or outlook).\n"
        "- Paper trading only: no agent ever places real orders; say 'cannot' for real trading.\n"
        f"- {symbols.symbol_hint()}\n"
        "- Schedules: 5-field cron in the owner's timezone (default Asia/Kolkata; Indian market hours are 09:15-15:30 on weekdays).\n"
        "- Budget: default month, 50 USD unless the owner says otherwise.\n"
        "- Ask a question only for what you cannot decide sensibly yourself; give 2-4 options and the one you recommend.\n"
        "- Write in plain English."
    )


def design_prompt(requirement: str, current: Optional[AgentDefinition], answers: Optional[List[dict]] = None) -> str:
    text = f"The owner's requirement:\n{requirement.strip()}\n"
    if answers:
        text += "\nThe owner's answers to your earlier questions (decided: do not ask them again):\n" + "\n".join(
            f"- {a.get('question', '').strip()} -> {a.get('answer', '').strip()}" for a in answers if a.get("answer")
        )
        text += "\n"
    if current is not None:
        text += "\nThe agent as it is now (change only what the requirement asks):\n" + json.dumps(current.model_dump(), ensure_ascii=False)
    return text


def compose(raw: dict) -> dict:
    """The LLM's proposal -> a valid AgentDefinition + schedules, with every dropped part listed in `issues`."""
    issues: List[str] = []
    u = raw.get("understanding") or {}
    d = raw.get("design") or {}
    skills = []
    for sid in d.get("skills") or []:
        if sid in SKILLS:
            skills.append(sid)
        else:
            issues.append(f"skill {sid!r} does not exist: left out")
    skills = list(dict.fromkeys(skills)) or ["report.market_prediction"]
    watch = []
    for w in d.get("watchlist") or []:
        hit = symbols.alias(w)
        sym = hit["symbol"] if hit else w.strip()
        if symbols.is_symbol(sym):
            watch.append(sym)
        else:
            issues.append(f"watchlist entry {w!r} is not a symbol: left out")
    requirements = []
    for i, r in enumerate(u.get("requirements") or [], start=1):
        try:
            req = Requirement.model_validate({**r, "id": f"R{i}"})
        except ValidationError:
            issues.append(f"requirement {i} was unreadable: left out")
            continue
        bad = [c for c in req.covered_by if c.startswith("skill:") and c[6:] not in skills]
        if bad:
            issues.append(f"R{i} names skills the agent does not have: {', '.join(bad)}")
        requirements.append(req)
    schedules = []
    for sch in d.get("schedules") or []:
        try:
            schedules.append(ScheduleSpec.model_validate({**sch, "enabled": True}))
        except ValidationError as exc:
            issues.append(f"schedule {sch.get('label')!r} left out: {exc.errors()[0]['msg']}")
    definition = {
        "name": (d.get("name") or "Stock market agent")[:200],
        "goal": (d.get("goal") or "Market predictions with their reasons")[:2000],
        "role": {"title": (d.get("role_title") or "market analyst")[:200], "skills": skills},
        "instructions": [x[:500] for x in (d.get("instructions") or [])][:40],
        "guardrails": {"min_confidence_for_signal": d.get("min_confidence") or "medium", "denied_topics": [x[:200] for x in (d.get("denied_topics") or [])][:30]},
        "budget": {"period": d.get("budget_period") or "month", "limit_usd": d.get("budget_limit_usd") if (d.get("budget_limit_usd") or 0) > 0 else 50},
        "rules": [{"id": f"rule-{i}", "title": r["title"][:200], "text": r["text"][:2000]} for i, r in enumerate(d.get("rules") or [], start=1) if r.get("title") and r.get("text")],
        "requirements": [r.model_dump() for r in requirements],
        "watchlist": list(dict.fromkeys(watch))[:50],
        "default_horizon_days": max(1, min(int(d.get("default_horizon_days") or 1), 30)),
    }
    try:
        agent = AgentDefinition.model_validate(definition)
    except ValidationError as exc:
        issues.append(f"the design was not valid: {exc.errors()[0]['msg']}")
        agent = None
    questions = [q for q in (raw.get("questions") or []) if q.get("question")]
    open_reqs = [r.id for r in requirements if r.status == "needs_answer"]
    return {
        "understanding": {"summary": u.get("summary", ""), "requirements": [r.model_dump() for r in requirements]},
        "definition": agent.model_dump() if agent else None,
        "schedules": [s.model_dump() for s in schedules],
        "questions": questions,
        "issues": issues,
        "ready": agent is not None and not questions and not open_reqs,
    }


async def design(llm: LLM, requirement: str, current: Optional[AgentDefinition] = None, answers: Optional[List[dict]] = None) -> tuple:
    """-> (the composed design, the LLM's JsonResult for its spend). Raises LlmError when the LLM cannot answer."""
    res = await llm.complete_json(builder_system(), design_prompt(requirement, current, answers), DESIGN_SCHEMA)
    return compose(res.data), res
