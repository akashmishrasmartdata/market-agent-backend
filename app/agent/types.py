"""
An agent's design, the same parts as a SmartAgentic staff agent: goal, role (which skills = which specialist agents it
may use), instructions, guardrails, budget, written rules, numbered requirements (R1, R2, ...) and schedules. Stored
as JSON on the agent row and validated on every write.
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional
from zoneinfo import ZoneInfo

from croniter import croniter
from pydantic import BaseModel, Field, field_validator


def _tz(value: str) -> str:
    try:
        ZoneInfo(value)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"unknown timezone {value!r} (e.g. Asia/Kolkata)") from exc
    return value


class Role(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    # Skill ids ("market.quote", "report.market_prediction", ...): what the agent may do. app/agent/skills.py.
    skills: List[str] = Field(min_length=1, max_length=60)
    data_scope: str = Field(default="", max_length=1000, description="What data it reads, in words")


class Guardrails(BaseModel):
    denied_topics: List[str] = Field(default_factory=list, max_length=30)
    # No buy / sell signal below this confidence (decided in code, app/analysis/report.py).
    min_confidence_for_signal: Literal["low", "medium", "high"] = "medium"
    # Paper trading only: the agent never places, and has no skill to place, real orders.
    paper_trading_only: Literal[True] = True
    disclaimer: str = Field(
        default="Model output for research and paper trading only, not investment advice.", max_length=500
    )


class Budget(BaseModel):
    period: Literal["day", "week", "month"] = "month"
    limit_usd: float = Field(default=50.0, gt=0, le=100000)
    timezone: str = "Asia/Kolkata"

    @field_validator("timezone")
    @classmethod
    def valid_tz(cls, v: str) -> str:
        return _tz(v)


class RuleDoc(BaseModel):
    """A rule the owner wrote ("never call a stock bullish when its risk level is high"): goes into every turn."""

    id: str = Field(min_length=1, max_length=40)
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2000)
    enabled: bool = True


class Requirement(BaseModel):
    id: str = Field(pattern=r"^R\d{1,3}$")
    text: str = Field(min_length=1, max_length=1000)
    covered_by: List[str] = Field(default_factory=list, description='"skill:<id>", "schedule:<label>", "guardrail:<name>", "goal"')
    status: Literal["done", "partial", "cannot", "needs_answer"] = "done"
    how: str = Field(default="", max_length=1000)


class ScheduleSpec(BaseModel):
    label: str = Field(min_length=1, max_length=200)
    cron: str = Field(min_length=9, max_length=100, description="Five fields: minute hour day month weekday")
    timezone: str = "Asia/Kolkata"
    task: str = Field(min_length=1, max_length=2000, description="What the agent is asked at that time")
    enabled: bool = True

    @field_validator("cron")
    @classmethod
    def valid_cron(cls, v: str) -> str:
        v = " ".join(v.split())
        if len(v.split(" ")) != 5 or not croniter.is_valid(v):
            raise ValueError(f"not a valid 5-field cron expression: {v!r}")
        return v

    @field_validator("timezone")
    @classmethod
    def valid_tz(cls, v: str) -> str:
        return _tz(v)


class AgentDefinition(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    goal: str = Field(min_length=1, max_length=2000)
    role: Role
    instructions: List[str] = Field(default_factory=list, max_length=40)
    guardrails: Guardrails = Field(default_factory=Guardrails)
    budget: Budget = Field(default_factory=Budget)
    rules: List[RuleDoc] = Field(default_factory=list, max_length=40)
    requirements: List[Requirement] = Field(default_factory=list, max_length=60)
    # Instruments it follows by default (Yahoo symbols): scans and daily reports use them when none is named.
    watchlist: List[str] = Field(default_factory=list, max_length=50)
    default_horizon_days: int = Field(default=1, ge=1, le=30)


def next_run(cron: str, tz: str, after: Optional[datetime] = None) -> datetime:
    """The next time a schedule fires, as an aware UTC datetime."""
    from datetime import timezone

    base = (after or datetime.now(timezone.utc)).astimezone(ZoneInfo(tz))
    return croniter(cron, base).get_next(datetime).astimezone(timezone.utc)
