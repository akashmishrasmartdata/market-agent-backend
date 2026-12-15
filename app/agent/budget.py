"""The agent's LLM budget per day / week / month, enforced in code before every LLM call (like the staff agents)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional
from zoneinfo import ZoneInfo

from sqlalchemy import func, select

from .. import db
from .types import Budget


def period_start(budget: Budget, now: Optional[datetime] = None) -> datetime:
    local = (now or datetime.now(timezone.utc)).astimezone(ZoneInfo(budget.timezone))
    start = local.replace(hour=0, minute=0, second=0, microsecond=0)
    if budget.period == "week":
        start -= timedelta(days=start.weekday())
    elif budget.period == "month":
        start = start.replace(day=1)
    return start.astimezone(timezone.utc)


ADJECTIVE = {"day": "daily", "week": "weekly", "month": "monthly"}


@dataclass
class BudgetState:
    allowed: bool
    spent_usd: float
    limit_usd: float
    period: str

    def message(self) -> str:
        return (
            f"This agent has used its {ADJECTIVE[self.period]} budget (US${self.spent_usd:.2f} of US${self.limit_usd:.2f}). "
            "It will answer again when the next period starts, or when the owner raises the budget."
        )


async def check(agent_id: str, budget: Budget, now: Optional[datetime] = None) -> BudgetState:
    since = period_start(budget, now)
    async with db.sessions()() as s:
        spent = (await s.execute(select(func.coalesce(func.sum(db.Spend.cost_usd), 0.0)).where(db.Spend.agent_id == agent_id, db.Spend.created_at >= since))).scalar_one()
    spent = float(spent or 0.0)
    return BudgetState(allowed=spent < budget.limit_usd, spent_usd=spent, limit_usd=budget.limit_usd, period=budget.period)
