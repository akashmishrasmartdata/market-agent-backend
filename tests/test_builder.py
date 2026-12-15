"""The builder: the LLM proposes, code keeps only what holds (skills exist, cron valid, symbols well-formed)."""

from __future__ import annotations

from app.agent import builder
from app.agent.skills import SKILLS
from app.agent.types import AgentDefinition


def proposal(**design) -> dict:
    d = {
        "name": "Bank Nifty watcher", "goal": "Daily Bank Nifty outlook", "role_title": "banking analyst",
        "skills": ["report.market_prediction", "news.sentiment", "trade.place_order"], "instructions": ["Keep it short."],
        "min_confidence": "high", "denied_topics": ["real orders"], "budget_period": "week", "budget_limit_usd": 10,
        "rules": [{"title": "Risk first", "text": "Lead with the risk level."}], "watchlist": ["bank nifty", "HDFCBANK.NS", "not a symbol!"],
        "default_horizon_days": 5,
        "schedules": [
            {"label": "Morning", "cron": "45 8 * * 1-5", "timezone": "Asia/Kolkata", "task": "Bank Nifty outlook for today"},
            {"label": "Broken", "cron": "every morning", "timezone": "Asia/Kolkata", "task": "x"},
        ],
    }
    d.update(design)
    return {
        "understanding": {
            "summary": "A daily Bank Nifty outlook.",
            "requirements": [
                {"id": "R1", "text": "Daily Bank Nifty prediction", "covered_by": ["skill:report.market_prediction", "schedule:Morning"], "status": "done", "how": "report each morning"},
                {"id": "R7", "text": "Place trades automatically", "covered_by": [], "status": "cannot", "how": "paper trading only"},
            ],
        },
        "design": d,
        "questions": [],
    }


def test_compose_keeps_what_holds_and_says_what_it_dropped():
    out = builder.compose(proposal())
    d = AgentDefinition.model_validate(out["definition"])
    assert d.role.skills == ["report.market_prediction", "news.sentiment"]
    assert d.watchlist == ["^NSEBANK", "HDFCBANK.NS"]
    assert d.guardrails.min_confidence_for_signal == "high" and d.guardrails.paper_trading_only is True
    assert d.budget.period == "week" and d.budget.limit_usd == 10 and d.default_horizon_days == 5
    assert [r.id for r in d.requirements] == ["R1", "R2"]  # renumbered in order
    assert [s["label"] for s in out["schedules"]] == ["Morning"]
    issues = " | ".join(out["issues"])
    assert "trade.place_order" in issues and "not a symbol!" in issues and "Broken" in issues
    assert out["ready"] is True


def test_open_questions_mean_not_ready():
    raw = proposal()
    raw["questions"] = [{"question": "Which horizon?", "options": ["1 day", "5 days"], "recommended": "1 day"}]
    out = builder.compose(raw)
    assert out["ready"] is False and out["questions"][0]["recommended"] == "1 day"


def test_a_requirement_naming_a_missing_skill_is_flagged():
    raw = proposal()
    raw["understanding"]["requirements"][0]["covered_by"].append("skill:risk.assess")
    out = builder.compose(raw)
    assert any("R1 names skills the agent does not have: skill:risk.assess" in i for i in out["issues"])


def test_empty_proposal_still_gives_a_valid_agent():
    out = builder.compose({"understanding": {}, "design": {}, "questions": []})
    d = AgentDefinition.model_validate(out["definition"])
    assert d.role.skills == ["report.market_prediction"] and d.budget.limit_usd == 50


def test_builder_prompt_lists_every_skill_and_the_answers():
    system = builder.builder_system()
    assert all(sid in system for sid in SKILLS)
    text = builder.design_prompt("Track gold", None, [{"question": "Horizon?", "answer": "5 days"}])
    assert "Horizon? -> 5 days" in text
