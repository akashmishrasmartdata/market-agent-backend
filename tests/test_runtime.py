"""The agent's turn loop: skills as tools, budget, step limit, failures, the number tracer, the disclaimer."""

from __future__ import annotations

import json

from sqlalchemy import func, select

from app import config, db
from app.agent import prompt
from app.agent.defaults import DEFAULT_AGENT
from app.agent.runtime import Runtime
from app.agent.skills import SKILLS, SkillContext, run_skill
from app.llm.base import LlmError, Usage

from . import fakes
from .conftest import run


async def make_agent(status: str = "active", **changes) -> db.Agent:
    d = DEFAULT_AGENT.model_validate({**DEFAULT_AGENT.model_dump(), **changes}).model_dump()
    async with db.sessions()() as s:
        a = db.Agent(name=d["name"], definition=d, status=status)
        s.add(a)
        await s.commit()
        return a


async def count(model) -> int:
    async with db.sessions()() as s:
        return (await s.execute(select(func.count()).select_from(model))).scalar_one()


def last_tool_results(messages) -> list:
    return [b for b in messages[-1]["content"] if b.get("type") == "tool_result"]


def test_prediction_turn_runs_the_report_and_adds_the_disclaimer():
    def answer(messages):
        data = json.loads(last_tool_results(messages)[0]["content"])
        rows = dict(data["table"])
        return f"Nifty 50 for {rows['Prediction period']}: predicted close {rows['Predicted close']}, direction {rows['Market direction']}."

    llm = fakes.ScriptLLM([{"calls": [("report.market_prediction", {"symbol": "Nifty 50", "horizon_days": 1})]}, answer])

    async def go():
        a = await make_agent()
        r = await Runtime(fakes.services(llm=llm)).turn(a, "Predict Nifty for tomorrow")
        return r, await count(db.Prediction), await count(db.Message), await count(db.Spend)

    r, n_pred, n_msg, n_spend = run(go())
    assert r.stopped == "reply" and r.rounds == 2
    assert r.steps[0]["skill"] == "report.market_prediction" and r.steps[0]["agent"] == "Recommendation Agent" and r.steps[0]["ok"]
    assert r.report["symbol"] == "^NSEI" and r.report["direction"] == "bullish"
    assert "predicted close" in r.reply and r.reply.rstrip().endswith("not investment advice._")
    assert r.removed_numbers == []
    assert (n_pred, n_msg, n_spend) == (1, 2, 2)
    assert r.spend_usd > 0
    # Only the agent's skills are offered, as provider-safe tool names; the turn starts with the time line.
    assert "report__market_prediction" in llm.seen[0]["tools"]
    assert llm.seen[0]["messages"][-1]["content"].startswith("[Now: ")


def test_untraceable_numbers_are_rewritten_once():
    llm = fakes.ScriptLLM(["Nifty will reach 99,999 next week.", "I can't give a level without a forecast; ask me to run one."])

    async def go():
        return await Runtime(fakes.services(llm=llm)).turn(await make_agent(), "Where will Nifty go?")

    r = run(go())
    assert r.reply == "I can't give a level without a forecast; ask me to run one."
    assert "99,999" in llm.seen[1]["messages"][-1]["content"]  # the repair request names the number


def test_numbers_that_stay_untraceable_are_removed():
    llm = fakes.ScriptLLM(["Nifty will reach 99,999. Stay careful.", "Still 99,999. Stay careful."])

    async def go():
        return await Runtime(fakes.services(llm=llm)).turn(await make_agent(), "Where will Nifty go?")

    r = run(go())
    assert "99,999" not in r.reply and "Stay careful." in r.reply and r.removed_numbers == ["99,999"]


def test_budget_stops_the_loop_but_keeps_the_computed_report():
    llm = fakes.ScriptLLM([{"calls": [("report.market_prediction", {"symbol": "^NSEI"})]}, "never reached"])

    async def go():
        a = await make_agent(budget={"period": "day", "limit_usd": 0.01, "timezone": "Asia/Kolkata"})
        return await Runtime(fakes.services(llm=llm)).turn(a, "Predict Nifty")

    r = run(go())
    assert r.stopped == "budget" and "daily budget" in r.reply
    assert "- Predicted close:" in r.reply  # the code-made table is still given
    assert len(llm.seen) == 1


def test_no_budget_left_means_no_llm_call():
    llm = fakes.ScriptLLM([])

    async def go():
        a = await make_agent()
        async with db.sessions()() as s:
            s.add(db.Spend(agent_id=a.id, provider="anthropic", model="claude-opus-5-5", cost_usd=51.0))
            await s.commit()
        return await Runtime(fakes.services(llm=llm)).turn(a, "Hi")

    r = run(go())
    assert r.stopped == "budget" and "monthly budget (US$51.00 of US$50.00)" in r.reply and llm.seen == []


def test_paused_agent_does_not_answer():
    llm = fakes.ScriptLLM([])
    r = run(_turn(llm, status="paused"))
    assert r.stopped == "paused" and llm.seen == []


async def _turn(llm, status="active", message="Hi", conversation_id=None, **services):
    a = await make_agent(status=status)
    return await Runtime(fakes.services(llm=llm, **services)).turn(a, message, conversation_id)


def test_unknown_skill_and_bad_inputs_come_back_as_errors():
    llm = fakes.ScriptLLM([{"calls": [("trade.place_order", {"symbol": "TCS.NS"}), ("market.quote", {}), ("market.quote", {"symbol": "BAD.NS"})]}, "I could not read those."])
    r = run(_turn(llm))
    assert [s["ok"] for s in r.steps] == [False, False, False]
    texts = [b["content"] for b in last_tool_results(llm.seen[1]["messages"])]
    assert "not one of this agent's skills" in texts[0]
    assert "missing input 'symbol'" in texts[1]
    assert "no price history for BAD.NS" in texts[2]
    assert r.reply == "I could not read those."


def test_step_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_ROUNDS", 2)
    quote = {"calls": [("market.quote", {"symbol": "TCS.NS"})]}
    llm = fakes.ScriptLLM([quote, quote, {"calls": [("market.quote", {"symbol": "TCS.NS"})], "text": "TCS data is above."}])
    r = run(_turn(llm))
    assert r.stopped == "max_rounds" and r.rounds == 3 and r.reply == "TCS data is above."
    # The last round's results carry the "no tool calls left" note.
    assert llm.seen[2]["messages"][-1]["content"][-1] == {"type": "text", "text": prompt.NO_STEPS_LEFT}


def test_llm_failure_midway_still_gives_the_report_table():
    llm = fakes.ScriptLLM([{"calls": [("report.market_prediction", {"symbol": "gold", "horizon_days": 5})]}, LlmError("the Anthropic API is rate-limiting this key")])
    r = run(_turn(llm))
    assert r.stopped == "llm_error" and "rate-limiting" in r.reply and "- Market direction:" in r.reply
    assert r.report["symbol"] == "GC=F" and r.report["horizon_days"] == 5


def test_earlier_turns_are_replayed_as_text():
    llm = fakes.ScriptLLM(["Hello, I follow the Indian market.", "You asked about the market."])

    async def go():
        a = await make_agent()
        rt = Runtime(fakes.services(llm=llm))
        first = await rt.turn(a, "Hi")
        return await rt.turn(a, "What did I ask?", first.conversation_id)

    run(go())
    msgs = llm.seen[1]["messages"]
    assert msgs[0]["content"] == "Hi" and msgs[1] == {"role": "assistant", "content": "Hello, I follow the Indian market."}
    assert msgs[2]["content"].endswith("What did I ask?")


def test_news_falls_back_to_the_llm_when_finbert_is_off():
    llm = fakes.ScriptLLM(json_data={"items": [{"i": 0, "label": "positive", "score": 0.8}, {"i": 1, "label": "neutral", "score": 0.0}]})
    spent = []

    async def rec(purpose, provider, model, usage):
        spent.append(purpose)

    ctx = SkillContext(market=fakes.FakeMarket(), news=fakes.FakeNews(), ml=fakes.FakeML(finbert=False), llm=llm, record_spend=rec)
    import asyncio

    res = asyncio.run(run_skill(SKILLS["news.sentiment"], ctx, {"symbol": "RELIANCE.NS"}))
    assert res.ok and res.data["scored_by"].startswith("llm:fake-1")
    assert [h["label"] for h in res.data["headlines"]] == ["positive", "neutral"] and spent == ["sentiment"]


def test_a_failing_ml_server_is_explained_not_invented():
    ml = fakes.FakeML()
    ml.down = True
    llm = fakes.ScriptLLM([{"calls": [("prediction.price_forecast", {"symbol": "TCS.NS"})]}, "The forecast is not available right now."])
    r = run(_turn(llm, ml=ml))
    assert r.steps[0]["ok"] is False and "could not be reached" in r.steps[0]["summary"]
    assert r.reply == "The forecast is not available right now."  # no prediction ran: no disclaimer needed


def test_usage_cost_is_recorded_per_call():
    from app.llm.pricing import cost_usd

    assert cost_usd("anthropic", "claude-opus-5-5", Usage(1_000_000, 0)) == 4.0
    assert cost_usd("ollama", "qwen3:8b", Usage(1_000_000, 1_000_000)) == 0.0
