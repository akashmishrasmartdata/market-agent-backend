"""The HTTP API end to end, with the fakes behind it."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app

from . import fakes
from .conftest import KEY
from .test_builder import proposal


def default_agent_id(client) -> str:
    agents = client.get("/v1/agents", headers=KEY).json()["agents"]
    assert len(agents) == 1
    return agents[0]["id"]


def test_health_is_open_and_v1_needs_the_key(client, monkeypatch):
    h = client.get("/health").json()
    assert h["ok"] and h["database"] == "ok" and h["ml_server"]["reachable"] and h["paper_trading_only"]
    if h["database_kind"] == "mongodb":  # the startup check of the database (made when missing)
        assert h["database_setup"]["database"].startswith("market_agent") and h["database_setup"]["collections"] > 10
    else:
        assert h["database_setup"] is None
    assert client.get("/v1/agents").status_code == 401
    assert client.get("/v1/agents", headers={"X-API-Key": "wrong"}).status_code == 401
    monkeypatch.setenv("BACKEND_API_KEY", "")
    r = client.get("/v1/agents", headers=KEY)
    assert r.status_code == 503 and "BACKEND_API_KEY" in r.json()["detail"]


def test_the_default_agent_is_created_once(client):
    aid = default_agent_id(client)
    a = client.get(f"/v1/agents/{aid}", headers=KEY).json()
    assert a["name"] == "Stock Market Intelligence Agent" and a["status"] == "active"
    assert [r["id"] for r in a["definition"]["requirements"]][:3] == ["R1", "R2", "R3"]
    assert a["schedules"][0]["label"] == "Daily pre-market report" and a["schedules"][0]["enabled"] is False
    assert a["schedules"][0]["next_run_at"] is None


def test_skills_and_models(client):
    agents = {g["agent"]: [s["id"] for s in g["skills"]] for g in client.get("/v1/skills", headers=KEY).json()["agents"]}
    assert agents["Prediction Agent"] == ["prediction.price_forecast", "prediction.direction", "prediction.ai_signal"]
    assert len(agents) == 9
    assert client.get("/v1/models", headers=KEY).json()["models"][1]["status"] == "not_hosted"
    client.ml.down = True
    r = client.get("/v1/models", headers=KEY)
    assert r.status_code == 503 and "ML_FINANCE_TOKEN" in r.json()["detail"]


def test_chat_and_conversations(client):
    aid = default_agent_id(client)
    client.llm.steps = [{"calls": [("report.market_prediction", {"symbol": "RELIANCE.NS", "horizon_days": 1})]}, "Reliance: see the table."]
    r = client.post(f"/v1/agents/{aid}/chat", json={"message": "Predict Reliance for tomorrow"}, headers=KEY)
    assert r.status_code == 200
    body = r.json()
    assert body["stopped"] == "reply" and body["report"]["symbol"] == "RELIANCE.NS" and body["steps"][0]["agent"] == "Recommendation Agent"
    assert "beta_1y" in body["report"]["risk"]  # NSE stock: beta against the Nifty
    conv = client.get(f"/v1/conversations/{body['conversation_id']}", headers=KEY).json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"] and conv["messages"][1]["report"]["symbol"] == "RELIANCE.NS"
    assert client.get(f"/v1/agents/{aid}/conversations", headers=KEY).json()["conversations"][0]["id"] == body["conversation_id"]
    spend = client.get(f"/v1/agents/{aid}/spend", headers=KEY).json()
    assert spend["spent_usd"] > 0 and spend["by_use"][0]["calls"] == 2 and spend["allowed"]
    preds = client.get("/v1/predictions", params={"symbol": "reliance"}, headers=KEY).json()["predictions"]
    assert len(preds) == 1 and preds[0]["agent_id"] == aid and preds[0]["confidence"] in ("low", "medium", "high")
    # An unknown conversation id is a clear 404.
    r = client.post(f"/v1/agents/{aid}/chat", json={"message": "hi", "conversation_id": "nope"}, headers=KEY)
    assert r.status_code == 404
    assert client.delete(f"/v1/conversations/{body['conversation_id']}", headers=KEY).status_code == 204


def test_paused_agent(client):
    aid = default_agent_id(client)
    assert client.put(f"/v1/agents/{aid}", json={"status": "paused"}, headers=KEY).json()["status"] == "paused"
    assert client.post(f"/v1/agents/{aid}/chat", json={"message": "hi"}, headers=KEY).json()["stopped"] == "paused"


def test_design_then_create_then_change(client):
    client.llm.json_data = proposal()
    out = client.post("/v1/agents/design", json={"requirement": "Every weekday morning tell me where Bank Nifty is headed"}, headers=KEY).json()
    assert out["ready"] and out["definition"]["watchlist"] == ["^NSEBANK", "HDFCBANK.NS"] and out["spend_usd"] > 0
    created = client.post("/v1/agents", json={"definition": out["definition"], "schedules": out["schedules"]}, headers=KEY)
    assert created.status_code == 201
    a = created.json()
    assert a["name"] == "Bank Nifty watcher" and a["schedules"][0]["next_run_at"] is not None
    # Change it: the builder sees the current design; the owner's answers go into its prompt.
    client.post("/v1/agents/design", json={"requirement": "Also follow gold", "agent_id": a["id"], "answers": [{"question": "Horizon?", "answer": "5 days"}]}, headers=KEY)
    assert "Bank Nifty watcher" in client.llm.json_prompts[-1] and "Horizon? -> 5 days" in client.llm.json_prompts[-1]
    d = out["definition"] | {"name": "Bank Nifty + gold"}
    assert client.put(f"/v1/agents/{a['id']}", json={"definition": d}, headers=KEY).json()["name"] == "Bank Nifty + gold"
    # Paper trading only cannot be switched off.
    bad = out["definition"] | {"guardrails": {**out["definition"]["guardrails"], "paper_trading_only": False}}
    assert client.put(f"/v1/agents/{a['id']}", json={"definition": bad}, headers=KEY).status_code == 422
    assert client.delete(f"/v1/agents/{a['id']}", headers=KEY).status_code == 204
    assert client.get(f"/v1/agents/{a['id']}", headers=KEY).status_code == 404


def test_design_when_the_llm_is_down():
    app = create_app(services=fakes.services(llm_error="the Anthropic API key is missing or wrong"), run_scheduler=False)
    with TestClient(app) as c:
        r = c.post("/v1/agents/design", json={"requirement": "anything at all"}, headers=KEY)
        assert r.status_code == 503 and "API key is missing" in r.json()["detail"]
        # Skills that need no LLM still work.
        assert c.post("/v1/tools/market.quote", json={"args": {"symbol": "TCS.NS"}}, headers=KEY).json()["ok"]


def test_schedules(client):
    aid = default_agent_id(client)
    r = client.post(f"/v1/agents/{aid}/schedules", json={"label": "Close", "cron": "0 16 * * 1-5", "task": "How did the market close?"}, headers=KEY)
    assert r.status_code == 201
    sid = r.json()["id"]
    assert r.json()["next_run_at"]
    bad = client.put(f"/v1/schedules/{sid}", json={"cron": "every day"}, headers=KEY)
    assert bad.status_code == 422 and "cron" in bad.json()["detail"]
    off = client.put(f"/v1/schedules/{sid}", json={"enabled": False}, headers=KEY).json()
    assert off["enabled"] is False and off["next_run_at"] is None
    client.llm.steps = ["The market closed higher."]
    ran = client.post(f"/v1/schedules/{sid}/run", headers=KEY).json()
    assert ran["last_status"] == "ok" and ran["run"]["reply"] == "The market closed higher." and ran["last_conversation_id"]
    conv = client.get(f"/v1/conversations/{ran['last_conversation_id']}", headers=KEY).json()
    assert conv["channel"] == "schedule"
    assert client.delete(f"/v1/schedules/{sid}", headers=KEY).status_code == 204
    assert client.post(f"/v1/schedules/{sid}/run", headers=KEY).status_code == 404


def test_tools_directly(client):
    r = client.post("/v1/tools/report.market_prediction", json={"args": {"symbol": "^NSEI", "horizon_days": 5}}, headers=KEY).json()
    assert r["ok"] and r["agent"] == "Recommendation Agent" and dict(r["data"]["table"])["Prediction period"].startswith("next 5 trading days")
    assert client.ml.forecast_calls[-1]["future_dates"] == ["2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17"]
    assert client.post("/v1/tools/trade.buy", json={"args": {}}, headers=KEY).status_code == 404
    r = client.post("/v1/tools/market.quote", json={"args": {"ticker": "TCS"}}, headers=KEY)
    assert r.status_code == 422 and "missing symbol" in r.json()["detail"] and "unknown ticker" in r.json()["detail"]
    r = client.post("/v1/tools/market.quote", json={"args": {"symbol": "BAD.NS"}}, headers=KEY).json()
    assert r["ok"] is False and "no price history" in r["error"]
    scan = client.post("/v1/tools/report.watchlist_scan", json={"args": {"symbols": ["TCS.NS", "INFY.NS", "BAD.NS"]}}, headers=KEY).json()
    assert [x["rank"] for x in scan["data"]["ranked"]] == [1, 2] and scan["data"]["failed"][0]["symbol"] == "BAD.NS"
    assert client.get("/v1/predictions/track-record", headers=KEY).json()["predictions"] == 1


def test_unknown_symbol_in_predictions_is_a_clear_404(client):
    r = client.get("/v1/predictions", params={"symbol": "a company that does not exist"}, headers=KEY)
    assert r.status_code == 404 and "Yahoo symbol" in r.json()["detail"]


def test_dashboard_market_data(client):
    u = client.get("/v1/market/universe", headers=KEY).json()
    assert len(u["nifty50"]) == 50 and "^NSEI" in u["indices"] and u["names"]["^NSEBANK"] == "Nifty Bank"
    c = client.get("/v1/market/candles", params={"symbol": "Bank Nifty", "days": 120}, headers=KEY).json()
    assert c["symbol"] == "^NSEBANK" and c["name"] == "Nifty Bank" and len(c["candles"]) == 120
    assert c["columns"][4] == "close" and c["candles"][-1][0] == c["as_of"]
    assert client.get("/v1/market/candles", params={"symbol": "BADSYM.NS"}, headers=KEY).status_code == 404
    q = client.get("/v1/market/quotes", params={"symbols": "^NSEI,RELIANCE.NS,BADSYM.NS,^NSEI"}, headers=KEY).json()["quotes"]
    assert [x["symbol"] for x in q] == ["^NSEI", "RELIANCE.NS", "BADSYM.NS"]  # duplicates dropped, order kept
    ok = q[0]
    assert len(ok["spark"]) == 30 and ok["spark"][-1] == ok["close"] and ok["low_52w"] <= ok["close"] <= ok["high_52w"]
    assert abs(ok["change_pct"] - 100 * (ok["close"] / ok["previous_close"] - 1)) < 1e-2
    assert "error" in q[2] and "close" not in q[2]
    assert client.get("/v1/market/quotes", params={"symbols": " , "}, headers=KEY).status_code == 422
    s = client.get("/v1/market/search", params={"q": "tata motors"}, headers=KEY).json()
    assert s["matches"][0]["symbol"] == "TATAMOTORS.NS"
    assert client.get("/v1/market/search", params={"q": "gold"}, headers=KEY).json()["matches"][0]["symbol"] == "GC=F"
    assert client.get("/v1/market/quotes", params={"symbols": "^NSEI"}).status_code == 401


def test_the_prediction_report_carries_the_forecast_path_for_a_chart(client):
    r = client.post("/v1/tools/report.market_prediction", json={"args": {"symbol": "RELIANCE.NS", "horizon_days": 5}}, headers=KEY).json()
    assert r["ok"], r
    path = r["data"]["forecast_path"]
    assert len(path) == 5 and all(p["low"] <= p["likely"] <= p["high"] for p in path)
    assert path[-1]["date"] == r["data"]["target_date"]
