"""The model validation: no look-ahead, baselines, metrics, market conditions, the run, its API and the agent's skill."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date

import numpy as np
import pytest

from app import validation
from app.agent.skills import SKILLS, SkillContext, run_skill
from app.market.data import Candles

from . import fakes
from .conftest import KEY, run


def test_cut_offs_leave_history_before_and_the_horizon_after():
    cuts = validation.cut_offs(n=1000, origins=5, span_years=1, max_h=30)
    assert len(cuts) == 5 and cuts[-1] == 970 and cuts[0] == 970 - 252
    assert validation.cut_offs(n=320, origins=5, span_years=1, max_h=30) == []  # listed too recently


def test_baselines_read_only_the_past():
    close = np.concatenate([np.linspace(100, 200, 400), np.full(50, 1.0)])  # a crash after the cut-off
    b = validation.baselines(close, 400, 5)
    assert b["random_walk"]["likely"] == 200.0
    assert b["drift"]["likely"] > 200 and b["drift"]["prob_up"] == 1.0  # it only knows the rise
    assert b["momentum"]["likely"] > 200 and b["momentum"]["prob_up"] == 0.55
    lo, hi = b["random_walk"]["range"]
    assert lo < 200 < hi


def rec(d, last, actual, likely=None, p=None, low=None, high=None, stride=True):
    return {"date": d, "last": last, "actual": actual, "likely": likely, "prob_up": p, "low": low, "high": high, "stride": stride}


def test_score_numbers():
    days = [date(2026, 1, i) for i in range(1, 11)]
    # Perfect price forecasts: MASE 0, every close inside the range, every call right.
    perfect = [rec(d, 100, 100 + (i % 2 * 2 - 1), likely=100 + (i % 2 * 2 - 1), p=0.9 if i % 2 else 0.1, low=98, high=102) for i, d in enumerate(days)]
    s = validation.score(perfect, 1, cost=0.001, rounds=200)
    assert s["mase"] == 0 and s["coverage_80"] == 1.0 and s["balanced_accuracy"] == 1.0 and s["brier"] == 0.01
    assert s["mase_ci"] == [0.0, 0.0]
    t = s["trading"]
    assert t["trades"] == 5 and t["win_rate"] == 1.0 and t["avg_net_return_pct"] == pytest.approx(0.8)
    assert t["max_drawdown"] == 0 and t["sharpe"] > 0
    # "No change" has MASE 1 by definition; no probability means no direction scores.
    rw = validation.score([dict(r, likely=r["last"], prob_up=None) for r in perfect], 1, 0.001, 0)
    assert rw["mase"] == 1.0 and "balanced_accuracy" not in rw


def test_balanced_accuracy_does_not_reward_always_up():
    days = [date(2026, 1, i) for i in range(1, 11)]
    always_up = [rec(d, 100, 101 if i < 8 else 99, p=0.7) for i, d in enumerate(days)]
    s = validation.score(always_up, 1, 0.0, 0)
    assert s["balanced_accuracy"] == 0.5 and s["precision_up"] == 0.8 and s["recall_up"] == 1.0


def test_market_conditions_from_the_index():
    n = 900
    rising = 100 * np.exp(np.linspace(0, 0.8, n))
    idx = Candles("^NSEI", fakes.weekdays_until(date(2026, 12, 10), n), rising, rising, rising, rising, np.ones(n))
    r = validation.Regimes(idx)
    assert r.on(idx.dates[-1]) == "bullish" and r.on(idx.dates[10]) is None
    assert r.on(date(2030, 1, 1)) == "bullish"  # a later day uses the last known
    shock = rising.copy()
    shock[-20:] *= np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.05, 20)))
    idx2 = Candles("^NSEI", idx.dates, shock, shock, shock, shock, np.ones(n))
    assert validation.Regimes(idx2).on(idx.dates[-1]) == "volatile"


PARAMS = dict(symbols=["RELIANCE.NS", "TCS.NS", "NEW.NS"], horizons=[1, 5], origins=4, span_years=1, models=["kronos-mini", "chronos-2", "bad"], bootstrap=50)


def short_market():
    m = fakes.FakeMarket()
    m.overrides["NEW.NS"] = fakes.make_candles("NEW.NS", 250)  # listed recently
    return m


def test_the_run_scores_every_model_against_the_baselines():
    ml = fakes.FakeML()
    records: list = []
    rep = asyncio.run(validation.run(short_market(), ml, validation.ValidationParams(**PARAMS), records_out=records))
    assert rep["data"]["symbols_used"] == ["RELIANCE.NS", "TCS.NS"]
    assert rep["data"]["skipped"][0]["symbol"] == "NEW.NS" and "listed recently" in rep["data"]["skipped"][0]["reason"]
    h1 = rep["horizons"]["1"]["models"]
    assert set(h1) == {"random_walk", "drift", "momentum", "kronos-mini", "chronos-2", "lightgbm-direction", "xgboost-direction"}
    assert h1["kronos-mini"]["mase"] == 0 and h1["chronos-2"]["mase"] == 1.0 and h1["random_walk"]["mase"] == 1.0
    assert h1["kronos-mini"]["n"] == 8  # 4 cut-offs x 2 instruments
    assert h1["lightgbm-direction"]["balanced_accuracy"] == 1.0 and h1["xgboost-direction"]["balanced_accuracy"] in (0.5, None)
    assert "mase" not in h1["lightgbm-direction"]
    # Only the part of the history the models need is sent; every cut-off has the horizon after it.
    call = ml.evaluate_calls[0]
    assert call["n"] < 600 and max(call["cuts"]) + 5 <= call["n"]
    assert any("bad: RuntimeError: out of memory" in n for n in rep["notes"])
    # Findings in plain words, and the per-instrument best model.
    assert any(f.startswith("1 day(s): best price forecast kronos-mini") for f in rep["findings"])
    tcs = rep["by_symbol"]["TCS.NS"]["5"]
    # The lowest error, but 4 forecasts prove nothing: no interval, so not "beats the random walk".
    assert tcs["best_price_model"] == "kronos-mini" and tcs["price_forecasts"] == 4 and tcs["beats_random_walk"] is False
    assert sum(rep["data"]["regime_counts"].values()) == 8
    assert {r["model"] for r in records} >= {"kronos-mini", "drift", "lightgbm-direction"}
    assert {r["horizon"] for r in records} == {1, 5}  # the CSV can be split by horizon
    json.dumps(rep, default=str)  # storable
    md = validation.summary_markdown(rep)
    assert "| kronos-mini |" in md and "## Skipped" in md


def test_heavy_models_only_on_their_subset():
    ml = fakes.FakeML()
    p = validation.ValidationParams(**{**PARAMS, "models": ["chronos-2"], "heavy_models": ["kronos-mini"], "heavy_symbols": 1, "heavy_horizons": [1], "direction": False})
    rep = asyncio.run(validation.run(short_market(), ml, p))
    assert rep["horizons"]["1"]["models"]["kronos-mini"]["n"] == 4  # first instrument only
    assert "kronos-mini" not in rep["horizons"]["5"]["models"]
    assert "lightgbm-direction" not in rep["horizons"]["1"]["models"]


def test_api_runs_in_the_background_and_the_agent_reads_it(client):
    r = client.post("/v1/validation/runs", json={**PARAMS, "models": ["kronos-mini", "chronos-2"]}, headers=KEY)
    assert r.status_code == 202
    rid = r.json()["id"]
    for _ in range(100):
        got = client.get(f"/v1/validation/runs/{rid}", headers=KEY).json()
        if got["status"] != "running":
            break
        time.sleep(0.05)
    assert got["status"] == "done", got
    assert got["report"]["horizons"]["5"]["models"]["kronos-mini"]["mase"] == 0
    assert client.get("/v1/validation/runs", headers=KEY).json()["runs"][0]["findings"]
    md = client.get(f"/v1/validation/runs/{rid}", params={"format": "markdown"}, headers=KEY)
    assert md.status_code == 200 and md.text.startswith("# Model validation")
    # The agent's skill quotes it, for one instrument and horizon.
    out = client.post("/v1/tools/backtest.model_validation", json={"args": {"symbol": "TCS.NS", "horizon_days": 4}}, headers=KEY).json()
    assert out["ok"] and out["data"]["horizons"]["5"]["kronos-mini"]["mase"] == 0
    assert out["data"]["instrument"]["results"]["5"]["best_price_model"] == "kronos-mini"
    assert client.get("/v1/validation/runs/nope", headers=KEY).status_code == 404


def test_one_run_at_a_time():
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app(services=fakes.services(), run_scheduler=False)
    with TestClient(app) as c:
        # A run that is going (made through the app's own event loop: the database client belongs to one loop).
        c.portal.call(validation.start_run, validation.ValidationParams(symbols=["TCS.NS"]))
        r = c.post("/v1/validation/runs", json={"symbols": ["TCS.NS"]}, headers=KEY)
        assert r.status_code == 409 and "already going" in r.json()["detail"]


def test_a_restart_marks_unfinished_runs_failed():
    async def go():
        rid = await validation.start_run(validation.ValidationParams(symbols=["TCS.NS"]))
        n = await validation.mark_interrupted()
        from app import db

        async with db.sessions()() as s:
            row = await s.get(db.ValidationRun, rid)
        return n, row.status, row.error

    n, status, error = run(go())
    assert n == 1 and status == "failed" and "restarted" in error


def test_skill_without_a_run_says_so():
    async def none():
        return None

    ctx = SkillContext(market=fakes.FakeMarket(), news=fakes.FakeNews(), ml=fakes.FakeML(), validation_report=none)
    res = asyncio.run(run_skill(SKILLS["backtest.model_validation"], ctx, {}))
    assert res.ok and res.data["available"] is False


def test_an_instrument_beats_the_random_walk_only_when_its_whole_interval_does():
    params = {**PARAMS, "symbols": ["TCS.NS"], "horizons": [1], "origins": 10, "models": ["kronos-mini", "chronos-2"]}
    rep = asyncio.run(validation.run(fakes.FakeMarket(), fakes.FakeML(), validation.ValidationParams(**params)))
    tcs = rep["by_symbol"]["TCS.NS"]["1"]
    assert tcs["price_forecasts"] == 10
    assert tcs["best_price_model"] == "kronos-mini" and tcs["models"]["kronos-mini"]["mase_ci"] == [0.0, 0.0]
    assert tcs["beats_random_walk"] is True  # the fake kronos-mini knows the future
    assert tcs["models"]["chronos-2"]["mase"] == 1.0  # "no change" is the random walk itself
    line = next(f for f in rep["findings"] if f.startswith("1 day(s), per instrument"))
    assert "beats the random walk for 1 of 1 (TCS.NS)" in line and "10 forecasts each" in line


def _block(**models):
    return {"models": models, "by_regime": {}}


def test_a_lone_95_percent_pass_is_a_lead_and_a_repeated_one_is_proven():
    p = validation.ValidationParams(horizons=[1, 5, 10])
    edge = {"n": 600, "balanced_accuracy": 0.59, "balanced_accuracy_ci": [0.53, 0.64]}
    none = {"n": 600, "balanced_accuracy": 0.50, "balanced_accuracy_ci": [0.46, 0.54]}
    good = {"n": 600, "mase": 0.95, "mase_ci": [0.92, 0.98]}
    level = {"n": 600, "mase": 1.0, "mase_ci": [0.97, 1.03]}
    rw = {"n": 600, "mase": 1.0, "mase_ci": [1.0, 1.0]}
    horizons = {
        "1": _block(random_walk=rw, a=level, x=none, y=edge),  # y clears at 1 day only
        "5": _block(random_walk=rw, a=good, x=edge, y=none),  # x clears at 5 and 10 days; a clears at 5 only
        "10": _block(random_walk=rw, a=level, x=edge, y=none),
    }
    f = validation.findings(horizons, p)
    one = next(x for x in f if x.startswith("1 day(s): best up/down call y"))
    assert "a lead to re-test, not proven" in one and "6 model-horizon checks" in one
    assert any(x.startswith("5 day(s): best up/down call x") and x.endswith("a real edge (it also clears at 10 day(s)).") for x in f)
    assert any(x.startswith("10 day(s): best up/down call x") and "a real edge (it also clears at 5 day(s))" in x for x in f)
    price5 = next(x for x in f if x.startswith("5 day(s): best price forecast a"))
    assert "a lead to re-test" in price5
    assert any(x.startswith("1 day(s): best price forecast a") and "not reliably better" in x for x in f)
