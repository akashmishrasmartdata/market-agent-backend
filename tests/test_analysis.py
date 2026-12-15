"""Indicators, risk, strategy backtests and the rules that combine everything into the prediction report."""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from app.analysis import indicators, report, risk, strategy

from .fakes import FakeML, make_candles


def test_indicators_on_an_uptrend():
    c = make_candles("UP.NS", 600, drift=0.002)
    out = indicators.analyze(c.close, c.high, c.low, c.volume)
    assert 0 <= out["rsi_14"] <= 100
    assert out["trend"] == "uptrend"
    assert out["sentiment"] == "bullish" and out["score"] > 0
    assert out["support"] <= out["close"] <= out["resistance"]
    assert out["reasons"]


def test_indicators_on_a_downtrend():
    c = make_candles("DOWN.NS", 600, drift=-0.002)
    out = indicators.analyze(c.close, c.high, c.low, c.volume)
    assert out["trend"] == "downtrend" and out["score"] < 0


def test_rsi_extremes():
    import pandas as pd

    up = pd.Series(np.linspace(100, 200, 60))
    assert indicators.rsi(up).iloc[-1] > 95


def test_risk_levels():
    calm = make_candles("CALM.NS", 600, drift=0.0, vol=0.004)
    wild = make_candles("WILD.NS", 600, drift=0.0, vol=0.03)
    assert risk.assess(calm.close, 1)["risk_level"] == "low"
    out = risk.assess(wild.close, 5)
    assert out["risk_level"] == "high"
    assert out["var_95_horizon"] > 0 and out["worst_horizon_loss_3y"] >= out["var_95_horizon"]
    assert out["max_drawdown_1y"] <= 0


def test_risk_needs_history():
    with pytest.raises(ValueError):
        risk.assess(np.array([100.0, 101.0, 102.0]), 1)


def test_beta_of_the_benchmark_is_one():
    c = make_candles("^NSEI", 300)
    assert risk.beta(c.close, c.close) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("name", list(strategy.STRATEGIES))
def test_strategies_are_paper_backtests(name):
    c = make_candles("S.NS", 600)
    out = strategy.backtest(c.close, name, 2, 10)
    assert out["paper_only"] is True
    assert set(out["result"]) >= {"total_return", "cagr", "sharpe", "max_drawdown"}
    if name == "buy_hold":
        assert out["result"]["total_return"] == pytest.approx(out["buy_and_hold"]["total_return"], rel=0.02)


def _report(ml: FakeML, tech_score=0.4, news_score=0.5, risk_level="medium", regime="stable", min_conf="medium", horizon=1):
    fc = asyncio.run(ml.forecast({"close": [100.0]}, horizon, ["kronos-mini", "chronos-2"], [f"2026-12-{11 + i:02d}" for i in range(horizon)]))
    dr = asyncio.run(ml.direction({}, horizon))
    tech = {"score": tech_score, "sentiment": "bullish" if tech_score > 0 else "bearish", "support": 98.0, "resistance": 104.0}
    sent = {"label": "positive" if news_score > 0 else "negative", "score": news_score}
    rk = {"risk_level": risk_level, "volatility_regime": regime, "volatility_60d_annual": 0.2}
    return report.combine(
        symbol="RELIANCE.NS", name="Reliance", currency="INR", as_of="2026-12-10", last_close=100.0, horizon_days=horizon,
        target_date=fc["dates"][-1], forecast=fc, direction=dr, technical=tech, sentiment=sent, risk=rk, min_confidence=min_conf,
    )


def test_everything_agrees_gives_a_high_confidence_signal():
    r = _report(FakeML())
    assert r["direction"] == "bullish" and r["confidence"] == "high"
    assert r["signal"].startswith("BULLISH") and "paper" in r["signal"]
    assert r["invalidation"] == "a close below support ₹98.00"
    rows = dict(r["table"])
    assert rows["Predicted close"] == "101.00" and rows["Prediction period"] == "next trading day (2026-12-11)"
    assert r["range_volatility"][0] < 100 < r["range_volatility"][1]


def test_models_that_lose_to_the_baselines_give_no_signal():
    r = _report(FakeML(skill=-0.1, dir_edge=0.0))
    assert r["direction"] == "bullish"  # the probabilities still lean up ...
    assert r["confidence"] == "low"  # ... but nothing was proven in the backtests
    assert r["signal"].startswith("No signal")
    assert any("did not beat the random walk" in w for w in r["why"])
    assert any("(not counted: direction_models, price_models)" in w for w in r["why"])
    assert dict(r["table"])["Price models in the backtest"].startswith("did not beat 'no change' (best skill -0.10)")
    # Unproven probabilities are pulled halfway to 50%.
    assert r["prob_up"] == pytest.approx(((0.5 + 0.18 / 2) + (0.5 + 0.14 / 2)) / 2, abs=1e-4)


def test_high_and_rising_risk_lower_the_confidence():
    r = _report(FakeML(), risk_level="high", regime="rising")
    assert r["confidence"] == "low" and r["signal"].startswith("No signal")
    assert "risk level is high" in r["why"] and "volatility is rising" in r["why"]


def test_low_minimum_lets_a_low_confidence_signal_through():
    r = _report(FakeML(skill=-0.1, dir_edge=0.0), min_conf="low")
    assert r["signal"].startswith("BULLISH")


def test_bearish():
    r = _report(FakeML(expected_return=-0.012, prob_up=0.3, dir_prob=0.35), tech_score=-0.5, news_score=-0.4)
    assert r["direction"] == "bearish" and r["confidence"] == "high" and r["signal"].startswith("BEARISH")
    assert r["invalidation"] == "a close above resistance ₹104.00"
    from app.analysis.report import price_text

    assert price_text(125430.5) == "₹1,25,430.50" and price_text(31230.28) == "₹31,230.28" and price_text(98) == "₹98.00"
    assert price_text(25921.8, "") == "25,921.80" and price_text(1234567.891) == "₹12,34,567.89" and price_text(None) == "—"


def test_disagreement_is_sideways_without_a_signal():
    r = _report(FakeML(expected_return=0.001, prob_up=0.52, dir_prob=0.48))
    assert r["direction"] == "sideways"
    assert r["confidence"] in ("low", "medium") and not r["signal"].startswith(("BULLISH", "BEARISH"))


def test_no_forecast_is_an_error():
    with pytest.raises(ValueError):
        report.combine(
            symbol="X", name="X", currency="", as_of="2026-12-10", last_close=1.0, horizon_days=1, target_date="2026-12-11",
            forecast={"ensemble": None, "models": []}, direction=None, technical={}, sentiment=None, risk={},
        )


def test_unproven_models_do_not_make_agreement():
    # Technical and news disagree with the models; the models are unproven: no agreement point from them.
    r = _report(FakeML(skill=-0.1, dir_edge=0.0), tech_score=-0.4, news_score=0.12)
    assert r["signals"]["news"] == 0  # 0.12 is "neutral" for the label too
    assert any(w.startswith("signals disagree: only 0 of 2 point bullish") for w in r["why"])
    assert dict(r["table"])["News sentiment"] == "positive"  # the label given in by the news step


def test_proven_models_are_said_in_the_table():
    r = _report(FakeML())
    assert dict(r["table"])["Price models in the backtest"] == "beat 'no change' (best skill +0.08)"
