"""The execution governance (the owner's review of 22 Dec 2026): with the validated-strategy gate (on by default) only an
approved version of the master strategy (ATPS, its stocks and index configurations) paper-trades on its own; every other
switched-on strategy, and every unapproved version, is watched in shadow only (every check runs, the would-be trade is
recorded apart from the paper portfolio, nothing is placed). Real orders stay off. The live trader's path is in
tests/test_discovery.py (test_a_live_trader_trades_only_a_switched_on_strategy)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app import config as app_config
from app import db
from app.trading import atps, discovery, store
from app.trading.engine import Trader

from .conftest import KEY, run


def _row(sid="atps-stocks", version=3, on=True, verdict=None):
    return SimpleNamespace(id=sid, version=version, trading=on, backtest={"verdict": verdict} if verdict else None)


@pytest.fixture
def gated(monkeypatch):
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)
    monkeypatch.setattr(app_config, "REQUIRE_VALIDATED_STRATEGY", True)


def test_the_permission_of_each_status():
    approved = {"atps-stocks": {"version": 3}, "atps-index": {"version": 5}}
    p = discovery.permission
    assert p(_row(), approved) == {"status": "approved", "mode": "paper", "why": discovery.GOVERNANCE_TEXT["approved"]}
    assert p(_row(on=False), approved)["mode"] == "off"  # approved but switched off: nothing
    assert p(_row("atps-index", 5), approved)["mode"] == "paper"  # the master's index configuration
    # An unapproved version of the master: shadow only, whatever its backtest says.
    other = p(_row(version=4, verdict="validated"), approved)
    assert other["status"] == "unvalidated" and other["mode"] == "shadow" and "not the approved version 3" in other["why"]
    assert p(_row(version=4, verdict="losing"), approved)["status"] == "failed"
    assert p(_row(version=4, verdict="unproven"), {})["status"] == "failed"
    assert p(_row(version=4, verdict="too_few"), {})["status"] == "unvalidated"  # too few trades: not judged yet
    # Any other strategy: never approved to trade on its own, even with a validated backtest (one master strategy).
    assert p(_row("ema-crossover", 1, verdict="validated"), {})["status"] == "not_master"
    assert p(_row("ema-crossover", 1, verdict="validated"), {"ema-crossover": {"version": 1}})["mode"] == "shadow"
    assert p(_row("ema-crossover", 1, verdict="losing"), {})["status"] == "failed"
    assert p(_row("ema-crossover", 1), {})["status"] == "unvalidated" and p(_row("ema-crossover", 1), {})["mode"] == "shadow"
    # The gate off (a test or research server) and a replay: every switched-on strategy trades, as before.
    assert p(_row("ema-crossover", 1), {}, gate=False)["mode"] == "paper"
    assert p(_row("ema-crossover", 1), {}, gate=False)["why"] == discovery.GOVERNANCE_TEXT["gate_off"]  # says it paper-trades, not "shadow only"
    assert p(_row("ema-crossover", 1), {}, replay=True)["mode"] == "paper"


def test_the_trader_gate_follows_the_permission(gated):
    tr = SimpleNamespace(replay=False, _approved={})
    tr.governance = lambda r: Trader.governance(tr, r)
    assert Trader.needs_validation(tr, _row())  # switched on is not approved
    assert Trader.needs_validation(tr, _row("ema-crossover", 1, verdict="validated"))
    tr._approved = {"atps-stocks": {"version": 3}}
    assert not Trader.needs_validation(tr, _row()) and Trader.needs_validation(tr, _row(version=4))
    tr.replay = True
    assert not Trader.needs_validation(tr, _row("ema-crossover", 1))


def test_switching_on_without_approval_asks_and_means_shadow_only(gated, client):
    sw = lambda sid, v, **kw: client.post(f"/v1/trading/strategies/{sid}/trading", json={"on": v, **kw}, headers=KEY)  # noqa: E731
    r = sw("ema-crossover", True)
    assert r.status_code == 409 and "shadow only" in r.json()["detail"] and "half size" not in r.json()["detail"]
    r = sw("ema-crossover", True, confirm=True)
    assert r.status_code == 200 and r.json()["trading"] is True
    assert r.json()["governance"] == {"status": "unvalidated", "mode": "shadow", "why": discovery.GOVERNANCE_TEXT["unvalidated"]}
    assert sw("atps-stocks", True, confirm=True).status_code == 200
    lst = client.get("/v1/trading/strategies", headers=KEY).json()
    assert lst["trades_with"] == ["atps-stocks", "ema-crossover"] and lst["paper_trades_with"] == [] and lst["validated_gate"] is True
    assert set(lst["shadow_only"]) == {"atps-stocks", "ema-crossover"} and lst["master"] == list(atps.IDS)
    one = client.get("/v1/trading/strategies/atps-stocks", headers=KEY).json()
    assert one["governance"]["mode"] == "shadow" and one["governance"]["status"] in ("unvalidated", "failed")

    async def approve():
        await store.Cache().put(discovery.APPROVED_KEY, {"atps-stocks": {"version": one["version"], "label": "test"}})

    run(approve())
    lst = client.get("/v1/trading/strategies", headers=KEY).json()
    assert lst["paper_trades_with"] == ["atps-stocks"] and lst["shadow_only"] == ["ema-crossover"]
    assert sw("atps-stocks", False).status_code == 200  # an approved one switches without a question
    assert sw("atps-stocks", True).status_code == 200


def test_the_shadow_record_is_kept_apart_and_summarised(client):
    rows = [{"symbol": "AAA", "side": "long", "day": "2026-12-21", "r": 2.0, "cost_r": 0.1, "rejected_at": "shadow", "version": 2},
            {"symbol": "BBB", "side": "short", "day": "2026-12-22", "r": -1.0, "cost_r": 0.1, "rejected_at": "shadow", "version": 2},
            {"symbol": "CCC", "side": "long", "day": "2026-12-22", "r": -1.0, "cost_r": 0.1, "rejected_at": "shadow", "version": 2}]

    async def go():
        await store.add_shadow_trades(store.Cache(), "ema-crossover", "agent-1", rows)

    run(go())
    out = client.get("/v1/trading/strategies/ema-crossover/shadow", headers=KEY).json()
    s = out["summary"]
    assert s["trades"] == 3 and s["sessions"] == 2 and s["win_rate"] == pytest.approx(1 / 3, abs=1e-4)
    # r is already after costs (engine.shadow_outcome takes cost_r off): the summary must not take it off again
    assert s["total_net_r"] == pytest.approx(0.0) and s["profit_factor"] == pytest.approx(2.0 / 2.0, abs=1e-3)
    assert [t["symbol"] for t in out["trades"]] == ["CCC", "BBB", "AAA"] and out["trades"][0]["version"] == 2 and "not a validation" in s["note"]
    # Nothing of it is a paper trade or a learning sample.

    async def counts():
        async with db.sessions()() as s:
            return (len((await s.execute(select(db.TradingTrade))).scalars().all()), len((await s.execute(select(db.TradingSample))).scalars().all()))

    assert run(counts()) == (0, 0)


def test_real_orders_stay_off():
    assert app_config.LIVE_TRADING_ENABLED is False


def test_an_option_shadow_counts_on_its_premium():
    rows = [{"symbol": "NIFTY", "side": "long", "day": "2026-12-23", "r": 1.8, "cost_r": 0.1, "option_gross_r": -1.0, "option_cost_r": 0.12,
             "option_symbol": "NIFTY 2026-12-30 25500 CE", "setups": ["trend_pullback"]},
            {"symbol": "NIFTY", "side": "short", "day": "2026-12-23", "r": -1.1, "cost_r": 0.1}]
    s = store.shadow_summary(rows)
    assert s["trades"] == 2 and s["priced_on_option_premiums"] == 1
    assert s["total_net_r"] == pytest.approx(-1.12 - 1.1)  # the premium's result, not the index's +1.8
