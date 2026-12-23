"""NIFTY Options 5-Layer (app/trading/nifty_options.py): its rules read like their layers and only the past, Layer 4
picks an eligible contract, Layer 5 holds the costs and the risk, the shadow record counts on the option premiums, and
its owner may approve it to paper-trade only after that record passed every gate. Real orders stay off."""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytest

from app import config as app_config
from app.trading import discovery, markets, nifty_options as N, store
from app.trading import strategy as strategies
from app.trading.engine import option_shadow_outcome
from app.trading.indicators import Frame

from . import indicator_refs as R
from .conftest import KEY, run


def frame(seed: int = 5, sessions: int = 14) -> Frame:
    return Frame(R.nse_bars(seed=seed, sessions=sessions, minutes=1, price=25000.0), 1, "NIFTY-FUT")


def test_it_is_a_nifty_options_strategy_that_starts_off():
    sd = strategies.builtin(N.SID)
    assert sd.instruments == "index" and sd.timeframe == "1m" and set(sd.higher_tfs) == {"5m", "15m"}
    assert sd.max_hold_minutes == 30 and sd.min_rr == 2 and sd.target.type == "rr" and sd.target.value == 2 and sd.models == "off"
    assert N.SID not in strategies.DEFAULT_INTRADAY and N.SID in strategies.INTRADAY_BUILTINS
    row = SimpleNamespace(id=N.SID, markets={"index": ["BANKNIFTY", "SENSEX"]})
    assert markets.of(row)["index"] == ["NIFTY"]  # NIFTY only, whatever is stored
    assert not store.is_on(SimpleNamespace(trading=None))


def test_each_layer_condition_is_exercised_and_reads_only_the_past():
    f = frame()
    seen = {}
    for sgn in (1, -1):
        named = {**N.layer1(sgn), **N.sideways(), **N.layer3(sgn), **N.layer3_stop(sgn)}
        for k, conds in N.layer2(sgn).items():
            named.update({f"{k}: {n}": c for n, c in conds.items()})
        for name, c in named.items():
            v = strategies.evaluate(strategies.norm_cond(c, "t"), f, None)
            seen.setdefault(name, [False, False])
            seen[name][0] |= bool(v[400:].any())
            seen[name][1] |= bool((~v[400:]).any())
    never_true = [k for k, (t, _) in seen.items() if not t]
    never_false = [k for k, (_, fl) in seen.items() if not fl]
    assert not never_false, never_false
    assert len(never_true) <= 2, never_true  # synthetic bars rarely make every pattern; most must fire
    sd = strategies.builtin(N.SID)
    full = sd.signals(f)
    for cut in (1500, 2300, 3100, f.n - 1):
        part = sd.signals(Frame(np.c_[f.t[:cut], f.open[:cut], f.high[:cut], f.low[:cut], f.close[:cut], f.volume[:cut]], 1, "NIFTY-FUT"))
        for side in ("long", "short"):
            assert bool(part[side][-1]) == bool(full[side][cut - 1]), (cut, side)  # no look-ahead


def test_the_readout_says_each_layers_verdict():
    r = N.readout(frame())
    assert r["layer1"]["verdict"] in ("BULLISH", "BEARISH", "SIDEWAYS", "CHOPPY") and r["layer1"]["chart"] == "15m"
    assert r["layer2"]["verdict"] in ("POTENTIAL BUY", "POTENTIAL SELL", "NO TRADE")
    assert r["layer3"]["verdict"] in ("ENTRY READY", "WAIT", "REJECT")
    assert all(set(p) == {"check", "ok"} for p in r["layer1"]["bullish"])


CHAIN = {"lot_size": 65, "as_of": "2026-12-23T10:00:00+05:30", "summary": {"atm_strike": 25500, "spot": 25510},
         "rows": [{"strike": s, "ce": {"key": f"NSE_FO|C{s}", "ltp": 150 + (25500 - s) * 0.6, "delta": 0.5 + (25500 - s) / 1000, "oi": 65 * 5000, "bid": 149.0, "ask": 149.5},
                   "pe": {"key": f"NSE_FO|P{s}", "ltp": 140 + (s - 25500) * 0.6, "delta": -(0.5 + (s - 25500) / 1000), "oi": 65 * 4000, "bid": 139.0, "ask": 139.4}}
                  for s in (25400, 25450, 25500, 25550, 25600)]}


def test_layer4_takes_the_atm_or_one_itm_contract_by_its_rules():
    calls = N.legs_from_chain(CHAIN, "NIFTY", "long", "2026-12-30")
    puts = N.legs_from_chain(CHAIN, "NIFTY", "short", "2026-12-30")
    assert [(x["strike"], x["moneyness"], x["kind"]) for x in calls] == [(25500, "ATM", "CE"), (25450, "ITM1", "CE")]
    assert [(x["strike"], x["moneyness"]) for x in puts] == [(25500, "ATM"), (25550, "ITM1")]
    pick = N.pick_contract(calls)
    assert pick["verdict"] == "ELIGIBLE OPTION CONTRACT" and pick["chosen"]["strike"] == 25450  # delta 0.55 is the best
    wide = [{**calls[0], "bid": 140.0, "ask": 150.0}, {**calls[1], "oi": 65 * 10}]
    p2 = N.pick_contract(wide)
    assert p2["verdict"] == "NO TRADE" and p2["chosen"] is None and "spread" in p2["why"] and "open interest" in p2["why"]
    stale = N.pick_contract(calls[:1], {calls[0]["key"]: {"bid": 149.0, "ask": 149.5, "ltp": 149.2, "time": time.time() - 600}}, time.time())
    assert stale["verdict"] == "NO TRADE" and "old" in stale["why"]


def test_layer5_holds_the_costs_and_the_risk():
    ok = N.layer5(0.12, 2.0, 30, 0.5, {"mode": "shadow", "why": "x"})
    assert ok["verdict"] == "TRADE APPROVED" and "after this strategy is validated" in ok["ai"]
    bad = N.layer5(0.4, 1.6, 45, 1.0)
    assert bad["verdict"] == "NO TRADE" and [c["check"] for c in bad["checks"] if not c["ok"]] == ["Charges and spread", "Planned reward to risk", "Holding time", "Risk a trade"]


def test_an_option_shadow_is_priced_on_the_contracts_own_bars():
    t0 = 1766553000.0  # 2026-12-24 10:40 IST
    sh = {"entry_ts": t0, "max_hold": 30, "option": {"entry": 150.0, "stop": 142.0, "target": 166.0, "risk": 8.0}}
    up = [[t0 + 60 * k, 150, 150 + 3 * k, 149, 150 + 3 * k, 100] for k in range(10)]
    assert option_shadow_outcome(sh, up)[:2] == (2.0, "target")
    both = [[t0, 150, 170, 140, 160, 100]]  # one bar touches both: the stop first
    assert option_shadow_outcome(sh, both)[:2] == (-1.0, "stop")
    flat = [[t0 + 60 * k, 150, 152, 149, 151, 100] for k in range(40)]
    r, why, px = option_shadow_outcome(sh, flat)
    assert why == "time" and px == 151 and r == pytest.approx(1 / 8)


def _rows(n, days, gross, cost=0.1, setups=("trend_pullback",)):
    return [{"day": f"2027-01-{1 + k % days:02d}", "r": 1.0, "option_gross_r": g, "option_cost_r": cost, "setups": list(setups), "version": 1}
            for k, g in zip(range(n), gross)]


def test_validation_counts_on_option_premiums_with_every_gate():
    v = N.validation(_rows(10, 5, [2.0] * 10), 1)
    assert v["state"] == "collecting" and "10 of 40" in v["why"]
    win = [2.0 if k % 2 else -1.0 for k in range(60)]  # +0.5R gross a trade, PF 2
    rows = [{**r, "day": f"2027-{1 + k // 28:02d}-{1 + k % 28:02d}"} for k, r in enumerate(_rows(60, 25, win))]
    good = N.validation(rows, 1)
    assert good["state"] == "passed", good["why"]
    assert good["option_premiums"]["avg_net_r"] == pytest.approx(0.4) and good["by_setup"]["trend_pullback"]["trades"] == 60
    # The index's points are shown apart and never count: every row there won +1R.
    assert good["underlying_points"]["avg_net_r"] == 1.0
    lose = [{**r, "option_gross_r": -1.0} for r in rows]
    assert N.validation(lose, 1)["state"] == "failed"
    pricey = [{**r, "option_cost_r": 0.45} for r in rows]  # +0.05R after costs, negative at 1.5x
    bad = N.validation(pricey, 1)
    assert bad["state"] == "failed" and "costs x1.5" in bad["why"]
    assert N.validation(rows, 2)["state"] == "collecting"  # another version's record does not count


def test_the_page_and_the_approval(client, monkeypatch):
    monkeypatch.setattr(app_config, "REQUIRE_VALIDATED_STRATEGY", True)
    out = client.get("/v1/trading/nifty-options", headers=KEY)
    assert out.status_code == 200
    j = out.json()
    assert j["id"] == N.SID and j["trading"] is False and j["validation"]["state"] == "collecting" and j["real_orders"] is False
    assert j["live"]["available"] is False  # no Upstox in the tests: said so, nothing made up
    assert set(j["rules"]["setups"]) == set(N.SETUPS)
    no = client.post("/v1/trading/nifty-options/approve", json={"phrase": "APPROVE PAPER TRADING"}, headers=KEY)
    assert no.status_code == 409 and "not passed validation" in no.json()["detail"]
    assert client.post("/v1/trading/nifty-options/approve", json={"phrase": "yes"}, headers=KEY).status_code == 400
    win = [2.0 if k % 2 else -1.0 for k in range(60)]
    rows = [{**r, "day": f"2027-{1 + k // 28:02d}-{1 + k % 28:02d}", "version": j["version"]} for k, r in enumerate(_rows(60, 25, win))]
    run(store.Cache().put(store.SHADOW_KEY + N.SID, rows))
    yes = client.post("/v1/trading/nifty-options/approve", json={"phrase": "APPROVE PAPER TRADING"}, headers=KEY)
    assert yes.status_code == 200 and yes.json()["approved"]["version"] == j["version"]
    assert yes.json()["governance"]["status"] == "approved" and yes.json()["governance"]["mode"] == "off"  # approved, still switched off
    back = client.post("/v1/trading/nifty-options/revoke", headers=KEY)
    assert back.status_code == 200 and back.json()["governance"]["status"] != "approved"


def test_its_index_cannot_be_changed(client):
    r = client.put(f"/v1/trading/strategies/{N.SID}/markets", json={"index": ["BANKNIFTY"]}, headers=KEY)
    assert r.status_code == 400 and "NIFTY options only" in r.json()["detail"]
    assert client.put(f"/v1/trading/strategies/{N.SID}/markets", json={"index": ["NIFTY"]}, headers=KEY).status_code == 200


def test_it_may_be_approved_but_other_strategies_still_may_not():
    row = SimpleNamespace(id=N.SID, version=1, trading=True, backtest=None)
    assert discovery.permission(row, {}, True)["mode"] == "shadow"
    assert discovery.permission(row, {N.SID: {"version": 1}}, True) == {"status": "approved", "mode": "paper", "why": discovery.GOVERNANCE_TEXT["approved"]}
    other = SimpleNamespace(id="ema-crossover", version=1, trading=True, backtest={"verdict": "validated"})
    assert discovery.permission(other, {"ema-crossover": {"version": 1}}, True)["status"] == "not_master"
    assert app_config.LIVE_TRADING_ENABLED is False
