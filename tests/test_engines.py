"""The engines added around the auto trader: custom formulas, the correlation and exposure checks, the trade execution
engine (paper fills, resting limits, the Upstox client on a mock transport), the safety and governance engine, the
strategy allocation bandit, delivery charges, the upgraded backtests (limit entries, scale-out, swing holding, risk
metrics, walk-forward, stress tests, the look-ahead check), weekly / monthly bars, the portfolio view and the swing desk."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from app import config
from app.routes.market import group_bars
from app.trading import allocation, backtest as bt, costs, formula, portfolio
from app.trading import strategy as strategies
from app.trading.broker import BrokerError, OrderRequest, PaperBroker, UpstoxBroker
from app.trading.governance import LIVE_PHRASE, Governance
from app.trading.indicators import Frame
from app.trading.risk import Book, Candidate, RiskConfig, check
from app.trading.scanner import Quote
from app.trading.swing import SwingDesk, SwingSettings, daily_bars
from app.trading.views import IST

from .conftest import KEY, run


def intraday_frame(seed: int = 1, days: int = 30, minutes: int = 5, drift: float = 0.0) -> Frame:
    rng = np.random.default_rng(seed)
    rows, px = [], 1000.0
    d = date(2026, 10, 1)
    n = 0
    while n < days:
        if d.weekday() < 5:
            t0 = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST).timestamp()
            for i in range(375 // minutes):
                o = px
                px = px * (1 + drift + rng.normal(0, 0.002))
                hi, lo = max(o, px) * (1 + abs(rng.normal(0, 0.001))), min(o, px) * (1 - abs(rng.normal(0, 0.001)))
                rows.append([t0 + i * minutes * 60, o, hi, lo, px, float(rng.integers(1000, 5000))])
            n += 1
        d += timedelta(days=1)
    return Frame(rows, minutes, "AAA.NS")


def daily_frame(seed: int = 3, n: int = 700, drift: float = 0.0005, sym: str = "S.NS") -> Frame:
    rng = np.random.default_rng(seed)
    t0 = int(datetime(2023, 1, 2, tzinfo=IST).timestamp())
    c = 1000 * np.exp(np.cumsum(rng.normal(drift, 0.015, n)))
    o = c * (1 + rng.normal(0, 0.004, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.006, n)))
    v = rng.integers(100_000, 1_000_000, n).astype(float)
    t = t0 + np.arange(n) * 86400
    return Frame(np.column_stack([t, o, h, lo, c, v]).tolist(), strategies.DAY_MINUTES, sym)


# --- formulas ----------------------------------------------------------------------------------------------------------------


def test_formula_matches_the_indicators_and_refuses_code():
    f = intraday_frame()
    tree = formula.compile_formula("(close - ema(20)) / atr(14)")
    got = formula.evaluate(tree, f)
    want = (f.close - f.get("ema", {"period": 20})) / f.get("atr", {"period": 14})
    ok = np.isfinite(want)
    assert np.allclose(got[ok], want[ok])
    assert {k for k, _ in formula.indicators_in(tree)} == {"ema", "atr"}
    assert formula.lookback(tree) >= 20
    assert np.allclose(formula.evaluate(formula.compile_formula("prev(close, 1)"), f)[1:], f.close[:-1])
    for bad in ("__import__('os')", "close.__class__", "open('x')", "lambda: 1", "close ** 2", "x" * 500, "nosuch(3)"):
        with pytest.raises(formula.FormulaError):
            formula.compile_formula(bad)


def test_formula_operand_in_a_strategy():
    d = dict(strategies.BUILTINS["ema-volume"])
    d["long_entry"] = {"all": [{"op": "gt", "left": {"formula": "(close - ema(20)) / atr(14)"}, "right": {"value": 1.0}}]}
    d["name"] = "formula test"
    sd = strategies.parse(d)
    f = intraday_frame(drift=0.0004)
    sig = sd.signals(f)["long"]
    assert sig.any()
    assert sd.rules_text()["buy_when"].startswith("[(close - ema(20)) / atr(14)]")


# --- risk: correlation and exposure ---------------------------------------------------------------------------------------


def _cand(**kw) -> Candidate:
    base = dict(symbol="BBB", underlying="BBB", sector="Banks", side="long", entry=100.0, stop=98.0, target=105.0, margin_per_unit=100.0,
                risk_per_unit=2.0, reward_per_unit=5.0, lot=1, charges_per_unit=0.05, spread_bps=3.0, quote_age_s=1.0)
    base.update(kw)
    return Candidate(**base)


def _book(open_=()) -> Book:
    return Book(capital=1_000_000, equity=1_000_000, day_start_equity=1_000_000, peak_equity=1_000_000, blocked=sum(p["margin"] for p in open_),
                open=list(open_), trades_today=0, consecutive_losses=0, last_loss_at={})


NOON = 12 * 60


def test_correlation_check_blocks_a_third_position_moving_with_two_others():
    cfg = RiskConfig(max_correlated=2, correlation_limit=0.75)
    held = [{"symbol": s, "underlying": s, "sector": "Banks", "margin": 50_000, "side": "long", "notional": 50_000} for s in ("HDFCBANK", "ICICIBANK")]
    res = check(cfg, _book(held), _cand(correlations={"HDFCBANK": 0.9, "ICICIBANK": 0.82}), NOON, time.time())
    c = next(x for x in res["checks"] if x["check"] == "Correlation")
    assert not c["ok"] and not res["ok"]
    res2 = check(cfg, _book(held), _cand(correlations={"HDFCBANK": 0.9, "ICICIBANK": 0.3}), NOON, time.time())
    assert next(x for x in res2["checks"] if x["check"] == "Correlation")["ok"]
    # a short against two longs is not the same direction
    res3 = check(RiskConfig(max_correlated=2, allow_short=True), _book(held), _cand(side="short", stop=102, target=95, correlations={"HDFCBANK": 0.9, "ICICIBANK": 0.9}), NOON, time.time())
    assert next(x for x in res3["checks"] if x["check"] == "Correlation")["ok"]


def test_exposure_cap_and_event_restriction():
    cfg = RiskConfig(max_exposure_pct=60, max_position_pct=100, max_sector_pct=100, risk_per_trade_pct=5)
    held = [{"symbol": "X", "underlying": "X", "sector": "IT", "margin": 500_000, "side": "long", "notional": 500_000}]
    res = check(cfg, _book(held), _cand(), NOON, time.time())
    assert res["ok"] and res["qty"] <= 1000  # 60% of 10 lakh = 6 lakh, 5 lakh held: room for ₹1 lakh = 1000 units
    assert "exposure cap" in next(x for x in res["checks"] if x["check"] == "Position size")["detail"]
    blocked = check(cfg, _book(), _cand(restriction="RBI policy at 10:00"), NOON, time.time())
    assert not blocked["ok"] and "RBI" in blocked["reason"]


# --- execution ------------------------------------------------------------------------------------------------------------------


def _quote(ltp=100.0, bid=99.95, ask=100.05) -> Quote:
    return Quote(key="K", ltp=ltp, prev_close=99, open=99, high=101, low=98, volume=1e6, vwap=100, bid=bid, ask=ask,
                 bids=[(bid, 5000), (bid - 0.05, 5000)], asks=[(ask, 5000), (ask + 0.05, 5000)], time=time.time())


def test_paper_broker_market_and_limit_orders():
    b = PaperBroker(slippage_bps=0)
    r = asyncio.run(b.place(OrderRequest("e1", "entry", "AAA", "K", "buy", 100), _quote()))
    assert r.status == "filled" and r.filled_qty == 100 and abs(r.avg_price - 100.05) < 0.01
    lim = OrderRequest("e2", "entry", "AAA", "K", "buy", 100, order_type="limit", limit_price=99.5)
    assert asyncio.run(b.place(lim, _quote())).status == "open"
    assert b.try_limit(lim, _quote(ltp=99.4, bid=99.35, ask=99.45)).avg_price == 99.45
    assert asyncio.run(b.place(OrderRequest("e3", "entry", "AAA", "K", "buy", 1), None)).status == "rejected"


def test_upstox_broker_on_a_mock_transport(monkeypatch):
    with pytest.raises(BrokerError) as off:
        UpstoxBroker("tok")  # a paper-only server (LIVE_TRADING_ENABLED off) never starts the real broker
    assert "paper only" in str(off.value)
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", True)
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.host, req.url.path, dict(req.url.params), json.loads(req.content or b"{}")))
        if req.url.path == "/v3/order/place":
            body = json.loads(req.content)
            if body["quantity"] == 7:
                return httpx.Response(400, json={"errors": [{"errorCode": "UDAPI1154", "message": "ip"}]})
            return httpx.Response(200, json={"status": "success", "data": {"order_ids": ["2501"]}})
        if req.url.path == "/v2/order/details":
            return httpx.Response(200, json={"data": {"status": "complete", "filled_quantity": 10, "average_price": 101.5}})
        return httpx.Response(404)

    b = UpstoxBroker("tok", transport=httpx.MockTransport(handler), retries=0)
    r = asyncio.run(b.place(OrderRequest("idem-1", "entry", "AAA", "NSE_EQ|X", "buy", 10)))
    assert r.status == "filled" and r.avg_price == 101.5 and r.broker_order_id == "2501"
    place = calls[0]
    assert place[1] == "api-hft.upstox.com" and place[4]["order_type"] == "MARKET" and place[4]["transaction_type"] == "BUY" and place[4]["tag"] == "idem-1"
    with pytest.raises(BrokerError) as e:
        asyncio.run(b.place(OrderRequest("idem-2", "entry", "AAA", "NSE_EQ|X", "buy", 7)))
    assert "static IP" in str(e.value) and not e.value.transient

    tries = []

    def busy(req: httpx.Request) -> httpx.Response:
        tries.append(1)
        return httpx.Response(429, json={"errors": [{"errorCode": "UDAPI10005", "message": "rate"}]})

    b2 = UpstoxBroker("tok", transport=httpx.MockTransport(busy), retries=1)
    with pytest.raises(BrokerError) as e2:
        asyncio.run(b2.status("1"))
    assert e2.value.transient and len(tries) == 2
    with pytest.raises(BrokerError):
        UpstoxBroker("")


# --- safety and governance ------------------------------------------------------------------------------------------------------


def test_governance_kill_switch_breakers_and_live_gates(monkeypatch):
    async def go():
        g = Governance()
        await g.load()
        assert g.block("a1") is None
        assert not g.live_status("a1", "upstox")["live"]  # LIVE_TRADING_ENABLED is off by default
        await g.kill_all("test")
        assert "global kill switch" in g.block("a1")
        await g.release_all()
        now = time.time()
        closes = [(now - 600 + i * 60, 22000 * (1 - 0.0015 * i)) for i in range(10)]
        why = await g.check_market(closes, now)
        assert why and "Nifty" in why and "circuit breaker" in g.block("a1", now)
        await g.clear("market halt")
        assert g.block("a1", now) is None
        await g.trip("unusual activity", "test", 10, kind="caution", now=now)
        factor, notes = g.caution("a1", now)
        assert factor == g.s.breakers.caution_size and notes
        for _ in range(g.s.breakers.max_order_failures):
            await g.note_order_failure("a1", "rejected", now)
        assert g.block("a1", now) and g.block("other", now) is None
        with pytest.raises(ValueError) as off:
            await g.grant_live("a1", LIVE_PHRASE, 10_000)  # paper-only server: refused even with the right phrase
        assert "paper only" in str(off.value) and "a1" not in g.s.live and g.snapshot()["paper_only"]
        monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", True)
        with pytest.raises(ValueError):
            await g.grant_live("a1", "yes please", 10_000)
        await g.grant_live("a1", LIVE_PHRASE, 10_000)
        gates = {x["gate"]: x["open"] for x in g.live_status("a1", "upstox")["gates"]}
        assert gates["live trading allowed for this trader (Safety page)"] and not all(gates.values())
        g2 = Governance()
        await g2.load()
        assert "a1" in g2.s.live  # persisted
        log = await Governance.audit_log()
        assert {"kill_all", "release_all", "live_granted"} <= {x["action"] for x in log}
        assert g.portfolio_room([{"capital": 1e6, "open": 20, "exposure": 0}]) is not None

    run(go())


def test_governance_api(client):
    r = client.get("/v1/trading/governance", headers=KEY)
    assert r.status_code == 200 and r.json()["kill_all"] is False and r.json()["live_phrase"] == LIVE_PHRASE
    body = r.json()
    body["limits"]["max_open_all"] = 9
    r = client.put("/v1/trading/governance", json={"limits": body["limits"]}, headers=KEY)
    assert r.json()["limits"]["max_open_all"] == 9
    assert client.post("/v1/trading/governance/kill-all", json={"reason": "drill"}, headers=KEY).json()["kill_all"] is True
    assert client.get("/v1/trading/governance", headers=KEY).json()["kill_all"] is True
    assert client.post("/v1/trading/governance/release-all", headers=KEY).json()["kill_all"] is False
    actions = [e["action"] for e in client.get("/v1/trading/audit", headers=KEY).json()["entries"]]
    assert {"safety_settings", "kill_all", "release_all"} <= set(actions)
    assert client.delete("/v1/trading/governance/breakers/nothing", headers=KEY).status_code == 404
    eng = client.get("/v1/trading/engines", headers=KEY).json()
    assert eng["total"] == 17 and {e["key"] for e in eng["engines"]} >= {"market_data", "safety", "portfolio", "backtesting"}
    port = client.get("/v1/trading/portfolio", headers=KEY).json()
    assert port["traders"] == [] and port["totals"]["positions"] == 0


# --- allocation and costs ------------------------------------------------------------------------------------------------------


def test_allocation_shrinks_a_strategy_that_keeps_losing():
    rng = np.random.default_rng(0)
    samples = [{"strategy": "good", "regime": "bullish", "r": float(rng.normal(0.4, 1)), "source": "live"} for _ in range(80)]
    samples += [{"strategy": "bad", "regime": "bullish", "r": float(rng.normal(-0.5, 1)), "source": "live"} for _ in range(80)]
    samples += [{"strategy": "new", "regime": "bullish", "r": -1.0, "source": "live"} for _ in range(3)]
    a = allocation.compute(samples)
    assert a["bullish"]["good"]["factor"] == 1.0
    assert a["bullish"]["bad"]["factor"] < 1.0
    assert a["bullish"]["new"]["factor"] == 1.0  # too few trades to judge
    f, note = allocation.factor(a, "bad", "bullish")
    assert f < 1 and note
    sh = allocation.shares(a, "bullish")
    assert abs(sum(x["share"] for x in sh) - 1) < 0.01 and sh[0]["strategy"] == "good"


def test_delivery_charges():
    c = costs.charges("equity_delivery", "sell", 100_000)
    assert c["total"] > costs.charges("equity_intraday", "sell", 100_000)["total"]  # STT 0.1% and the DP charge
    buy = costs.charges("equity_delivery", "buy", 100_000)
    assert buy["total"] > 100  # STT on the buy too
    assert costs.round_trip("equity_delivery", "long", 100_000, 100_000) == round(buy["total"] + c["total"], 2)


def test_fo_stt_is_the_rate_since_april_2026():
    """Budget 2026-27 raised STT on F&O sells from 1 April 2026: futures 0.05% (was 0.02%), options 0.15% of the premium
    (was 0.1%). A Nifty futures scalp's charges were a fifth too low."""
    assert costs.charges("futures", "sell", 1_000_000)["stt"] == 500.0
    assert costs.charges("futures", "buy", 1_000_000)["stt"] == 0.0
    assert costs.charges("options", "sell", 100_000)["stt"] == 150.0
    assert costs.charges("equity_intraday", "sell", 1_000_000)["stt"] == 250.0  # cash intraday unchanged


# --- backtests ------------------------------------------------------------------------------------------------------------------


def test_swing_backtest_holds_for_days_with_delivery_charges_and_full_scores():
    sd = strategies.parse(strategies.BUILTINS["swing-ema-pullback"])
    frames = {f"S{k}.NS": daily_frame(seed=k, sym=f"S{k}.NS") for k in range(5)}
    res = bt.run(sd, frames, bt.BtConfig(), daily_frame(seed=99, sym="^NSEI"))
    trades = res["_trades"]
    assert trades and all(t["days"] is not None and t["days"] <= sd.max_hold_days for t in trades)
    assert any(t["days"] > 1 for t in trades)
    one = trades[0]
    assert one["charges"] >= costs.round_trip("equity_delivery", "long", one["entry"] * one["qty"], one["exit"] * one["qty"]) * 0.99
    for k in ("sharpe", "sortino", "expectancy_r", "payoff_ratio", "walk_forward", "stress", "leakage"):
        assert k in res
    assert res["leakage"]["ok"] is True and res["leakage"]["checked"] > 0
    assert set(res["stress"]) == {"costs_doubled", "slippage_plus_5bps", "without_best_5pct", "monte_carlo"}
    assert res["stress"]["costs_doubled"]["avg_r"] < res["avg_r"]
    assert res["avg_days"] and res["avg_minutes"] is None


def test_limit_entries_and_scale_out_in_backtests():
    d = dict(strategies.BUILTINS["ema-volume"])
    d["name"] = "limit test"
    d["entry"] = {"type": "limit", "offset_atr": 2.0, "expire_bars": 1}
    sd = strategies.parse(d)
    frames = {"AAA.NS": intraday_frame(seed=5, days=40, drift=0.0002)}
    res = bt.run(sd, frames, bt.BtConfig(), leakage=False)
    assert res["counts"].get("limit not filled", 0) > 0
    assert all(t["entry_type"] == "limit" for t in res["_trades"])
    d2 = dict(strategies.BUILTINS["swing-breakout"])
    d2["name"] = "scale test"
    d2["scale_out"] = {"enabled": True, "at_r": 0.5, "fraction": 0.5, "move_stop": "entry"}
    res2 = bt.run(strategies.parse(d2), {f"S{k}.NS": daily_frame(seed=k, sym=f"S{k}.NS") for k in range(4)}, bt.BtConfig(), leakage=False)
    parts = [t for t in res2["_trades"] if t["partial"]]
    assert parts and res2["partial_exits"] == len(parts)


def test_leakage_check_catches_a_rule_that_looks_ahead():
    sd = strategies.parse(strategies.BUILTINS["swing-breakout"])
    frames = {"S1.NS": daily_frame(seed=1, sym="S1.NS"), "S2.NS": daily_frame(seed=2, sym="S2.NS")}
    real = sd.signals

    def peeking(f, ctx=None):
        out = real(f, ctx)
        nxt = np.r_[f.close[1:] > f.close[:-1], False]  # tomorrow's close
        return {k: v & nxt for k, v in out.items()}

    object.__setattr__(sd, "signals", peeking)
    res = bt.leakage_check(sd, frames, samples=20)
    assert res["checked"] > 0 and res["ok"] is False


def test_walk_forward_and_stricter_verdict():
    wf = bt.walk_forward(np.r_[np.full(10, 0.5), np.full(10, 0.4), np.full(10, -0.3), np.full(10, 0.6)])
    assert wf["positive"] == 3 and wf["consistent"]
    assert bt.walk_forward(np.ones(5))["positive"] is None


# --- weekly / monthly bars and the swing desk -----------------------------------------------------------------------------------


def test_weekly_and_monthly_bars():
    days = [datetime(2026, 11, 30, tzinfo=IST) + timedelta(days=k) for k in range(14) if (datetime(2026, 11, 30) + timedelta(days=k)).weekday() < 5]
    rows = [[int(d.timestamp()), 100 + k, 105 + k, 95 + k, 101 + k, 1000] for k, d in enumerate(days)]
    wk = group_bars(rows, "1w")
    assert len(wk) == 2 and wk[0][1] == 100 and wk[0][4] == 105 and wk[0][5] == 5000 and wk[0][2] == 109 and wk[0][3] == 95
    mo = group_bars(rows, "1mo")
    assert len(mo) == 2 and mo[0][4] == 101  # 30 Nov alone, then December


class _Candles:
    def __init__(self, f: Frame):
        self.dates = [datetime.fromtimestamp(int(t), IST).date() for t in f.t]
        self.open, self.high, self.low, self.close, self.volume = f.open, f.high, f.low, f.close, f.volume


def test_swing_desk_orders_on_a_signal_and_fills_at_the_open():
    sd = strategies.parse(strategies.BUILTINS["swing-breakout"])
    f = None
    for seed in range(40):  # a synthetic stock whose last daily bar is a breakout signal
        g = daily_frame(seed=seed, n=400, drift=0.002, sym="AAA")
        sig = sd.signals(g)["long"]
        hits = np.flatnonzero(sig)
        if len(hits) and hits[-1] > 300:
            f = Frame(np.column_stack([g.t, g.open, g.high, g.low, g.close, g.volume])[: hits[-1] + 1].tolist(), strategies.DAY_MINUTES, "AAA")
            break
    assert f is not None
    today = datetime.fromtimestamp(int(f.t[-1]), IST).date()
    nifty = daily_frame(seed=7, n=400, sym="^NSEI")

    class Market:
        async def candles(self, sym):
            return _Candles(nifty if sym == "^NSEI" else f)

    member = SimpleNamespace(symbol="AAA", key="NSE_EQ|AAA", industry="Tests")
    quote = SimpleNamespace(ltp=float(f.close[-1]) * 1.001)

    class View:
        market = Market()

        async def members(self):
            return [member]

        async def quotes(self, keys):
            return {k: quote for k in keys}

        def now(self):
            return time.time()

    events = []

    async def event(kind, msg, symbol=None, data=None):
        events.append(msg)

    from app.trading.risk import RiskConfig as RC

    tr = SimpleNamespace(
        replay=False, killed=False, paused=False, agent_id="agent-1", mode="live", state={}, regime={"tags": []}, _stats={}, view=View(), learner=None, realized=0.0,
        cfg=SimpleNamespace(swing=SwingSettings(enabled=True, strategies=["swing-breakout"]), unvalidated="paper_test", risk=RC()),
        gov=Governance(persist=False), event=event, _save=lambda *a, **k: None,
    )
    tr.capital = lambda: 1_000_000.0

    async def go():
        from app.trading import store

        await store.ensure_builtins()
        desk = SwingDesk(tr)
        now = datetime(today.year, today.month, today.day, 15, 45, tzinfo=IST).timestamp()
        await desk.evening(now, today.isoformat())
        assert desk.last["checked"] == 1
        assert [o["symbol"] for o in desk.orders if o["kind"] == "entry"] == ["AAA"], desk.last
        await desk._fill_orders(now + 17 * 3600)
        assert not desk.orders and len(desk.positions) == 1
        p = next(iter(desk.positions.values()))
        assert p["qty"] > 0 and p["entry"] * p["qty"] <= 1_000_000 * 0.30 + 1
        snap = desk.snapshot()
        assert snap["positions"][0]["symbol"] == "AAA"
        await desk.close(p, "target", now + 20 * 3600, p["target"])
        assert not desk.positions and tr.realized != 0
        assert any("Swing buy" in e for e in events) and any("Swing sell" in e for e in events)

    run(go())


def test_daily_bars_from_candles():
    f = daily_frame(n=10)
    rows = daily_bars(_Candles(f))
    assert len(rows) == 10 and rows[0][0] == int(f.t[0]) and rows[-1][4] == pytest.approx(f.close[-1])


def test_portfolio_shares():
    rows = [{"sector": "Banks", "notional": 100.0, "pnl": 5.0}, {"sector": "Banks", "notional": 50.0, "pnl": -1.0}, {"sector": "IT", "notional": 30.0, "pnl": 0.0}]
    out = portfolio._share(rows, lambda r: r["sector"], 1000.0)
    assert out[0]["name"] == "Banks" and out[0]["pct"] == 15.0 and out[0]["positions"] == 2


def test_ai_signal_falls_back_to_the_direction_models_on_an_older_ml_server():
    import asyncio

    from app.agent.skills import SKILLS, SkillContext, run_skill
    from app.ml_server import MlServerError

    from . import fakes

    class OldML(fakes.FakeML):
        async def predict(self, *a, **k):
            raise MlServerError("ML server 404: Not Found", 404)

        async def regime(self, *a, **k):
            raise MlServerError("ML server 404: Not Found", 404)

        async def anomaly(self, *a, **k):
            raise MlServerError("ML server 404: Not Found", 404)

    ml = OldML(finbert=False)
    ml.dir_prob, ml.dir_edge = 0.61, 0.04
    ctx = SkillContext(market=fakes.FakeMarket(), news=fakes.FakeNews(), ml=ml)
    r = asyncio.run(run_skill(SKILLS["prediction.ai_signal"], ctx, {"symbol": "RELIANCE.NS"}))
    assert r.ok, r.error
    d = r.data
    assert d["probability_up"] == 0.61 and d["model_validation_status"] == "PASSED" and d["direction"] == "BULLISH"
    assert "redeploy" in d["note"] and d["regime"] == {"error": "not on the ML server yet (it needs a redeploy)"}
    # A weak edge is not a call.
    ml.dir_edge = 0.0
    d = asyncio.run(run_skill(SKILLS["prediction.ai_signal"], ctx, {"symbol": "RELIANCE.NS"})).data
    assert d["model_validation_status"] == "FAILED" and d["direction"] == "NEUTRAL"


def test_upstox_blocked_by_the_network_is_told_plainly(client):
    import httpx

    from app.market.upstox import UpstoxError, unreachable

    cut = httpx.ConnectError("[Errno 104] Connection reset by peer")
    assert "this network cut the connection to upstox.com" in unreachable(cut)
    assert unreachable(httpx.ConnectError("[Errno -2] Name or service not known")) == "Upstox could not be reached (ConnectError)"

    async def boom():
        raise UpstoxError(unreachable(cut))

    client.app.add_api_route("/v1/test-upstox-down", boom)
    r = client.get("/v1/test-upstox-down")
    assert r.status_code == 502 and r.json()["detail"].startswith("Upstox could not be reached: this network cut") and r.json()["detail"].endswith("Try again in a minute.")


def test_yahoo_refusing_a_cloud_server_is_one_plain_warning_not_a_flood(caplog):
    import logging

    from app.market.data import YAHOO_REFUSALS, YahooRefusals

    assert YAHOO_REFUSALS in logging.getLogger("yfinance").filters
    f = YahooRefusals()
    yf_log = logging.getLogger("yfinance.test-refusals")
    yf_log.addFilter(f)
    with caplog.at_level(logging.INFO):
        for _ in range(20):
            yf_log.error('HTTP Error 401: {"finance":{"result":null,"error":{"code":"Unauthorized","description":"Invalid Crumb"}}}')
        yf_log.error("some other yfinance problem")
    texts = [r.getMessage() for r in caplog.records]
    assert sum("Invalid Crumb" in t for t in texts) == 0  # the flood is gone
    assert sum("Yahoo Finance refuses requests from this server" in t for t in texts) == 1  # said once
    assert "some other yfinance problem" in texts  # other errors still show
    assert f.count == 20 and f.note()["refused"] == 20


def test_hosting_services_database_addresses_work_with_asyncpg():
    from app.config import database_url

    assert database_url("postgres://u:p@dpg-x.oregon-postgres.render.com/db") == "postgresql+asyncpg://u:p@dpg-x.oregon-postgres.render.com/db"
    assert database_url("postgresql://u:p@ep-x.neon.tech/db?sslmode=require&channel_binding=require") == "postgresql+asyncpg://u:p@ep-x.neon.tech/db?ssl=require"
    assert database_url("postgresql+asyncpg://u:p@market-agent-db:5432/market_agent") == "postgresql+asyncpg://u:p@market-agent-db:5432/market_agent"
    assert database_url("sqlite+aiosqlite:///./data/x.db") == "sqlite+aiosqlite:///./data/x.db"
