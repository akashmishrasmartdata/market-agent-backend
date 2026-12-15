"""Paper portfolios: charges, fills at live prices, pending orders, the signals portfolio, live P&L, the API."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import db, paper
from app.main import create_app
from app.market.data import LiveQuote

from . import fakes
from .conftest import KEY, run

T0 = datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc)  # Monday 10:30 IST


def q(symbol: str, price: float, prev: float = None, open_: bool = True) -> LiveQuote:
    return LiveQuote(symbol=symbol, price=price, previous_close=prev or price, time=T0, currency="INR", market_open=open_)


def market(**prices) -> fakes.FakeMarket:
    m = fakes.FakeMarket(live_quotes={"^NSEI": q("^NSEI", 25900.0)})
    for k, v in prices.items():
        m.live_quotes[k.replace("_", ".")] = q(k.replace("_", "."), v)
    return m


def test_delivery_charges():
    buy = paper.charges("buy", 100_000, "RELIANCE.NS")
    assert buy == {"total": 118.62, "stt": 100.0, "exchange": 2.97, "sebi": 0.1, "stamp_duty": 15.0, "gst": 0.55, "dp": 0.0}
    sell = paper.charges("sell", 100_000, "RELIANCE.NS")
    assert sell["total"] == 119.55 and sell["dp"] == 15.93 and sell["stamp_duty"] == 0
    assert paper.charges("buy", 100_000, "RELIANCE.BO")["exchange"] == 3.75


def test_only_shares_and_etfs():
    assert "NIFTYBEES.NS" in paper.not_tradable("^NSEI")
    assert "GOLDBEES.NS" in paper.not_tradable("GOLD.MCX")
    assert "not futures" in paper.not_tradable("USDINR.CDS")
    assert paper.not_tradable("RELIANCE.NS") is None and paper.not_tradable("SBIN.BO") is None


def test_buy_sell_cash_average_and_realized_pnl():
    m = market(RELIANCE_NS=1280.0)

    async def go():
        p = await paper.create(m, "Mine", 1_000_000)
        b1 = await paper.place(m, p.id, "RELIANCE.NS", "buy", 100, now=T0)
        m.live_quotes["RELIANCE.NS"] = q("RELIANCE.NS", 1300.0, prev=1280.0)
        b2 = await paper.place(m, p.id, "RELIANCE.NS", "buy", 100, now=T0)
        s1 = await paper.place(m, p.id, "RELIANCE.NS", "sell", 50, now=T0)
        with pytest.raises(paper.PaperError, match="sell at most 150"):
            await paper.place(m, p.id, "RELIANCE.NS", "sell", 151, now=T0)
        with pytest.raises(paper.PaperError, match="not enough cash"):
            await paper.place(m, p.id, "RELIANCE.NS", "buy", 10_000, now=T0)
        with pytest.raises(paper.PaperError, match="index cannot be bought"):
            await paper.place(m, p.id, "^NSEI", "buy", 1, now=T0)
        snap = await paper.snapshot(m, p.id)
        return b1, b2, s1, snap

    b1, b2, s1, snap = run(go())
    assert b1["status"] == b2["status"] == s1["status"] == "filled"
    assert b1["price"] == 1280.0 and b1["charges"] == paper.charges("buy", 128_000)["total"]
    h = snap["holdings"][0]
    assert h["quantity"] == 150 and h["avg_price"] == 1290.0 and h["price"] == 1300.0 and h["pnl"] == 1500.0
    assert s1["realized_pnl"] == round(10 * 50 - paper.charges("sell", 65_000)["total"], 2)
    paid = b1["charges"] + b2["charges"] + s1["charges"]
    assert snap["cash"] == round(1_000_000 - 128_000 - 130_000 + 65_000 - paid, 2)
    assert snap["total_value"] == round(snap["cash"] + 150 * 1300, 2)
    assert snap["total_pnl"] == round(snap["total_value"] - 1_000_000, 2) and snap["charges_paid"] == round(paid, 2)
    assert snap["closed_trades"] == 1 and snap["win_rate"] == 1.0 and snap["benchmark"]["start"] == 25900.0


def test_a_closed_exchange_makes_a_pending_order_that_fills_at_the_next_open():
    m = market()
    m.live_quotes["TCS.NS"] = q("TCS.NS", 3200.0, open_=False)

    async def go():
        p = await paper.create(m, "Mine", 1_000_000)
        o = await paper.place(m, p.id, "TCS.NS", "buy", 10, now=T0)
        nothing = await paper.work_pending(m, T0)
        m.live_quotes["TCS.NS"] = q("TCS.NS", 3215.0, prev=3200.0, open_=True)
        filled = await paper.work_pending(m, T0 + timedelta(hours=12))
        o2 = await paper.place(m, p.id, "TCS.NS", "sell", 5, now=T0)
        m.live_quotes["TCS.NS"] = q("TCS.NS", 3215.0, open_=False)
        o3 = await paper.place(m, p.id, "TCS.NS", "sell", 5, now=T0)
        with pytest.raises(paper.PaperError, match="already in pending sells"):
            await paper.place(m, p.id, "TCS.NS", "sell", 1, now=T0)
        c = await paper.cancel(p.id, o3["id"])
        with pytest.raises(paper.PaperError, match="only a pending order"):
            await paper.cancel(p.id, o3["id"])
        return o, nothing, filled, o2, c, await paper.snapshot(m, p.id)

    o, nothing, filled, o2, c, snap = run(go())
    assert o["status"] == "pending" and "next open" in o["note"]
    assert nothing == 0 and filled == 1 and o2["status"] == "filled" and c["status"] == "cancelled"
    assert snap["holdings"][0]["quantity"] == 5 and snap["holdings"][0]["avg_price"] == 3215.0


async def add_prediction(symbol, signal, confidence="medium", direction="bullish", made=T0, target=date(2026, 12, 21), agent_id=None) -> str:
    async with db.sessions()() as s:
        p = db.Prediction(
            agent_id=agent_id, symbol=symbol, made_at=made, as_of=date(2026, 12, 11), horizon_days=5, target_date=target, last_close=100, likely=101,
            low=98, high=104, prob_up=0.6, direction=direction, confidence=confidence, signal=signal, models={},
        )
        s.add(p)
        await s.commit()
        return p.id


def test_the_signals_portfolio_follows_actionable_signals_only_and_exits_on_the_target_date():
    m = market(NIFTYBEES_NS=290.0, INFY_NS=1600.0, TCS_NS=3200.0)

    async def go():
        p = await paper.create(m, "Signals", 1_000_000, "signals", {"min_confidence": "medium", "allocation_pct": 10, "since": (T0 - timedelta(hours=1)).isoformat()})
        await add_prediction("^NSEI", "BULLISH bias (paper trading only)", made=T0)
        await add_prediction("INFY.NS", "No signal: confidence low is below the minimum (medium)", confidence="low", made=T0 + timedelta(seconds=1))
        await add_prediction("TCS.NS", "BULLISH bias (paper trading only)", confidence="low", made=T0 + timedelta(seconds=2))
        await add_prediction("GOLD.MCX", "BEARISH bias (paper trading only)", direction="bearish", made=T0 + timedelta(seconds=3))
        await add_prediction("^NSEI", "BULLISH bias (paper trading only)", made=T0 + timedelta(seconds=4), target=date(2026, 12, 23))
        await add_prediction("USDINR.CDS", "BULLISH bias (paper trading only)", made=T0 + timedelta(seconds=5))
        acted = await paper.follow_signals(m, T0 + timedelta(minutes=1))
        again = await paper.follow_signals(m, T0 + timedelta(minutes=2))  # each prediction is taken once
        mid = await paper.snapshot(m, p.id)
        await add_prediction("^NSEI", "BEARISH bias (paper trading only)", direction="bearish", made=T0 + timedelta(minutes=5))
        sold = await paper.follow_signals(m, T0 + timedelta(minutes=6))
        return p.id, acted, again, mid, sold, await paper.snapshot(m, p.id)

    pid, acted, again, mid, sold, end = run(go())
    assert acted == 1 and again == 0 and sold == 1
    h = mid["holdings"][0]
    assert h["symbol"] == "NIFTYBEES.NS" and h["quantity"] == int(100_000 // (290 * 1.0013)) and h["exit_on"] == "2026-12-23"
    counts = mid["settings"]["counts"]
    assert counts == {"bought": 1, "no_signal": 1, "low_confidence": 1, "bearish_not_held": 1, "held_longer": 1, "not_tradable": 1}
    log = mid["signal_log"]
    assert log[0]["decision"] == "not_tradable" and "not futures" in log[0]["why"]
    assert end["holdings"] == [] and end["orders"][0]["source"] == "signal" and end["orders"][0]["side"] == "sell"


def test_a_signal_position_is_sold_on_its_target_date():
    m = market(NIFTYBEES_NS=290.0)

    async def go():
        p = await paper.create(m, "Signals", 1_000_000, "signals", {"since": (T0 - timedelta(hours=1)).isoformat()})
        await add_prediction("^NSEI", "BULLISH bias (paper trading only)", made=T0, target=date(2026, 12, 15))
        await paper.follow_signals(m, T0)
        before = await paper.work_exits(m, datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc))
        m.live_quotes["NIFTYBEES.NS"] = q("NIFTYBEES.NS", 293.0, prev=290.0)
        on_day = await paper.work_exits(m, datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc))
        return before, on_day, await paper.snapshot(m, p.id)

    before, on_day, snap = run(go())
    assert before == 0 and on_day == 1
    assert snap["holdings"] == [] and snap["orders"][0]["source"] == "exit" and snap["orders"][0]["realized_pnl"] > 0


@pytest.fixture
def api():
    m = market(RELIANCE_NS=1280.0)
    app = create_app(services=fakes.services(market=m), run_scheduler=False)
    with TestClient(app) as c:
        c.market = m
        yield c


def test_portfolios_through_the_api(api):
    r = api.post("/v1/portfolios", headers=KEY, json={})
    assert r.status_code == 201 and r.json()["starting_cash"] == 1_000_000 and r.json()["name"] == "My paper portfolio"
    pid = r.json()["id"]
    pre = api.post(f"/v1/portfolios/{pid}/orders/preview", headers=KEY, json={"symbol": "RELIANCE.NS", "side": "buy", "quantity": 10})
    assert pre.status_code == 200 and pre.json()["value"] == 12800 and pre.json()["problem"] is None and pre.json()["fills"].startswith("now")
    o = api.post(f"/v1/portfolios/{pid}/orders", headers=KEY, json={"symbol": "RELIANCE.NS", "side": "buy", "quantity": 10})
    assert o.status_code == 201 and o.json()["status"] == "filled"
    bad = api.post(f"/v1/portfolios/{pid}/orders", headers=KEY, json={"symbol": "RELIANCE.NS", "side": "sell", "quantity": 11})
    assert bad.status_code == 400 and bad.json()["detail"] == "You hold 10 RELIANCE.NS; sell at most 10 (no short selling)."
    idx = api.post(f"/v1/portfolios/{pid}/orders", headers=KEY, json={"symbol": "^NSEI", "side": "buy", "quantity": 1})
    assert idx.status_code == 400 and "NIFTYBEES" in idx.json()["detail"]
    one = api.get(f"/v1/portfolios/{pid}", headers=KEY).json()
    assert one["holdings"][0]["quantity"] == 10 and one["orders"][0]["symbol"] == "RELIANCE.NS"
    lst = api.get("/v1/portfolios", headers=KEY).json()["portfolios"]
    assert lst[0]["holdings"] == 1 and "orders" not in lst[0]
    sig = api.post("/v1/portfolios", headers=KEY, json={"name": "Agent signals", "kind": "signals", "signals": {"min_confidence": "high", "allocation_pct": 5}})
    assert sig.status_code == 201 and sig.json()["settings"]["min_confidence"] == "high" and sig.json()["signal_log"] == []
    assert api.put(f"/v1/portfolios/{pid}", headers=KEY, json={"signals": {"min_confidence": "low"}}).status_code == 400
    assert api.delete(f"/v1/portfolios/{pid}", headers=KEY).status_code == 204
    assert api.get(f"/v1/portfolios/{pid}", headers=KEY).status_code == 404


def test_deleting_a_portfolio_removes_its_positions_and_orders(api):
    pid = api.post("/v1/portfolios", headers=KEY, json={}).json()["id"]
    api.post(f"/v1/portfolios/{pid}/orders", headers=KEY, json={"symbol": "RELIANCE.NS", "side": "buy", "quantity": 1})
    api.delete(f"/v1/portfolios/{pid}", headers=KEY)

    async def left():
        async with db.sessions()() as s:
            return (await s.execute(select(db.PaperOrder))).scalars().all() + (await s.execute(select(db.Position))).scalars().all()

    assert run(left()) == []
