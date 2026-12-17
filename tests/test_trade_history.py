"""The trade history (GET /v1/trading/history) and one trade's full report (GET /v1/trading/trades/{id})."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from app import db

from .conftest import KEY

UTC = timezone.utc


def _decision(at: datetime) -> dict:
    return {
        "at": at.timestamp(),
        "rules": {
            "buy_when": "EMA(9) crosses above EMA(21) and Close > VWAP",
            "sell_short_when": "EMA(9) crosses below EMA(21) and Close < VWAP",
            "exit_long_when": "EMA(9) crosses below EMA(21)",
            "stop": "1.5 ATR below/above the entry",
            "target": "2 × the risk",
            "trailing": "1.5 ATR behind the best price, once 1R in profit",
        },
        "scanner": {"score": 46, "parts": {"trend": 15, "liquidity": 10, "spread": 7.7, "move": 4.3}, "change_pct": 0.711, "rvol_day": 1.25},
        "regime_detail": {"regime": "uncertain", "vix": {"value": 14.6, "change_pct": -2.47}, "event": "CPI inflation on Mon 14 Dec"},
        "learner": {"verdict": "weak", "estimate_r": -0.32, "why": "similar setups averaged -0.32R: half size"},
        "allocation": {"why": "the evidence leans negative here: half size"},
        "models": {"prob_up": 0.62},
        "rr": 2.0,
        "max_hold": 60,
        "checks": [{"check": "Kill switch", "ok": True, "detail": "off"}, {"check": "Trades today", "ok": True, "detail": "1 of 20"}],
    }


def _trade(**kw) -> db.TradingTrade:
    base = dict(
        agent_id="trader-1", mode="live", strategy_id="ema-crossover", strategy_name="EMA crossover", timeframe="5m", symbol="BOSCHLTD",
        underlying="BOSCHLTD", instrument="equity", trade_key="NSE_EQ|B", watch_key="NSE_EQ|B", side="long", qty=1, lot=1, entry_price=58111.62,
        watch_entry=58111.62, stop=57859.21, target=58581.58, cur_stop=57859.21, risk_rupees=252.41, margin=11622.0, entry_charges=20.0,
    )
    base.update(kw)
    return db.TradingTrade(**base)


def _seed() -> dict:
    async def go():
        async with db.sessions()() as s:
            s.add(db.TradingAgent(id="trader-1", name="Intraday paper trader", settings={}))
            loss = _trade(
                idem_key="a", entry_time=datetime(2026, 12, 14, 4, 0, tzinfo=UTC), status="closed", exit_time=datetime(2026, 12, 14, 4, 25, tzinfo=UTC),
                exit_price=57843.43, exit_reason="stop", gross=-268.19, charges=61.5, net=-329.69, r=-1.31,
                track={"mfe_r": 0.4, "mae_r": -1.05, "path": [[0.2, -0.1, 0.1], [0.4, -1.05, -1.0]]}, decision=_decision(datetime(2026, 12, 14, 3, 59, tzinfo=UTC)),
                review={"outcome": "loss", "quality": "mixed", "right": ["with the trend"], "wrong": ["late in the move"]},
            )
            win = _trade(
                idem_key="b", symbol="NIFTY26DEC26000CE", underlying="NIFTY", instrument="option", qty=150, lot=75, entry_price=120.0,
                watch_entry=26000.0, stop=25950.0, target=26100.0, cur_stop=26040.0, risk_rupees=3750.0,
                entry_time=datetime(2026, 12, 14, 8, 0, tzinfo=UTC), status="closed", exit_time=datetime(2026, 12, 14, 8, 40, tzinfo=UTC),
                exit_price=150.0, exit_reason="trailing stop", gross=4500.0, charges=110.0, net=4390.0, r=1.17,
                track={"mfe_r": 1.6, "mae_r": -0.2}, decision=_decision(datetime(2026, 12, 14, 7, 59, tzinfo=UTC)), review={"outcome": "win"},
            )
            # 19:00 UTC on the 14th is 00:30 IST on the 15th: it belongs to the 15th
            still = _trade(idem_key="c", symbol="RELIANCE", underlying="RELIANCE", side="short", entry_time=datetime(2026, 12, 14, 19, 0, tzinfo=UTC), decision={})
            s.add_all([loss, win, still])
            await s.flush()
            s.add(db.TradingOrder(agent_id="trader-1", idem_key="o1", trade_id=loss.id, purpose="entry", symbol="BOSCHLTD", instrument_key="NSE_EQ|B",
                                  side="buy", qty=1, filled_qty=1, avg_price=58111.62, status="filled", created_at=datetime(2026, 12, 14, 4, 0, tzinfo=UTC)))
            s.add(db.TradingOrder(agent_id="trader-1", idem_key="o2", trade_id=loss.id, purpose="exit", symbol="BOSCHLTD", instrument_key="NSE_EQ|B",
                                  side="sell", qty=1, filled_qty=1, avg_price=57843.43, status="filled", reason="stop", created_at=datetime(2026, 12, 14, 4, 25, tzinfo=UTC)))
            s.add(db.TradingEvent(agent_id="trader-1", kind="entry", symbol="BOSCHLTD", message="Bought 1 BOSCHLTD at ₹58,111.62", data={"trade_id": loss.id},
                                  at=datetime(2026, 12, 14, 4, 0, 1, tzinfo=UTC)))
            s.add(db.TradingEvent(agent_id="trader-1", kind="exit", symbol="BOSCHLTD", message="Sold 1 BOSCHLTD at ₹57,843.43 (stop)", data={"trade_id": loss.id},
                                  at=datetime(2026, 12, 14, 4, 25, 1, tzinfo=UTC)))
            s.add(db.TradingEvent(agent_id="trader-1", kind="entry", symbol="BOSCHLTD", message="another trade's entry", data={"trade_id": "someone-else"},
                                  at=datetime(2026, 12, 14, 4, 10, tzinfo=UTC)))
            await s.commit()
            return {"loss": loss.id, "win": win.id, "open": still.id}

    return asyncio.run(go())


def test_trades_are_grouped_by_indian_day_with_each_days_totals(client):
    ids = _seed()
    h = client.get("/v1/trading/history?start=2026-12-14&end=2026-12-15", headers=KEY).json()
    assert [d["day"] for d in h["days"]] == ["2026-12-15", "2026-12-14"]
    d15, d14 = h["days"]
    assert [t["id"] for t in d15["trades"]] == [ids["open"]] and d15["summary"]["open"] == 1
    assert [t["id"] for t in d14["trades"]] == [ids["loss"], ids["win"]]  # in time order within the day
    s14 = d14["summary"]
    assert s14["trades"] == 2 and s14["wins"] == 1 and s14["losses"] == 1 and s14["win_rate"] == 0.5
    assert s14["net"] == round(4390.0 - 329.69, 2) and s14["charges"] == 171.5 and s14["best"] == 4390.0 and s14["worst"] == -329.69
    assert h["totals"]["trades"] == 3 and h["totals"]["closed"] == 2
    t = d14["trades"][0]
    assert t["agent"] == "Intraday paper trader" and t["held_minutes"] == 25 and t["day"] == "2026-12-14"
    assert h["agents"] == [{"id": "trader-1", "name": "Intraday paper trader"}]

    wins = client.get("/v1/trading/history?start=2026-12-14&end=2026-12-15&outcome=win", headers=KEY).json()
    assert [t["id"] for d in wins["days"] for t in d["trades"]] == [ids["win"]]
    found = client.get("/v1/trading/history?start=2026-12-14&end=2026-12-15&q=nifty", headers=KEY).json()
    assert [t["id"] for d in found["days"] for t in d["trades"]] == [ids["win"]]
    only_14 = client.get("/v1/trading/history?start=2026-12-14&end=2026-12-14", headers=KEY).json()
    assert [d["day"] for d in only_14["days"]] == ["2026-12-14"]


def test_a_trades_report_says_why_it_was_taken_and_closed_with_money_orders_and_timeline(client):
    ids = _seed()
    r = client.get(f"/v1/trading/trades/{ids['loss']}", headers=KEY).json()
    assert r["agent"] == "Intraday paper trader" and r["held_minutes"] == 25
    taken = " ".join(r["story"]["taken"])
    assert 'The strategy "EMA crossover" (5m candles) said buy BOSCHLTD at 09:29: EMA(9) crosses above EMA(21) and Close > VWAP.' in taken
    assert "scored it 46 out of 100" in taken and "India VIX 14.6" in taken and "CPI inflation" in taken
    assert "62% chance of the price going up" in taken and "similar setups averaged -0.32R" in taken and "All 2 risk checks passed." in taken
    assert r["story"]["exit"].startswith("The price fell to the stop at 57,859.21, set at entry (1.5 ATR below/above the entry)")
    assert "lost ₹330 after ₹62 of charges" in r["story"]["result"] and "-1.31R" in r["story"]["result"] and "Held 25 minutes." in r["story"]["result"]
    m = r["money"]
    assert m["gross"] == -268.19 and m["entry_charges"] == 20.0 and m["exit_charges"] == 41.5 and m["net"] == -329.69 and m["capital_used"] == 11622.0
    assert [o["purpose"] for o in r["orders"]] == ["entry", "exit"]
    kinds = [i["kind"] for i in r["timeline"]]
    assert kinds == ["signal", "order", "entry", "order", "exit"]  # another trade's event is left out
    assert r["decision"]["rules"]["stop"] and r["review"]["wrong"] == ["late in the move"] and r["path"]

    w = client.get(f"/v1/trading/trades/{ids['win']}", headers=KEY).json()
    assert "It bought the call option NIFTY26DEC26000CE for it." in " ".join(w["story"]["taken"])
    assert "from 25,950.00 to 26,040.00" in w["story"]["exit"] and "The NIFTY price then came back" in w["story"]["exit"]
    assert "(2 lots of 75)" in " ".join(w["story"]["taken"])
    o = client.get(f"/v1/trading/trades/{ids['open']}", headers=KEY).json()
    assert o["story"]["exit"].startswith("Still open") and o["story"]["result"] is None
    assert client.get("/v1/trading/trades/nope", headers=KEY).status_code == 404


def test_health_warns_when_the_data_is_on_a_disk_that_is_erased(client, monkeypatch):
    from app import config

    assert client.get("/health").json()["database_warning"] is None
    monkeypatch.setattr(config, "EPHEMERAL_DISK", True)
    warning = client.get("/health").json()["database_warning"]
    if db.is_mongo():
        assert warning is None  # MongoDB keeps the data wherever the backend runs
    else:
        assert "not being kept" in warning and "MONGODB_URL" in warning


def test_live_entries_and_exits_are_also_written_to_the_server_log(caplog):
    import logging

    from app.trading import store

    from .conftest import run

    with caplog.at_level(logging.INFO, logger="trading.store"):
        run(store.event("trader-1abc", "live", "exit", "Sold 1 BOSCHLTD at ₹57,843.43 (stop)"))
        run(store.event("trader-1abc", "replay:x", "exit", "a replay's exit"))
        run(store.event("trader-1abc", "live", "scan", "scanned 500"))
    lines = [r.getMessage() for r in caplog.records if r.name == "trading.store"]
    assert lines == ["trade exit [trader-1] Sold 1 BOSCHLTD at ₹57,843.43 (stop)"]
