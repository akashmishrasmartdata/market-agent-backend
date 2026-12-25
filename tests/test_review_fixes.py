"""Fixes from the 16 Dec 2026 review, one test each: a paper-only server (the real-money switch strict, no real broker,
no live permission, the order token not read), the portfolio limits across traders checked again right before each
entry order with resting and in-flight entries counted, the bar caches pruned, and longer-timeframe indicators given
enough history."""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config as app_config
from app import db
from app.market.upstox import BARS_KEEP_SECONDS, TODAY_KEEP_SECONDS
from app.trading import strategy as strategies
from app.trading.broker import PaperBroker
from app.trading.engine import MAX_KEEP_BARS, keep_bars
from app.trading.governance import LIVE_PHRASE, Governance
from app.trading.manager import TradingManager
from app.trading.views import IST, days_for, history_bars

from .conftest import KEY, run
from .test_paper_fixes import _trader
from .test_trading import DAY, STOCK, _open, _strategy, replay_day
from .test_upstox import market as upstox_market

# --- a paper-only server --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value,on", [("1", True), ("yes", True), ("TRUE", True), ("on", True), ("", False), ("0", False), ("off", False),
                                      ("enabled", False), ("of", False), ("2", False), ("no", False)])
def test_the_real_money_switch_turns_on_only_when_asked_exactly(monkeypatch, value, on):
    monkeypatch.setenv("LIVE_TRADING_TEST_SWITCH", value)
    assert app_config._strict_on("LIVE_TRADING_TEST_SWITCH") is on


def test_a_paper_only_server_keeps_every_real_order_path_shut(client: TestClient):
    assert app_config.LIVE_TRADING_ENABLED is False and app_config.UPSTOX_TRADING_TOKEN == ""  # the order token is not even read
    h = client.get("/health").json()
    assert h["real_orders_enabled"] is False and h["paper_trading_only"] is True
    real = {"execution": {"broker": "upstox"}}
    r = client.post("/v1/trading/agents", json={"name": "Real", "settings": real}, headers=KEY)
    assert r.status_code == 400 and "paper only" in r.json()["detail"]
    r = client.post("/v1/trading/agents", json={"name": "Paper"}, headers=KEY)
    assert r.status_code == 201 and r.json()["real_orders_enabled"] is False
    aid = r.json()["id"]
    r = client.put(f"/v1/trading/agents/{aid}", json={"settings": real}, headers=KEY)
    assert r.status_code == 400 and "Choose Paper" in r.json()["detail"]
    assert client.get(f"/v1/trading/agents/{aid}", headers=KEY).json()["settings"]["execution"]["broker"] == "paper"
    r = client.post(f"/v1/trading/agents/{aid}/live", json={"phrase": LIVE_PHRASE, "max_order_value": 10_000}, headers=KEY)
    assert r.status_code == 400 and "paper only" in r.json()["detail"]
    g = client.get("/v1/trading/governance", headers=KEY).json()
    assert g["paper_only"] is True and g["paper_only_text"] and aid not in g["live"]


def test_with_the_switch_on_the_real_broker_can_still_be_chosen(client: TestClient, monkeypatch):
    monkeypatch.setattr(app_config, "LIVE_TRADING_ENABLED", True)
    r = client.post("/v1/trading/agents", json={"name": "Real", "settings": {"execution": {"broker": "upstox"}}}, headers=KEY)
    assert r.status_code == 201 and r.json()["real_orders_enabled"] is True


# --- the portfolio limits across traders -------------------------------------------------------------------------------------


def test_portfolio_room_counts_pending_entries_and_the_new_position():
    g = Governance()
    g.s.limits.max_open_all, g.s.limits.max_exposure_all_pct = 3, 100.0
    books = [{"capital": 1e6, "open": 1, "exposure": 500_000.0, "pending": 2, "pending_exposure": 300_000.0}]
    assert "3 positions open or being opened" in g.portfolio_room(books)
    books[0]["pending"] = 1
    assert g.portfolio_room(books) is None  # 2 open or pending, ₹8 lakh of ₹10 lakh
    assert "would take market exposure" in g.portfolio_room(books, extra=250_000)
    assert g.portfolio_room(books, extra=150_000) is None
    assert g.portfolio_room([{"capital": 1e6, "open": 20, "exposure": 0}]) is not None  # books without the new keys still work


def test_the_portfolio_view_counts_resting_and_in_flight_entries():
    book = SimpleNamespace(capital=1e6, equity=1e6, day_start_equity=1e6)
    tr = SimpleNamespace(agent_id="a1", name="A", book=lambda: book, positions={}, pending={"o1": {"notional": 40_000.0}}, entering={"i1": 25_000.0},
                         swing=SimpleNamespace(positions={}, notional=lambda: 0.0), real_net=lambda: {})
    (b,) = TradingManager.books(SimpleNamespace(live={"a1": tr}))
    assert b["open"] == 0 and b["pending"] == 2 and b["pending_exposure"] == 65_000.0 and b["real"] == {}


def test_an_entry_that_would_break_the_portfolio_limits_is_not_sent():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        await tr.load()
        tr.gov.s.limits.max_exposure_all_pct = 1.0  # ₹10,000 across all traders
        tr.portfolio = lambda: [{"capital": 1e6, "day_pnl": 0.0, "open": 0, "exposure": 9_000.0}]  # another trader already holds ₹9,000
        await replay_day(tr, tr.view)
        async with db.sessions()() as s:
            events = (await s.execute(select(db.TradingEvent.message).where(db.TradingEvent.kind == "reject"))).scalars().all()
        return tr, events

    tr, events = run(go())
    assert not tr.positions and tr.counts["rejected: risk"] >= 1
    assert any("would take market exposure" in e for e in events)


def test_an_entry_on_its_way_holds_its_room_until_it_is_on_the_book():
    seen, box = [], {}

    class Spy(PaperBroker):
        async def place(self, req, q):
            seen.append(dict(box["tr"].entering))
            return await super().place(req, q)

    async def go():
        sid = await _strategy()
        tr = box["tr"] = _trader(sid=sid)
        await tr.load()
        tr._broker = Spy(tr.cfg.risk.slippage_bps)
        tr.portfolio = lambda: [{"capital": 1e6, "day_pnl": 0.0, "open": len(tr.positions), "exposure": 0.0}]
        await replay_day(tr, tr.view)
        return tr

    tr = run(go())
    assert seen and all(len(x) == 1 and next(iter(x.values())) > 0 for x in seen)  # the order's value, while it is sent
    assert tr.entering == {}  # and gone once the position (or the rejection) is done


def test_a_swing_buy_keeps_to_the_portfolio_limits_too():
    async def go():
        tr = _trader()
        tr.replay = False
        tr.gov.s.limits.max_exposure_all_pct = 1.0  # ₹10,000 across all traders
        tr.portfolio = lambda: [{"capital": 1e6, "open": 0, "exposure": 9_000.0}]
        notes = []

        async def event(kind, msg, *a, **k):
            notes.append(msg)

        tr.event = event
        o = {"symbol": "AAA", "key": STOCK.key, "stop": 900.0, "target": 1100.0, "strategy_id": "swing-breakout", "strategy_name": "Swing", "day": DAY.isoformat(),
             "close": 950.0}
        await tr.swing._enter(o, 950.0, _open(DAY) + 300)
        blocked = (dict(tr.swing.positions), notes[-1])
        tr.gov.s.limits.max_exposure_all_pct = 200.0
        await tr.swing._enter(o, 950.0, _open(DAY) + 300)
        return blocked, tr.swing.positions, tr.entering

    (held, note), after, entering = run(go())
    assert held == {} and "portfolio limits" in note and "would take market exposure" in note
    assert len(after) == 1 and entering == {}  # bought once there is room; its reservation gone once it is held


# --- the caches ----------------------------------------------------------------------------------------------------------------


def test_the_upstox_bar_caches_drop_what_would_be_fetched_again():
    m, _ = upstox_market()
    now = time.time()
    today = datetime.now(IST).date()
    m._bars = {("AAA", "1m", 7): (("K", today), now - 60, {}), ("OLD", "1m", 7): (("K", today - timedelta(days=1)), now - 60, {}),
               ("STALE", "1m", 7): (("K", today), now - BARS_KEEP_SECONDS - 1, {})}
    m._today = {("AAA", "1m"): ("K", now - 5, {}), ("GONE", "1m"): ("K", now - TODAY_KEEP_SECONDS - 1, {})}
    m._prune()
    assert set(m._bars) == {("AAA", "1m", 7)} and set(m._today) == {("AAA", "1m")}


def test_the_trader_keeps_bars_only_of_what_it_watches():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        await tr.load()
        tr._bars["NSE_EQ|GONE"] = [[0, 1, 1, 1, 1, 1]]
        await replay_day(tr, tr.view, until=_open(DAY) + 30 * 60)
        return tr

    tr = run(go())
    assert "NSE_EQ|GONE" not in tr._bars and STOCK.key in tr._bars


# --- longer timeframes get enough history ------------------------------------------------------------------------------------


MTF = {
    "name": "Hourly trend", "timeframe": "5m", "direction": "long",
    "long_entry": {"all": [{"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 50}, "tf": "1h"}}]},
    "stop": {"type": "atr", "value": 1.5}, "target": {"type": "rr", "value": 2}, "max_hold_minutes": 60,
}


def test_a_strategy_knows_how_many_bars_its_indicators_need():
    sd = strategies.parse(MTF)
    assert sd.bars_needed() == 3 * 50 * 12 == 1800  # an hourly EMA of 50, in 5-minute bars
    # The review of 22 Dec 2026: an hourly chart holds 90 sessions (6,750 five-minute bars), at most MAX_KEEP_BARS.
    assert keep_bars(sd) == MAX_KEEP_BARS > history_bars(5)
    assert strategies.parse({**MTF, "long_entry": {"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 20}}}}).bars_needed() == 60
    assert days_for(5, 1800) >= 26 * 7 // 5  # some 26 sessions of 5-minute bars


def test_earlier_bars_from_the_broker_fill_what_the_one_minute_history_lacks():
    asked = []

    async def earlier_bars(key, name, minutes, days):
        asked.append((key, minutes, days))
        start = datetime(DAY.year, DAY.month, DAY.day, 9, 15, tzinfo=IST).timestamp() - 60 * 86400
        return np.asarray([[start + i * 300, 1000, 1001, 999, 1000, 10] for i in range(5000)], dtype=float)  # more than the frame keeps

    async def go():
        sid = await _strategy(MTF, sid="mtf")
        tr = _trader(sid=sid)
        tr.view.earlier_bars = earlier_bars
        await tr.load()
        await tr._load_strategies(force=True)
        now = _open(DAY) + 3 * 3600
        tr.view.advance(now)
        sd = tr._strats["mtf"][1]
        tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
        alone = len(tr._frame(STOCK.key, 5, now, keep_bars(sd)).close)
        await tr._fetch_earlier({STOCK.key: {"symbol": STOCK.symbol}}, now)
        tr._frames.clear()
        both = tr._frame(STOCK.key, 5, now, keep_bars(sd))
        await tr._fetch_earlier({STOCK.key: {"symbol": STOCK.symbol}}, now)  # fetched once a day
        return alone, both, sd

    alone, both, sd = run(go())
    assert len(asked) == 1 and asked[0][1] == 5
    assert alone < keep_bars(sd) and len(both.close) == keep_bars(sd)
    assert np.all(np.diff(both.t) > 0)  # in time order, no bar twice


def test_a_strategy_read_without_its_earlier_bars_is_counted_and_shown():
    async def go():
        sid = await _strategy(MTF, sid="mtf")
        tr = _trader(sid=sid)
        tr.replay = False  # as a live trader
        await tr.load()
        await tr._load_strategies(force=True)
        now = _open(DAY) + 3 * 3600
        tr.view.advance(now)
        tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
        tr.scan_info = {}
        await tr._signals_in({STOCK.key: {"kind": "stock", "symbol": STOCK.symbol, "underlying": STOCK.symbol}}, now, (None, None))
        return tr

    tr = run(go())
    name = tr._strats["mtf"][0].name
    assert tr.scan_info["history_missing"] == {name: 1} and tr.counts["rules read without the earlier days' bars"] == 1


def test_a_daily_rule_in_an_intraday_strategy_counts_whole_sessions():
    sd = strategies.parse({**MTF, "long_entry": {"left": "close", "op": "gt", "right": {"ind": "sma", "params": {"period": 20}, "tf": "1d"}}})
    assert sd.bars_needed() == 3 * 20 * 75  # 75 five-minute bars a session
    assert keep_bars(sd) == 0  # a daily rule keeps every bar there is


def test_the_models_read_the_earlier_bars_too():
    tr = _trader()
    start = datetime(DAY.year, DAY.month, DAY.day, 9, 15, tzinfo=IST).timestamp()
    older = np.asarray([[start - 400 * 3600 + i * 3600, 1, 1, 1, 1, 1] for i in range(400)], dtype=float)  # all before the day
    recent = np.asarray([[start + i * 3600, 1, 1, 1, 1, 1] for i in range(5)], dtype=float)
    tr._earlier[("K", 60)] = (DAY.isoformat(), 0.0, older)
    out = tr._with_earlier("K", 60, recent, 330)
    assert len(out) == 330 and out[-1][0] == recent[-1][0] and np.all(np.diff(out[:, 0]) > 0)
    assert len(tr._with_earlier("K", 60, recent, 0)) == len(older[older[:, 0] < start]) + 5
    assert tr._with_earlier("OTHER", 60, recent, 330) is recent
