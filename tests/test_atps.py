"""The single strategy, ATPS (the owner's spec of 17 Dec 2026): the trader's settings held to it, its quality score and
mandatory conditions, the stop entry (in the backtest, a replay and live paper), and what a single-strategy server
refuses (another strategy's signal, a stop moved away, a stop entry moved, the optimizer applying by itself, an
automatic pause). Its rules bar by bar are in test_builtin_strategies.py."""

from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import select

from app import config as app_config
from app import db
from app.trading import atps, risk, store
from app.trading import backtest as bt
from app.trading import strategy as strategies
from app.trading.broker import BrokerError, ShutBroker, UpstoxBroker
from app.trading.engine import TraderConfig, pos_from_row
from app.trading.governance import LIVE_PHRASE
from app.trading.indicators import Frame
from app.trading.risk import Candidate

from .conftest import KEY, run
from .test_builtin_strategies import frame_for
from .test_paper_fixes import _row, _trader
from .test_real_orders import _plan, _quotes
from .test_trading import BREAKOUT, DAY, STOCK, _open, _strategy


@pytest.fixture
def single(monkeypatch):
    """A single-strategy server (the tests' default is off: they trade the other strategies)."""
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)


# --- the settings ---------------------------------------------------------------------------------------------------------------


def test_enforce_holds_a_traders_settings_to_the_strategy():
    cfg = TraderConfig.model_validate({"strategies": ["ema-crossover", "momentum"], "llm_mode": "enhanced", "use_models": False,
                                       "risk": {"risk_per_trade_pct": 1.0, "max_daily_loss_pct": 3.0, "max_trades_per_day": 12, "max_open_positions": 6,
                                                "max_consecutive_losses": 5, "min_rr": 1.2},
                                       "execution": {"broker": "upstox"}, "swing": {"enabled": True}, "plan": {"adaptive": True, "patience": True}})
    changed = atps.enforce(cfg)
    r = cfg.risk
    # What trades is the owner's switches (Strategies page), read by the trader: the saved list is left as it is.
    assert cfg.strategies == ["ema-crossover", "momentum"] and cfg.execution.broker == "paper" and cfg.swing.enabled is False
    assert (r.risk_per_trade_pct, r.max_daily_loss_pct, r.max_trades_per_day, r.max_open_positions, r.max_consecutive_losses) == (0.5, 1.5, 5, 3, 3)
    assert r.min_rr == 2 and r.rr_floor >= 2
    assert cfg.plan.adaptive is False and cfg.plan.patience is False and cfg.plan.select_best is True
    assert cfg.use_models is True and cfg.llm_mode == "hybrid" and cfg.unvalidated == "paper_test" and cfg.index_hold_max <= 30
    assert any(x.startswith("broker:") for x in changed) and atps.enforce(cfg) == []  # held already: nothing more to change


def test_a_stricter_setting_the_owner_chose_stays():
    cfg = TraderConfig.model_validate({"risk": {"risk_per_trade_pct": 0.25, "max_trades_per_day": 2, "max_open_positions": 1, "min_rr": 3}})
    atps.enforce(cfg)
    assert (cfg.risk.risk_per_trade_pct, cfg.risk.max_trades_per_day, cfg.risk.max_open_positions, cfg.risk.min_rr) == (0.25, 2, 1, 3)


def test_on_a_single_strategy_server_every_saved_setting_is_held_to_the_rules(single):
    cfg = TraderConfig.model_validate({"strategies": ["ema-crossover"], "execution": {"broker": "upstox"}, "risk": {"risk_per_trade_pct": 2}})
    assert cfg.execution.broker == "paper" and cfg.risk.risk_per_trade_pct == 0.5


def test_off_the_settings_are_as_saved():
    cfg = TraderConfig.model_validate({"strategies": ["ema-crossover"], "risk": {"risk_per_trade_pct": 1.0}})
    assert cfg.strategies == ["ema-crossover"] and cfg.risk.risk_per_trade_pct == 1.0


# --- the quality score ------------------------------------------------------------------------------------------------------------


def _setup(sid: str = "atps-index", seed: int = 5):
    """A long signal of the strategy on the test bars, with the stop entry's price and the levels from it."""
    sd = strategies.builtin(sid)
    f = frame_for(sd, seed)
    i = int(np.flatnonzero(sd.signals(f)["long"])[0])
    entry = sd.entry_trigger(f, i, "long")
    stop, target, why = sd.levels(f, i, "long", entry)
    assert stop is not None, why
    return sd, f, i, entry, stop, target


GOOD_AI = {"p": 0.68, "agree": 1, "news": None}


def test_a_signal_with_the_ai_behind_it_passes_every_mandatory_condition():
    sd, f, i, entry, stop, target = _setup()
    q = atps.assess(sd, f, i, "long", entry, stop, target, GOOD_AI)
    assert q["failed"] == [] and q["ai_checked"] and q["rr"] == pytest.approx(2.0)
    assert [p["key"] for p in q["parts"]] == ["trend", "ema", "volume", "vwap", "structure", "ai", "rr"]
    assert sum(p["max"] for p in q["parts"]) == 100 and all(p["ok"] for p in q["parts"])
    assert 60 <= q["score"] <= 100 and q["band"] == atps.band(q["score"])
    assert q["score"] == round(sum(p["points"] for p in q["parts"])) or abs(q["score"] - sum(p["points"] for p in q["parts"])) <= 1
    assert "quality" in atps.text(q) and f"{q['score']}/100" in atps.text(q)


def test_the_score_follows_how_strongly_the_ai_agrees():
    sd, f, i, entry, stop, target = _setup()
    weak = atps.assess(sd, f, i, "long", entry, stop, target, {"p": 0.52, "agree": None, "news": None})
    strong = atps.assess(sd, f, i, "long", entry, stop, target, {"p": 0.72, "agree": 1, "news": 0.4})
    assert weak["failed"] == [] and strong["score"] > weak["score"]


@pytest.mark.parametrize("ai,words", [({"p": 0.45, "agree": 1, "news": None}, "does not confirm"),
                                      ({"p": None, "agree": None, "news": None}, "no prediction"),
                                      ({"p": 0.7, "agree": 0, "news": None}, "conflict"),
                                      ({"p": 0.7, "agree": 1, "news": -0.6}, "news sentiment")])
def test_an_ai_that_does_not_validate_rejects_the_trade_whatever_the_score(ai, words):
    sd, f, i, entry, stop, target = _setup()
    q = atps.assess(sd, f, i, "long", entry, stop, target, ai)
    assert any(words in x for x in q["failed"]), q["failed"]
    assert next(p for p in q["parts"] if p["key"] == "ai")["ok"] is False


def test_without_the_models_the_ai_part_is_left_out_and_the_rest_scaled_to_100():
    sd, f, i, entry, stop, target = _setup()
    q = atps.assess(sd, f, i, "long", entry, stop, target, None)
    assert not q["ai_checked"] and "ai" not in [p["key"] for p in q["parts"]] and sum(p["max"] for p in q["parts"]) == 85
    assert q["score"] == round(sum(p["points"] for p in q["parts"]) * 100 / 85) and "AI not checked" in atps.text(q)


def test_a_reward_under_two_to_one_fails():
    sd, f, i, entry, stop, target = _setup()
    q = atps.assess(sd, f, i, "long", entry, stop, entry + 1.5 * (entry - stop), GOOD_AI)
    assert any("reward to risk 1:1.50" in x for x in q["failed"])


def test_stale_or_missing_data_rejects():
    sd, f, i, entry, stop, target = _setup()
    late = float(f.t[i]) + 60 * 5  # the 1-minute candle ended four minutes before the decision
    assert any("stale" in x for x in atps.assess(sd, f, i, "long", entry, stop, target, GOOD_AI, late)["failed"])
    assert not any("stale" in x for x in atps.assess(sd, f, i, "long", entry, stop, target, GOOD_AI, float(f.t[i]) + 65)["failed"])
    bars = [[float(f.t[k]), float(f.open[k]), float(f.high[k]), float(f.low[k]), float(f.close[k]), float(f.volume[k])] for k in range(i + 1) if k != i - 2]
    g = Frame(bars, f.interval, f.symbol)
    assert any("incomplete" in x for x in atps.assess(sd, g, g.n - 1, "long", entry, stop, target, GOOD_AI)["failed"])


def test_a_bar_that_is_no_setup_fails_its_mandatory_conditions():
    sd = strategies.builtin("atps-index")
    f = frame_for(sd, 5)
    sig = sd.signals(f)["long"]
    i = next(k for k in range(400, f.n) if not sig[k] and f.close[k] < f.open[k])  # a falling candle: no bullish confirmation
    entry = sd.entry_trigger(f, i, "long")
    q = atps.assess(sd, f, i, "long", entry, entry - 10, entry + 20, GOOD_AI)
    assert "no completed bullish confirmation candle" in q["failed"]


def test_the_bands():
    assert [atps.band(s) for s in (95, 90, 85, 80, 75, 70, 60)] == ["high priority", "high priority", "eligible", "eligible", "watchlist", "watchlist", "reject"]


# --- the backtest ------------------------------------------------------------------------------------------------------------------


def test_the_backtest_enters_on_the_stop_and_keeps_only_quality_trades():
    sd = strategies.builtin("atps-index")
    frames = {f"S{k}": frame_for(sd, seed) for k, seed in enumerate((5, 11, 17, 23))}
    res = bt.run(sd, frames, bt.BtConfig(), leakage=False)
    assert res["_trades"] and res["counts"].get("stop entry not reached") and res["counts"].get("quality: watchlist only (70-79)"), res["counts"]
    for t in res["_trades"]:  # as it trades: 2R, no adaptive target, no early exit
        assert t["entry_type"] == "stop" and t["rr"] == pytest.approx(2.0) and not t["reason"].startswith("early exit")


@pytest.mark.parametrize("sid", list(atps.IDS))
def test_the_backtests_stop_entry_fills_at_the_candles_high_or_the_open_beyond_it(sid):
    sd = strategies.builtin(sid)
    checked = 0
    for seed in (5, 11, 17, 23):
        f = frame_for(sd, seed)
        at = {int(t): k for k, t in enumerate(f.t.tolist())}
        for t in bt.run(sd, {"S": f}, bt.BtConfig(slippage_bps=0), leakage=False)["_trades"]:
            i, k = at[int(t["signal_time"])], at[int(t["entry_time"])]
            trig = sd.entry_trigger(f, i, t["side"])
            want = max(trig, float(f.open[k])) if t["side"] == "long" else min(trig, float(f.open[k]))
            assert 1 <= k - i <= sd.entry.expire_bars and t["entry"] == pytest.approx(want)
            checked += 1
    assert checked >= 3


# --- the stop entry on the trader ----------------------------------------------------------------------------------------------


STOP_ENTRY = {**BREAKOUT, "entry": {"type": "stop", "offset_atr": 0.0, "expire_bars": 3}}


def _stop_plan(tr, sid: str, trigger: float) -> dict:
    plan = _plan(tr, sid, broker="paper", boid=None, limit=trigger, stop=trigger - 10)
    sd = strategies.parse(STOP_ENTRY)
    plan.update({"sd": sd, "req": None, "w_entry": trigger, "stop": trigger - 10, "target": trigger + 20, "rpu": 10.0, "broker_order_id": None,
                 "idem": f"stop-{trigger}", "d": {**plan["d"], "notes": []}, "margin": plan["margin_pu"] * plan["qty"], "notional": trigger * plan["qty"]})
    return plan


async def _events(kind: str = "order") -> list:
    async with db.sessions()() as s:
        return [e.message for e in (await s.execute(select(db.TradingEvent).where(db.TradingEvent.kind == kind))).scalars().all()]


async def _order(oid: str):
    async with db.sessions()() as s:
        return await s.get(db.TradingOrder, oid)


def test_a_replayed_stop_entry_fills_when_a_minute_reaches_its_price():
    async def go():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr.view.advance(now + 60)
        nxt = tr.view.last_bar(STOCK.key)  # the minute after the order
        tr.view.advance(now)
        trig = round((nxt[1] + nxt[2]) / 2, 2)  # between its open and its high
        oid = await tr._place_stop(_stop_plan(tr, sid, trig), trig, now)
        placed = await _order(oid)
        tr.view.advance(now + 60)
        await tr._work_pending(now + 60)
        return tr, oid, trig, placed, await _order(oid), await _events()

    tr, oid, trig, placed, after, events = run(go())
    assert placed.order_type == "stop" and placed.status == "open" and placed.broker_order_id is None
    (p,) = tr.positions.values()
    # a replay prices a fill as the backtest does: the settings' slippage plus the backtest's half spread (3 bps in all)
    assert tr._slip_bps() == bt.BtConfig.slippage_bps
    assert p.entry_price == pytest.approx(trig * (1 + bt.BtConfig.slippage_bps / 10000), abs=0.01)
    assert p.target == pytest.approx(p.entry_price + 2 * (p.entry_price - p.stop), abs=0.01)  # 2R from the real fill
    assert oid not in tr.pending and any(e.startswith("Stop entry: buy") and "crosses above" in e for e in events)


def test_a_stop_entry_not_reached_runs_out_and_is_cancelled():
    async def go():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        oid = await tr._place_stop(_stop_plan(tr, sid, 99_999.0), 99_999.0, now)
        for k in (1, 2, 3):
            tr.view.advance(now + 60 * k)
            await tr._work_pending(now + 60 * k)
        waiting = oid in tr.pending  # its 3rd minute was just looked at
        tr.view.advance(now + 240)
        await tr._work_pending(now + 240)
        return tr, waiting, await _order(oid), await _events()

    tr, waiting, o, events = run(go())
    assert waiting and tr.pending == {} and tr.positions == {} and o.status == "expired"
    assert any("stop entry at ₹99,999.00 expired" in e for e in events)


def test_a_replayed_stop_entry_is_watched_through_its_last_bar():
    """The backtest fills a stop entry in any of its bars (3 on 1 minute); a replay used to cancel it as its 3rd minute
    ended without looking at that minute (19 Nov 2026, BANKNIFTY 11:48: crossed at 11:50, filled in the backtest only)."""

    async def go():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now + 180)
        last = tr.view.last_bar(STOCK.key)  # the order's 3rd minute
        tr.view.advance(now)
        trig = round((last[1] + last[2]) / 2, 2)
        firsts = []
        for k in (1, 2):
            tr.view.advance(now + 60 * k)
            firsts.append(tr.view.last_bar(STOCK.key)[2])
        tr.view.advance(now)
        if max(firsts) >= trig:  # this test needs a price first reached in the 3rd minute
            pytest.skip("the test bars reach the price earlier")
        oid = await tr._place_stop(_stop_plan(tr, sid, trig), trig, now)
        for k in (1, 2, 3):
            tr.view.advance(now + 60 * k)
            await tr._work_pending(now + 60 * k)
        return tr, oid, trig, await _order(oid), now

    tr, oid, trig, o, now = run(go())
    assert o.status == "filled" and oid not in tr.pending
    (p,) = tr.positions.values()
    assert p.entry_price == pytest.approx(trig * (1 + bt.BtConfig.slippage_bps / 10000), rel=1e-3)
    # Filled inside the order's 3rd minute: the hold counts from that minute's start, as the backtest counts a bar's fill
    # (it counted from the minute's end, so a 30-minute index trade's time exit came a minute late).
    assert p.entry_ts == now + 120


def test_live_paper_a_crossed_stop_entry_goes_in_at_the_market():
    async def go():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr.replay = False
        oid = await tr._place_stop(_stop_plan(tr, sid, 1000.0), 1000.0, now)
        px = {"q": 999.0}

        async def quotes(keys):  # a live quote of the look (a stop entry fires only on a fresh one)
            return {k: dataclasses.replace(_quotes(px["q"])[STOCK.key], time=now + 30) for k in keys}

        tr.view.quotes = quotes
        tr.view.ranges = lambda keys: {}
        await tr._work_pending(now + 30)  # not yet
        waiting = oid in tr.pending
        px["q"] = 1000.5
        await tr._work_pending(now + 40)
        return tr, waiting

    tr, waiting = run(go())
    assert waiting and tr.pending == {}
    (p,) = tr.positions.values()
    assert p.entry_price == pytest.approx(1000.55 * (1 + tr.cfg.risk.slippage_bps / 10000), abs=0.01)  # the market: the ask, with slippage


def test_live_paper_a_stop_entry_crossed_between_two_looks_is_seen():
    async def go():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr.replay = False
        plan = _stop_plan(tr, sid, 1000.0)
        await tr._place_stop(plan, 1000.0, now)
        hit = tr._crossed(plan, _quotes(999.0), {STOCK.key: (1000.2, 998.0, None)})
        miss = tr._crossed(plan, _quotes(999.0), {STOCK.key: (999.9, 998.0, None)})
        return hit, miss

    hit, miss = run(go())
    assert hit == (1000.0, "crossed between two looks") and miss is None


def test_a_stop_entry_is_cancelled_but_never_moved():
    async def go():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        oid = await tr._place_stop(_stop_plan(tr, sid, 99_999.0), 99_999.0, now)
        with pytest.raises(ValueError) as err:
            await tr.modify_order(oid, 99_990.0)
        await tr.cancel_order(oid, "cancelled by hand", now)
        return err.value, await _order(oid), await _events()

    err, o, events = run(go())
    assert "cancel it rather than move it" in str(err) and o.status == "cancelled"
    assert any("stop entry at ₹99,999.00 cancelled (cancelled by hand)" in e for e in events)


# --- what a single-strategy server refuses ---------------------------------------------------------------------------------------


def test_a_switched_off_strategys_signal_is_turned_down(single):
    async def go():
        tr = _trader()
        tr.replay = False  # a live paper trader (a replay trades the strategies it is given)
        tr.cfg.strategies = ["test-breakout"]  # as an old saved trader might still list
        row = SimpleNamespace(id="test-breakout", name="Test breakout", version=1, updated_at=None, trading=None)
        out = await tr.decide(row, strategies.parse(BREAKOUT), STOCK.key, {"underlying": "AAA"}, None, "long", None, int(_open(DAY)), _open(DAY) + 600, 600)
        return out, await _events("reject")

    out, events = run(go())
    assert out is None and any("Test breakout is switched off on the Strategies page: only switched-on strategies trade" in e for e in events)


def test_the_stop_is_never_moved_further_away(single):
    async def go():
        tr = _trader()
        sd = strategies.parse(BREAKOUT)
        async with db.sessions()() as s:
            row = _row(entry_time=datetime.fromtimestamp(_open(DAY) + 3600, timezone.utc))
            s.add(row)
            await s.commit()
        p = pos_from_row(row, sd)
        tr.positions[p.id] = p
        with pytest.raises(ValueError) as err:
            await tr.modify_position(p.id, stop=985.0)  # 990 → 985: further from the price
        out = await tr.modify_position(p.id, stop=995.0)  # closer: allowed
        return err.value, out

    err, out = run(go())
    assert "never moved further" in str(err) and out["stop"] == 995.0


def test_a_losing_streak_is_proposed_not_paused(single):
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        await tr.load()
        tr._samples = [{"strategy": sid, "source": "live", "r": -1.0 + 0.01 * i, "strategy_version": 1} for i in range(25)]
        await tr._maybe_pause(sid)
        await tr._maybe_pause(sid)  # said once
        return (await store.load_strategies([sid]))[sid].status, await _events("learn"), tr.state.get("pause_proposed")

    status, events, proposed = run(go())
    assert status == "active" and proposed and len([e for e in events if e.startswith("Proposal (not applied): switch off")]) == 1


def test_the_optimizer_never_applies_by_itself(single, client):
    v = client.get("/v1/trading/optimizer", headers=KEY).json()["settings"]
    assert v["auto_apply"] is False and v["single_strategy"] is True
    r = client.put("/v1/trading/optimizer/settings", json={"auto_apply": True}, headers=KEY)
    assert r.status_code == 200 and r.json()["auto_apply"] is False


def test_the_api_shows_the_strategy(single, client):
    r = client.get("/v1/trading/atps", headers=KEY)
    assert r.status_code == 200
    body = r.json()
    assert body["on"] is True and body["id"] == list(atps.IDS) and body["version"] == "1.0"
    assert [s["id"] for s in body["strategies"]] == list(atps.IDS) and sum(w["max"] for w in body["weights"]) == 100
    lst = client.get("/v1/trading/strategies", headers=KEY).json()
    assert lst["single_strategy"] is True and lst["trades_with"] == []  # every strategy starts switched off
    a = client.post("/v1/trading/agents", json={"name": "Desk", "settings": {"strategies": ["momentum"], "execution": {"broker": "upstox"}}}, headers=KEY)
    assert a.status_code == 201 and a.json()["settings"]["execution"]["broker"] == "paper"
    assert client.get("/v1/trading/atps").status_code == 401


# --- the owner's On / Off switch (Strategies page) ------------------------------------------------------------------------------


def _audits() -> list:
    async def go():
        async with db.sessions()() as s:
            return [(a.action, a.target, a.detail) for a in (await s.execute(select(db.TradingAudit))).scalars().all()]
    return run(go())


def test_only_the_switched_on_strategies_trade_one_or_several(single, client):
    on = lambda: client.get("/v1/trading/strategies", headers=KEY).json()["trades_with"]  # noqa: E731
    sw = lambda sid, v, **kw: client.post(f"/v1/trading/strategies/{sid}/trading", json={"on": v, **kw}, headers=KEY)  # noqa: E731
    assert on() == []  # every strategy starts off: nothing trades until the owner switches one on
    r = sw("atps-stocks", True)
    assert r.status_code == 409 and "not validated (never backtested)" in r.json()["detail"] and "half size" in r.json()["detail"] and on() == []
    r = sw("atps-stocks", True, confirm=True)
    assert r.status_code == 200 and r.json()["trading"] is True and r.json()["status"] == "active" and on() == ["atps-stocks"]
    assert sw("ema-crossover", True, confirm=True).status_code == 200 and on() == ["atps-stocks", "ema-crossover"]  # several at once
    swing = strategies.SWING_BUILTINS[0]
    r = sw(swing, True, confirm=True)
    assert r.status_code == 409 and "holds overnight" in r.json()["detail"] and swing not in on()
    lst = {x["id"]: x for x in client.get("/v1/trading/strategies", headers=KEY).json()["strategies"]}
    assert lst[swing]["switch_refusal"] and lst["atps-stocks"]["switch_refusal"] is None and lst["atps-stocks"]["validated"] is False
    assert sw("atps-stocks", False).status_code == 200 and on() == ["ema-crossover"]
    assert sw("no-such-strategy", True, confirm=True).status_code == 404
    acts = [(a, t) for a, t, _ in _audits()]
    assert ("strategy_on", "atps-stocks") in acts and ("strategy_off", "atps-stocks") in acts and ("strategy_on", "ema-crossover") in acts


def test_a_traders_settings_show_the_switched_on_strategies(single, client):
    a = client.post("/v1/trading/agents", json={"name": "Desk", "settings": {"strategies": ["momentum", "breakout"]}}, headers=KEY)
    assert a.status_code == 201 and a.json()["settings"]["strategies"] == []  # its saved list is not what trades
    client.post("/v1/trading/strategies/atps-index/trading", json={"on": True, "confirm": True}, headers=KEY)
    aid = a.json()["id"]
    assert client.get(f"/v1/trading/agents/{aid}", headers=KEY).json()["settings"]["strategies"] == ["atps-index"]
    assert [x["settings"]["strategies"] for x in client.get("/v1/trading/agents", headers=KEY).json()["agents"]] == [["atps-index"]]


def test_new_settings_on_a_running_trader_keep_the_switched_strategies(single):
    async def go():
        tr = _trader()
        tr.replay = False
        tr.cfg.strategies = ["atps-stocks"]  # as read from the switches
        tr.apply_config(TraderConfig.model_validate({"strategies": ["momentum"]}))
        return tr.cfg.strategies

    assert run(go()) == ["atps-stocks"]


def test_the_switch_is_for_single_strategy_servers_only(client):
    r = client.post("/v1/trading/strategies/atps-stocks/trading", json={"on": True, "confirm": True}, headers=KEY)
    assert r.status_code == 409 and "Pause / Activate" in r.json()["detail"]


def test_a_live_trader_reads_the_switches(single):
    async def go():
        await store.ensure_builtins()
        tr = _trader()
        tr.replay = False  # a live paper trader
        await tr._load_strategies(force=True)
        before = (list(tr.cfg.strategies), sorted(tr._strats))
        async with db.sessions()() as s:
            for sid in ("ema-crossover", atps.IDS[1]):
                (await s.get(db.TradingStrategy, sid)).trading = True
            await s.commit()
        await tr._load_strategies(force=True)
        after = (list(tr.cfg.strategies), sorted(tr._strats))
        rep = _trader()  # a replay (a backtest, the shadow paper test) trades the strategies it is given
        await rep._load_strategies(force=True)
        return before, after, list(rep.cfg.strategies)

    before, after, rep = run(go())
    assert before == ([], [])  # none on: no new trades
    assert after == ([atps.IDS[1], "ema-crossover"], sorted([atps.IDS[1], "ema-crossover"]))  # built-ins in their usual order
    assert rep == ["test-breakout"]


def test_a_single_strategy_server_makes_no_signals_portfolio(single, client):
    r = client.post("/v1/portfolios", json={"name": "Signals", "starting_cash": 1_000_000, "kind": "signals"}, headers=KEY)
    assert r.status_code == 409 and "switched on on the Strategies page" in r.json()["detail"]
    assert client.get("/v1/portfolios", headers=KEY).json()["single_strategy"] is True
    r = client.post("/v1/portfolios", json={"name": "Mine", "starting_cash": 1_000_000, "kind": "manual"}, headers=KEY)
    assert r.status_code == 201


def test_the_research_page_says_what_trades(single, client):
    a = client.get("/v1/trading/research", headers=KEY).json()["autonomous"]
    assert a["switched_on"] == [] and "no strategy is switched on" in a["note"]
    client.post("/v1/trading/strategies/atps-index/trading", json={"on": True, "confirm": True}, headers=KEY)
    a = client.get("/v1/trading/research", headers=KEY).json()["autonomous"]
    assert [x["id"] for x in a["switched_on"]] == ["atps-index"] and "only the strategies switched on" in a["note"]


# --- a day on a single-strategy server ---------------------------------------------------------------------------------------------


def _quality(score: int, failed=()):
    def assess(sd, f, i, side, entry, stop, target, ai=None, now=None):
        return {"score": score, "band": atps.band(score), "min_score": 80, "failed": list(failed), "ai_checked": ai is not None, "rr": 2.0, "room_r": None,
                "parts": [{"key": "trend", "label": "Trend strength", "points": 20.0, "max": 20, "ok": True, "why": "test"}]}
    return assess


@pytest.mark.parametrize("score,failed,stage", [(92, (), None), (75, (), "watchlist"), (95, ("the AI does not confirm: 40% for a rise",), "quality")])
def test_a_replayed_day_on_a_single_strategy_server(single, monkeypatch, score, failed, stage):
    """The whole path: a signal, the quality gate, the stop entry, its fill. ATPS's own rules seldom hold on made-up
    bars, so its stocks row here reads the breakout's rule on 1-minute bars (the gate and the stop entry are ATPS's),
    and the score is given."""
    from app.trading.engine import Trader
    from app.trading.meta import MetaModel

    from . import fakes
    from .test_trading import config, make_view, replay_day

    monkeypatch.setattr(atps, "assess", _quality(score, failed))

    async def go():
        d = {**strategies.BUILTINS[atps.IDS[0]], "timeframe": "1m", "direction": "long", "long_entry": BREAKOUT["long_entry"], "short_entry": None,
             "session_start": "09:20"}
        await _strategy(d, atps.IDS[0])
        await _strategy(BREAKOUT, "test-breakout")
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(atps.IDS[0]), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        await replay_day(tr, view)
        async with db.sessions()() as s:
            trades = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.mode == "replay:t1"))).scalars().all()
            orders = (await s.execute(select(db.TradingOrder))).scalars().all()
            evs = (await s.execute(select(db.TradingEvent).where(db.TradingEvent.mode == "replay:t1"))).scalars().all()
        return tr, trades, orders, evs

    tr, trades, orders, evs = run(go())
    assert tr.cfg.strategies == [atps.IDS[0]] and tr.cfg.execution.broker == "paper"
    assert not [e.message for e in evs if e.kind == "error"]
    rejects = [e for e in evs if e.kind == "reject"]
    assert not any("switched off" in e.message for e in rejects)  # a replay trades the strategies it is given
    if stage is None:
        assert trades and {t.strategy_id for t in trades} == {atps.IDS[0]}
        stops = [o for o in orders if o.purpose == "entry"]
        assert stops and all(o.order_type == "stop" for o in stops)
        for t in trades:
            trig = next(o.trigger_price for o in stops if o.id == (t.decision or {}).get("order_id"))
            assert t.entry_price >= trig - 1e-6 and t.target == pytest.approx(t.entry_price + 2 * (t.entry_price - t.stop), abs=0.02)
            assert any(n.startswith("quality 92/100") for n in t.decision["notes"])
    else:
        assert not trades and rejects and all((e.data or {}).get("stage") in (stage, "levels", "risk", "plan") for e in rejects)
        assert any((e.data or {}).get("stage") == stage for e in rejects)


# --- the risk limits that hold whatever the strategy (P0 of the 17 Dec review) ------------------------------------------------------


def _cand(underlying: str = "BBB") -> Candidate:
    return Candidate(symbol=underlying, underlying=underlying, sector="X", side="long", entry=1000, stop=990, target=1020, margin_per_unit=1000,
                     risk_per_unit=10, reward_per_unit=20, lot=1, charges_per_unit=0.5, spread_bps=3, quote_age_s=1)


def test_the_third_loss_in_a_row_stops_new_trades_at_once():
    """Not at the next scan (up to a minute later): a stop entry waiting on the book is cancelled at the next look even
    though the market crosses it, and every new trade is refused for the rest of the day."""

    async def go():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr.view.advance(now + 60)
        nxt = tr.view.last_bar(STOCK.key)
        tr.view.advance(now)
        trig = round((nxt[1] + nxt[2]) / 2, 2)  # the next minute crosses it
        oid = await tr._place_stop(_stop_plan(tr, sid, trig), trig, now)
        async with db.sessions()() as s:
            row = _row(strategy_id=sid, entry_time=datetime.fromtimestamp(now - 1800, timezone.utc))
            s.add(row)
            await s.commit()
        p = pos_from_row(row, strategies.parse(STOP_ENTRY))
        tr.positions[p.id] = p
        tr.state["consecutive_losses"] = 2
        await tr.close(p, "stop", now + 30, _quotes(989.0), level=990.0)  # the 3rd loss in a row
        suspended = dict(tr.state.get("suspended") or {})
        tr.view.advance(now + 60)
        await tr._work_pending(now + 60)
        refused = risk.check(tr.cfg.risk, tr.book(), _cand(), 12 * 60, now + 60)
        await tr._roll_day(DAY + timedelta(days=1))
        return tr, oid, suspended, await _order(oid), await _events("risk"), refused

    tr, oid, suspended, o, events, refused = run(go())
    assert tr.state["consecutive_losses"] == 0 and tr.state.get("suspended") is None  # the next day trades again
    assert "3 losses in a row: no new trades today" in suspended["reason"] and not suspended["sticky"]
    assert oid not in tr.pending and o.status == "cancelled" and "3 losses in a row" in (o.reason or "")
    assert tr.positions == {}  # the crossed stop entry never filled
    assert any(e.startswith("New trades stopped: 3 losses in a row") for e in events)
    failed = {x["check"] for x in refused["checks"] if not x["ok"]}
    assert not refused["ok"] and {"Trading suspended", "Losses in a row"} <= failed


def test_entries_waiting_to_fill_count_toward_the_days_trades():
    cfg = risk.RiskConfig(max_trades_per_day=5)
    waiting = {"symbol": "AAA", "underlying": "AAA", "sector": "X", "margin": 1000.0, "side": "long", "notional": 1000.0, "pending": True}
    book = risk.Book(capital=1e6, equity=1e6, day_start_equity=1e6, peak_equity=1e6, blocked=1000.0, open=[waiting], trades_today=4,
                     consecutive_losses=0, last_loss_at={})
    tt = next(x for x in risk.check(cfg, book, _cand(), 12 * 60, 0)["checks"] if x["check"] == "Trades today")
    assert not tt["ok"] and tt["detail"] == "4 of 5 (+1 waiting to fill)"  # 4 filled + 1 waiting = 5: no 6th
    book.trades_today = 3
    assert next(x for x in risk.check(cfg, book, _cand(), 12 * 60, 0)["checks"] if x["check"] == "Trades today")["ok"]

    async def slots():
        sid = await _strategy(STOP_ENTRY)
        tr = _trader(sid=sid)
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr.cfg.risk.max_trades_per_day, tr.state["trades_today"] = 5, 4
        before = tr._free_slots()
        await tr._place_stop(_stop_plan(tr, sid, 99_999.0), 99_999.0, now)
        return before, tr._free_slots()

    assert run(slots()) == (1, 0)


@pytest.mark.parametrize("single_on", [True, False])
def test_real_orders_stay_shut_whichever_way_the_single_strategy_is_set(client, monkeypatch, single_on):
    """The paper-only lock is LIVE_TRADING_ENABLED (off unless exactly 1/on/true/yes), not SINGLE_STRATEGY: with the single
    strategy switched off a server is still paper only."""
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", single_on)
    assert app_config.LIVE_TRADING_ENABLED is False and app_config.UPSTOX_TRADING_TOKEN == ""  # the order token is not even read
    r = client.post("/v1/trading/agents", json={"name": "Real", "settings": {"execution": {"broker": "upstox"}}}, headers=KEY)
    if single_on:  # held to the strategy's settings: saved on paper
        assert r.status_code == 201 and r.json()["settings"]["execution"]["broker"] == "paper"
    else:
        assert r.status_code == 400 and "paper only" in r.json()["detail"]
    aid = client.post("/v1/trading/agents", json={"name": "Paper"}, headers=KEY).json()["id"]
    r = client.post(f"/v1/trading/agents/{aid}/live", json={"phrase": LIVE_PHRASE, "max_order_value": 10_000}, headers=KEY)
    assert r.status_code == 400 and "paper only" in r.json()["detail"]
    with pytest.raises(BrokerError):
        UpstoxBroker("tok")
    tr = _trader()
    assert tr._real() is None and isinstance(tr.broker_of("upstox"), ShutBroker)  # nothing held at Upstox is reached, nor booked on paper
    assert client.get("/health").json()["paper_trading_only"] is True


@pytest.mark.parametrize("sid", list(atps.IDS))
def test_the_backtest_decides_a_stop_entry_at_its_trigger_as_live(sid, monkeypatch):
    """Parity with the trader: it scores and checks the charges of a stop entry when it places it, on the levels from
    the trigger (engine.decide), not from the fill with slippage; the trade is then the fill's (2R of the real risk)."""
    sd = strategies.builtin(sid)
    seen, real = [], atps.assess

    def spy(sd_, f_, i, side, entry, stop, target, ai=None, now=None):
        seen.append((f_, i, side, entry, stop, target))
        return real(sd_, f_, i, side, entry, stop, target, ai, now)

    monkeypatch.setattr(bt.atps, "assess", spy)
    taken = {}
    for slip in (0.0, 40.0):  # a big slippage moves the fill, not the decision
        got = []
        for seed in (5, 11, 17, 23):
            f = frame_for(sd, seed)
            got += [(seed, t["signal_time"], t["side"]) for t in bt.run(sd, {"S": f}, bt.BtConfig(slippage_bps=slip), leakage=False)["_trades"]]
        taken[slip] = got
    assert seen and all(entry == pytest.approx(sd.entry_trigger(f_, i, side)) and target == pytest.approx(entry + (2 if side == "long" else -2) * abs(entry - stop))
                        for f_, i, side, entry, stop, target in seen)
    assert taken[0.0] and set(taken[40.0]) <= set(taken[0.0])  # only the size (risk budget / lots) can drop a trade the slippage made wider
