"""The paper-trading fixes of 16 Dec 2026, one test each: swing rows kept out of the intraday reconcile, Resume and a
capital change against the loss limits, model answers for every strategy of a bar size, index futures looked up again
after a failure, the portfolio's daily loss until midnight, a removed strategy's position after a restart, proposals
saved as the editor saves them, the option reward to risk, the first bar after a live entry, live facts in exit rules,
the kill switch and pause with swing holdings, the trade-outcome model's break-even, auto-pause by version, unknown
outside answers asked again soon, swing holdings in the limits, the move after a target, the bootstrap chance of
ending down, a pause proposal only applied when asked, /health, and the replay's market, contracts and limit fills."""

from __future__ import annotations

from datetime import date, datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import db
from app.trading import learning, plan, store
from app.trading import strategy as strategies
from app.trading.backtest import stress
from app.trading.broker import OrderRequest, PaperBroker
from app.trading.engine import Trader, after_exit_r, option_units, pos_from_row
from app.trading.governance import IST as GOV_IST
from app.trading.governance import Governance
from app.trading.meta import MetaModel
from app.trading.risk import suspension
from app.trading.views import IST, front_month_then

from . import fakes
from .conftest import KEY, run
from .test_trading import DAY, FUT, STOCK, _open, _strategy, config, make_view


def _trader(view=None, sid: str = "test-breakout", **cfg) -> Trader:
    view = view or make_view()
    cache = store.Cache()
    return Trader("agent-1", "Test", config(sid, **cfg), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})


def _row(**kw) -> db.TradingTrade:
    base = dict(id="t-1", agent_id="agent-1", mode="replay:t1", idem_key="i-1", status="open", strategy_id="test-breakout", strategy_name="Test breakout",
                timeframe="1m", symbol=STOCK.symbol, underlying=STOCK.symbol, sector=STOCK.industry, instrument="equity", trade_key=STOCK.key,
                watch_key=STOCK.key, side="long", qty=10, lot=1, entry_price=1000.0, watch_entry=1000.0, stop=990.0, target=1020.0, cur_stop=990.0,
                margin=10000.0, risk_rupees=100.0, entry_charges=5.0, entry_time=datetime.fromtimestamp(_open(DAY) + 3600, timezone.utc), decision={}, track={})
    base.update(kw)
    return db.TradingTrade(**base)


# --- 1. the reconcile leaves swing holdings to the swing desk ---------------------------------------------------------------


def test_reconcile_does_not_take_swing_holdings_into_the_intraday_book():
    async def go():
        sid = await _strategy()
        async with db.sessions()() as s:
            s.add(_row(id="swing-1", idem_key="s-1", timeframe="1d", strategy_id=sid))
            s.add(_row(id="intra-1", idem_key="i-1", strategy_id=sid))
            await s.commit()
        tr = _trader(sid=sid)
        await tr.load()
        assert set(tr.positions) == {"intra-1"}
        tr.positions.clear()
        out = await tr.reconcile()
        return set(tr.positions), out

    held, out = run(go())
    assert held == {"intra-1"} and out["checked"] == 1


# --- 2, 3. Resume and a capital change against the loss limits -------------------------------------------------------------


def test_resume_clears_a_drawdown_suspension_for_good():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid, risk={"max_drawdown_pct": 5})
        eq = tr.equity()
        tr.state.update({"peak_equity": eq * 1.10, "day_start_equity": eq, "suspended": {"reason": "drawdown", "sticky": True}})
        assert "drawdown" in suspension(tr.cfg.risk, tr.book())
        tr.resume()
        after = suspension(tr.cfg.risk, tr.book())
        return after, tr.state

    after, st = run(go())
    assert after is None and st["suspended"] is None and st["peak_equity"] == pytest.approx(1_000_000)


def test_resume_counts_the_daily_loss_again_from_where_it_resumed():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid, risk={"max_daily_loss_pct": 2})
        eq = tr.equity()
        tr.state.update({"day_start_equity": eq / 0.97, "peak_equity": eq / 0.97})  # down 3% today
        assert "daily loss" in suspension(tr.cfg.risk, tr.book())
        tr.resume()
        first = suspension(tr.cfg.risk, tr.book())
        tr.realized -= 0.025 * eq  # another 2.5% lost after resuming
        second = suspension(tr.cfg.risk, tr.book())
        return first, second, tr.book()

    first, second, b = run(go())
    assert first is None
    assert second is not None and "daily loss" in second
    assert b.day_start_equity == pytest.approx(1_000_000 / 0.97)  # the day's start (for the report) is unchanged


def test_a_smaller_capital_is_not_counted_as_a_loss():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        tr.state.update({"day_start_equity": tr.equity(), "peak_equity": tr.equity()})
        tr.apply_config(config(sid, risk={"capital": 500_000}))
        return suspension(tr.cfg.risk, tr.book()), tr.state

    why, st = run(go())
    assert why is None and st["day_start_equity"] == pytest.approx(500_000) and st["peak_equity"] == pytest.approx(500_000)


# --- 4. one model answer serves every strategy of the bar size --------------------------------------------------------------


class _Status:
    status = "active"


def test_the_models_are_asked_for_what_any_strategy_of_the_bar_size_reads():
    async def go():
        tr = _trader()
        ema = strategies.parse(strategies.BUILTINS["ema-crossover"])
        ai = strategies.parse(strategies.BUILTINS["ai-prediction"])
        assert ema.minutes == ai.minutes
        tr._strats = {"ema-crossover": (_Status(), ema), "ai-prediction": (_Status(), ai)}
        asked = {}

        async def models(key, name, minutes, tf, lt, forecast, vol=False):
            asked.update(forecast=forecast, vol=vol)

        tr._run_models = models
        f = tr._frame(STOCK.key, ema.minutes, _open(DAY) + 3600) if tr._bars else None
        if f is None:
            tr.view.advance(_open(DAY) + 3600)
            tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
            f = tr._frame(STOCK.key, ema.minutes, _open(DAY) + 3600)
        await tr.prefetch(STOCK.key, "AAA", ema, f, wait=True)  # the EMA crossover asks first, as in the default list
        return asked

    assert run(go())["forecast"] is True


# --- 5. index futures looked up again after a failure ----------------------------------------------------------------------


def test_index_futures_that_failed_to_look_up_are_tried_again():
    async def go():
        view = make_view()
        calls = {"n": 0}

        async def index_future(u):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("instrument file not downloaded yet")
            return FUT

        view.index_future = index_future
        tr = _trader(view)
        first = dict(await tr._futures(DAY))
        again = dict(await tr._futures(DAY))  # within 5 minutes: not asked again
        tr._futs_tried -= 301
        later = dict(await tr._futures(DAY))
        return first, again, later, calls["n"]

    first, again, later, n = run(go())
    assert first == {} and again == {} and later == {"NIFTY": FUT} and n == 2


# --- 6. the portfolio's daily loss lasts until midnight --------------------------------------------------------------------


def test_the_portfolio_daily_loss_breaker_ends_at_midnight():
    async def go():
        gov = Governance(persist=False)
        now = datetime(2026, 12, 16, 14, 0, tzinfo=GOV_IST).timestamp()
        await gov.check_portfolio([{"capital": 1_000_000, "day_pnl": -60_000, "open": 0, "exposure": 0}], now)
        return gov.s.active["portfolio daily loss"]["until"]

    until = run(go())
    assert datetime.fromtimestamp(until, GOV_IST) == datetime(2026, 12, 17, 0, 0, tzinfo=GOV_IST)


# --- 7. a removed strategy still manages its position after a restart; it cannot be deleted while holding ---------------


def test_after_a_restart_a_position_keeps_the_rules_of_a_strategy_taken_off_the_list():
    async def go():
        sid = await _strategy()
        other = await _strategy(sid="other-breakout")
        async with db.sessions()() as s:
            s.add(_row(strategy_id=other))
            await s.commit()
        tr = _trader(sid=sid)  # "other-breakout" is not on its list any more
        await tr.load()
        return tr.positions["t-1"].sd

    assert run(go()) is not None


def test_a_strategy_with_an_open_position_cannot_be_deleted(client: TestClient):
    sid = client.post("/v1/trading/strategies", json={"definition": strategies.BUILTINS["ema-crossover"] | {"name": "Mine"}}, headers=KEY).json()["id"]

    async def hold():
        async with db.sessions()() as s:
            s.add(_row(strategy_id=sid, mode="live"))
            await s.commit()

    run(hold())
    r = client.delete(f"/v1/trading/strategies/{sid}", headers=KEY)
    assert r.status_code == 409 and "open position" in r.json()["detail"]


# --- 8, 20. proposals ------------------------------------------------------------------------------------------------------


def test_saving_an_applied_proposal_unchanged_keeps_its_backtest(client: TestClient):
    sid = client.post("/v1/trading/strategies", json={"definition": strategies.BUILTINS["ema-crossover"] | {"name": "Mine"}}, headers=KEY).json()["id"]
    from app.trading import lab

    async def apply():
        async with db.sessions()() as s:
            r = await s.get(db.TradingStrategy, sid)
            r.definition = lab.changed(r.definition, {"target_rr": 3})  # as an older proposal stored it: fewer fields
            r.backtest = {"verdict": "validated"}
            await s.commit()
            return r.definition

    stored = run(apply())
    assert "operand" not in stored["target"]
    r = client.put(f"/v1/trading/strategies/{sid}", json={"definition": stored}, headers=KEY)
    assert r.status_code == 200 and (r.json().get("backtest") or {}).get("verdict") == "validated"


def test_testing_a_pause_proposal_without_apply_does_not_pause(client: TestClient):
    r = client.post("/v1/trading/learning/proposals/test", json={"strategy": "ema-crossover", "change": {"status": "paused"}, "apply": False}, headers=KEY)
    assert r.status_code == 200 and r.json()["applied"] is False
    s = client.get("/v1/trading/strategies/ema-crossover", headers=KEY).json()
    assert s["status"] == "active"


# --- 9, 13. the option reward to risk and the trade-outcome model's break-even -----------------------------------------------


def test_an_option_keeps_the_plans_reward_to_risk():
    rpu, reward, _ = option_units(prem=200.0, delta=0.5, risk_w=40.0, reward_w=80.0)  # the delta sets the risk: room on both
    assert reward / rpu == pytest.approx(2.0)
    rpu, reward, _ = option_units(prem=20.0, delta=0.5, risk_w=40.0, reward_w=80.0)  # the premium caps the risk: better than 1:2
    assert rpu == pytest.approx(19.0) and reward / rpu > 2.0


def test_break_even_matches_the_expected_result():
    be = plan.break_even(2.0, 0.1)
    assert be == pytest.approx(1.1 / 3) and plan.expected_r(be, 2.0, 0.1) == pytest.approx(0.0, abs=1e-12)


# --- 10, 12. the first bar after a live entry, and live facts in exit rules ---------------------------------------------------


def _exit_def(rule: dict) -> strategies.StrategyDef:
    d = dict(strategies.BUILTINS["ema-crossover"])
    d.update(timeframe="1m", long_exit=rule)
    return strategies.parse(d)


async def _held(tr: Trader, sd, entry_ts: float):
    async with db.sessions()() as s:
        row = _row(entry_time=datetime.fromtimestamp(entry_ts, timezone.utc))
        s.add(row)
        await s.commit()
    p = pos_from_row(row, sd)
    tr.positions[p.id] = p
    return p


def test_the_bar_in_progress_at_a_live_entry_is_the_first_one_checked():
    async def go():
        tr = _trader()
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
        lt = int(tr._bars[STOCK.key][-1][0])  # the last finished minute
        sd = _exit_def({"left": "close", "op": "gt", "right": 0})  # always true
        await _held(tr, sd, lt + 20)  # entered 20 s into that minute (live)
        await tr._exit_rules(now)
        return tr.positions

    assert run(go()) == {}  # its exit rule ran on that minute


def test_an_exit_rule_on_a_live_fact_closes_the_position():
    async def go():
        tr = _trader(plan={"manage": False})  # only the exit rule: the plan would close a stalled trade early
        tr.replay = False  # live facts are read live only
        now = _open(DAY) + 120 * 60
        tr.view.advance(now)
        tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
        sd = _exit_def({"left": {"ctx": "nifty_change_pct"}, "op": "lt", "right": -0.5})
        await _held(tr, sd, _open(DAY) + 60 * 60)
        await tr._exit_rules(now, (-0.2, 0.5, {}, {}))
        still = dict(tr.positions)
        tr.view.advance(now + 120)  # a new minute (the exit rule runs on each new bar)
        tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
        await tr._exit_rules(now + 120, (-1.0, 0.5, {}, {}))
        return still, tr.positions

    still, after = run(go())
    assert "t-1" in still and after == {}


def test_a_swing_strategy_cannot_read_live_facts():
    d = dict(strategies.BUILTINS["swing-breakout"])
    d["long_exit"] = {"left": {"ctx": "news_sentiment"}, "op": "lt", "right": -0.3}
    with pytest.raises(strategies.StrategyError):
        strategies.parse(d)


# --- 11, 16. the kill switch, pause and limits with swing holdings -----------------------------------------------------------


def _swing_pos(sym: str = "AAA", key: str = None) -> dict:
    return {"id": "sw-1", "strategy_id": "swing-breakout", "strategy_name": "Swing", "symbol": sym, "key": key or STOCK.key, "sector": STOCK.industry,
            "qty": 10, "entry": 900.0, "stop": 850.0, "target": 1000.0, "cur_stop": 850.0, "risk_rupees": 500.0, "entry_charges": 1.0,
            "entry_ts": _open(DAY) - 86400 * 3, "track": {}, "decision": {}}


def test_the_kill_switch_sells_swing_holdings_too():
    async def go():
        tr = _trader()
        tr.replay = False
        tr.view.advance(_open(DAY) + 3600)
        tr.swing.positions["sw-1"] = _swing_pos()
        tr.swing.orders = [{"kind": "entry", "symbol": "BBB"}]
        n = await tr.kill()
        return n, tr.swing.positions, tr.swing.orders

    n, held, orders = run(go())
    assert n == 1 and held == {} and orders == []


def test_a_paused_trader_makes_no_swing_buy():
    async def go():
        tr = _trader()
        tr.replay = False
        tr.paused = True
        notes = []

        async def event(kind, msg, *a, **k):
            notes.append(msg)

        tr.event = event
        await tr.swing._enter({"symbol": "AAA", "key": STOCK.key, "stop": 900.0, "target": 1100.0, "strategy_id": "swing-breakout"}, 950.0, _open(DAY) + 300)
        return notes, tr.swing.positions

    notes, held = run(go())
    assert held == {} and "paused" in notes[-1]


def test_swing_holdings_count_in_the_limits_but_not_in_the_open_positions():
    async def go():
        tr = _trader(risk={"max_open_positions": 1})
        tr.swing.positions["sw-1"] = _swing_pos()
        return tr.book()

    b = run(go())
    swing = [p for p in b.open if p.get("swing")]
    assert len(swing) == 1 and swing[0]["notional"] == pytest.approx(9000.0) and swing[0]["underlying"] == "AAA"
    from app.trading.risk import Candidate, RiskConfig, check

    c = Candidate(symbol="AAA", underlying="AAA", sector=STOCK.industry, side="long", entry=1000.0, stop=990.0, target=1020.0, margin_per_unit=1000.0,
                  risk_per_unit=10.0, reward_per_unit=20.0, lot=1, charges_per_unit=0.1, spread_bps=5, quote_age_s=1)
    res = check(RiskConfig(max_open_positions=1), b, c, 11 * 60, _open(DAY) + 7200)
    by = {x["check"]: x["ok"] for x in res["checks"]}
    assert by["Open positions"] is True and by["No averaging"] is False


# --- 14. auto-pause from the current rules' trades only --------------------------------------------------------------------


def test_auto_pause_counts_only_the_current_versions_trades():
    async def go():
        sid = await _strategy()
        async with db.sessions()() as s:
            r = await s.get(db.TradingStrategy, sid)
            r.version = 2
            await s.commit()
        tr = _trader(sid=sid)
        await tr.load()
        losses = [{"strategy": sid, "source": "live", "r": -1.0 + 0.01 * i, "strategy_version": 1} for i in range(25)]
        tr._samples = losses
        await tr._maybe_pause(sid)
        kept = (await store.load_strategies([sid]))[sid].status
        tr._samples = [x | {"strategy_version": 2} for x in losses]
        await tr._maybe_pause(sid)
        return kept, (await store.load_strategies([sid]))[sid].status

    kept, after = run(go())
    assert kept == "active" and after == "paused"


# --- 15. an unknown outside answer is asked again soon -------------------------------------------------------------------------


def test_a_failed_lookup_is_asked_again_after_ten_minutes_not_six_hours():
    async def go():
        tr = _trader()
        calls = {"n": 0}

        async def fails():
            calls["n"] += 1
            raise RuntimeError("Yahoo refused")

        await tr._ext_get(("fundamentals", "AAA"), 6 * 3600, fails)
        await tr._ext_get(("fundamentals", "AAA"), 6 * 3600, fails)
        at, v = tr._ext[("fundamentals", "AAA")]
        tr._ext[("fundamentals", "AAA")] = (at - 601, v)
        await tr._ext_get(("fundamentals", "AAA"), 6 * 3600, fails)
        return calls["n"]

    assert run(go()) == 2


# --- 17. the move after a target ---------------------------------------------------------------------------------------------


def test_the_move_after_a_target_exit_is_measured():
    ex = _open(DAY) + 100 * 60
    t = SimpleNamespace(side="long", watch_entry=1000.0, stop=990.0, target=1020.0, exit_time=datetime.fromtimestamp(ex, timezone.utc))
    bars = [[ex - 120, 1015, 1019, 1014, 1018, 1], [ex, 1020, 1022, 1019, 1021, 1], [ex + 60, 1021, 1045, 1020, 1040, 1]]
    assert after_exit_r(t, bars) == pytest.approx(2.5)
    assert after_exit_r(t, bars[:1]) is None  # nothing after the exit


def test_end_of_day_adds_the_trailing_lesson_after_a_target_exit():
    async def go():
        sid = await _strategy()
        tr = _trader(sid=sid)
        ex = _open(DAY) + 100 * 60
        tr.view.advance(_open(DAY) + 375 * 60)
        bars = await tr.view.bars(STOCK.key)
        px = [b for b in bars if b[0] >= ex]
        top = max(b[2] for b in px)
        async with db.sessions()() as s:
            s.add(_row(status="closed", exit_reason="target", exit_time=datetime.fromtimestamp(ex, timezone.utc), target=top - 25.0, stop=top - 45.0,
                       watch_entry=top - 35.0, review={"lessons": []}))
            await s.commit()
        n = await tr.after_exits(DAY)
        async with db.sessions()() as s:
            row = await s.get(db.TradingTrade, "t-1")
        return n, row.review

    n, rv = run(go())
    assert n == 1 and rv["after_exit_r"] == pytest.approx(2.5, abs=0.01) and any("trailing exit" in x for x in rv["lessons"])


# --- 18. the chance of ending down -----------------------------------------------------------------------------------------------


def test_the_chance_of_ending_down_is_a_real_chance():
    rng = np.random.default_rng(3)
    trades = [{"r": float(r), "cost_r": 0.05, "entry": 1000.0, "risk_rupees": 100.0, "qty": 10} for r in rng.normal(0.05, 1.0, 40)]
    p = stress(trades)["monte_carlo"]["chance_of_ending_down"]
    assert 0.0 < p < 1.0


# --- 21. /health ----------------------------------------------------------------------------------------------------------------


def test_health_says_paper_only_while_no_trader_sends_real_orders(client: TestClient):
    assert client.get("/health").json()["paper_trading_only"] is True


# --- 22, 23, 24. the replay ---------------------------------------------------------------------------------------------------------


def _expiry(d: date) -> float:
    return datetime(d.year, d.month, d.day, 15, 30, tzinfo=IST).timestamp() * 1000


def test_a_later_months_contract_is_not_taken_for_that_days_own():
    assert front_month_then(_expiry(date(2026, 12, 29)), date(2026, 12, 1))  # that month's
    assert front_month_then(_expiry(date(2027, 1, 26)), date(2026, 12, 30))  # the next, after that month's expiry (Tue 29 Dec)
    assert not front_month_then(_expiry(date(2027, 1, 26)), date(2026, 12, 1))  # December's has expired: January's was not the nearest
    assert not front_month_then(_expiry(date(2027, 2, 23)), date(2026, 12, 30))


def test_a_replay_reads_the_market_from_nifty_even_without_index_trades():
    class Market:
        async def index_future(self, u, at):
            return {**FUT, "key": f"NSE_FO|{u}FUT", "contract": f"{u} FUT", "underlying": u, "expires_ms": _expiry(date(2026, 12, 29))}

    from .test_trading import FakeReplay, session_bars

    async def go():
        view = FakeReplay({STOCK.key: session_bars(1, 1000.0, 6)})
        view.index, view._futures, view.market = [], {}, Market()

        async def members():
            return [STOCK]

        async def fetch(key):
            return session_bars(2, 26000.0, 6)

        view.universe = SimpleNamespace(members=members)
        view._fetch = fetch
        view.symbols = ["AAA"]
        return await view.load()

    info = run(go())
    assert info["market_from"] == {"NIFTY": "NIFTY FUT"} and info["futures"] == []


def test_a_replay_limit_fills_when_the_minute_reaches_it():
    buy = OrderRequest(idem="x", purpose="entry", symbol="AAA", instrument_key=STOCK.key, side="buy", qty=10, order_type="limit", limit_price=100.0)
    hit = PaperBroker.try_limit_in_bar(buy, 101.0, 101.5, 99.8)  # closed above the limit, but its low reached it
    assert hit is not None and hit.avg_price == pytest.approx(100.0)
    gap = PaperBroker.try_limit_in_bar(buy, 99.0, 99.5, 98.0)  # opened below it: filled at the open
    assert gap.avg_price == pytest.approx(99.0)
    assert PaperBroker.try_limit_in_bar(buy, 101.0, 102.0, 100.5) is None


def test_learning_review_reads_the_after_exit_move():
    rv = learning.review({"r": 2.0, "exit_reason": "target", "path": [[0, 1, 1]], "after_exit_r": 1.6, "side": "long"})
    assert any("1.6R after the target" in x for x in rv["lessons"])
