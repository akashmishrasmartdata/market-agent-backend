"""AI-enhanced vs traditional (review Phase 9, app/trading/versus.py): the arms on the same bars, the layers walked day
by day without seeing later days, each judged day by day and against random skips of as many trades, the models' hook in
the backtest, the live record of what each check refused, and the routes."""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from app.trading import backtest as bt
from app.trading import versus
from app.trading import strategy as strategies
from app.trading.indicators import Frame
from app.trading.plan import PlanSettings
from app.trading.views import IST

from . import fakes
from .conftest import KEY, run
from .test_replay_accuracy import rows_of

D0 = date(2026, 10, 5)  # a Monday


def _ts(day: int, minute: int = 600) -> int:
    d = D0 + timedelta(days=day)
    return int(datetime(d.year, d.month, d.day, minute // 60, minute % 60, tzinfo=IST).timestamp())


def _t(day: int, r: float, strategy: str = "s1", rsi: float = 55.0, net: float = None, minute: int = 600, side: str = "long", **kw) -> dict:
    return {"entry_time": _ts(day, minute), "exit_time": _ts(day, minute) + 1800, "r": r, "net": 500.0 * r if net is None else net, "strategy": strategy,
            "timeframe": "5m", "symbol": "AAA.NS", "side": side, "regime": "bullish", "snapshot": {"rsi": rsi}, "entry_minute": minute, "rr": 2.0,
            "cost_r": 0.1, "reason": "target" if r > 0 else "stop", **kw}


# --- the arms --------------------------------------------------------------------------------------------------------------


def test_the_traditional_arm_is_the_rules_with_their_own_levels_and_the_plan_arm_has_the_plan():
    base = {"settings": PlanSettings(adaptive=False, manage=False), "min_rr": 1.5}
    trad, plan = versus.arm_plan("traditional", base), versus.arm_plan("plan", base)
    assert (trad["settings"].adaptive, trad["settings"].manage, trad["settings"].with_stock_trend) == (False, False, False)
    assert (plan["settings"].adaptive, plan["settings"].manage, plan["settings"].with_stock_trend) == (True, True, True)
    assert trad["min_rr"] == plan["min_rr"] == 1.5 and "p_dir" not in plan


# --- the walks: no look-ahead --------------------------------------------------------------------------------------------------


def test_the_learner_decides_each_day_from_earlier_days_only():
    # A losing setup (RSI against the trade) on days 0-9; winners otherwise. Day 0 knows nothing; later days skip it.
    trades = []
    for d in range(12):
        trades += [_t(d, -1.0, rsi=30.0, minute=640 + k) for k in range(3)] + [_t(d, 0.8, rsi=60.0, minute=650 + k) for k in range(3)]
    trades.sort(key=lambda t: t["entry_time"])
    fs = versus.walk_learning(trades)
    first_day = [f for (f, _), t in zip(fs, trades) if versus.day_of(t["entry_time"]) == versus.day_of(_ts(0))]
    assert all(f == 1.0 for f in first_day)  # nothing learnt yet
    late = [(f, why) for (f, why), t in zip(fs, trades) if t["snapshot"]["rsi"] == 30.0 and t["entry_time"] >= _ts(9)]
    assert late and all(f == 0.0 for f, _ in late) and "RSI" in late[0][1]
    assert all(f > 0 for (f, _), t in zip(fs, trades) if t["snapshot"]["rsi"] == 60.0)


def test_a_days_own_losses_do_not_teach_that_same_day():
    trades = sorted([_t(0, 0.5, minute=600 + k) for k in range(20)] + [_t(1, -1.0, rsi=30.0, minute=600 + k) for k in range(40)],
                    key=lambda t: t["entry_time"])
    fs = versus.walk_learning(trades)
    assert all(f == 1.0 for f, _ in fs)  # day 1's losers were unknown when day 1 was decided


def test_the_trade_outcome_model_is_trained_on_earlier_sessions_and_used_only_while_useful(monkeypatch):
    trades = sorted([_t(d, 0.5 if k % 2 else -1.0, minute=600 + k) for d in range(25) for k in range(4)], key=lambda t: t["entry_time"])
    trained = []

    async def check(self, samples):
        trained.append((len(samples), max(s["day"] for s in samples)))
        self.status = {"useful": len(samples) >= 80, "model_id": "m1", "state": "useful" if len(samples) >= 80 else "no edge"}
        return self.status

    class Ml:
        scored = 0

        async def outcome_score(self, model_id, rows):
            Ml.scored += len(rows)
            return {"probs": [0.2] * len(rows)}

    monkeypatch.setattr(versus.MetaModel, "check", check)
    probs, states = run(versus.walk_meta(trades, Ml(), every=10))
    days = sorted({versus.day_of(t["entry_time"]) for t in trades})
    assert [n for n, _ in trained] == [40, 80]  # before session 11 and session 21, never the block being scored
    assert all(last < days[10] for n, last in trained[:1]) and trained[1][1] < days[20]
    assert all(p is None for p, t in zip(probs, trades) if versus.day_of(t["entry_time"]) < days[20])  # 40 trades: not useful, not used
    assert all(p == 0.2 for p, t in zip(probs, trades) if versus.day_of(t["entry_time"]) >= days[20]) and Ml.scored == 20
    assert [s["useful"] for s in states] == [False, True]
    fs = versus.meta_factors(trades, probs, [(1.0, None)] * len(trades))
    assert all(f == 0.0 for (f, _), p in zip(fs, probs) if p is not None)  # 20% is under break-even at 1:2 after charges


# --- the scores ------------------------------------------------------------------------------------------------------------


def test_scores_count_a_smaller_trade_by_its_size_and_every_session_in_the_drawdown():
    trades = [_t(0, 1.0, net=1000), _t(1, -1.0, net=-1000), _t(1, -1.0, net=-1000, minute=700), _t(3, 2.0, net=2000)]
    days = sorted({versus.day_of(t["entry_time"]) for t in trades} | {versus.day_of(_ts(2))})
    s = versus.score(trades, [1.0, 0.5, 0.0, 1.0], days)
    assert s["trades"] == 3 and s["skipped"] == 1
    assert s["net"] == 1000 - 500 + 2000
    assert s["avg_r"] == pytest.approx((1.0 - 0.5 + 2.0) / 2.5, abs=1e-4)
    assert s["max_drawdown"] == 500 and s["worst_day"] == -500


def test_a_filter_that_skips_the_losers_beats_random_skips_and_one_that_only_trades_less_does_not():
    rng = np.random.default_rng(3)
    trades = []
    for d in range(40):
        for k in range(6):
            r = float(rng.choice([-1.0, 1.2]))
            trades.append(_t(d, r, minute=600 + k))
    base = [1.0] * len(trades)
    smart = [0.0 if t["r"] < 0 and i % 2 == 0 else 1.0 for i, t in enumerate(trades)]  # skips half the losers
    blind = [0.0 if i % 4 == 0 else 1.0 for i in range(len(trades))]  # skips a quarter of all trades
    days = sorted({versus.day_of(t["entry_time"]) for t in trades})
    by_base = versus.daily(trades, base)
    for fs, want in ((smart, "helps"), (blind, None)):
        p = versus.paired(by_base, versus.daily(trades, fs), days)
        plc = versus.placebo(trades, base, fs, draws=200)
        v, why = versus.verdict(p, plc)
        if want:
            assert v == "helps" and plc["share_at_least_as_good"] < 0.05, (p, plc)
        else:
            assert v != "helps" and plc["share_at_least_as_good"] > 0.1, (v, why, plc)
    kept = versus.skipped_vs_kept(trades, base, smart)
    assert kept["skipped_avg_r"] == -1.0 and kept["kept_avg_r"] > 0


def test_a_layer_needs_enough_sessions_and_a_range_clear_of_zero():
    days = [f"2026-10-{d:02d}" for d in range(1, 31)]
    worse = versus.paired({d: 100.0 for d in days}, {d: 100.0 - 50 - (i % 3) for i, d in enumerate(days)}, days)
    assert versus.verdict(worse)[0] == "hurts"
    noise = versus.paired({d: 0.0 for d in days}, {d: (100.0 if i % 2 else -100.0) for i, d in enumerate(days)}, days)
    assert versus.verdict(noise)[0] == "unclear"
    assert versus.verdict(versus.paired({}, {}, days[:5]))[0] == "too_early"
    better = versus.paired({d: 0.0 for d in days}, {d: 50.0 + i for i, d in enumerate(days)}, days)
    assert versus.verdict(better, {"share_at_least_as_good": 0.6})[0] == "fewer_trades"


# --- the models' hook in the backtest ----------------------------------------------------------------------------------------------


def _frame(seed: int = 5, days: int = 30) -> Frame:
    return Frame(rows_of(seed, days, minutes=5), 5, "AAA.NS")


def test_the_backtest_hands_the_models_answer_to_the_plan_and_refuses_what_they_contradict():
    sd = strategies.builtin("ema-crossover")
    f = _frame()
    base = bt.simulate(sd, f, bt.BtConfig())
    assert base and all(t["p_dir"] is None for t in base)
    asked = []

    def p_dir(sym, ts, side):
        asked.append((sym, ts, side))
        return 0.7

    agree = bt.simulate(sd, f, bt.BtConfig(p_dir=p_dir, models_confirm=True))
    assert asked and asked[0][0] == "AAA.NS" and all(t["p_dir"] == 0.7 for t in agree)
    counts: dict = {}
    against = bt.simulate(sd, f, bt.BtConfig(p_dir=lambda *_: 0.4, models_confirm=True), counts=counts)
    assert against == [] and counts["the models point the other way"] >= len(base)
    assert bt.simulate(sd, f, bt.BtConfig(p_dir=lambda *_: 0.4)) != []  # without confirm they only reach the plan


# --- the whole comparison ----------------------------------------------------------------------------------------------------


class _Mkt:
    async def intraday_bars(self, sym, tf, days):
        return SimpleNamespace(exchange="NSE", key=sym), rows_of(abs(hash(sym)) % 100, 30, minutes=int(tf[:-1]), start=14.0 if "VIX" in sym else 1000.0)

    async def key_bars(self, key, tf, days, name=""):
        return []

    async def index_future(self, u):
        return None

    async def candles(self, sym):
        return fakes.make_candles(sym, 80)


def test_the_arms_run_on_the_same_bars_and_each_layer_is_judged_against_the_one_before():
    sds = {"ema-crossover": strategies.builtin("ema-crossover"), "momentum": strategies.builtin("momentum"),
           "news-momentum": strategies.builtin("news-momentum")}
    res = run(versus.compare(_Mkt(), sds, ["AAA.NS", "BBB.NS"], 60))
    assert set(res["arms"]) == {"traditional", "plan", "learning"}  # no ML server, no models handed in
    assert res["strategies"] == 2  # news-momentum reads live-only facts
    assert [x["layer"] for x in res["layers"]] == ["plan", "learning"]
    lay = {x["layer"]: x for x in res["layers"]}
    assert lay["learning"]["placebo"] is not None and lay["plan"]["placebo"] is None
    assert res["arms"]["learning"]["trades"] + res["arms"]["learning"]["skipped"] == res["arms"]["plan"]["trades"]
    assert res["overall"]["against"] == "traditional" and res["sessions"] >= 20
    assert any("direction models" in x for x in res["left_out"]) and any("trade-outcome" in x for x in res["left_out"])
    assert {r["strategy"] for r in res["by_strategy"]} == {"ema-crossover", "momentum"}


def test_the_verdict_says_when_the_ai_arm_still_loses_and_a_model_that_never_acted_gets_no_arm(monkeypatch):
    # Two strategies on their own capital; both lose. The trade-outcome model never beats the base rate: it never acts, so
    # it gets no arm of its own (a ₹0 "no clear effect" would read as if it had been tested), and the page says why.
    trades = sorted([_t(d, -1.0 if k % 3 == 0 else -0.2, strategy=f"s{k % 2}", minute=600 + k) for d in range(25) for k in range(6)],
                    key=lambda t: t["entry_time"])

    async def check(self, samples):
        self.status = {"useful": False, "state": "no edge"}
        return self.status

    monkeypatch.setattr(versus.MetaModel, "check", check)
    got = {"arms": {"traditional": [dict(t) for t in trades], "plan": [dict(t) for t in trades], "models": []},
           "strategies": {"s0": {"name": "S0", "timeframe": "5m"}, "s1": {"name": "S1", "timeframe": "5m"}}, "problems": [], "models": False}
    res = run(versus.judge(got, ml=object()))
    assert set(res["arms"]) == {"traditional", "plan", "learning"} and [x["layer"] for x in res["layers"]] == ["plan", "learning"]
    assert len(res["meta_trainings"]) == 2 and any("never beat the base rate" in x for x in res["left_out"])
    t = res["arms"]["traditional"]
    assert t["return_pct"] == pytest.approx(t["net"] / (2 * versus.CAPITAL) * 100, abs=0.01)  # each strategy's own ₹10 lakh
    assert res["overall"]["still_loses"] is True and "it loses less, it does not make money" in res["overall"]["why"]
    assert versus._reason("learned: trades with strategy = Momentum averaged -0.31R over 80 trades") == "strategy = Momentum"


def test_a_layer_that_changes_the_trades_helps_only_if_its_trades_are_better_not_just_fewer():
    trad = [_t(d, -0.5, minute=600 + k) for d in range(25) for k in range(4)]
    fewer = [_t(d, -0.5, minute=600 + k) for d in range(25) for k in range(2)]  # half the trades, each no better
    better = [_t(d, -0.2, minute=600 + k) for d in range(25) for k in range(4)]  # as many trades, each better

    def judged(plan):
        got = {"arms": {"traditional": [dict(t) for t in trad], "plan": [dict(t) for t in plan], "models": []},
               "strategies": {"s1": {"name": "S1", "timeframe": "5m"}}, "problems": [], "models": False}
        return {x["layer"]: x for x in run(versus.judge(got))["layers"]}["plan"]

    a, b = judged(fewer), judged(better)
    assert a["paired"]["ci90"][0] > 0 and a["verdict"] == "fewer_trades" and "not better ones" in a["why"]
    assert b["verdict"] == "helps" and b["why"].startswith("better by +₹600 a day")


# --- the live record -----------------------------------------------------------------------------------------------------------


def test_the_live_record_says_which_checks_refused_worse_signals_than_the_ones_taken():
    rng = np.random.default_rng(1)
    samples = [{"source": "live", "r": float(x)} for x in rng.normal(0.1, 1.0, 60)]
    samples += [{"source": "shadow", "rejected_at": "learning", "r": float(x)} for x in rng.normal(-0.8, 0.5, 40)]
    samples += [{"source": "shadow", "rejected_at": "models", "r": float(x)} for x in rng.normal(0.1, 1.0, 40)]
    samples += [{"source": "shadow", "rejected_at": "regime", "r": -0.5} for _ in range(3)]
    res = versus.live_filters(samples)
    rows = {r["stage"]: r for r in res["checks"]}
    assert res["taken"] == 60
    assert rows["learning"]["verdict"] == "saves" and rows["learning"]["ai"]
    assert rows["models"]["verdict"] == "unclear"
    assert rows["regime"]["verdict"] == "too_early" and not rows["regime"]["ai"]


# --- the routes --------------------------------------------------------------------------------------------------------------------


def test_the_comparison_runs_once_at_a_time_outside_the_busy_hours(client, monkeypatch):
    from app.trading import pipelines

    m = client.app.state.trading
    monkeypatch.setattr(pipelines, "quiet_hours", lambda now: True)
    r = client.post("/v1/trading/versus", json={}, headers=KEY)
    assert r.status_code == 409 and "15:45" in r.json()["detail"]
    monkeypatch.setattr(pipelines, "quiet_hours", lambda now: False)
    calls = []

    async def fake_compare(market, sds, symbols, days, base_plan, ml=None, p_dir=None, progress=None):
        calls.append((sorted(sds), days, ml is not None))
        progress("backtesting", 0.5)
        return {"at": time.time(), "seconds": 0.1, "sessions": 30, "period": ["2026-10-01", "2026-11-12"], "strategies": len(sds),
                "arms": {}, "layers": [{"layer": "plan", "verdict": "unclear"}], "overall": {"verdict": "unclear", "why": "x"}, "by_strategy": []}

    monkeypatch.setattr(versus, "compare", fake_compare)
    r = client.post("/v1/trading/versus", json={"strategies": ["ema-crossover", "news-momentum", "swing-breakout"], "days": 90,
                                                 "trade_outcome": False}, headers=KEY)
    assert r.status_code == 202, r.text
    assert any("news-momentum" not in s and "live-only" in s for s in r.json()["skipped"]) or len(r.json()["skipped"]) == 2
    for _ in range(50):
        if m.versus.status["state"] != "running":
            break
        time.sleep(0.05)
    v = client.get("/v1/trading/versus", headers=KEY).json()
    assert v["status"]["state"] == "done", v["status"]
    assert calls == [(["ema-crossover"], 90, False)]
    assert v["last"]["request"]["days"] == 90 and len(v["runs"]) == 1 and "checks" in v["live"]
    r = client.post("/v1/trading/versus", json={"strategies": ["swing-breakout"]}, headers=KEY)
    assert r.status_code == 400
