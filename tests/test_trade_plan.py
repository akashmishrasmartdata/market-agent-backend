"""The trade plan: each trade's own reward to risk and holding time, the expected-value check in the risk engine, and
the open trade watched against its plan (early exits before the stop, a tighter stop, a cut or extended time, a
target moved further while the trend is strong), unit by unit and on a replayed day."""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from app.trading import plan, store
from app.trading.engine import Trader
from app.trading.meta import MetaModel
from app.trading.risk import Book, Candidate, RiskConfig, check
from app.trading.universe import Member
from app.trading.views import day_stats

from . import fakes
from .conftest import run
from .test_trading import DAY, FUT, STOCK, FakeReplay, _open, _strategy, _trades, config, replay_day, session_bars

CFG = plan.PlanSettings()
OTHER = Member("BBB", "Bbb Limited", "Capital Goods", "INE000B01011")


def base(**kw) -> dict:
    x = {"side": "long", "tf": 5, "risk": 3.0, "atr": 2.0, "base_k": 2.0, "target_kind": "rr", "min_k": 2.0, "floor_k": 1.0, "base_hold": 90,
         "hold_cap": 120, "minutes_left": 240, "adx": 24, "rvol": 1.3, "counter_trend": False, "market": "uncertain", "tags": [], "with_market": 0,
         "rs": 0.2, "p_dir": None, "record": None, "cost_r": 0.05, "min_edge": 0.1}
    x.update(kw)
    return x


def test_win_chance_at_any_target():
    assert abs(plan.hit_prob(0.6, 1) - 0.6) < 1e-9
    assert abs(plan.hit_prob(0.5, 3) - 0.25) < 1e-9
    assert plan.hit_prob(0.6, 3) < plan.hit_prob(0.6, 2) < 0.6
    assert abs(plan.hit_prob(plan.p1_from(0.3, 2.5), 2.5) - 0.3) < 1e-4
    assert plan.expected_r(0.5, 2, 0.1) == pytest.approx(0.4)


def test_record_edge_fits_the_win_chance_from_trades_with_different_targets():
    rng = np.random.default_rng(3)
    samples = []
    for _ in range(400):
        k = float(rng.choice([1.0, 2.0, 3.0]))
        samples.append({"strategy": "s", "side": "long", "rr": k, "label_target_first": int(rng.random() < plan.hit_prob(0.62, k)), "mfe_r": 1.0})
    e = plan.record_edge(samples, "s", "long")
    assert e and e["n"] == 400 and abs(e["p1"] - 0.62) < 0.05
    assert plan.record_edge(samples, "s", "short") is None  # no trades in that direction
    assert plan.record_edge(samples[:4], "s", "long") is None  # too few to say


def test_a_strong_setup_aims_further_and_holds_longer():
    strong = plan.choose(base(atr=3.0, adx=34, rvol=2.4, market="bullish", with_market=1, tags=["strong"], rs=1.5, p_dir=0.68), CFG)
    plain = plan.choose(base(atr=3.0), CFG)
    assert strong["grade"] == "A" and strong["target_r"] >= 3 and plain["target_r"] == 2
    assert strong["hold"] > plain["hold"] and strong["hold"] <= 120
    assert any("strong trend" in r for r in strong["reasons"]) and strong["p_win"] is not None and strong["reject"] is None


def test_a_weak_setup_takes_a_near_target_only_when_the_win_chance_pays_for_it():
    weak = dict(adx=14, rvol=0.8, market="bearish", with_market=-1, rs=-1.2)
    no_chance = plan.choose(base(**weak), CFG)
    assert no_chance["target_r"] == 2  # without a win chance it never goes under the least reward to risk
    assert any("no win chance" in n for n in no_chance["notes"])
    likely = plan.choose(base(**weak, p_dir=0.66), CFG)
    assert 1 <= likely["target_r"] < 2 and likely["ev_r"] >= 0.1
    unlikely = plan.choose(base(**weak, p_dir=0.5), CFG)
    assert unlikely["target_r"] == 2  # a near target that does not pay after charges is not taken


def test_no_room_in_the_time_left_is_a_reason_not_to_trade():
    late = plan.choose(base(minutes_left=12, atr=1.0, risk=3.0), CFG)
    assert late["reject"] and "square-off" in late["reject"]
    kept = plan.choose(base(target_kind="indicator", base_k=1.3, min_k=1.2), CFG)
    assert kept["target_r"] == 1.3 and kept["reject"] is None  # a level in the chart (e.g. the middle band) is kept


def test_a_record_of_short_runs_caps_the_target():
    rec = {"n": 30, "p1": 0.55, "wins": 14, "mfe_p70": 1.6}
    x = plan.choose(base(adx=34, rvol=2.4, market="bullish", with_market=1, p_dir=0.7, record=rec), CFG)
    assert x["target_r"] == 1.5 and any("rarely ran past" in n for n in x["notes"]) and x["p_source"].startswith("its record")


def state(**kw) -> dict:
    s = {"side": "long", "r": 0.2, "mfe": 0.4, "mae": -0.2, "elapsed": 10, "hold": 60, "hold0": 60, "target_r": 2.0, "stop_r": -1.0, "ext": 0,
         "hold_ext": 0, "cut": False, "tf": 5, "minutes_left": 200, "cost_r": 0.05, "market_entry": "bullish", "market_now": "bullish",
         "bar": {"vwap": 1, "ema": 1, "ema21": 1, "adx": 26, "adx_rising": True, "rvol": 1.2, "body_atr": 0.3, "opposite": False}}
    s.update(kw)
    return s


def test_exits_before_the_stop_when_the_plan_is_not_working():
    broke = plan.review(state(r=-0.4, bar={"vwap": -1, "ema": -1, "ema21": -1, "body_atr": -0.4}), CFG)
    assert broke[0]["do"] == "exit" and broke[0]["code"] == "setup broke" and "VWAP" in broke[0]["why"]
    stalled = plan.review(state(elapsed=32, r=0.0, mfe=0.3), CFG)
    assert stalled[0]["code"] == "not moving"
    flipped = plan.review(state(bar={**state()["bar"], "opposite": True}), CFG)
    assert flipped[0]["code"] == "opposite signal"
    candle = plan.review(state(r=-0.1, bar={**state()["bar"], "body_atr": -1.6, "rvol": 2.2}), CFG)
    assert candle[0]["code"] == "big candle against"
    turned = plan.review(state(market_now="bearish", r=0.1), CFG)
    assert turned[0]["code"] == "market turned"
    gave = plan.review(state(mfe=1.8, r=0.5, stop_r=0.05), CFG)
    assert gave[0]["code"] == "gave back profit"
    fine = plan.review(state(), CFG)
    assert not fine  # on track: nothing to do


def test_locks_profit_and_cuts_the_time_of_a_trade_losing_steam():
    be = plan.review(state(mfe=1.1, r=0.9), CFG)
    assert be == [{"do": "stop", "stop_r": 0.05, "why": be[0]["why"]}] and "break-even" in be[0]["why"]
    lock = plan.review(state(mfe=2.6, r=2.2, target_r=3.0, stop_r=0.05), CFG)
    assert lock[0]["stop_r"] == 1.5
    turned_up = plan.review(state(market_now="bearish", r=0.8, mfe=0.9), CFG)
    assert turned_up[0]["do"] == "stop" and turned_up[0]["stop_r"] == 0.05  # in profit when the market turns: protect it, don't exit
    cut = plan.review(state(elapsed=20, r=0.1, mfe=0.6, bar={**state()["bar"], "vwap": -1}), CFG)
    assert cut[0]["do"] == "hold" and cut[0]["minutes"] < 60 and cut[0]["cut"]
    assert not plan.review(state(elapsed=20, r=0.1, mfe=0.6, cut=True, bar={**state()["bar"], "vwap": -1}), CFG)  # cut once


def test_a_strong_trade_runs_past_its_target_and_its_time():
    ext = plan.extend_at_target(state(r=2.05, mfe=2.05), CFG)
    assert ext["target_r"] == 3 and ext["stop_r"] == 1.0 and ext["minutes"] >= 60
    assert plan.extend_at_target(state(r=2.05, bar={**state()["bar"], "vwap": -1}), CFG) is None  # not strong: take the profit
    assert plan.extend_at_target(state(r=2.05, ext=2), CFG) is None  # at most twice
    assert plan.extend_at_target(state(r=4.0, target_r=4.0), CFG) is None  # not past the farthest target
    more = plan.extend_at_time(state(elapsed=60, r=0.9, mfe=1.2, stop_r=0.05), CFG)
    assert more["minutes"] == 90 and "more minutes" in more["why"]
    assert plan.extend_at_time(state(elapsed=60, r=0.2), CFG) is None  # not working: closed at the time


def test_health_for_the_screen():
    assert plan.health(state(r=1.2))["status"] == "strong"
    assert plan.health(state(r=-0.6))["status"] == "at risk"
    assert plan.health(state(elapsed=30, mfe=0.2, r=0.1))["status"] == "slow"
    assert plan.health(state())["status"] == "on track"


def test_risk_engine_allows_a_near_target_only_with_an_edge():
    cfg = RiskConfig(min_rr=2.0)
    book = Book(capital=1e6, equity=1e6, day_start_equity=1e6, peak_equity=1e6, blocked=0, open=[], trades_today=0, consecutive_losses=0, last_loss_at={})

    def cand(rr: float, p=None) -> Candidate:
        return Candidate(symbol="AAA", underlying="AAA", sector="X", side="long", entry=1000, stop=990, target=1000 + 10 * rr, margin_per_unit=1000, risk_per_unit=10,
                         reward_per_unit=10 * rr, lot=1, charges_per_unit=0.5, spread_bps=3, quote_age_s=1, win_prob=p, win_source="the models")

    def rr_check(c):
        return next(x for x in check(cfg, book, c, 10 * 60, 0)["checks"] if x["check"] == "Reward to risk")

    assert not rr_check(cand(1.2))["ok"]  # no win chance: the fixed least 1:2
    ok = rr_check(cand(1.2, 0.62))
    assert ok["ok"] and "62% win chance" in ok["detail"]
    assert not rr_check(cand(1.2, 0.45))["ok"]
    assert not rr_check(cand(0.8, 0.9))["ok"]  # never under the floor (1:1)
    assert rr_check(cand(2.5))["ok"]


# --- on a replayed day --------------------------------------------------------------------------------------------------


def shaped_day(seed: int, start: float, shape) -> list:
    """Five sessions of quiet 1-minute bars, and on DAY each minute's (drift, volume multiple, noise) from shape(i)."""
    rng = np.random.default_rng(seed)
    days = []
    d = DAY - timedelta(days=12)
    while d <= DAY:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    out, px = [], start
    for d in days[-6:]:
        o = _open(d)
        for i in range(375):
            drift, vm, noise = shape(i) if d == DAY else (0.0, 1.0, 0.0004)
            op = px
            px = px * (1 + drift + rng.normal(0, noise))
            w = noise * 0.5
            hi, lo = max(op, px) * (1 + abs(rng.normal(0, w))), min(op, px) * (1 - abs(rng.normal(0, w)))
            out.append([o + i * 60, op, hi, lo, px, 1000.0 * vm])
    return out


def view_of(shape) -> FakeReplay:
    return FakeReplay({STOCK.key: shaped_day(1, 1000.0, shape), FUT["key"]: session_bars(2, 26000.0, 6, ramp=0.0002)})


async def _day(shape, **cfg):
    sid = await _strategy()
    view = view_of(shape)
    cache = store.Cache()
    tr = Trader("agent-1", "Test", config(sid, **cfg), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
    await tr.load()
    await replay_day(tr, view)
    return tr, await _trades()


def test_a_trade_that_stops_moving_is_closed_before_its_stop():
    def shape(i):
        if i == 75:
            return 0.003, 5.0, 0.0002  # one bar through the 30-bar high on heavy volume: the breakout signal
        if i > 75:
            return 0.0, 1.0, 0.00003  # then nothing happens
        return 0.0, 1.0, 0.0004

    tr, trades = run(_day(shape))
    assert trades, f"no trade; decisions: {list(tr.decisions)[:3]}"
    t = trades[0]
    assert t.decision["plan"]["target_r"] >= 1 and t.decision["max_hold"] == t.decision["plan"]["hold"]
    assert t.track["plan"]["hold0"] == t.decision["plan"]["hold"]
    assert (t.target - t.watch_entry) / (t.watch_entry - t.stop) == pytest.approx(t.decision["plan"]["target_r"], abs=0.01)  # 1:k on the real fill
    assert t.exit_reason.startswith("early exit"), (t.exit_reason, t.track.get("manage"))
    assert t.r > -1 and t.track["manage"] and t.track["manage"][-1]["do"] == "exit"
    assert t.review["right"] and "Closed early" in t.review["right"][0]


def test_a_strong_trend_moves_the_target_further():
    def shape(i):
        if 75 <= i < 135:
            return 0.0012, 3.0, 0.0002  # an hour-long climb on heavy volume
        return 0.0, 1.0, 0.0004

    tr, trades = run(_day(shape))
    assert trades
    t = trades[0]
    ext = [m for m in t.track["manage"] if m["do"] == "extend"]
    assert ext, t.track.get("manage")
    assert t.track["plan"]["ext"] == len(ext) and t.target > t.decision["target"]
    assert t.cur_stop > t.watch_entry  # the stop locked profit when the target moved
    assert t.r > 0


def test_plan_off_keeps_the_strategy_levels():
    def shape(i):
        if 75 <= i < 135:
            return 0.0012, 3.0, 0.0002
        return 0.0, 1.0, 0.0004

    tr, trades = run(_day(shape, plan={"adaptive": False, "manage": False}))
    assert trades
    t = trades[0]
    assert "plan" not in t.decision and t.decision["rr"] == pytest.approx(2, abs=0.01) and t.decision["max_hold"] == 60
    assert not t.track["manage"] and not t.exit_reason.startswith("early exit")


BREAKDOWN = {
    "name": "Test breakdown", "timeframe": "1m", "direction": "short", "session_start": "09:20", "session_end": "15:00",
    "short_entry": {"all": [{"left": "close", "op": "cross_below", "right": {"ind": "donchian", "out": "lower", "params": {"period": 30}}},
                            {"left": {"ind": "rvol"}, "op": "gt", "right": 1.5}]},
    "stop": {"type": "atr", "value": 2}, "target": {"type": "rr", "value": 2}, "max_hold_minutes": 60, "min_rr": 1.5,
}


def test_a_weak_stock_is_shorted_in_a_rising_market_at_smaller_size():
    from app.trading.indicators import Frame

    assert plan.counter_market("bullish", "short") and not plan.counter_market("bearish", "short")
    assert plan.stock_trend_ok("bearish", "short", 1.2) and not plan.stock_trend_ok("bearish", "short", 0.3) and not plan.stock_trend_ok("sideways", "short", 2.0)
    o = _open(DAY)
    falling = Frame([[o + i * 60, 100 - i * 0.1, 100.05 - i * 0.1, 99.85 - i * 0.1, 99.9 - i * 0.1, 1000 + 10 * i] for i in range(80)], 1)
    bv = plan.bar_view(falling, "short", 0.2)
    assert bv["vwap"] == 1 and bv["ema"] == 1 and bv["ema21"] == 1 and bv["body_atr"] > 0  # all on a short's side

    def shape(i):
        if 35 <= i < 77:
            return -0.0005, 1.0, 0.0002  # the stock slides while the market rises
        if 77 <= i < 85:
            return 0.0, 0.8, 0.0002  # pauses
        if i == 85:
            return -0.003, 5.0, 0.0002  # and breaks down on heavy volume
        if i > 85:
            return -0.0003, 1.2, 0.0002
        return 0.0, 1.0, 0.0002

    class TwoStocks(FakeReplay):
        def __init__(self, bars: dict) -> None:
            super().__init__(bars)
            self._members = [STOCK, OTHER]
            self._stats = {m.key: day_stats(bars[m.key], DAY) for m in self._members}

    async def go():
        sid = await _strategy(BREAKDOWN, "test-breakdown")
        view = TwoStocks({STOCK.key: shaped_day(4, 1000.0, shape), OTHER.key: shaped_day(5, 500.0, lambda i: (0.00005, 1.0, 0.0002)),
                          FUT["key"]: session_bars(2, 26000.0, 6, ramp_at=30, ramp=0.0003)})
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        await replay_day(tr, view)
        return tr, await _trades()

    tr, trades = run(go())
    shorts = [t for t in trades if t.side == "short"]
    assert shorts, f"no short; decisions: {[(d.get('regime'), d.get('reason')) for d in list(tr.decisions)[:8]]}"
    against = [t for t in shorts if t.decision.get("regime") == "bullish"]
    assert against, [t.decision.get("regime") for t in shorts]
    t = against[0]
    assert t.decision["stock_trend"]["own"] == "bearish" and t.decision["stock_trend"]["rs"] >= 0.75
    assert t.decision["size_factor"] == pytest.approx(0.3)  # half size (unvalidated) × 0.6 against the market
    assert "0.6× size" in next(c["detail"] for c in t.decision["checks"] if c["check"] == "Position size")


# --- the free slots go to the best signals ------------------------------------------------------------------------------


class _Row:
    def __init__(self, i: str) -> None:
        self.id, self.name = i, f"Strategy {i}"


def _cand(sym: str, value: float, grade: str = "B", minutes: int = 5, ev=None, src: str = "grade") -> dict:
    return {"row": _Row("s-" + sym), "sym": sym, "label": sym, "side": "long", "minutes": minutes, "notes": [], "key": sym, "instrument": "equity",
            "d": {"strategy_name": "S", "side": "long", "symbol": sym}, "rank": {"value": value, "ev": ev, "p": None, "src": src, "grade": grade, "k": 2.0}}


def _selector(max_open: int = 5, patience: bool = True):
    from app.trading.engine import TraderConfig

    cfg = TraderConfig.model_validate({"strategies": [], "use_models": False, "llm_mode": "off", "index": {"enabled": False},
                                       "risk": {"max_open_positions": max_open}, "plan": {"patience": patience}})
    tr = Trader("agent-sel", "Sel", cfg, view_of(lambda i: (0.0, 1.0, 0.0004)), fakes.services(), store.Cache(), MetaModel(fakes.FakeML(), store.Cache()), state={})
    taken, rejected = [], []

    async def execute(c, now, recheck=False):
        taken.append(c["sym"])
        tr.positions[c["sym"]] = type("P", (), {"underlying": c["sym"]})()
        return "trade-" + c["sym"]

    async def reject(d, reason, stage):
        rejected.append((d["symbol"], stage, reason))

    async def refresh(c, now):
        return c.get("_stale")

    tr._execute, tr._reject, tr._refresh = execute, reject, refresh
    return tr, taken, rejected


def test_the_best_signals_get_the_free_slots_not_the_first():
    tr, taken, rejected = _selector(max_open=2)
    pool = [_cand("AAA", 0.05), _cand("BBB", 0.45, "A"), _cand("CCC", 0.35), _cand("DDD", -0.1)]
    run(tr._select(pool, 1000.0))
    assert taken == ["BBB", "CCC"]  # ranked by expected result, two slots
    assert set(tr._waiting) == {"s-AAA:AAA:long", "s-DDD:DDD:long"}  # no slot: they wait in line
    assert "no free slot" in tr._waiting["s-AAA:AAA:long"]["why_waiting"]
    tr.positions.pop("BBB")  # a slot frees
    run(tr._select([], 1060.0))
    assert taken[-1] == "AAA" and "s-AAA:AAA:long" not in tr._waiting  # the best one in line takes it
    run(tr._select([], 1000.0 + 11 * 60))  # DDD waited past its time
    assert ("DDD", "selection") in [(s, st) for s, st, _ in rejected] and not tr._waiting


def test_with_few_slots_left_a_so_so_signal_waits_a_scan_for_something_better():
    tr, taken, rejected = _selector(max_open=1)
    run(tr._select([_cand("AAA", 0.05)], 1000.0))
    assert taken == [] and "waiting a scan" in tr._waiting["s-AAA:AAA:long"]["why_waiting"]
    run(tr._select([_cand("BBB", 0.4, "A")], 1060.0))  # something better came: it takes the slot
    assert taken == ["BBB"] and "s-AAA:AAA:long" in tr._waiting
    tr2, taken2, _ = _selector(max_open=1)
    run(tr2._select([_cand("AAA", 0.05)], 1000.0))
    run(tr2._select([], 1060.0))  # nothing better: the so-so one is taken after its scan
    assert taken2 == ["AAA"]
    tr3, taken3, rejected3 = _selector(max_open=1)
    stale = _cand("AAA", 0.05)
    run(tr3._select([stale], 1000.0))
    stale["_stale"] = "the price ran 0.6R past its entry while it waited for a slot: not chased"
    run(tr3._select([], 1060.0))
    assert taken3 == [] and "not chased" in rejected3[0][2]
    tr4, taken4, _ = _selector(max_open=1, patience=False)
    run(tr4._select([_cand("AAA", 0.05)], 1000.0))
    assert taken4 == ["AAA"]


def test_two_stocks_signal_together_and_the_better_one_gets_the_only_slot():
    def strong(i):
        if 75 <= i < 78:
            return 0.002, 6.0, 0.0002
        return (0.0, 1.0, 0.00005) if i >= 78 else (0.0, 1.0, 0.0004)

    def weak(i):
        if 75 <= i < 78:
            return 0.0015, 1.7, 0.0002
        return (0.0, 1.0, 0.00005) if i >= 78 else (0.0, 1.0, 0.0004)

    class TwoStocks(FakeReplay):
        def __init__(self, bars: dict) -> None:
            super().__init__(bars)
            self._members = [STOCK, OTHER]
            self._stats = {m.key: day_stats(bars[m.key], DAY) for m in self._members}

    async def go():
        sid = await _strategy()
        view = TwoStocks({STOCK.key: shaped_day(1, 1000.0, strong), OTHER.key: shaped_day(1, 500.0, weak), FUT["key"]: session_bars(2, 26000.0, 6, ramp=0.0002)})
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid, risk={"max_open_positions": 1}, plan={"patience": False}), view, fakes.services(), cache,
                    MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        await replay_day(tr, view, until=_open(DAY) + 100 * 60)
        return tr, await _trades()

    tr, trades = run(go())
    assert trades and trades[0].underlying == "AAA", [(t.underlying, t.decision.get("selection")) for t in trades]
    sel = trades[0].decision["selection"]
    assert sel["rank"] == 1 and sel["of"] >= 2
    lost = [d for d in tr.decisions if d.get("symbol") == "BBB" and d.get("stage") == "selection"]
    assert lost and ("no slot" in lost[0]["reason"] or "better" in lost[0]["reason"] or "ran" in lost[0]["reason"])


# --- in a backtest ------------------------------------------------------------------------------------------------------


def _backtest(shape, pc=plan.PlanSettings()):
    from app.trading import backtest as bt, strategy as strategies
    from app.trading.indicators import Frame

    from .test_trading import BREAKOUT

    f = Frame(shaped_day(1, 1000.0, shape), 1, "AAA.NS")
    return bt.simulate(strategies.parse(BREAKOUT), f, bt.BtConfig(plan=pc), counts={})


def test_a_backtest_closes_a_stalled_trade_early_as_the_live_trader_does():
    def shape(i):
        if i == 75:
            return 0.003, 5.0, 0.0002
        if i > 75:
            return 0.0, 1.0, 0.00003
        return 0.0, 1.0, 0.0004

    planned, fixed = _backtest(shape), _backtest(shape, None)
    assert planned and fixed
    t, f0 = planned[0], fixed[0]
    assert t["reason"].startswith("early exit"), (t["reason"], t["plan"])
    assert t["plan"]["changes"][-1]["do"] == "exit" and t["plan"]["hold0"] <= 120
    assert t["rr"] >= 2 and t["label_target_first"] in (0, 1)  # the past has no model answers: never under the least 1:2
    assert not f0["reason"].startswith("early exit") and f0["plan"] is None and f0["rr"] == pytest.approx(2, abs=0.01)
    assert t["minutes"] < f0["minutes"]


def test_a_backtest_moves_the_target_further_in_a_strong_trend():
    def shape(i):
        if 75 <= i < 135:
            return 0.0012, 3.0, 0.0002
        return 0.0, 1.0, 0.0004

    trades = _backtest(shape)
    assert trades
    t = trades[0]
    assert any(c["do"] == "extend" for c in t["plan"]["changes"]), t["plan"]
    assert t["plan"]["target_r"] > t["plan"]["target_r0"] and t["r"] > 0


def test_backtest_trades_count_toward_the_win_chance_at_a_lower_weight():
    def shape(i):
        if i == 75:
            return 0.003, 5.0, 0.0002
        return 0.0, 1.0, 0.0004

    t = _backtest(shape)[0]
    s = store.sample_of(t, "backtest")
    assert s["rr"] == t["rr"] and s["label_target_first"] == t["label_target_first"] and "path" not in s
    rows = [dict(s, strategy="x", label_target_first=k % 2, rr=2.0) for k in range(19)]
    assert plan.RecordBook(rows).edge("x", "long") is None  # 19 × 0.3 = 5.7 weighted trades: not yet enough
    assert plan.RecordBook(rows + rows[:1]).edge("x", "long")["n"] == 20


def test_a_so_so_signal_that_fires_again_on_the_next_bar_keeps_its_place_in_line():
    tr, taken, _ = _selector(max_open=1)
    run(tr._select([_cand("AAA", 0.05)], 1000.0))
    assert taken == [] and tr._waiting["s-AAA:AAA:long"]["seen"] == 1
    run(tr._select([_cand("AAA", 0.05)], 1060.0))  # the same signal on a newer bar: it has waited its scan already
    assert taken == ["AAA"]


def test_a_waiting_signal_is_not_chased_by_small_moves_that_add_up():
    from types import SimpleNamespace as NS

    from app.trading.engine import Trader as T

    tr, _, _ = _selector(max_open=1)
    c = {"key": "K", "side": "long", "w_entry": 100.0, "risk_w": 1.0, "entry0": 100.0, "risk0": 1.0, "stop": 99.0, "instrument": "equity",
         "sd": NS(target=NS(type="rr")), "k": 2.0, "target": 102.0, "margin_pu": 20.0, "d": {}, "rc": NS()}
    tr._quotes = {"K": NS(ask=100.35, bid=100.35, ltp=100.35)}
    assert run(T._refresh(tr, c, 1060.0)) is None and c["w_entry"] == 100.35  # 0.35R: still worth it, levels follow the price
    tr._quotes = {"K": NS(ask=100.7, bid=100.7, ltp=100.7)}
    why = run(T._refresh(tr, c, 1120.0))
    assert why and "not chased" in why  # 0.7R from where it first waited, though only 0.35R since the last scan


def test_a_losing_record_rules_a_signal_out_but_a_neutral_model_answer_alone_does_not():
    tr, taken, rejected = _selector(max_open=5)
    run(tr._select([_cand("AAA", -0.05, ev=-0.05, src="the models"), _cand("BBB", -0.2, ev=-0.2, src="its record (30 trades)")], 1000.0))
    assert taken == ["AAA"]
    assert rejected and rejected[0][0] == "BBB" and "not worth a slot" in rejected[0][2]


def test_a_signal_that_waited_is_checked_against_the_market_again_before_it_is_placed():
    from app.trading.views import ist_minute

    from .test_trading import DAY, _open, make_view

    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        await replay_day(tr, view, until=_open(DAY) + 140 * 60)
        d0 = (await _trades())[0].decision
        tr2 = Trader("agent-2", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr2.load()
        row, sd = tr2._strats[sid]
        view.advance(d0["at"])
        tr2._bars[STOCK.key] = await view.bars(STOCK.key)
        tr2._quotes = await view.quotes([STOCK.key])
        f = tr2._frame(STOCK.key, 1, d0["at"])
        tg = {"kind": "stock", "symbol": "AAA", "underlying": "AAA", "sector": STOCK.industry, "row": None, "member": STOCK}
        plan_ = await tr2.decide(row, sd, STOCK.key, tg, f, "long", None, d0["signal_bar"], now=d0["at"], minute=ist_minute(d0["at"]))
        assert isinstance(plan_, dict), tr2.decisions[:1]
        plan_["since"] = d0["at"] - 300  # it waited five minutes for a slot, and meanwhile the market turned
        tr2.regime = {"regime": "bearish", "tags": []}
        return await tr2._execute(plan_, d0["at"], recheck=True), tr2

    res, tr2 = run(go())
    assert res is None
    assert tr2.decisions[0]["result"] == "rejected" and "the market changed while it waited" in tr2.decisions[0]["reason"]
