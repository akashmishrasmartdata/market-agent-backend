"""Phase 4: historical replay and backtest accuracy. The backtest reads the market as live does (the Nifty's 5-minute
bars at each moment, India VIX, official previous closes), charges every exit order, counts every session in Sharpe and
Sortino, lets a look-ahead block "validated", and only a standard-size test may replace a saved verdict. Replays take
that morning's daily candles (official close, volume, ATR) and India VIX, let the live traders go first and teach the
learner once a day. Live is compared with the backtest per strategy, and a replayed day with the live day."""

from __future__ import annotations

import asyncio
import time
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import unquote

import numpy as np
import pytest
from sqlalchemy import select

from app import db
from app.trading import backtest as bt
from app.trading import compare, costs, lab, manager as manager_mod, regime as regimes, store
from app.trading import plan as planner
from app.trading import strategy as strategies
from app.trading.engine import Trader
from app.trading.indicators import IST_OFFSET, Frame
from app.trading.meta import MetaModel
from app.trading.universe import stats_from_daily
from app.trading.views import IST, VIX_KEY, ReplayView, day_stats

from . import fakes
from .conftest import KEY, run
from .test_trade_plan import shaped_day
from .test_trading import BREAKOUT, DAY, FUT, STOCK, FakeReplay, _open, _strategy, config, session_bars


def rows_of(seed: int, days: int, minutes: int = 5, start: float = 1000.0, sd: float = 0.002, first: date = date(2026, 10, 1)) -> list:
    rng = np.random.default_rng(seed)
    rows, px, d, n = [], start, first, 0
    while n < days:
        if d.weekday() < 5:
            t0 = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST).timestamp()
            for i in range(375 // minutes):
                o = px
                px = px * (1 + rng.normal(0, sd))
                hi, lo = max(o, px) * (1 + abs(rng.normal(0, sd / 2))), min(o, px) * (1 - abs(rng.normal(0, sd / 2)))
                rows.append([t0 + i * minutes * 60, o, hi, lo, px, float(rng.integers(1000, 5000))])
            n += 1
        d += timedelta(days=1)
    return rows


def _day_no(t: float) -> int:
    return int((t + IST_OFFSET) // 86400)


# --- the market tape -----------------------------------------------------------------------------------------------------------


def test_the_tape_gives_the_regime_of_the_last_nifty_bar_finished_by_then():
    nf = Frame(rows_of(4, 12), 5, "^NSEI")
    tape = bt.Tape(nf)
    labels = regimes.series(nf)
    k = nf.n - 20
    end = int(nf.t[k]) + 300
    assert tape.regime(end) == labels[k]  # the bar is finished at its end
    assert tape.regime(end - 1) == labels[k - 1]  # a second before, it is not: the bar before is the latest
    assert tape.regime(int(nf.t[0])) == "uncertain"  # nothing finished yet
    assert tape.tags(end) == regimes.tag_series(nf)[k]


def test_india_vix_up_8_percent_makes_the_market_volatile_on_the_tape():
    nf = Frame(rows_of(4, 12), 5, "^NSEI")
    vix_rows = rows_of(5, 12, start=14.0, sd=0.0005)
    vf = Frame(vix_rows, 5, "^INDIAVIX")
    days = sorted(set(int(d) for d in vf.day))
    jump = days[6]
    last_before = float(vf.close[np.flatnonzero(vf.day == days[5])[-1]])
    closes = {days[5]: last_before / 1.12}  # the official close of the day before: VIX opens ~12% above it
    tape = bt.Tape(nf, vix=vf, vix_closes=closes)
    plain = bt.Tape(nf)
    on_jump = [i for i in range(nf.n) if int(nf.day[i]) == jump]
    other = [i for i in range(nf.n) if int(nf.day[i]) == days[8]]
    assert all(tape.regime(int(nf.t[i]) + 300) == "volatile" for i in on_jump)
    assert tape.vix_volatile >= len(on_jump) - 1
    assert [tape.regime(int(nf.t[i]) + 300) for i in other] == [plain.regime(int(nf.t[i]) + 300) for i in other]


def test_the_day_change_starts_from_the_official_close():
    f = Frame(rows_of(6, 3), 5, "X")
    days = sorted(set(int(d) for d in f.day))
    a = int(np.flatnonzero(f.day == days[1])[0])
    bar_close = float(f.close[a - 1])
    plain = bt.day_change(f)
    official = bt.day_change(f, {days[0]: bar_close * 1.002})  # 20 bps off, as the 15:29 bar is at the median
    assert plain[a] == pytest.approx((f.close[a] / bar_close - 1) * 100)
    assert official[a] == pytest.approx((f.close[a] / (bar_close * 1.002) - 1) * 100)
    assert np.isnan(official[0])


def test_official_closes_come_from_the_daily_candles():
    c = fakes.make_candles("RELIANCE.NS", 30)
    got = bt.closes_by_day(c)
    assert len(got) == 30
    assert got[(c.dates[-1] - date(1970, 1, 1)).days] == pytest.approx(float(c.close[-1]))


def test_a_backtest_reads_the_regime_from_5_minute_nifty_bars_whatever_its_own_bars():
    class Mkt:
        def __init__(self) -> None:
            self.asked: list = []
            self.closes: list = []

        async def intraday_bars(self, sym, tf, days):
            self.asked.append((sym, tf))
            minutes = int(tf[:-1])
            return SimpleNamespace(exchange="NSE"), rows_of(hash(sym) % 100, 8, minutes=minutes, start=14.0 if "VIX" in sym else 1000.0)

        async def key_bars(self, key, tf, days, name=""):
            return []

        async def index_future(self, u):
            return None

        async def candles(self, sym):
            self.closes.append(sym)
            return fakes.make_candles(sym, 60)

    m = Mkt()
    sd = strategies.parse(BREAKOUT)  # 1-minute bars
    frames, mk, lots, problems = run(lab.frames_for(m, sd, ["AAA.NS", "BBB.NS"], 8))
    assert set(frames) == {"AAA.NS", "BBB.NS"} and frames["AAA.NS"].interval == 1
    assert ("^NSEI", "5m") in m.asked and ("^INDIAVIX", "5m") in m.asked
    assert mk["regime"].interval == 5 and mk["vix"].symbol == "^INDIAVIX"
    assert set(mk["closes"]) == {"AAA.NS", "BBB.NS", "^NSEI", "^INDIAVIX"}


def test_stocks_and_index_futures_are_scored_together_and_both_checked_for_look_ahead():
    sd = strategies.builtin("ema-crossover")
    stock = Frame(rows_of(11, 25), 5, "AAA.NS")
    fut = Frame(rows_of(12, 25, start=26000.0, sd=0.001), 5, "NIFTY FUT")
    nf = Frame(rows_of(13, 25, start=26000.0, sd=0.001), 5, "^NSEI")
    vf = Frame(rows_of(14, 25, start=14.0, sd=0.001), 5, "^INDIAVIX")
    res = lab.run_on(sd, {"AAA.NS": stock, "NIFTY FUT": fut}, {"regime": nf, "vix": vf, "closes": {}}, {"NIFTY FUT": 65})
    syms = {t["symbol"] for t in res["_trades"]}
    assert syms == {"AAA.NS", "NIFTY FUT"}, syms
    assert res["days"] == 25 and res["days_traded"] <= 25
    assert res["leakage"]["checked"] > 0 and res["leakage"]["ok"] is True
    assert sum(res["counts"].values()) > 0
    assert res["market"]["vix"] is True and "5-minute" in res["market"]["regime"]


# --- scores -----------------------------------------------------------------------------------------------------------------


def _trade(day: int, net: float, r: float) -> dict:
    t = day * 86400 - IST_OFFSET + 10 * 3600
    return {"r": r, "net": net, "exit_time": t, "entry_time": t - 600}


def test_sharpe_and_sortino_count_every_session_not_only_the_days_that_traded():
    trades = [_trade(20000, 1000, 0.5), _trade(20003, 2000, 1.0), _trade(20005, -500, -0.25)]
    sessions = list(range(20000, 20010))
    only_traded = bt.risk_metrics(trades)
    every = bt.risk_metrics(trades, sessions=sessions)
    assert only_traded["days"] == 3 and every["days"] == 10 and every["days_traded"] == 3
    assert every["sharpe"] < only_traded["sharpe"]
    daily = np.array([1000, 0, 0, 2000, 0, -500, 0, 0, 0, 0]) / 1_000_000
    want = daily.mean() / np.sqrt((np.minimum(daily, 0) ** 2).mean()) * np.sqrt(252)
    assert every["sortino"] == pytest.approx(round(want, 2))


def test_a_look_ahead_found_means_not_validated():
    res = {"verdict": "validated", "why": "Made money.", "leakage": {"ok": False, "note": "2 of 25 signals changed when later bars were removed"}}
    bt.judge_leakage(res)
    assert res["verdict"] == "unproven" and res["why"].startswith("Not validated: 2 of 25 signals changed")
    other = {"verdict": "losing", "why": "Loses.", "leakage": {"ok": False, "note": "1 of 25 signals changed"}}
    assert bt.judge_leakage(other)["verdict"] == "losing" and "1 of 25" in other["why"]
    clean = {"verdict": "validated", "why": "Made money.", "leakage": {"ok": True, "note": "clean"}}
    assert bt.judge_leakage(clean)["verdict"] == "validated"


def test_every_exit_order_pays_its_own_brokerage():
    one = costs.round_trip_orders("equity_intraday", "long", 200_000, [201_000])
    assert one == costs.round_trip("equity_intraday", "long", 200_000, 201_000)
    two = costs.round_trip_orders("equity_intraday", "long", 200_000, [100_500, 100_500])
    sell_half = costs.charges("equity_intraday", "sell", 100_500)["total"]
    assert two == pytest.approx(costs.charges("equity_intraday", "buy", 200_000)["total"] + 2 * sell_half, abs=0.011)
    assert two > one  # the second order's ₹20 brokerage (and its GST)
    fut = costs.round_trip_orders("futures", "short", 1_500_000, [750_000, 760_000])
    assert fut > costs.round_trip("futures", "short", 1_500_000, 1_510_000)


def test_a_bar_that_moves_the_target_and_closes_under_the_new_stop_exits_at_that_stop(monkeypatch):
    seen = []
    real = planner.extend_at_target

    def spy(st, pc):
        out = real(st, pc)
        if out:
            seen.append(out)
        return out

    monkeypatch.setattr(planner, "extend_at_target", spy)

    def shape(i):
        return (0.0012, 3.0, 0.0002) if 75 <= i < 135 else (0.0, 1.0, 0.0004)

    bars = shaped_day(1, 1000.0, shape)
    sd = strategies.parse(BREAKOUT)
    cfg = bt.BtConfig(plan=planner.PlanSettings(), max_cost_share=1.0)  # the target's move, not the charges' check (1-minute bars)
    first = bt.simulate(sd, Frame(bars, 1, "AAA.NS"), cfg, counts={})[0]
    ch = next(c for c in first["plan"]["changes"] if c["do"] == "extend")
    risk = abs(first["entry"] - first["stop"])
    new_stop = first["entry"] + seen[0]["stop_r"] * risk
    k = next(i for i, b in enumerate(bars) if b[0] == ch["t"])
    t, o, h, lo, c, v = bars[k]
    close = new_stop - 0.02 * risk  # the old target was reached, then the price fell back through the new stop
    bars[k] = [t, o, h, min(lo, close, new_stop - 0.05 * risk), close, v]
    second = bt.simulate(sd, Frame(bars, 1, "AAA.NS"), cfg, counts={})[0]
    assert second["entry_time"] == first["entry_time"]
    assert second["reason"] == "trailing stop" and second["exit_time"] == t + 60
    assert second["exit"] == pytest.approx(new_stop * (1 - 3 / 10000), rel=1e-4)


# --- a saved verdict only from a standard test ----------------------------------------------------------------------------


def test_only_a_standard_size_backtest_may_replace_the_saved_verdict():
    sd = strategies.parse(BREAKOUT)  # 1m: 20 days standard
    assert lab.standard_test(sd, None, None) is None
    assert lab.standard_test(sd, None, 20) is None
    assert "shorter than the standard test" in lab.standard_test(sd, None, 10)
    assert "fewer than the standard test" in lab.standard_test(sd, ["RELIANCE", "TCS"], None)
    assert lab.standard_test(sd, [f"S{i}" for i in range(12)], 30) is None
    index = strategies.parse({**BREAKOUT, "instruments": "index"})
    assert lab.standard_test(index, ["NIFTY"], None) is None


def test_a_short_backtest_shows_its_result_but_keeps_the_saved_verdict(client, monkeypatch):
    async def fake_backtest(market, sd, symbols=None, days=None, plan=None):
        n = 5 if days else 40
        return {"trades": n, "verdict": "too_few" if days else "validated", "why": "x", "avg_r": 0.2, "_trades": [], "setup": {"days": days or 20}}

    monkeypatch.setattr(lab, "backtest", fake_backtest)
    sid = client.post("/v1/trading/strategies", json={"definition": BREAKOUT}, headers=KEY).json()["id"]
    r = client.post(f"/v1/trading/strategies/{sid}/backtest", json={"days": 10}, headers=KEY)
    assert r.status_code == 200 and r.json()["saved"] is False and "standard test" in r.json()["not_saved_why"]
    assert client.get(f"/v1/trading/strategies/{sid}", headers=KEY).json()["verdict"] == "not tested"
    r = client.post(f"/v1/trading/strategies/{sid}/backtest", json={}, headers=KEY)
    assert r.json()["saved"] is True
    assert client.get(f"/v1/trading/strategies/{sid}", headers=KEY).json()["verdict"] == "validated"
    r = client.post(f"/v1/trading/strategies/{sid}/backtest", json={"symbols": ["RELIANCE"]}, headers=KEY)
    assert r.json()["saved"] is False
    assert client.get(f"/v1/trading/strategies/{sid}", headers=KEY).json()["verdict"] == "validated"


# --- replays read the day as live read it ----------------------------------------------------------------------------------


def test_daily_candle_stats_keep_the_last_close_and_its_day():
    rows = [[f"2026-12-{d:02d}T00:00:00+05:30", 100, 102, 99, 100 + d, 1000 * d, 0] for d in range(1, 11)]
    s = stats_from_daily(list(reversed(rows)))
    assert s["last_close"] == 110 and s["last_day"] == "2026-12-10" and s["days"] == 10
    assert s["adv"] == round(sum(1000 * d for d in range(1, 11)) / 10)
    assert "error" in stats_from_daily(rows[:4])


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, IST).isoformat()


class UpstoxPast:
    """Upstox's past candles for a replay: 1-minute bars and daily candles whose close is the official one."""

    def __init__(self, minute: dict, daily: dict) -> None:
        self.minute, self.daily = minute, daily
        self.paths: list = []

    async def _get(self, path: str) -> dict:
        self.paths.append(path)
        parts = path.split("/")
        key, unit = unquote(parts[3]), parts[4]
        if unit == "minutes":
            return {"candles": [[_iso(b[0]), *b[1:6], 0] for b in self.minute.get(key, [])]}
        return {"candles": self.daily.get(key, [])}

    async def index_future(self, u, at=None):
        return {**FUT, "expires_ms": datetime(2026, 12, 29, 15, 30, tzinfo=IST).timestamp() * 1000}


def _daily_for(bars: list, bump: float) -> list:
    """Daily candles of the sessions before DAY (the official close `bump` above the 15:29 bar) and 15 older ones."""
    by: dict = {}
    for b in bars:
        d = datetime.fromtimestamp(b[0], IST).date()
        if d < DAY:
            by.setdefault(d, []).append(b)
    rows = [[f"{d.isoformat()}T00:00:00+05:30", v[0][1], max(x[2] for x in v), min(x[3] for x in v), v[-1][4] * (1 + bump), sum(x[5] for x in v) * 1.03, 0]
            for d, v in sorted(by.items())]
    first = min(by)
    older = [[f"{(first - timedelta(days=k)).isoformat()}T00:00:00+05:30", 990, 1010, 980, 1000, 400_000, 0] for k in range(30, 15, -1)]
    return older + rows


def test_a_replay_takes_the_official_previous_close_and_that_mornings_daily_stats():
    stock = session_bars(1, 1000.0, 6)
    fut = session_bars(2, 26000.0, 6, ramp=0.0002)
    vix = session_bars(3, 14.0, 6, ramp=0.0)
    mkt = UpstoxPast({STOCK.key: stock, FUT["key"]: fut, VIX_KEY: vix},
                     {STOCK.key: _daily_for(stock, 0.002), FUT["key"]: _daily_for(fut, 0.001), VIX_KEY: _daily_for(vix, -0.1)})

    async def go():
        view = ReplayView(mkt, store.Cache(), DAY, ["AAA"], ["NIFTY"], "acc1")

        async def members():
            return [STOCK]

        view.universe.members = members
        info = await view.load()
        view.advance(_open(DAY) + 30 * 60)
        q = await view.quotes([STOCK.key, VIX_KEY, FUT["key"]])
        return view, info, q

    view, info, q = run(go())
    before = [b for b in stock if datetime.fromtimestamp(b[0], IST).date() < DAY]
    official = before[-1][4] * 1.002
    assert info["accuracy"] == {"official_prev_close": 1, "prev_close_from_bars": 0, "vix": True, "stats": "daily candles"}
    assert q[STOCK.key].prev_close == pytest.approx(official)
    assert view._stats[STOCK.key]["last_close"] == pytest.approx(official)
    assert view._stats[STOCK.key]["adv"] != day_stats(stock, DAY)["adv"]  # the daily candles' volume, as live
    assert view.has_vix and q[VIX_KEY].prev_close == pytest.approx(vix[[i for i, b in enumerate(vix) if b[0] < _open(DAY)][-1]][4] * 0.9)
    assert q[FUT["key"]].prev_close == pytest.approx([b for b in fut if b[0] < _open(DAY)][-1][4] * 1.001)
    assert any("/days/1/" in p for p in mkt.paths)


def test_a_replay_falls_back_to_the_last_bar_when_the_daily_candle_is_missing():
    stock = session_bars(1, 1000.0, 6)
    daily = _daily_for(stock, 0.002)[:-1]  # no candle of the day before: it is not the same day as the bars'
    mkt = UpstoxPast({STOCK.key: stock, FUT["key"]: session_bars(2, 26000.0, 6)}, {STOCK.key: daily})

    async def go():
        view = ReplayView(mkt, store.Cache(), DAY, ["AAA"], [], "acc2")

        async def members():
            return [STOCK]

        view.universe.members = members
        info = await view.load()
        view.advance(_open(DAY) + 30 * 60)
        return view, info, await view.quotes([STOCK.key])

    view, info, q = run(go())
    before = [b for b in stock if datetime.fromtimestamp(b[0], IST).date() < DAY]
    assert info["accuracy"]["prev_close_from_bars"] == 1 and not view.has_vix
    assert q[STOCK.key].prev_close == pytest.approx(before[-1][4])
    assert any("India VIX" in n for n in info["notes"])


def test_a_replay_reads_india_vix_into_its_regime_as_live_does():
    async def go():
        sid = await _strategy()
        view = FakeReplay({STOCK.key: session_bars(1, 1000.0, 6), FUT["key"]: session_bars(2, 26000.0, 6, ramp=0.0002),
                           VIX_KEY: session_bars(3, 14.0, 6, ramp=0.0)})
        vix_before = [b for b in view._bars[VIX_KEY] if b[0] < _open(DAY)][-1][4]
        view.has_vix = True
        view._prev[VIX_KEY] = vix_before / 1.1  # VIX up ~10% on its official close
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        o = _open(DAY)
        for t in range(int(o) + 60, int(o) + 40 * 60, 60):
            view.advance(t)
            await tr.step()
        return tr.regime

    reg = run(go())
    assert reg["regime"] == "volatile" and "India VIX" in reg["why"] and reg["vix"]["change_pct"] >= 8


# --- replays let live go first and teach once a day ----------------------------------------------------------------------------


class _LiveTr:
    def __init__(self, wake=None) -> None:
        self.lock = asyncio.Lock()
        self.wake = wake
        self.view = SimpleNamespace(now=time.time)

    def next_wake(self, now):
        return self.wake


def test_a_replay_minute_waits_while_a_live_trader_steps(monkeypatch):
    monkeypatch.setattr(manager_mod, "REPLAY_YIELD_MAX", 0.4)

    async def go():
        free = SimpleNamespace(live={"a": _LiveTr(wake=20.0)})
        idle = await manager_mod.TradingManager._live_first(free)
        tr = _LiveTr()
        busy = SimpleNamespace(live={"a": tr})
        await tr.lock.acquire()

        async def let_go():
            await asyncio.sleep(0.15)
            tr.lock.release()

        task = asyncio.create_task(let_go())
        stepped = await manager_mod.TradingManager._live_first(busy)
        await task
        soon = await manager_mod.TradingManager._live_first(SimpleNamespace(live={"a": _LiveTr(wake=0.5)}))
        return idle, stepped, soon

    idle, stepped, soon = asyncio.run(go())
    assert idle < 0.05
    assert 0.1 <= stepped < 0.35  # until the live step ended
    assert 0.35 <= soon < 0.6  # a scan due within LIVE_FIRST_SECONDS: waited, but at most REPLAY_YIELD_MAX


def _trade_row(agent: str, mode: str, tid: str, **kw) -> db.TradingTrade:
    base = dict(id=tid, agent_id=agent, mode=mode, idem_key=tid, status="closed", strategy_id="s1", strategy_name="S1", timeframe="5m", symbol="AAA",
                underlying="AAA", trade_key="K", watch_key="K", side="long", qty=10, entry_price=100.0, watch_entry=100.0, stop=99.0, target=102.0,
                cur_stop=99.0, risk_rupees=10.0, entry_time=datetime(2026, 12, 11, 5, 0, tzinfo=timezone.utc), r=0.5, exit_reason="target")
    base.update(kw)
    return db.TradingTrade(**base)


def test_a_day_replayed_again_teaches_the_learner_once():
    async def go():
        async with db.sessions()() as s:
            for run_id, tid in (("old1", "t-old1"), ("old2", "t-old2"), ("new", "t-new"), ("other", "t-other")):
                s.add(_trade_row("ag", f"replay:{run_id}", tid))
                s.add(db.TradingSample(source="replay", agent_id="ag", strategy_id="s1", trade_id=tid, data={"r": 0.5}))
            s.add(db.TradingSample(source="live", agent_id="ag", strategy_id="s1", trade_id="t-old1", data={"r": 0.1}))
            s.add(db.TradingSample(source="shadow", agent_id="ag", strategy_id="s1", data={"r": -1.0, "mode": "replay:old1"}))
            s.add(db.TradingSample(source="shadow", agent_id="ag", strategy_id="s1", data={"r": 0.4, "mode": "replay:new"}))
            s.add(db.TradingSample(source="shadow", agent_id="ag", strategy_id="s1", data={"r": 0.2, "mode": "live"}))
            await s.commit()
        runs = [{"id": "old1", "day": "2026-12-11", "status": "done"}, {"id": "old2", "day": "2026-12-11", "status": "done"},
                {"id": "new", "day": "2026-12-11", "status": "done"}, {"id": "other", "day": "2026-12-10", "status": "done"}]

        async def replay_runs(agent_id=None):
            return runs

        removed = await manager_mod.TradingManager._drop_earlier_replays(SimpleNamespace(replay_runs=replay_runs), "ag", "2026-12-11", "new")
        async with db.sessions()() as s:
            left = (await s.execute(select(db.TradingSample))).scalars().all()
        return removed, sorted((x.source, x.trade_id or x.data.get("mode")) for x in left)

    removed, left = run(go())
    assert removed == 3  # two earlier replays' trades and one's shadow
    assert left == [("live", "t-old1"), ("replay", "t-new"), ("replay", "t-other"), ("shadow", "live"), ("shadow", "replay:new")]


# --- live against the backtest, a replay against live --------------------------------------------------------------------------


def _samples(strategy, n, r, source="live", version=2):
    return [{"source": source, "strategy": strategy, "strategy_version": version, "r": r + (0.4 if k % 2 else -0.4)} for k in range(n)]


def test_live_is_compared_with_the_backtest_of_the_same_rules():
    sts = [{"id": "a", "name": "A", "version": 2, "backtest": {"verdict": "validated", "trades": 80, "avg_r": 0.35, "avg_r_ci90": [0.1, 0.6]}},
           {"id": "b", "name": "B", "version": 2, "backtest": {"verdict": "validated", "trades": 80, "avg_r": 0.2}},
           {"id": "c", "name": "C", "version": 2, "backtest": {"verdict": "unproven", "trades": 50, "avg_r": 0.05}},
           {"id": "d", "name": "D", "version": 1, "backtest": None}]
    samples = (_samples("a", 30, -0.3) + _samples("b", 30, 0.18) + _samples("c", 6, 0.1) + _samples("a", 30, 0.9, version=1)
               + _samples("b", 12, 0.2, source="replay") + [{"source": "live", "strategy": "d", "r": 0.3}] * 3)
    rows = {r["strategy"]: r for r in compare.live_vs_backtest(sts, samples)}
    assert rows["a"]["live"]["verdict"] == "worse" and rows["a"]["live"]["trades"] == 30  # version 1's trades are other rules
    assert "too hopeful" in rows["a"]["live"]["why"]
    assert rows["b"]["live"]["verdict"] == "in_line" and rows["b"]["replay"]["trades"] == 12
    assert rows["c"]["live"]["verdict"] == "too_few"
    assert rows["d"]["live"]["verdict"] == "no_backtest" and rows["d"]["live"]["trades"] == 3  # no version yet = version 1
    assert compare.live_vs_backtest(sts, samples)[0]["strategy"] == "a"  # the worst news first
    # an index strategy's options trades are never compared with the underlying's backtest: shown apart
    opts = [dict(x, instrument="option", r=-2.0) for x in _samples("b", 15, 0.0)] + [dict(x, instrument="future") for x in _samples("b", 4, 0.1)]
    rows = {r["strategy"]: r for r in compare.live_vs_backtest(sts, samples + opts)}
    assert rows["b"]["live"]["trades"] == 30 and rows["b"]["live"]["verdict"] == "in_line"  # unchanged by the options' losses
    assert rows["b"]["by_instrument"]["option"]["live"]["trades"] == 15 and rows["b"]["by_instrument"]["option"]["live"]["verdict"] == "not_compared"
    assert rows["b"]["by_instrument"]["future"]["live"]["trades"] == 4 and rows["a"]["by_instrument"] == {}


def _t(tid, mins, strategy="s1", und="AAA", side="long", r=0.5, entry=100.0, instrument="equity", reason="target", tf="5m"):
    return {"id": tid, "strategy": strategy, "strategy_name": strategy.upper(), "underlying": und, "side": side, "instrument": instrument,
            "timeframe": tf, "entry_ts": 1_800_000_000 + mins * 60, "watch_entry": entry, "r": r, "net": r * 100, "exit_reason": reason, "status": "closed"}


def test_a_replayed_day_is_matched_trade_by_trade_with_the_live_day():
    live = [_t("L1", 10), _t("L2", 50, und="BBB", r=-1.0, reason="stop"), _t("L3", 90, und="NIFTY", instrument="option"), _t("L4", 200, und="CCC")]
    rep = [_t("R1", 12, entry=100.1, r=0.4), _t("R2", 51, und="BBB", r=-1.0, reason="stop"), _t("R3", 91, und="NIFTY", instrument="future"),
           _t("R4", 300, und="DDD"), _t("R5", 30, und="AAA", side="short")]
    out = compare.match_day(live, rep)
    s = out["summary"]
    assert s["matched"] == 3 and s["only_live"] == 1 and s["only_replay"] == 2
    pairs = {p["live_id"]: p for p in out["pairs"]}
    assert pairs["L1"]["entry_gap_s"] == 120 and pairs["L1"]["entry_diff_bps"] == pytest.approx(10.0)
    assert pairs["L1"]["r_diff"] == pytest.approx(-0.1) and pairs["L2"]["same_exit"]
    assert pairs["L3"]["r_diff"] is None and pairs["L3"]["instruments"] == "live option, replay future"
    assert out["verdict"] == "differs" and s["agreement"] == pytest.approx(0.5)
    assert compare.match_day([], rep)["verdict"] == "no_live"
    close = compare.match_day(live[:2], rep[:2])
    assert close["verdict"] == "close" and "2 of the same trades" in close["why"]
    far = compare.match_day([_t("L1", 10)], [_t("R1", 10 + 5 + 3)])  # 8 minutes apart on 5-minute bars: not the same trade
    assert far["summary"]["matched"] == 0


def test_the_comparison_routes(client):
    aid = client.post("/v1/trading/agents", json={"name": "Desk"}, headers=KEY).json()["id"]

    async def seed():
        await store.Cache().put("replay:rr1", {"id": "rr1", "agent_id": aid, "day": "2026-12-11", "status": "done", "started": 1.0})
        await store.Cache().put("replay:rr2", {"id": "rr2", "agent_id": aid, "day": "2026-12-11", "status": "running", "started": 2.0})
        async with db.sessions()() as s:
            s.add(_trade_row(aid, "live", "lv1"))
            s.add(_trade_row(aid, "replay:rr1", "rp1", entry_time=datetime(2026, 12, 11, 5, 2, tzinfo=timezone.utc), r=0.3))
            s.add(_trade_row(aid, "live", "lv-other-day", entry_time=datetime(2026, 12, 10, 5, 0, tzinfo=timezone.utc)))
            await s.commit()

    run(seed())
    r = client.get(f"/v1/trading/agents/{aid}/replays/rr1/vs-live", headers=KEY)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["summary"]["live_trades"] == 1 and body["summary"]["matched"] == 1 and body["pairs"][0]["r_diff"] == pytest.approx(-0.2)
    assert client.get(f"/v1/trading/agents/{aid}/replays/rr2/vs-live", headers=KEY).status_code == 409
    assert client.get(f"/v1/trading/agents/{aid}/replays/nope/vs-live", headers=KEY).status_code == 404
    lv = client.get("/v1/trading/live-vs-backtest", headers=KEY)
    assert lv.status_code == 200 and len(lv.json()["strategies"]) == len(strategies.BUILTINS) and lv.json()["min_trades"] == compare.MIN_TRADES


def test_bars_of_every_strategy_size_lose_only_the_one_still_forming():
    from app.intraday import bar_minutes, finished

    assert [bar_minutes(x) for x in ("1m", "3m", "5m", "10m", "30m", "1h", "1d")] == [1, 3, 5, 10, 30, 60, 375]
    t = 1_800_000_000
    bars = [[t + i * 60, 1, 1, 1, 1, 1] for i in range(5)]
    assert len(finished(bars, "1m", now=t + 4 * 60 + 30)) == 4  # the 5th minute is still forming
    assert len(finished(bars, "1m", now=t + 5 * 60)) == 5
    assert len(finished(bars, "3m", now=t + 6 * 60)) == 4


def test_a_backtest_refuses_trades_the_live_risk_check_refuses_for_charges():
    """Live, "Charges vs reward" refuses a trade whose charges take over max_cost_share of the reward at its target; the
    backtest did not, and an index scalp with a stop of a few points on 1-minute bars backtested at 1R of charges a
    trade (Phase 6). Now the backtest skips them too, and says how many."""
    from . import indicator_refs as R

    sd = strategies.parse({"name": "scalp", "timeframe": "1m", "direction": "long",
                           "long_entry": {"all": [{"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 9}}}]},
                           "stop": {"type": "atr", "value": 0.5}, "target": {"type": "rr", "value": 2}})
    f = Frame(R.nse_bars(seed=4, sessions=3, minutes=1, price=24000.0), 1, "NIFTY FUT")
    cfg = dict(segment="futures", lot_size=65, max_position_pct=1000, plan=None, hold_cap=30)
    counts: dict = {}
    kept = bt.simulate(sd, f, bt.BtConfig(**cfg), counts=counts)
    loose = bt.simulate(sd, f, bt.BtConfig(**cfg, max_cost_share=1.0), counts={})
    assert loose and len(kept) < len(loose)
    assert counts.get("charges too high for the reward", 0) >= len(loose) - len(kept) > 0
    for t in kept:
        reward = abs(t["target"] - t["entry"]) * t["qty"]
        assert costs.round_trip("futures", t["side"], t["entry"] * t["qty"], t["target"] * t["qty"]) <= 0.25 * reward
