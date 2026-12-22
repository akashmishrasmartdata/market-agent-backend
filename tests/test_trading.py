"""The autonomous paper trader end to end on a made-up session (a replay view with synthetic 1-minute bars): scan, signal,
risk, fill, monitor, exit, review, learning; idempotency, stale prices, the kill switch, restart recovery, the LLM
being unavailable; the lab and the API."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta

import numpy as np
from sqlalchemy import select

from app import db
from app.trading import learning, store
from app.trading import strategy as strategies
from app.trading.engine import Trader, TraderConfig
from app.trading.meta import MetaModel, features
from app.trading.universe import Member
from app.trading.views import IST, ReplayView, day_stats, resample

from . import fakes
from .conftest import KEY, run

DAY = date(2026, 12, 11)
STOCK = Member("AAA", "Aaa Industries", "Capital Goods", "INE000A01011")
FUT = {"key": "NSE_FO|NIFTYFUT", "contract": "NIFTY FUT DEC", "lot_size": 65, "expires_ms": 0, "underlying": "NIFTY", "spot": "^NSEI"}


def _open(d: date) -> float:
    return datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST).timestamp()


def session_bars(seed: int, start: float, days: int, ramp_at: int = 75, ramp: float = 0.0012, step_vol: float = 1000.0) -> list:
    """`days` sessions of 1-minute bars ending on DAY; on DAY the price ramps up from minute `ramp_at` for an hour."""
    rng = np.random.default_rng(seed)
    out, px = [], start
    d = DAY - timedelta(days=days * 2)
    sessions = []
    while d <= DAY:
        if d.weekday() < 5:
            sessions.append(d)
        d += timedelta(days=1)
    for d in sessions[-days:]:
        o = _open(d)
        for i in range(375):
            drift = ramp if (d == DAY and ramp_at <= i < ramp_at + 60) else 0.0
            vol = step_vol * (3 if (d == DAY and ramp_at <= i < ramp_at + 60) else 1)
            ret = drift + rng.normal(0, 0.0004)
            op = px
            px = px * (1 + ret)
            hi, lo = max(op, px) * (1 + abs(rng.normal(0, 0.0002))), min(op, px) * (1 - abs(rng.normal(0, 0.0002)))
            out.append([o + i * 60, op, hi, lo, px, vol])
    return out


class FakeReplay(ReplayView):
    """A replay of DAY on made-up bars (no Upstox)."""

    def __init__(self, bars: dict, run_id: str = "t1") -> None:
        super().__init__(market=None, cache=store.Cache(), day=DAY, symbols=["AAA"], index=["NIFTY"], run_id=run_id)
        self._bars = bars
        self._arr = {k: np.asarray([b[0] for b in v], dtype=np.int64) for k, v in bars.items()}
        self._members = [STOCK]
        self._futures = {"NIFTY": FUT}
        self._stats = {STOCK.key: day_stats(bars[STOCK.key], DAY)}


def make_view(**kw) -> FakeReplay:
    return FakeReplay({STOCK.key: session_bars(1, 1000.0, 6, **kw), FUT["key"]: session_bars(2, 26000.0, 6, ramp=0.0002)})


BREAKOUT = {
    "name": "Test breakout", "timeframe": "1m", "direction": "long", "session_start": "09:20", "session_end": "15:00",
    "long_entry": {"all": [{"left": "close", "op": "cross_above", "right": {"ind": "donchian", "out": "upper", "params": {"period": 30}}},
                           {"left": {"ind": "rvol"}, "op": "gt", "right": 1.5}]},
    "stop": {"type": "atr", "value": 2}, "target": {"type": "rr", "value": 2}, "max_hold_minutes": 60, "min_rr": 1.5,
}


async def _strategy(d: dict = BREAKOUT, sid: str = "test-breakout") -> str:
    sd = strategies.parse(d)
    async with db.sessions()() as s:
        s.add(db.TradingStrategy(id=sid, name=sd.name, source="user", definition=sd.model_dump(mode="json")))
        await s.commit()
    return sid


def config(sid: str, **kw) -> TraderConfig:
    base = {"strategies": [sid], "use_models": False, "llm_mode": "off", "index": {"enabled": False}, "min_turnover_cr": 1}
    base.update(kw)
    return TraderConfig.model_validate(base)


async def replay_day(tr: Trader, view: FakeReplay, until: float = None) -> None:
    o, c = view.session()
    t = o + 60
    end = until or c + 60
    while t <= end:
        view.advance(t)
        await tr.step()
        t += 60


async def _trades(mode: str = "replay:t1") -> list:
    async with db.sessions()() as s:
        return (await s.execute(select(db.TradingTrade).where(db.TradingTrade.mode == mode).order_by(db.TradingTrade.entry_time))).scalars().all()


def test_resample_never_shows_an_unfinished_bar():
    o = _open(DAY)
    bars = [[o + i * 60, 100 + i, 101 + i, 99 + i, 100.5 + i, 10] for i in range(30)]
    five = resample(bars, 5, o + 12 * 60)
    assert len(five) == 2 and five[1][0] == o + 300 and five[1][4] == 109.5 and five[1][5] == 50
    assert len(resample(bars, 1, o + 3 * 60 + 30)) == 3
    assert len(resample(bars, 5, o + 15 * 60, lag=20)) == 2  # the third 5-minute bar needs 20 s more live


def test_replay_view_hides_the_future():
    v = make_view()
    t = _open(DAY) + 30 * 60
    v.advance(t)
    q = asyncio.run(v.quotes([STOCK.key]))[STOCK.key]
    bars = asyncio.run(v.bars(STOCK.key))
    assert bars[-1][0] + 60 <= t and q.time <= t
    assert q.ltp == bars[-1][4] and q.volume == sum(b[5] for b in bars if b[0] >= _open(DAY))


def test_a_day_of_paper_trading():
    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        await replay_day(tr, view)
        trades = await _trades()
        async with db.sessions()() as s:
            evs = (await s.execute(select(db.TradingEvent).where(db.TradingEvent.mode == "replay:t1"))).scalars().all()
            day = (await s.execute(select(db.TradingDay).where(db.TradingDay.mode == "replay:t1"))).scalar_one()
            samples = (await s.execute(select(db.TradingSample))).scalars().all()
        return tr, trades, evs, day, samples

    tr, trades, evs, day, samples = run(go())
    assert trades, f"no trade; decisions: {list(tr.decisions)[:3]}; counts {dict(tr.counts)}"
    t = trades[0]
    assert t.status == "closed" and t.instrument == "equity" and t.side == "long"
    assert t.charges > 0 and abs(t.net - (t.gross - t.charges)) < 0.05
    assert t.exit_reason in ("target", "stop", "trailing stop", "time", "square-off 15:20", "stop (gap)", "target (gap)")
    assert t.decision["checks"] and all(c["ok"] for c in t.decision["checks"])
    assert t.decision["size_factor"] == 0.5  # an unvalidated strategy is paper-tested at half size
    assert t.review["outcome"] in ("win", "loss", "flat") and t.review["quality"] in ("good", "mixed", "poor") and t.review["verdict"]
    assert len(t.track["path"]) >= 1
    kinds = {e.kind for e in evs}
    assert {"entry", "exit"} <= kinds
    assert day.report["trades"] == len([x for x in trades if x.status == "closed"]) and day.end_equity is not None
    assert len(samples) == len(trades) and samples[0].source == "replay" and samples[0].data["label_target_first"] in (0, 1)
    assert not tr.positions  # nothing left open after the session


def test_a_signal_trades_once():
    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        o = _open(DAY)
        await replay_day(tr, view, until=o + 140 * 60)
        first = await _trades()
        assert first, "the ramp should have traded"
        # A restart: a new engine on the same session sees the same signal bar again.
        tr2 = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr2.load()
        d0 = first[0].decision
        row, sd = tr2._strats[sid]
        view.advance(d0["at"])
        tr2._bars[STOCK.key] = await view.bars(STOCK.key)
        tr2._quotes = await view.quotes([STOCK.key])
        f = tr2._frame(STOCK.key, 1, d0["at"])
        f_t = int(f.t[-1])
        tg = {"kind": "stock", "symbol": "AAA", "underlying": "AAA", "sector": STOCK.industry, "row": None, "member": STOCK}
        from app.trading.views import ist_minute
        res = await tr2.decide(row, sd, STOCK.key, tg, f, "long", None, d0["signal_bar"], now=d0["at"], minute=ist_minute(d0["at"]))
        if isinstance(res, dict):  # checked; with best-signal selection on it is placed by the selection step
            res = await tr2._execute(res, d0["at"], recheck=True)
        return first, await _trades(), res, f_t, tr2

    first, after, res, f_t, tr2 = run(go())
    assert len(after) == len(first) and res is None
    assert tr2.decisions[0]["result"] in ("duplicate", "rejected")


def test_stale_price_is_refused():
    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        o = _open(DAY)
        real = view.quotes

        async def stale(keys):
            out = await real(keys)
            for q in out.values():
                q.time -= 90  # older than the 30 s the risk engine accepts, newer than the scanner's 5-minute cut
            return out

        view.quotes = stale
        await replay_day(tr, view, until=o + 200 * 60)
        return tr, await _trades()

    tr, trades = run(go())
    assert not trades
    risk = [d for d in tr.decisions if d.get("stage") == "risk"]
    assert risk and "Fresh price" in risk[0]["reason"]


def test_kill_switch_closes_everything_and_blocks_new_trades():
    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid, risk={"max_daily_loss_pct": 20}), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        o = _open(DAY)
        # Up to the first entry.
        t = o + 60
        while not tr.positions and t < o + 300 * 60:
            view.advance(t)
            await tr.step()
            t += 60
        assert tr.positions, "expected an open position"
        n = await tr.kill()
        trades = await _trades()
        await replay_day(tr, view)
        return n, trades, await _trades(), tr

    n, at_kill, end, tr = run(go())
    assert n == 1 and at_kill[0].exit_reason == "kill switch" and len(end) == len(at_kill)


def test_restart_closes_yesterdays_positions_and_flags_them():
    async def go():
        await _strategy()
        view = make_view()
        view.advance(_open(DAY) + 30 * 60)
        y = datetime(DAY.year, DAY.month, DAY.day, 10, 0, tzinfo=IST) - timedelta(days=1)
        async with db.sessions()() as s:
            s.add(db.TradingTrade(agent_id="agent-1", mode="replay:t1", idem_key="x", strategy_id="test-breakout", strategy_name="Test breakout", timeframe="1m",
                                  symbol="AAA", underlying="AAA", instrument="equity", trade_key=STOCK.key, watch_key=STOCK.key, side="long", qty=10,
                                  entry_price=990, watch_entry=990, stop=980, target=1010, cur_stop=980, margin=9900, risk_rupees=100, entry_charges=3, entry_time=y))
            await s.commit()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config("test-breakout"), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        assert len(tr.positions) == 1
        await tr.recover()
        return tr, await _trades()

    tr, trades = run(go())
    assert not tr.positions and trades[0].status == "closed" and "backend was down" in trades[0].exit_reason


def test_llm_unavailable_does_not_stop_trading():
    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid, llm_mode="hybrid"), view, fakes.services(llm_error="no key"), cache, MetaModel(fakes.FakeML(), cache), state={})
        tr.use_llm = True
        await tr.load()
        await tr.outlook(DAY)
        await replay_day(tr, view)
        async with db.sessions()() as s:
            evs = (await s.execute(select(db.TradingEvent).where(db.TradingEvent.kind == "llm"))).scalars().all()
        return tr, evs, await _trades()

    tr, evs, trades = run(go())
    assert evs and "unavailable" in evs[0].message and trades
    assert (tr.state.get("outlook") or {}).get("stance") is None


def test_morning_outlook_can_only_make_trades_smaller():
    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        llm = fakes.ScriptLLM(json_data={"stance": "cautious", "summary": "Weak global cues", "reasons": ["US futures down"], "watch": ["banks"]})
        tr = Trader("agent-1", "Test", config(sid, llm_mode="hybrid"), view, fakes.services(llm=llm), cache, MetaModel(fakes.FakeML(), cache), state={})
        tr.use_llm = True
        await tr.load()
        view.advance(_open(DAY) - 1800)
        await tr._roll_day(DAY)
        await tr.outlook(DAY)
        await replay_day(tr, view)
        return await _trades()

    trades = run(go())
    assert trades and trades[0].decision["size_factor"] == 0.25  # half for the paper test, half again for caution


def test_models_are_asked_and_recorded():
    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        ml = fakes.FakeML(dir_prob=0.7)
        tr = Trader("agent-1", "Test", config(sid, use_models=True), view, fakes.services(ml=ml), cache, MetaModel(ml, cache), state={})
        await tr.load()
        await replay_day(tr, view)
        return await _trades()

    trades = run(go())
    assert trades and trades[0].decision["models"]["calls"] == {"lightgbm": 0.7, "xgboost": 0.7}
    assert trades[0].decision["models"]["prob_up"] == 0.7


def test_review_separates_decision_from_outcome():
    good = {"side": "long", "r": -1.0, "exit_reason": "stop", "regime": "bullish", "snapshot": {"rvol_tod": 2.0, "vwap_dist_atr": 0.5},
            "models": {"prob_up": 0.62}, "entry_estimate_r": 0.2, "slippage_r": 0.05, "rr": 2.0, "path": [[0.3, -0.2, 0.1], [0.4, -1.0, -1.0]]}
    rv = learning.review(good)
    assert rv["outcome"] == "loss" and rv["quality"] == "good" and "bad outcome" in rv["verdict"]
    lucky = {"side": "long", "r": 1.5, "exit_reason": "target", "regime": "bearish", "snapshot": {"rvol_tod": 0.6, "vwap_dist_atr": 2.5},
             "models": {"prob_up": 0.3}, "entry_estimate_r": -0.3, "rr": 1.2}
    rv = learning.review(lucky)
    assert rv["outcome"] == "win" and rv["quality"] == "poor" and "lucky" in rv["verdict"]


def test_trade_outcome_model_waits_for_the_ml_server_update():
    class NoRoute(fakes.FakeML):
        async def outcome(self, *a, **k):
            from app.ml_server import MlServerError
            raise MlServerError("ML server 404: Not Found", 404)

    async def go():
        cache = store.Cache()
        m = MetaModel(NoRoute(), cache)
        few = await m.check([{"r": 0.5, "side": "long", "snapshot": {"rsi": 50}}] * 10)
        many = [{"r": (1 if i % 3 else -1), "side": "long", "snapshot": {"rsi": 40 + i % 30}, "source": "live"} for i in range(80)]
        waiting = await m.check(many)
        return few, waiting, await m.win_chance(many, many[0])

    few, waiting, p = run(go())
    assert few["state"] == "learning" and waiting["state"] == "waiting" and "update" in waiting["note"] and p is None
    f = features({"side": "short", "snapshot": {"vwap_dist_atr": -1.5}, "regime": "bearish", "models": {"prob_up": 0.3}})
    assert f["a_vwap_dist_atr"] == 1.5 and f["regime_bearish"] == 1.0 and abs(f["models_for_side"] - 0.7) < 1e-9


def test_api(client):
    r = client.get("/v1/trading/strategies", headers=KEY)
    assert r.status_code == 200 and len(r.json()["strategies"]) == len(strategies.BUILTINS)
    r = client.post("/v1/trading/agents", json={"name": "Desk 1"}, headers=KEY)
    assert r.status_code == 201
    aid = r.json()["id"]
    # a new trader follows the intraday built-ins, not the predefined library's templates (research only, switched off)
    assert set(r.json()["settings"]["strategies"]) == set(strategies.DEFAULT_INTRADAY) and set(strategies.DEFAULT_INTRADAY) < set(strategies.INTRADAY_BUILTINS)
    r = client.post(f"/v1/trading/agents/{aid}/start", headers=KEY)
    assert r.status_code == 409 and "UPSTOX_ACCESS_TOKEN" in r.json()["detail"]
    assert client.get(f"/v1/trading/agents/{aid}", headers=KEY).json()["live_problem"]
    bad = client.post("/v1/trading/strategies/check", json={"definition": {"name": "x", "direction": "long"}}, headers=KEY)
    assert bad.status_code == 400 and "long_entry" in bad.json()["detail"]
    ok = client.post("/v1/trading/strategies", json={"definition": BREAKOUT}, headers=KEY)
    assert ok.status_code == 201 and ok.json()["rules"]["buy_when"].lower().startswith("close crosses above")
    sid = ok.json()["id"]
    assert client.post(f"/v1/trading/strategies/{sid}/pause", headers=KEY).json()["status"] == "paused"
    r = client.post(f"/v1/trading/strategies/{sid}/backtest", json={}, headers=KEY)
    assert r.status_code == 400 and "Upstox" in r.json()["detail"]
    cat = client.get("/v1/trading/indicators", headers=KEY).json()
    assert len(cat["indicators"]) >= 80 and "model_prob_up" in cat["context"]
    learn = client.get("/v1/trading/learning", headers=KEY).json()
    assert learn["summary"]["trades"] == 0 and learn["meta"]["state"] == "learning"
    r = client.post(f"/v1/trading/agents/{aid}/replays", json={"day": "2020-01-01"}, headers=KEY)
    assert r.status_code == 422
    assert client.delete(f"/v1/trading/agents/{aid}", headers=KEY).status_code == 204


def test_strategy_from_words(client):
    client.llm.json_data = {"strategy_json": __import__("json").dumps(BREAKOUT), "notes": "Assumed a 60-minute holding limit."}
    r = client.post("/v1/trading/strategies/draft", json={"text": "Buy a 1-minute breakout of the 30-bar high on heavy volume, 2 ATR stop, 2R target."}, headers=KEY)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["definition"]["name"] == "Test breakout" and out["attempts"] == 1 and out["notes"]
    client.llm.json_data = {"strategy_json": "{\"name\": \"bad\", \"direction\": \"long\"}", "notes": ""}
    r = client.post("/v1/trading/strategies/draft", json={"text": "Something vague that cannot become rules at all"}, headers=KEY)
    assert r.status_code == 400 and "did not pass the check" in r.json()["detail"]


def test_replay_route_is_not_taken_for_a_control(client):
    aid = client.post("/v1/trading/agents", json={"name": "Desk 2"}, headers=KEY).json()["id"]
    r = client.post(f"/v1/trading/agents/{aid}/replays", json={"day": "2026-12-11"}, headers=KEY)
    assert r.status_code == 409 and "Upstox" in r.json()["detail"]  # the fake market has no past 1-minute bars


# --- multi-timeframe rules ---------------------------------------------------------------------------------------------


def test_higher_timeframe_reads_only_finished_bars():
    """A 15-minute rule read on 5-minute bars uses the last finished 15-minute bar: the same values as the 15-minute
    chart itself, a bar late; and a later 1-minute bar never changes an earlier answer (no look-ahead)."""
    from app.trading.indicators import Frame

    one = session_bars(3, 500.0, 3)
    end = one[-1][0] + 60
    f5 = Frame(resample(one, 5, end), 5, "X")
    f15 = Frame(resample(one, 15, end), 15, "X")
    op = strategies.norm_operand({"ind": "ema", "params": {"period": 5}, "tf": "15m"}, "t")
    got = strategies.operand_values(op, f5, None)
    direct = f15.get("ema", {"period": 5})
    hf, idx = f5.higher(15)
    assert hf.n == f15.n and np.allclose(hf.close, f15.close) and np.allclose(hf.high, f15.high)
    for i in range(f5.n):
        # the 15-minute bar finished by this 5-minute bar's close
        done = [k for k in range(f15.n) if f15.t[k] + 15 * 60 <= f5.t[i] + 5 * 60]
        if done:
            assert np.isclose(got[i], direct[done[-1]], equal_nan=True)
        else:
            assert np.isnan(got[i])
    # the first two 5-minute bars of a 15-minute bar still see the previous one; the third sees its own
    i = int(np.flatnonzero(((f5.t - f5.t[0]) // 60) % 15 == 0)[5])
    assert np.isclose(got[i], got[i + 1]) and not np.isclose(got[i + 1], got[i + 2])
    # cutting the data at any bar gives the same answers up to there
    cut = Frame(resample(one, 5, f5.t[i + 1] + 5 * 60), 5, "X")
    assert np.allclose(strategies.operand_values(op, cut, None), got[: cut.n], equal_nan=True)
    # daily: the previous session's close until today's session ends
    d = strategies.operand_values(strategies.norm_operand({"ind": "price", "out": "close", "tf": "1d"}, "t"), f5, None)
    last_day = f5.day == f5.day[-1]
    prev_close = f5.close[~last_day][-1]
    assert np.allclose(d[last_day][:-1], prev_close) and np.isclose(d[-1], f5.close[-1])


def test_multi_timeframe_strategy_checks_and_text():
    d = {**BREAKOUT, "timeframe": "5m", "long_entry": {"all": [
        {"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 20}, "tf": "15m"}},
        {"left": {"ind": "rsi", "tf": "1h"}, "op": "gt", "right": 50},
        {"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 9}, "tf": "5m"}},  # its own chart: dropped
    ]}}
    sd = strategies.parse(d)
    assert sd.higher_tfs == ["15m", "1h"]
    text = sd.rules_text()["buy_when"]
    assert "EMA(20) (15m)" in text and "(1h)" in text and "EMA(9) (5m)" not in text
    from app.trading.engine import keep_bars
    from app.trading.engine import MAX_KEEP_BARS

    assert keep_bars(sd) == MAX_KEEP_BARS  # an hourly chart's 90 sessions (22 Dec 2026 review), capped
    try:
        strategies.parse({**d, "long_entry": {"left": "close", "op": "gt", "right": {"ind": "ema", "tf": "1m"}}})
        raise AssertionError("a shorter chart must be refused")
    except (strategies.StrategyError, ValueError) as exc:
        assert "shorter one it divides into" in str(exc)
    try:
        strategies.parse({**d, "timeframe": "3m", "long_entry": {"left": "close", "op": "gt", "right": {"ind": "ema", "tf": "10m"}}})
        raise AssertionError("10m does not divide into 3m bars")
    except (strategies.StrategyError, ValueError) as exc:
        assert "a 3m strategy can read" in str(exc)
    daily = strategies.parse({**d, "long_entry": {"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 10}, "tf": "1d"}}})
    assert "(daily)" in daily.rules_text()["buy_when"] and keep_bars(daily) == 0


def test_strategy_versions(client):
    sid = client.post("/v1/trading/strategies", json={"definition": BREAKOUT}, headers=KEY).json()["id"]
    v = client.get(f"/v1/trading/strategies/{sid}/versions", headers=KEY).json()["versions"]
    assert [x["version"] for x in v] == [1] and v[0]["why"] == "created" and v[0]["current"]
    same = client.put(f"/v1/trading/strategies/{sid}", json={"definition": BREAKOUT}, headers=KEY).json()
    assert same["version"] == 1  # nothing changed: no new version
    wider = {**BREAKOUT, "stop": {"type": "atr", "value": 3}}
    out = client.put(f"/v1/trading/strategies/{sid}", json={"definition": wider, "why": "a wider stop"}, headers=KEY).json()
    assert out["version"] == 2 and "3 ATR" in out["rules"]["stop"]
    v = client.get(f"/v1/trading/strategies/{sid}/versions", headers=KEY).json()["versions"]
    assert [(x["version"], x["current"]) for x in v] == [(2, True), (1, False)] and v[0]["why"] == "a wider stop"
    back = client.post(f"/v1/trading/strategies/{sid}/versions/1/restore", headers=KEY).json()
    assert back["version"] == 3 and "2 ATR" in back["rules"]["stop"]
    v = client.get(f"/v1/trading/strategies/{sid}/versions", headers=KEY).json()["versions"]
    assert v[0]["why"] == "restored version 1" and [x["current"] for x in v] == [True, False, True]
    assert client.post(f"/v1/trading/strategies/{sid}/versions/9/restore", headers=KEY).status_code == 404
    # a built-in has its rules as version 1; a reset to unchanged rules adds none
    b = client.get("/v1/trading/strategies/ema-crossover/versions", headers=KEY).json()["versions"]
    assert len(b) == 1 and client.post("/v1/trading/strategies/ema-crossover/reset", headers=KEY).json()["version"] == 1
    cat = client.get("/v1/trading/indicators", headers=KEY).json()
    assert "1d" in cat["operand_timeframes"] and any("CVD" in u["name"] for u in cat["unavailable"]) and "book_imbalance" in cat["context"]
    assert {"structure", "fvg", "order_block", "ema_ribbon", "anchored_vwap", "fib", "hv"} <= {i["id"] for i in cat["indicators"]}
    assert client.delete(f"/v1/trading/strategies/{sid}", headers=KEY).status_code == 204


def test_learner_avoids_only_what_is_reliably_worse_than_the_rest():
    """One bad day where everything lost blocks nothing (that is the base rate, not a condition); a condition that
    loses against the other trades over several days is avoided."""
    def t(day, r, rsi, e50=1.0):
        return {"strategy": "s1", "side": "long", "regime": "uncertain", "r": r, "source": "replay", "day": day,
                "snapshot": {"rsi": rsi, "ema50_dist_atr": e50, "rvol_tod": 1.2, "vwap_dist_atr": 0.5}}

    bad_day = [t("2026-12-11", -1.0 if i % 5 else 0.5, 55 + i % 10) for i in range(80)]
    ln = learning.Learner(bad_day)
    est = ln.estimate(t("2026-12-14", 0, 58))
    assert est["verdict"] != "avoid", est["why"]
    assert not any(f["reliable"] for f in ln.factor_table())

    days = [f"2026-12-0{d}" for d in range(1, 8)]
    rows = []
    for i in range(140):
        day = days[i % len(days)]
        over = i % 2 == 0  # RSI overextended at entry: loses; the rest: small wins
        rows.append(t(day, -1.0 if over else (0.6 if i % 3 else -0.4), 75 if over else 55))
    ln = learning.Learner(rows)
    assert ln.estimate(t("2026-12-14", 0, 76))["verdict"] == "avoid"
    assert ln.estimate(t("2026-12-14", 0, 55))["verdict"] != "avoid"
    rsi = {f["value"]: f for f in ln.factor_table() if f["factor"] == "rsi"}
    assert rsi["overextended (>70)"]["reliable"] == "losing" and rsi["overextended (>70)"]["days"] == 7
