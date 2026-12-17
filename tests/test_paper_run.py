"""Extended live paper trading (review Phase 8): data gaps never book a price nobody saw (app/trading/gaps.py), and the
paper run's health watch, alerts, replay checks and scorecard (app/trading/paperrun.py)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app import db
from app.trading import gaps, store
from app.trading.paperrun import (PaperRuns, RunError, RunSettings, drawdown, first_session, mark, sessions_between, spans_of,
                                  summarize, trades_needed, verdict_of)
from app.trading.views import IST

from .conftest import KEY, run
from .test_live_feed import _quote
from .test_paper_fixes import _held, _trader
from .test_trading import DAY, STOCK, _open

O = _open(DAY)  # 09:15 of the test day
C = O + 375 * 60  # 15:30


def flat(start: float, n: int, price: float, at: dict = None) -> list:
    """n 1-minute bars from `start` at `price`; at: {minute index: (o, h, l, c)} for the ones that differ."""
    out = []
    for i in range(n):
        o, h, lo, c = (at or {}).get(i, (price, price, price, price))
        out.append([start + i * 60, o, h, lo, c, 1000.0])
    return out


# --- the gap walk (pure) ------------------------------------------------------------------------------------------------


def test_the_walk_finds_the_first_exit_like_the_backtest():
    bars = flat(O, 30, 1000.0, {5: (1000, 1004, 989, 995), 8: (1000, 1025, 999, 1010)})
    assert gaps.walk("long", 990, 1020, bars, O, O + 30 * 60) == ("stop", 990, O + 300, True)  # the stop, not the later target
    assert gaps.walk("long", 990, 1020, bars, O + 6 * 60, O + 30 * 60) == ("target", 1020, O + 480, True)
    assert gaps.walk("long", 990, 1020, bars, O + 9 * 60, O + 30 * 60) is None
    both = flat(O, 3, 1000.0, {1: (1000, 1025, 985, 1000)})
    assert gaps.walk("long", 990, 1020, both, O, O + 180)[0] == "stop"  # one minute reaching both: the stop first
    jump = flat(O, 3, 1000.0, {2: (980, 982, 975, 978)})
    assert gaps.walk("long", 990, 1020, jump, O, O + 180) == ("stop", 980, O + 120, False)  # opened past it: its open
    assert gaps.walk("short", 1010, 980, flat(O, 3, 1000.0, {1: (1000, 1012, 999, 1001)}), O, O + 180) == ("stop", 1010, O + 60, True)
    assert gaps.walk("long", 990, 1020, bars, O + 9 * 60, O + 30 * 60, time_at=O + 20 * 60) == ("time", 1000.0, O + 1200, False)
    assert gaps.walk("long", 990, 1020, bars, O + 9 * 60, O + 30 * 60, square_at=O + 12 * 60)[0] == "square-off"
    assert gaps.walk("long", 990, 1020, bars, O + 9 * 60, O + 5 * 60 + 61) is None  # nothing before since, until exclusive


def test_the_price_at_a_moment_and_whether_the_bars_reach_it():
    bars = flat(O, 5, 100.0, {2: (101, 103, 100, 102)})
    assert gaps.price_at(bars, O + 120 + 10) == 101 and gaps.price_at(bars, O + 120 + 45) == 102
    assert gaps.price_at([b for b in bars if b[0] != O + 180], O + 190) == 102  # no trade that minute: the last close
    assert gaps.price_at(bars, O - 60) is None
    assert gaps.covers(bars, O + 5 * 60) and not gaps.covers(bars[:2], O + 10 * 60) and not gaps.covers([], O)
    assert gaps.covers(flat(O, 375, 100.0), O + 2 * 86400, session_end=C)  # a gap past the close: the session's end will do
    track: dict = {}
    gaps.note_gap(track, O, O + 120)
    gaps.note_gap(track, O + 120, O + 300)  # touches the last one: one span
    gaps.note_gap(track, O + 900, O + 960)
    assert [g["minutes"] for g in track["gaps"]] == [5.0, 1.0] and gaps.blind_minutes(track) == 6.0


# --- the engine: no price booked that nobody saw -----------------------------------------------------------------------


def _live(tr, quotes: dict, bars=None):
    tr.replay = False
    tr._last_reconcile = 1e18

    async def q(keys):
        return {k: v for k, v in quotes.items() if k in keys}

    async def b(key, name=""):
        if isinstance(bars, Exception):
            raise bars
        return bars or []

    tr.view.quotes = q
    tr.view.ranges = lambda keys: {}
    tr.view.bars = b


async def _row_of(tid: str) -> db.TradingTrade:
    async with db.sessions()() as s:
        return await s.get(db.TradingTrade, tid)


async def _samples() -> int:
    async with db.sessions()() as s:
        return int((await s.execute(select(func.count()).select_from(db.TradingSample))).scalar_one())


def test_a_stop_hit_while_blind_is_booked_where_the_bars_show_it():
    async def go():
        tr = _trader(plan={"manage": False})
        now = O + 200 * 60
        tr.view.advance(now)
        p = await _held(tr, None, now - 3600)  # long 10 at 1000, stop 990, target 1020
        p.track["seen"] = now - 1800  # no price for 30 minutes
        bars = flat(now - 1800 - 30, 31, 1000.0, {10: (1000, 1001, 988, 995)})
        _live(tr, {STOCK.key: _quote(1000.0)}, bars)  # back at 1000 now: without the walk nothing would close
        await tr.monitor(now, C)
        return tr, p, await _row_of(p.id), await _samples()

    tr, p, row, n = run(go())
    assert not tr.positions and row.exit_reason == "stop" and row.exit_price == pytest.approx(990 * (1 - 2 / 10000))
    gap_start = O + 200 * 60 - 1800 - 30
    assert db.aware(row.exit_time).timestamp() == pytest.approx(gap_start + 600 + 30)  # in the gap, not now
    assert row.track["gaps"][0]["minutes"] == 30.0 and n == 1  # learnt from: its price is a real one


def test_the_square_off_with_no_price_takes_the_minutes_price_from_the_bars():
    async def go():
        tr = _trader(plan={"manage": False})
        now = O + 365 * 60 + 5  # 15:20:05
        tr.view.advance(now)
        p = await _held(tr, None, O + 105 * 60)
        p.track["plan"] = {"hold": 375}  # held to the square-off unless a level comes
        p.track.update({"seen": O + 135 * 60, "trade_price": 1005.0})  # last seen 11:30 at 1005
        bars = flat(O + 135 * 60, 231, 1010.0, {230: (1012, 1013, 1011, 1012)})  # 11:30 .. 15:20, 15:20 opens at 1012
        _live(tr, {}, bars)  # no quote now
        await tr.monitor(now, C)
        return await _row_of(p.id)

    row = run(go())
    assert row.exit_reason == "square-off 15:20" and row.exit_price == pytest.approx(1012 * (1 - 2 / 10000))
    assert not row.track.get("price_pending")


def test_with_no_bars_either_the_price_waits_and_is_put_right_later():
    async def go():
        tr = _trader(plan={"manage": False})
        now = O + 365 * 60 + 5
        tr.view.advance(now)
        p = await _held(tr, None, O + 105 * 60)
        p.track["plan"] = {"hold": 375}  # held to the square-off unless a level comes
        p.track.update({"seen": O + 135 * 60, "trade_price": 1005.0})
        async with db.sessions()() as s:
            s.add(db.TradingDay(agent_id="agent-1", mode="replay:t1", day=DAY, start_equity=tr.equity(), end_equity=tr.equity(), report={"net": 0, "trades": 0}))
            await s.commit()
        _live(tr, {}, RuntimeError("Upstox could not be reached"))
        await tr.monitor(now, C)
        first = (await _row_of(p.id), await _samples(), set(tr._unpriced), tr.realized)
        # A new trader (a restart) knows it still waits.
        tr2 = _trader(plan={"manage": False})
        tr2.view.advance(now + 600)
        tr2.replay = False
        await tr2.load()
        waiting = set(tr2._unpriced)
        # Upstox answers again: the bars show the stop was hit at 12:00, long before the square-off.
        _live(tr, {}, flat(O + 135 * 60, 240, 1004.0, {30: (1000, 1001, 985, 987)}))
        n = await tr.reprice()
        async with db.sessions()() as s:
            day = (await s.execute(select(db.TradingDay))).scalar_one()
        return first, waiting, n, await _row_of(p.id), await _samples(), tr, day

    (prov, n0, unpriced, realized0), waiting, n, row, n1, tr, day = run(go())
    assert prov.track["price_pending"] and prov.exit_price == pytest.approx(1005 * (1 - 2 / 10000)) and n0 == 0  # kept out of the learning
    assert unpriced == {prov.id} and waiting == {prov.id}
    assert n == 1 and row.exit_reason == "stop" and row.exit_price == pytest.approx(990 * (1 - 2 / 10000))
    assert db.aware(row.exit_time).timestamp() == pytest.approx(O + 165 * 60 + 30) and "price_pending" not in row.track
    assert row.track["repriced"]["provisional"] == pytest.approx(prov.exit_price) and n1 == 1 and not tr._unpriced
    assert tr.realized == pytest.approx(realized0 + row.net - prov.net)
    assert day.report["net"] == pytest.approx(row.net) and day.report["trades"] == 1 and day.report["price_pending"] == 0


def test_a_position_left_open_by_a_restart_closes_at_its_own_days_square_off():
    async def go():
        tr = _trader(plan={"manage": False})
        y = DAY - timedelta(days=1)
        yo = _open(y)
        tr.view.advance(O + 30 * 60)
        p = await _held(tr, None, yo + 60 * 60)
        p.track["plan"] = {"hold": 375}
        p.track.update({"seen": yo + 120 * 60, "trade_price": 1001.0})
        _live(tr, {STOCK.key: _quote(1100.0)}, flat(yo + 120 * 60, 255, 1003.0))  # today's price is 1100: not used
        await tr.recover()
        return await _row_of(p.id)

    row = run(go())
    assert row.status == "closed" and "backend was down" in row.exit_reason and row.exit_price == pytest.approx(1003 * (1 - 2 / 10000))


# --- the paper-run watch -----------------------------------------------------------------------------------------------


class Notifier:
    def __init__(self) -> None:
        self.sent = []

    def ready(self, ch: str) -> bool:
        return ch == "telegram"

    async def send(self, title, body, channels, link=None):
        self.sent.append((title, body, tuple(channels)))
        return {c: "sent" for c in channels}


def _fake_trader(**kw):
    base = dict(name="Paper 1", beat=0.0, data_ok_at=0.0, data_error=None, last_error=None, cfg=SimpleNamespace(scan_seconds=60), positions={},
                _session={DAY: (O, C)}, day_symbols={})
    base.update(kw)
    return SimpleNamespace(**base)


def _manager(traders: dict, replay=None):
    async def agent(aid):
        return SimpleNamespace(id=aid, name="Paper 1", settings={"strategies": [], "risk": {"capital": 1_000_000, "max_drawdown_pct": 5}, "use_models": False,
                                                                   "index": {"enabled": False}})

    async def in_use():
        return {}

    async def audit(*a, **k):
        return None

    return SimpleNamespace(live=traders, services=SimpleNamespace(events=SimpleNamespace(holidays=set())), replays={}, _agent=agent,
                           pipelines=SimpleNamespace(in_use=in_use), gov=SimpleNamespace(audit=audit), replay=replay)


def test_the_watch_marks_each_minute_and_says_a_data_gap_once_and_its_end():
    async def go():
        clock = [O + 600.0]
        tr = _fake_trader(beat=clock[0], data_ok_at=clock[0])
        note = Notifier()
        w = PaperRuns(_manager({"a1": tr}), store.Cache(), note, clock_fn=lambda: clock[0])
        w._booted = O - 3600  # started before the open
        await w.tick()  # 09:25 fine
        tr.data_error = "Upstox could not be reached (ConnectError)"
        for _ in range(15):  # 5 minutes of no quotes, the loop still stepping
            clock[0] += 20
            tr.beat = clock[0]
            await w.tick()
        alerted = list(note.sent)
        clock[0] += 20
        tr.beat = tr.data_ok_at = clock[0]
        tr.data_error = None
        await w.tick()
        rec = await w.record("a1", DAY)
        return alerted, note.sent, rec

    alerted, sent, rec = run(go())
    assert len(alerted) == 1 and "no market data since 09:27" in alerted[0][0] and "ConnectError" in alerted[0][1] and alerted[0][2] == ("telegram",)
    assert len(sent) == 2 and "market data is back" in sent[1][0]
    assert rec["m"][10] == "o" and rec["m"][13] == "d" and rec["m"][:10] == "-" * 10


def test_a_refused_token_is_said_at_once_and_a_stuck_loop_after_two_minutes():
    async def go():
        clock = [O + 600.0]
        tr = _fake_trader(beat=clock[0], data_ok_at=clock[0] - 400, data_error="Upstox refused the token (expired or revoked): make a new one")
        note = Notifier()
        w = PaperRuns(_manager({"a1": tr}), store.Cache(), note, clock_fn=lambda: clock[0])
        w._booted = O - 3600
        await w.tick()
        token = list(note.sent)
        tr.data_ok_at, tr.data_error = clock[0], None
        tr.last_error = "TimeoutError: database"
        for _ in range(14):  # the loop stops stepping
            clock[0] += 20
            tr.data_ok_at = clock[0]
            await w.tick()
        return token, note.sent

    token, sent = run(go())
    assert len(token) == 1 and "refused the market-data token" in token[0][0]
    assert any("has not finished a step" in t for t, _, _ in sent) and any("accepts the market-data token again" in t for t, _, _ in sent)


def test_a_backend_restart_in_the_session_is_said_with_the_minutes_not_watched():
    async def go():
        cache = store.Cache()
        rec = {"day": DAY.isoformat(), "open": O, "close": C, "m": "o" * 60 + "-" * 315, "why": {}, "blind": {}, "starts": [], "symbols": [], "final": False}
        await cache.put(f"health:a1:{DAY.isoformat()}", rec)
        clock = [O + 75 * 60.0]
        tr = _fake_trader(beat=clock[0], data_ok_at=clock[0])
        note = Notifier()
        w = PaperRuns(_manager({"a1": tr}), cache, note, clock_fn=lambda: clock[0])  # booted at 10:30
        await w.tick()
        await w.tick()
        return note.sent, await w.record("a1", DAY)

    sent, rec = run(go())
    assert len(sent) == 1 and "restarted during the session (10:30)" in sent[0][0] and "10:15–10:30" in sent[0][1]
    assert rec["starts"] == ["10:30"]


def test_a_finished_session_gets_its_summary():
    rec = {"open": O, "m": "o" * 10 + "d" * 5 + "o" * 5 + "-" * 3 + "s" * 2, "why": {"10": "ConnectError", "23": "stuck"}, "blind": {"11": 2}}
    s = summarize(rec)
    assert (s["minutes"], s["ok"], s["data_gap"], s["not_watched"], s["stuck"], s["blind_minutes"]) == (25, 15, 5, 3, 2, 1)
    assert s["uptime_pct"] == 60.0
    assert spans_of(rec) == [
        {"kind": "data", "from": "09:25", "to": "09:30", "minutes": 5, "why": "ConnectError", "positions_without_price": 2},
        {"kind": "down", "from": "09:35", "to": "09:38", "minutes": 3, "why": None, "positions_without_price": 0},
        {"kind": "stuck", "from": "09:38", "to": "09:40", "minutes": 2, "why": "stuck", "positions_without_price": 0}]
    assert summarize(rec, upto=10)["uptime_pct"] == 100.0
    assert mark("o-", 1, "d") == "od" and mark("sd", 0, "o") == "sd" and mark("o", 5, "s") == "o"


# --- runs and the scorecard --------------------------------------------------------------------------------------------


def test_a_run_counts_the_sessions_that_open_after_it_starts():
    hol = {date(2026, 12, 25)}
    assert first_session(datetime(2026, 12, 16, 8, 0, tzinfo=IST).timestamp()) == date(2026, 12, 16)
    assert first_session(datetime(2026, 12, 16, 17, 45, tzinfo=IST).timestamp()) == date(2026, 12, 17)
    assert first_session(datetime(2026, 12, 18, 16, 0, tzinfo=IST).timestamp()) == date(2026, 12, 21)  # Friday evening: Monday
    assert first_session(datetime(2026, 12, 24, 16, 0, tzinfo=IST).timestamp(), hol) == date(2026, 12, 28)
    assert len(sessions_between(date(2026, 12, 21), date(2026, 12, 31), hol)) == 8


def test_the_verdict_keeps_to_the_runs_own_pass_marks():
    run_ = {"sessions": 20, "min_trades": 100, "min_uptime_pct": 95, "max_drawdown_pct": 5}
    done = [{"day": f"d{i}", "state": "done", "watched": True} for i in range(20)]
    edge = {"trades": 120, "avg_r": 0.2, "ci90": [0.05, 0.35]}
    flat_ = {"trades": 120, "avg_r": 0.02, "ci90": [-0.1, 0.14]}
    lose = {"trades": 120, "avg_r": -0.3, "ci90": [-0.45, -0.15]}
    ok_dd = {"pct": 2.0}
    assert verdict_of(run_, done[:5], {"trades": 12, "avg_r": 0.5, "ci90": [0, 1]}, ok_dd, 12)[0] == "too_early"
    assert verdict_of(run_, done[:10], edge, ok_dd, 120)[0] == "edge"
    assert verdict_of(run_, done, edge, ok_dd, 120)[0] == "pass"
    assert verdict_of(run_, done, flat_, ok_dd, 120)[0] == "fail"
    assert verdict_of(run_, done, lose, ok_dd, 120)[0] == "fail"
    assert verdict_of(run_, done, edge, {"pct": 6.5}, 120)[0] == "fail"  # past its own drawdown limit
    blind = done[:19] + [{"day": "d19", "state": "done", "watched": False}]
    v, why = verdict_of(run_, blind, edge, ok_dd, 120)
    assert v == "fail" and "1 of 20 sessions" in why
    assert verdict_of(run_, done, edge, ok_dd, 60)[0] == "inconclusive"
    assert drawdown([100, -50, -80, 40, -200, 500], 10_000) == {"rupees": 290.0, "pct": 2.9}
    assert trades_needed([1.0, -1.0] * 10) == 285 and trades_needed([0.5]) == 271


def _trade(i: int, day: date, r: float, track: dict = None, mode: str = "live") -> db.TradingTrade:
    t = datetime(day.year, day.month, day.day, 10, 0, tzinfo=IST) + timedelta(minutes=i)
    return db.TradingTrade(agent_id="a1", mode=mode, idem_key=f"k{i}{mode}", status="closed", strategy_id="s1", strategy_name="Breakout", timeframe="5m",
                           symbol=f"S{i % 3}", underlying=f"S{i % 3}", instrument="equity", trade_key="K", watch_key="K", side="long", qty=1, entry_price=100,
                           watch_entry=100, stop=99, target=102, cur_stop=99, margin=100, risk_rupees=100, entry_time=t, exit_time=t + timedelta(minutes=20),
                           exit_price=100 + r, exit_reason="stop" if r < 0 else "target", gross=r * 100, charges=10, net=r * 100 - 10, r=r, track=track or {},
                           decision={"regime": "bullish" if i % 2 else "sideways"})


def test_the_scorecard_keeps_gap_trades_and_pending_prices_apart():
    async def go():
        cache = store.Cache()
        clock = [datetime(DAY.year, DAY.month, DAY.day, 8, 0, tzinfo=IST).timestamp()]
        w = PaperRuns(_manager({}), cache, None, clock_fn=lambda: clock[0])
        r = await w.start_run("a1", RunSettings(sessions=5, min_trades=20))
        with pytest.raises(RunError):
            await w.start_run("a1", RunSettings())
        async with db.sessions()() as s:
            for i in range(6):
                s.add(_trade(i, DAY, 1.0 if i % 2 else -0.5))
            s.add(_trade(10, DAY, -1.0, {"gaps": [{"from": O, "to": O + 600, "minutes": 10}]}))
            s.add(_trade(11, DAY, -1.0, {"price_pending": {"since": O, "until": O + 60}}))
            s.add(_trade(12, DAY - timedelta(days=1), 3.0))  # before the run
            s.add(_trade(13, DAY, 5.0, mode="replay:x"))  # a replay's
            await s.commit()
        await cache.put(f"health:a1:{DAY.isoformat()}", {"day": DAY.isoformat(), "open": O, "close": C, "m": "o" * 360 + "d" * 15, "why": {},
                                                         "blind": {}, "starts": [], "symbols": ["S1"], "final": True})
        clock[0] = C + 3600
        return r, await w.scorecard("a1")

    r, sc = run(go())
    assert r["first_day"] == DAY.isoformat() and r["fingerprint"]["digest"]
    s0 = sc["sessions"][0]
    assert s0["state"] == "done" and s0["health"]["uptime_pct"] == 96.0 and s0["watched"] is True and s0["trades"] == 8
    res = sc["results"]
    assert res["clean"]["trades"] == 6 and res["with_gaps"] == 1 and res["price_pending"] == 1
    assert res["all_priced"]["trades"] == 7 and res["net"] == pytest.approx(3 * 90 + 3 * -60 + -110)
    assert sc["progress"] == {"sessions_done": 1, "sessions": 5, "trades": 8, "min_trades": 20, "watched_sessions": 1, "uptime_pct": 96.0}
    assert sc["verdict"] == "too_early" and {x["regime"] for x in sc["by_regime"]} == {"bullish", "sideways"}


def test_a_change_of_rules_during_a_run_is_listed_with_its_day():
    a = {"settings_digest": "x", "strategies": {"s1": {"version": 1, "status": "active"}}, "models": {"direction": "aa"}}
    b = {"settings_digest": "y", "strategies": {"s1": {"version": 2, "status": "active"}, "s2": {"version": 1, "status": "active"}}, "models": {}}
    assert PaperRuns.diff(a, b) == ["the trader's settings", "s1 rules v1 → v2", "s2 added", "model direction: no longer used"]


def test_each_session_is_replayed_outside_the_busy_hours_and_matched_with_live():
    async def go():
        cache = store.Cache()
        started = []

        async def replay(aid, params):
            rec = {"id": "r1", "agent_id": aid, "day": params.day.isoformat(), "status": "running"}
            started.append((params.day, list(params.symbols), params.index))
            m.replays["r1"] = rec
            return rec

        m = _manager({}, replay)
        clock = [datetime(DAY.year, DAY.month, DAY.day, 8, 0, tzinfo=IST).timestamp()]
        w = PaperRuns(m, cache, None, clock_fn=lambda: clock[0])
        await w.start_run("a1", RunSettings(sessions=5))
        async with db.sessions()() as s:
            s.add(_trade(1, DAY, 1.0))
            await s.commit()
        await cache.put(f"health:a1:{DAY.isoformat()}", {"day": DAY.isoformat(), "open": O, "close": C, "m": "o" * 375, "why": {}, "blind": {},
                                                         "starts": [], "symbols": ["S2", "S9"], "final": True})
        nxt = DAY + timedelta(days=3)  # Monday
        clock[0] = datetime(nxt.year, nxt.month, nxt.day, 11, 0, tzinfo=IST).timestamp()
        await w._replay_checks(clock[0])  # in the busy hours: not now
        busy = list(started)
        clock[0] = datetime(nxt.year, nxt.month, nxt.day, 17, 0, tzinfo=IST).timestamp()
        await w._replay_checks(clock[0])
        m.replays["r1"]["status"] = "done"
        await w._replay_checks(clock[0])
        return busy, started, (await w.current("a1"))["checks"]

    busy, started, checks = run(go())
    assert busy == [] and started == [(DAY, ["S1", "S2", "S9"], False)]
    c = checks[DAY.isoformat()]
    assert c["status"] == "done" and c["verdict"] == "differs" and c["summary"]["live_trades"] == 1 and c["summary"]["replay_trades"] == 0


# --- the API -----------------------------------------------------------------------------------------------------------


def test_the_run_api(client: TestClient):
    aid = client.post("/v1/trading/agents", json={"name": "Paper"}, headers=KEY).json()["id"]
    r = client.get(f"/v1/trading/agents/{aid}/run", headers=KEY)
    assert r.status_code == 200 and r.json()["run"] is None
    r = client.post(f"/v1/trading/agents/{aid}/run", json={"sessions": 10, "min_trades": 50}, headers=KEY)
    assert r.status_code == 201 and r.json()["run"]["status"] == "running" and r.json()["progress"]["sessions"] == 10
    assert client.post(f"/v1/trading/agents/{aid}/run", json={}, headers=KEY).status_code == 409
    assert client.post(f"/v1/trading/agents/{aid}/run", json={"sessions": 2}, headers=KEY).status_code == 422
    assert client.get(f"/v1/trading/agents/{aid}/health", headers=KEY).json() == {"health": None}
    r = client.post(f"/v1/trading/agents/{aid}/run/end", headers=KEY)
    assert r.status_code == 200 and r.json()["run"]["status"] == "ended"
    assert client.post(f"/v1/trading/agents/{aid}/run/end", headers=KEY).status_code == 404
    assert client.get("/v1/trading/agents/nope/run", headers=KEY).status_code == 404
    assert "paper_run_watch" in client.get("/health").json()
