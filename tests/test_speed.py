"""Phase 3 of the 16 Dec review: faster scanning, indicators and models. Bars finished the moment their last minute is
in (the feed's 1-minute candles), scans right after a minute ends, the feed's minutes used and checked against REST, the
direction models trained once a day and then only scored, the scan waiting briefly for this bar's model answer, the two
slowest indicators in numpy (same values as the pandas versions they replace), the dynamic shortlist and the speed
figures."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import pytest

from app.intraday import stand_in_dates
from app.market.feed import UpstoxFeed, decode_feed
from app.ml_server import MlServer
from app.trading import engine as engine_mod
from app.trading import scanner, store
from app.trading.engine import FEED_WAIT, REST_WAIT, SCORE_BARS, TraderConfig
from app.trading.indicators import REGISTRY, Frame
from app.trading.universe import Member
from app.trading.views import FEED_VERIFY_SECONDS, LiveView, resample

from .conftest import run
from .test_feed import FakeConnect, FakeSocket, _field, _until, ltpc
from .test_live_feed import BOOK, message
from .test_paper_fixes import _trader
from .test_trading import DAY, STOCK, _open
from .test_upstox import market as upstox_market


def full_with_minute(price: float, ltt_ms: int, minute: tuple, day=(1000.0, 1012.0, 990.0, 1005.0, 50_000)) -> bytes:
    """A full-mode Feed whose candles carry the day and the last finished minute ("I1", with its start in ms)."""
    t, o, h, lo, c, v = minute
    level = b"".join(_field(1, _field(1, int(bq)) + _field(2, float(bp)) + _field(3, int(aq)) + _field(4, float(ap))) for (bp, bq), (ap, aq) in zip(*BOOK))
    candles = _field(1, _field(1, "1d") + _field(2, day[0]) + _field(3, day[1]) + _field(4, day[2]) + _field(5, day[3]) + _field(6, day[4])) \
        + _field(1, _field(1, "I1") + _field(2, o) + _field(3, h) + _field(4, lo) + _field(5, c) + _field(6, v) + _field(7, int(t) * 1000))
    mff = _field(1, ltpc(price, ltt_ms, 995.0)) + _field(2, level) + _field(4, candles) + _field(5, 1001.5) + _field(6, 123_456)
    return _field(2, _field(1, mff))


def _minute_bar(t: int, base: float = 1000.0) -> list:
    return [t, base, base + 2, base - 1, base + 1, 500.0]


# --- bars finished as soon as their last minute is in -----------------------------------------------------------------------


def test_a_bar_counts_as_finished_once_its_last_minute_is_in_the_data():
    o = _open(DAY)
    bars = [_minute_bar(o + i * 60) for i in range(10)]  # 09:15 .. 09:24
    now = o + 10 * 60 + 1  # one second after 09:25
    with_lag = resample(bars, 5, now, lag=45)
    verified = resample(bars, 5, now, lag=45, done=bars[-1][0])
    assert [int(b[0]) for b in with_lag] == [o]  # the 09:20 bar waits 45 s for its last minute
    assert [int(b[0]) for b in verified] == [o, o + 300]  # its last minute (09:24) is in: finished now
    short = bars[:9]  # 09:24 not in yet (REST is 20-25 s late): not finished until the lag
    assert [int(b[0]) for b in resample(short, 5, now, lag=45, done=short[-1][0])] == [o]
    assert [int(b[0]) for b in resample(short, 5, o + 10 * 60 + 46, lag=45, done=short[-1][0])] == [o, o + 300]  # a minute without trades


# --- the feed's 1-minute candles ---------------------------------------------------------------------------------------------


def test_a_full_mode_message_carries_the_last_finished_minute():
    t = _open(DAY) + 3600
    _, feeds = decode_feed(message({"A": full_with_minute(1001.0, (t + 61) * 1000, (t, 1000.0, 1003.0, 999.5, 1001.5, 4200))}))
    assert feeds["A"]["minute"] == [t, 1000.0, 1003.0, 999.5, 1001.5, 4200.0]
    assert feeds["A"]["day"] == {"open": 1000.0, "high": 1012.0, "low": 990.0, "close": 1005.0, "vol": 50_000}


class BreakingSocket(FakeSocket):
    async def recv(self) -> bytes:
        got = await self.inbox.get()
        if isinstance(got, Exception):
            raise got
        return got


def test_the_feed_keeps_each_traders_minutes_from_its_first_message_and_starts_again_after_a_reconnect():
    async def go():
        m, _ = upstox_market()
        ws = BreakingSocket()
        feed = UpstoxFeed(m, connect=FakeConnect(ws))
        w = feed.trade_watch()
        await feed.trade_keys(w, {"A", "B"}, set())
        await _until(lambda: ws.sent)
        t = _open(DAY) + 3600
        for i in range(3):
            ws.inbox.put_nowait(message({"A": full_with_minute(1001.0, (t + i * 60 + 61) * 1000, _minute_bar(t + i * 60))}))
        await _until(lambda: len(feed.minutes.get("A", {})) == 3)
        first, mins = feed.trade_minutes("A")
        view = LiveView(None, None, store.Cache(), feed)
        ready = (view.minutes_ready(["A", "B"], t + 120), view.minutes_ready(["A"], t + 180))  # B never sent one: not waited for
        await feed.trade_keys(w, {"A"}, set())  # B dropped
        ws.inbox.put_nowait(ConnectionError("dropped"))
        await _until(lambda: not feed.connected)
        after = (dict(feed.minutes), dict(feed.first_minute), feed.trade_minutes("A"))
        await feed.close()
        return first, sorted(mins), ready, after

    first, mins, ready, after = run(go())
    t = _open(DAY) + 3600
    assert first == t and mins == [t, t + 60, t + 120]
    assert ready == (True, False)
    assert after == ({}, {}, None)  # a new connection's minutes start again: a gap is never filled from the feed


class BarsMarket:
    def __init__(self, bars) -> None:
        self.bars, self.asked = bars, 0

    async def key_bars(self, key, interval, days, name=""):
        self.asked += 1
        return [list(b) for b in self.bars]


def test_the_newest_bars_come_from_the_feed_and_rest_is_asked_only_to_cover_and_to_check():
    async def go():
        o = _open(DAY)
        rest = [_minute_bar(o + i * 60) for i in range(59)]  # REST: up to 10:13
        mkt = BarsMarket(rest)
        feed = UpstoxFeed(market=None)
        feed.connected = True
        view = LiveView(mkt, None, store.Cache(), feed)
        feed.first_minute["K"] = o + 57 * 60  # the feed's first minute: 10:12
        feed.minutes["K"] = {o + i * 60: _minute_bar(o + i * 60) for i in range(57, 61)}
        feed.minutes["K"][o + 58 * 60] = _minute_bar(o + 58 * 60, 1000.5)  # differs from REST's 10:13
        first = await view.bars("K")
        feed.minutes["K"][o + 61 * 60] = _minute_bar(o + 61 * 60)  # 10:16 finished
        second = await view.bars("K")
        asked_after_two = mkt.asked
        day, _, cached = view._rest_bars["K"]
        view._rest_bars["K"] = (day, time.time() - FEED_VERIFY_SECONDS - 1, cached)  # time to check again
        await view.bars("K")
        feed.first_minute["K"] = o + 80 * 60  # a run that starts long after REST's newest: REST covers the gap
        await view.bars("K")
        await view.bars("K")
        return first, second, asked_after_two, mkt.asked, view.bar_stats

    first, second, asked_after_two, asked, stats = run(go())
    o = _open(DAY)
    assert [int(b[0]) for b in first[-3:]] == [o + 58 * 60, o + 59 * 60, o + 60 * 60] and first[-3][4] == 1001.0  # REST's minute, then the feed's
    assert int(second[-1][0]) == o + 61 * 60 and asked_after_two == 1  # the feed covers after REST's newest: not asked again
    assert asked == 4  # again after FEED_VERIFY_SECONDS, and on every look while the feed does not cover the gap
    assert stats["from_feed"] == 1 and stats["over_rest"] == 4
    assert stats["minutes_checked"] == 2 and stats["minutes_differed"] == 1  # 10:12 the same, 10:13 not


def test_a_minute_rest_has_and_the_feed_never_sent_is_counted():
    async def go():
        o = _open(DAY)
        mkt = BarsMarket([_minute_bar(o + i * 60) for i in range(61)])
        feed = UpstoxFeed(market=None)
        feed.connected = True
        view = LiveView(mkt, None, store.Cache(), feed)
        feed.first_minute["K"] = o + 57 * 60
        feed.minutes["K"] = {o + i * 60: _minute_bar(o + i * 60) for i in (57, 58, 60)}  # 10:14 missing
        await view.bars("K")
        return view.bar_stats

    stats = run(go())
    assert stats["feed_missed"] == 1 and stats["minutes_differed"] == 0 and stats["minutes_checked"] == 3


# --- scans right after a minute ends -------------------------------------------------------------------------------------------


def _live(tr, feed: bool = True, ready: bool = True):
    tr.replay = False
    state = {"ready": ready}
    tr.view.feed_live = lambda: feed
    tr.view.minutes_ready = lambda keys, minute: state["ready"]
    tr._session[DAY] = (_open(DAY), _open(DAY) + 375 * 60)
    return state


def test_a_live_scan_starts_right_after_a_minute_ends_once_its_bars_are_in():
    tr = _trader()
    state = _live(tr, ready=False)
    b = _open(DAY) + 3600
    tr._next_minute = b
    assert not tr._scan_due(b - 1)  # the minute has not ended
    assert not tr._scan_due(b + FEED_WAIT[0] - 0.1)
    assert not tr._scan_due(b + 2)  # its bars are not all in yet
    state["ready"] = True
    assert tr._scan_due(b + 2)
    state["ready"] = False
    assert tr._scan_due(b + FEED_WAIT[1])  # at most FEED_WAIT[1] after the end
    tr.view.feed_live = lambda: False
    assert not tr._scan_due(b + REST_WAIT - 1) and tr._scan_due(b + REST_WAIT)  # without the feed: REST is 20-25 s late


def test_the_loop_wakes_for_the_next_scan():
    tr = _trader()
    _live(tr)
    o = _open(DAY)
    b = o + 3600
    tr._next_minute = b + 60
    assert tr.next_wake(b + 10) == pytest.approx(60 + FEED_WAIT[0] - 10)
    tr._next_minute = b
    assert tr.next_wake(b + 0.2) == pytest.approx(FEED_WAIT[0] - 0.2)
    assert tr.next_wake(b + 1) == 0.25  # waiting for its bars: looks again shortly
    assert tr.next_wake(o - 100) == pytest.approx(100 + FEED_WAIT[0])
    assert tr.next_wake(o + 375 * 60 + 1) is None


def test_scan_every_two_minutes_waits_for_every_other_minute():
    async def go():
        tr = _trader(scan_seconds=120)
        _live(tr)
        b = _open(DAY) + 3600
        scans = []

        async def scan(now, open_ts, close_ts):
            scans.append(now)

        tr.scan = scan
        tr.view.advance(b - 120)
        await tr._roll_day(DAY)
        for t in (b + 1, b + 30, b + 61, b + 121, b + 181):
            tr.view.now = lambda t=t: t
            await tr.step()
        return scans

    assert run(go()) == [_open(DAY) + 3601, _open(DAY) + 3721]


# --- the direction models: trained once a day, then scored ---------------------------------------------------------------------


def test_the_direction_models_train_once_a_day_then_only_score_each_new_bar():
    async def go():
        tr = _trader(use_models=True)
        ml = tr.services.ml
        now = _open(DAY) + 120 * 60
        out, lts, kept_n = [], [], None
        for step, change in enumerate((None, "score", "restart", "score", "new day")):
            tr.view.advance(now + step * 60)
            tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
            lt = int(tr._bars[STOCK.key][-1][0])
            if change == "score":
                ml.scored_prob = 0.31
            elif change == "restart":
                ml.kept.clear()  # the ML server restarted: its kept models are gone
            elif change == "new day":
                tr._kept[(STOCK.key, 1)]["day"] = "2026-12-10"
            await tr._run_models(STOCK.key, "AAA", 1, "1m", lt, False)
            out.append(dict(tr._models[(STOCK.key, 1)]))
            lts.append(lt)
            if step == 0:
                kept_n = tr._kept[(STOCK.key, 1)]["n"]
        return ml, out, lts, kept_n

    ml, out, lts, kept_n = run(go())
    assert [o["how"] for o in out] == ["trained", "scored", "trained", "scored", "trained"]
    assert ml.direction_calls == 3
    assert out[1]["calls"] == {"lightgbm": 0.31, "xgboost": 0.31} and out[1]["edge"] == out[0]["edge"]  # the morning's check still stands
    mid, sent, last_date = ml.score_calls[0]
    assert sent == SCORE_BARS
    assert last_date == stand_in_dates(kept_n + (lts[1] - lts[0]) // 60)[-1]  # the stand-in dates go on from the training's
    assert len(ml.score_calls) == 3  # the one after the restart failed (404) and trained again


def test_an_older_ml_server_that_keeps_nothing_trains_on_every_bar_as_before():
    async def go():
        tr = _trader(use_models=True)
        tr.services.ml.keeps = False
        now = _open(DAY) + 120 * 60
        hows = []
        for step in range(3):
            tr.view.advance(now + step * 60)
            tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
            await tr._run_models(STOCK.key, "AAA", 1, "1m", int(tr._bars[STOCK.key][-1][0]), False)
            hows.append(tr._models[(STOCK.key, 1)]["how"])
        return tr.services.ml, hows

    ml, hows = run(go())
    assert hows == ["trained"] * 3 and ml.direction_calls == 3 and ml.score_calls == []


def test_the_scan_waits_a_moment_for_this_bars_model_answer(monkeypatch):
    monkeypatch.setattr(engine_mod, "MODEL_WAIT", 0.3)

    async def go():
        tr = _trader(use_models=True)
        sd = SimpleNamespace(minutes=5, models="confirm", live_only=False)

        async def answer(after: float):
            await asyncio.sleep(after)

        tr._inflight[("K", 5)] = asyncio.create_task(answer(0.05))
        t0 = time.monotonic()
        waited = await tr._await_models([(None, sd, "K")])
        quick = time.monotonic() - t0
        tr._inflight[("K", 5)] = slow = asyncio.create_task(answer(5))
        t0 = time.monotonic()
        await tr._await_models([(None, sd, "K")])
        capped = time.monotonic() - t0
        none = await tr._await_models([(None, sd, "other")])
        slow.cancel()
        return waited, quick, capped, none

    waited, quick, capped, none = run(go())
    assert waited is True and quick < 0.2
    assert 0.25 < capped < 1.0  # never longer than MODEL_WAIT
    assert none is False


# --- faster indicators: the same values -----------------------------------------------------------------------------------------


def _frame(seed: int, days: int = 12, minutes: int = 5, gaps: bool = True) -> Frame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(days):
        start = _open(DAY) - (days - d) * 86400
        p = 1000.0
        for i in range(375 // minutes):
            if gaps and rng.random() < 0.08:
                continue  # a bar without trades
            o = p
            p *= np.exp(rng.normal(0, 0.002))
            rows.append([start + i * minutes * 60, o, max(o, p) * 1.001, min(o, p) * 0.999, p, float(rng.integers(100, 9000))])
    return Frame(np.asarray(rows), minutes, "T")


def _old_rvol_tod(f: Frame, days: int) -> np.ndarray:
    df = pd.DataFrame({"m": f.minute, "v": f.volume})
    prior = df.groupby("m")["v"].transform(lambda s: s.shift(1).rolling(days, min_periods=max(2, days // 3)).mean()).values
    return f.volume / prior


def _old_prev_day(f: Frame) -> dict:
    df = pd.DataFrame({"d": f.day, "o": f.open, "h": f.high, "l": f.low, "c": f.close})
    daily = df.groupby("d").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    m = daily.shift(1).reindex(f.day)
    return {"open": m["o"].values, "high": m["h"].values, "low": m["l"].values, "close": m["c"].values}


@pytest.mark.parametrize("seed,days,minutes", [(1, 10, 5), (2, 3, 1), (3, 20, 15), (4, 7, 3)])
def test_the_faster_time_of_day_volume_and_previous_day_give_the_same_values(seed, days, minutes):
    f = _frame(seed, minutes=minutes)
    new = REGISTRY["rvol_tod"].fn(f, days)["value"]
    assert np.allclose(new, _old_rvol_tod(f, days), rtol=1e-9, equal_nan=True)
    assert np.isnan(new).sum() == np.isnan(_old_rvol_tod(f, days)).sum()
    got, want = REGISTRY["prev_day"].fn(f), _old_prev_day(f)
    for k in ("open", "high", "low", "close"):
        assert np.array_equal(got[k], want[k], equal_nan=True)


def test_the_trader_turns_an_instruments_bars_into_an_array_once_per_fetch():
    tr = _trader()
    rows = [_minute_bar(_open(DAY) + i * 60) for i in range(30)]
    tr._bars["K"] = rows
    a = tr._array("K")
    assert tr._array("K") is a and a.shape == (30, 6)
    tr._bars["K"] = rows + [_minute_bar(_open(DAY) + 30 * 60)]  # the next fetch
    assert tr._array("K") is not a and tr._array("K").shape == (31, 6)


# --- the dynamic shortlist -------------------------------------------------------------------------------------------------------


def test_strong_members_join_the_shortlist_past_its_size_up_to_the_most(monkeypatch):
    scores = {"A": 90, "B": 85, "C": 74, "D": 71, "E": 69, "F": 72}

    def score(m, q, stats, minutes_open, now, cfg, nifty):
        return {"symbol": m.symbol, "industry": "X", "key": m.key, "score": scores[m.symbol], "bias": "long", "reject": None, "change_pct": 0.5}

    monkeypatch.setattr(scanner, "score", score)
    members = [Member(s, s, "X", f"INE{s}") for s in scores]
    cfg = SimpleNamespace(shortlist=2, shortlist_max=4, strong_score=70)
    assert scanner.scan(members, {}, {}, 60, 0, cfg, None)["shortlist"] == ["A", "B", "C", "F"]  # D scores 71 but the most is 4
    cfg.shortlist_max = 2
    assert scanner.scan(members, {}, {}, 60, 0, cfg, None)["shortlist"] == ["A", "B"]
    assert TraderConfig(shortlist=20, shortlist_max=10).shortlist_max == 20  # never fewer than the fixed shortlist


# --- the ML client and the speed figures ----------------------------------------------------------------------------------------


def test_the_ml_client_asks_to_keep_the_models_and_scores_with_them():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content)))
        if request.url.path.endswith("/score"):
            return httpx.Response(404, json={"detail": "that direction model is not kept here (the server restarted?): train it again"})
        return httpx.Response(200, json={"model_id": "abc123abc123abcd", "models": []})

    async def go():
        ml = MlServer("http://ml", "t", transport=httpx.MockTransport(handler))
        got = await ml.direction({"close": [1]}, 3, keep=True)
        try:
            await ml.direction_score(got["model_id"], {"close": [1]})
        except Exception as exc:  # noqa: BLE001
            return got, exc

    got, exc = run(go())
    assert seen[0] == ("/v1/finance/direction", {"candles": {"close": [1]}, "ahead": 3, "keep": True})
    assert seen[1] == ("/v1/finance/direction/score", {"model_id": "abc123abc123abcd", "candles": {"close": [1]}})
    assert getattr(exc, "status", None) == 404


def test_the_speed_figures():
    tr = _trader()
    tr._speed.append({"at": 1.0, "late_s": 0.8, "quotes_ms": 180.0, "bars_ms": 40.0, "rules_ms": 600.0, "decide_ms": 20.0, "total_ms": 850.0})
    tr._speed.append({"at": 2.0, "late_s": 1.2, "quotes_ms": 220.0, "bars_ms": 60.0, "rules_ms": 400.0, "models_wait_ms": 90.0, "decide_ms": 30.0, "total_ms": 820.0})
    tr._model_runs.extend([("trained", 2100), ("scored", 40), ("scored", 60)])
    now = _open(DAY) + 3600
    tr.view.advance(now)
    tr.decisions.appendleft({"at": now, "signal_delay_s": 1.5, "latency_ms": 12.0})
    tr.decisions.appendleft({"at": now, "signal_delay_s": 2.5, "latency_ms": 18.0})
    sp = tr.speed()
    assert sp["scans"] == 2 and sp["scan"]["late_s"] == 1.0 and sp["scan"]["total_ms"] == 835.0 and sp["scan"]["models_wait_ms"] == 90.0
    assert sp["signal_delay_s"]["median"] == 2.0 and sp["signal_delay_s"]["n"] == 2 and 2.3 <= sp["signal_delay_s"]["p95"] <= 2.5
    assert sp["models"] == {"scored": 2, "trained": 1, "scored_ms": 50.0, "trained_ms": 2100.0}
