"""Trade intelligence (app/tradeintel; the owner's specification of 24 Dec 2026): the market recorded every minute
(NIFTY futures, spot, VIX, the NIFTY 50's members and breadth, sectors, the option chain, indicators, the 13 engines,
news, global markets), the options trial's signals, rejected signals, trades, legs, events and premium marks, the
post-trade analysis and each day's metrics; point in time (nothing a decision could not have known), written in the
background (a failing database never touches the trading), the same records after a restart, a storage guard, the
API and exports, the research dataset and the suitability (INSUFFICIENT DATA until there is enough).

The market is the trial tests' fake one (tests/test_opt_trial.py) with quotes for the NIFTY 50's members and the sector
indices: a harness for the record keeping, never a test of any strategy's profitability."""

from __future__ import annotations

import asyncio
import csv
import io
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.tradeintel import analytics as A, records as R, snapshot as S
from app.tradeintel.recorder import Recorder, Settings
from app.tradeintel.store import RAW, MemoryStore, MongoStore
from app.trading import opt_trial as O

from .conftest import KEY, confirmed, run
from .test_opt_trial import DAY, F0, FakeFeed, LeaseCache, daily_rows, ep, history, session

SID = "opt-straddle-920-sl25"  # sells the ATM straddle at 09:20, out by 15:15
UID = "t0book"  # the test book's uid (pinned): a trade's id is sid:day:n:uid (opt_trial.trade_id)
ID = f"{SID}:{DAY.isoformat()}:1:{UID}"


class IntelFeed(FakeFeed):
    """FakeFeed with quotes for the NIFTY 50's members (member i up 3% - 0.12% * i) and the sector indices (sector j
    up 1.5% - 0.2% * j); refuse=True: Upstox refuses a read that holds an unverified sector key."""

    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.members = {m.key: i for i, m in enumerate(S.members())}
        self.sectors = {k: j for j, k in enumerate(S.SECTORS.values())}
        self.refuse = False
        self.unverified_reads = 0

    async def quotes(self, keys):
        bad = {S.SECTORS[n] for n in S.UNVERIFIED_SECTORS}
        if any(k in bad for k in keys):
            self.unverified_reads += 1
            if self.refuse:
                raise RuntimeError("UDAPI1004: invalid instrument key")
        out = await super().quotes([k for k in keys if k not in self.members and k not in self.sectors])
        for k in keys:
            if k in self.members:
                prev = 1000.0
                px = round(prev * (1 + (3.0 - 0.12 * self.members[k]) / 100), 2)
                out[k] = O.Quote(k, px, prev, prev * 1.001, px * 1.002, prev * 0.998, 1e5, px * 0.999, px - 0.05, px + 0.05, [], [], self.now - 1)
            elif k in self.sectors:
                prev = 20000.0
                px = round(prev * (1 + (1.5 - 0.2 * self.sectors[k]) / 100), 2)
                out[k] = O.Quote(k, px, prev, prev, max(px, prev), min(px, prev), 0.0, None, None, None, [], [], self.now - 1)
        return out


class FakeSentiment:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def sentiment(self, symbol=None):
        if self.fail:
            raise RuntimeError("the news could not be read")
        return {"label": "positive", "score": 0.21, "counts": {"last_1h": 4, "last_24h": 60, "labels_24h": {"positive": 30, "neutral": 20, "negative": 10}},
                "shock": {"active": False, "direction": "positive", "reason": "No unusual news"},
                "headlines": [{"title": "RBI keeps the repo rate unchanged", "source": "Wire", "published": "2026-12-23T08:00:00Z", "label": "neutral", "score": 0.1},
                              {"title": "IT stocks rally on US demand", "source": "Wire", "published": "2026-12-23T08:30:00Z", "label": "positive", "score": 0.7}]}


class FakeYahoo:
    """Global quotes as of the feed's moment; the Nikkei's carries a time after it (it must be refused)."""

    def __init__(self, feed) -> None:
        self.feed = feed

    async def _live_raw(self, symbols):
        out = {}
        for i, sym in enumerate(symbols):
            t = self.feed.now + (3600 if sym == "^N225" else -600)
            out[sym] = SimpleNamespace(price=100.0 + i, previous_close=100.0, time=datetime.fromtimestamp(t, timezone.utc), market_open=False)
        return out


def cfg(**kw) -> Settings:
    c = Settings()
    c.indicators_s = 1800.0  # the engines are slow-ish: twice an hour here (every 5 minutes on the server)
    c.spool_dir = None  # a test that spools gives its own folder
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def setup(store=None, cache=None, sentiment=None, settings=None, intel=True, depth=None, switch=True):
    feed = IntelFeed(history() + session(DAY, [F0] * 375), daily_rows())
    if depth is not None:
        feed.depth = depth
    cache = cache if cache is not None else LeaseCache()
    store = store if store is not None else MemoryStore()
    rec = Recorder(feed, store, cache, None, sentiment or FakeSentiment(), FakeYahoo(feed), settings or cfg()) if intel else None
    tr = O.OptionsTrial(feed, cache, intel=rec)
    if rec is not None:
        rec.trial = tr
    if switch:
        asyncio.run(tr.set_on(SID, True, now=feed.now))
        tr.books[SID]["uid"] = UID
        tr._dirty.add(SID)
        asyncio.run(tr.save())  # the trial reads its books again from the cache when it takes its lease
    return feed, tr, rec, store


def run_both(tr, rec, feed, frm, to, every=5.0) -> None:
    async def go():
        t = ep(DAY, *frm)
        end = ep(DAY, *to)
        while t <= end:
            feed.now = t
            for f in (tr.tick, rec.tick if rec is not None else None):
                if f is None:
                    continue
                try:
                    await f(t)
                except Exception as exc:  # noqa: BLE001 - as the loops: counted, the next look goes on
                    (tr if f == tr.tick else rec).status["errors"] += 1
                    (tr if f == tr.tick else rec).status["last_error"] = repr(exc)
            t += every
    asyncio.run(go())


def a_day(store=None, **kw):
    feed, tr, rec, store = setup(store=store, **kw)
    run_both(tr, rec, feed, (9, 4, 0), (9, 30, 0))
    run_both(tr, rec, feed, (9, 30, 5), (15, 25, 0), every=30)
    run_both(tr, rec, feed, (15, 31, 0), (15, 33, 0), every=30)
    return feed, tr, rec, store


@pytest.fixture(scope="module")
def day():
    return a_day(settings=cfg(indicators_s=900.0))


# --- a day's records ----------------------------------------------------------------------------------------------------


def test_the_market_is_recorded_every_minute_with_its_parts(day):
    feed, tr, rec, st = day
    snaps = st.d["market_snapshots"]
    per = sorted((m for m in snaps.values() if m["kind"] == "periodic"), key=lambda m: m["at"])
    assert 360 <= len(per) <= 376 and per[0]["time"].startswith("09:15")
    assert len({m["time"][:5] for m in per}) == len(per)  # one a minute
    pre = [m for m in snaps.values() if m["kind"] == "pre_open"]
    assert len(pre) == 1 and "09:05" <= pre[0]["time"] < "09:15"
    m = next(x for x in per if x["time"].startswith("10:00"))
    n = m["nifty"]
    assert n["future"]["ltp"] == pytest.approx(F0) and n["future"]["contract"] and n["spot"]["ltp"] and n["vix"]["ltp"] == 13.0
    assert n["vix"]["change_pct"] == pytest.approx(4.0) and n["levels"]["pdh"] and n["levels"]["or15_high"] is not None
    br = m["breadth"]
    names = [x.symbol for x in S.members()]
    assert br["priced"] == 50 and br["advancing"] == 25 and br["unchanged"] == 1 and br["declining"] == 24 and br["pct_up"] == 0.5
    assert br["top_gainers"] == names[:5] and br["top_losers"] == names[::-1][:5]
    assert m["sectors"]["strongest"] == list(S.SECTORS)[0] and m["sectors"]["weakest"] == list(S.SECTORS)[-1]
    assert m["options"]["expiry"] == "2026-12-29" and m["options"]["pcr_oi"] is not None and m["options"]["next_expiry"] == "2027-01-05"
    assert m["options"]["iv_rank"] is None  # no IV history in the test: never made up
    assert m["news"]["label"] == "positive" and m["sentiment"]["confidence"] == "not calibrated" and m["sentiment"]["breadth"] == 0.0
    assert "Nikkei 225" not in m["global"] and m["global"]["Dow Jones"] == pytest.approx(0.0)  # a quote timed after the moment is refused
    assert not [x for x in m["missing"] if "sector" in x]
    # the parts, at their own cadence, referenced by id
    refs = m["refs"]
    assert st.d["market_breadth_snapshots"][refs["breadth"]]["top_gainers"][0]["symbol"] == names[0]
    cons = S.rows_of(st.d["constituent_snapshots"][refs["constituents"]])
    assert len(cons) == 50 and cons[0]["symbol"] == names[0] and cons[0]["change_pct"] == pytest.approx(3.0) and cons[0]["weight_pct"] is None
    near = st.d["option_chain_history"][refs["chain_latest"]]
    assert near["kind"] == "near" and len(near["strikes"]) == 2 * S.NEAR_STRIKES + 1 and "rho not given" in near["source"]
    assert {"iv", "delta", "gamma", "theta", "vega", "oi", "bid", "ask"} <= set(near["ce"])
    kinds = {}
    for c in st.d["option_chain_history"].values():
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    assert kinds["near"] >= 360 and 70 <= kinds["full"] <= 80 and 20 <= kinds["next"] <= 30
    assert st.d["indicator_snapshots"][refs["indicators"]]["timeframes"]["5m"]["ema20"] is not None
    assert st.d["intelligence_snapshots"][refs["intelligence"]]["available"] is True
    assert len(st.d["market_regime_history"]) >= 360
    heads = [d for d in st.d["news_sentiment_history"].values() if d["kind"] == "headline"]
    assert sorted(h["title"] for h in heads) == ["IT stocks rally on US demand", "RBI keeps the repo rate unchanged"]  # each once
    assert 24 <= len(st.d["global_market_history"]) <= 26  # every 15 minutes


def test_a_trade_is_recorded_with_its_signal_legs_events_marks_exit_and_analysis(day):
    feed, tr, rec, st = day
    t = st.d["strategy_trade_history"][ID]
    bt = tr.books[SID]["trades"][0]
    assert t["open"] is False and t["net"] == bt["net"] and t["gross"] == bt["gross"] and t["charges"] == bt["charges"]
    assert t["result"] == R.result_of(bt["net"], bt["margin"]) and t["exit_kind"] == "time" and t["exit_time"].startswith("15:15")
    assert t["legs_n"] == 2 and sorted(t["structure"].split(" + ")) == sorted(f"SELL {l['type'].upper()} {l['strike']}" for l in bt["legs"])
    assert t["strategy_name"] == tr.strats[SID].name and t["verified"] == tr.strats[SID].verified and t["version_id"].startswith(f"{SID}:v")
    assert t["book_id"] == f"{SID}:{tr.books[SID]['started_day']}:{UID}" and t["engine_version"] == O.VERSION
    assert t["days_to_expiry"] == 6 and t["weekday"] == "Wednesday" and t["capital_used"] == bt["margin"]
    assert t["return_pct"] == pytest.approx(100 * bt["net"] / bt["margin"], abs=0.001)
    assert t["mfe_rs"] >= t["net"] >= t["mae_rs"] and t["marks"] > 300
    # point in time: the decision's snapshot was taken at or before the entry; the entry's own right after it
    dec = st.d["market_snapshots"][t["decision_snapshot_id"]]
    ent = st.d["market_snapshots"][t["entry_snapshot_id"]]
    assert dec["kind"] == "periodic" and t["entry_at"] - 60 <= dec["at"] <= t["entry_at"]
    assert ent["kind"] == "event" and t["entry_at"] <= ent["at"] <= t["entry_at"] + 10
    assert st.d["market_snapshots"][t["exit_snapshot_id"]]["at"] >= t["exit_at"]
    assert st.d["market_snapshots"][t["exit_decision_snapshot_id"]]["at"] <= t["exit_at"]
    sig = st.d["strategy_signals"][t["signal_id"]]
    assert sig["outcome"] == "traded" and sig["trade_id"] == ID and sig["at"] == t["signal_at"] and sig["subsequent"]["chg_5m_pct"] == 0.0
    legs = sorted((x for x in st.d["trade_legs"].values() if x["trade_id"] == ID), key=lambda x: x["leg"])
    assert sorted(x["option_type"] for x in legs) == ["CE", "PE"] and [x["leg"] for x in legs] == [0, 1]
    assert all(x["direction"] == "SELL" and x["moneyness"] == "ATM" and x["exit_premium"] is not None and x["entry_slippage_rs"] is not None for x in legs)
    kinds = [e["kind"] for e in sorted((e for e in st.d["trade_events"].values() if e["trade_id"] == ID), key=lambda e: e["at"])]
    assert kinds[0] == "entry" and kinds.count("leg_exit") == 2 and kinds[-1] == "exit"
    marks = sorted((x for x in st.d["option_quote_history"].values() if x["trade_id"] == ID), key=lambda x: x["at"])
    assert 340 <= len(marks) <= 360 and len({x["_id"] for x in marks}) == len(marks)
    assert all(len(x["legs"]) == 2 and len(x["legs"][0]["ltp"]) == len(x["t_offset_s"]) for x in marks)
    assert any(x["depth"] for x in marks) and marks[0]["legs"][0]["bid"][0] is not None
    ln = st.d["trade_learning_records"][ID]
    assert ln["result"] == t["result"] and ln["time_exit"] is True and ln["cost_impact_rs"] > 0 and "not proven causes" in ln["note"]
    assert ln["entry_quality"] is None and "not computed" in ln["quality_note"]
    assert tr.books[SID]["trades"][0] == bt and "market_entry" not in bt  # the trade's own record is the trial's, unchanged


def test_each_day_closes_with_its_metrics_close_snapshot_and_data_quality(day):
    feed, tr, rec, st = day
    dm = st.d["daily_strategy_metrics"][f"{DAY.isoformat()}:{SID}"]
    bt = tr.books[SID]["trades"][0]
    assert dm["trades"] == 1 and dm["net"] == bt["net"] and dm["signals"] == 1 and dm["rejected"] == 0
    assert st.d["market_snapshots"][dm["close_snapshot_id"]]["kind"] == "close"
    assert len(st.d["daily_strategy_metrics"]) == len(tr.books) == 1 and dm["on"] is True  # every strategy switched on, traded or not
    dq = [x for x in st.d["data_quality_events"].values() if x["kind"] == "day_summary"]
    assert len(dq) == 1 and "1 trades" in dq[0]["text"]
    assert len(st.d["strategy_versions"]) == len(tr.strats) and all(v["rules_hash"] for v in st.d["strategy_versions"].values())


def test_the_indicators_use_only_finished_bars_and_an_opening_range_waits_for_its_end(day):
    feed, tr, rec, st = day
    tf_min = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60}
    for d in st.d["indicator_snapshots"].values():
        for tf, v in d["timeframes"].items():
            if tf in tf_min:  # a bar counts once it has ended (the session's last one ends at 15:30)
                assert min(v["_at"] + tf_min[tf] * 60, ep(DAY, 15, 30)) <= d["at"] + 0.5, (tf, d["_id"])
            else:
                assert S.day_of(v["_at"]) < DAY.isoformat()  # the daily bars: before today
    at917 = next(m for m in st.d["market_snapshots"].values() if m["kind"] == "periodic" and m["time"].startswith("09:17"))
    assert at917["nifty"]["levels"]["or5_high"] is None and at917["nifty"]["levels"]["or15_high"] is None
    at921 = next(m for m in st.d["market_snapshots"].values() if m["kind"] == "periodic" and m["time"].startswith("09:21"))
    assert at921["nifty"]["levels"]["or5_high"] is not None and at921["nifty"]["levels"]["or15_high"] is None


# --- never in the trading's way ------------------------------------------------------------------------------------------


def test_a_failing_database_never_changes_or_stops_the_trading():
    feed, ref, _, _ = setup(intel=False)
    run_both(ref, None, feed, (9, 15, 5), (15, 25, 0), every=30)
    st = MemoryStore()
    st.fail = "*"
    feed2, tr, rec, _ = setup(store=st)
    run_both(tr, rec, feed2, (9, 15, 5), (15, 25, 0), every=30)
    a, b = ref.books[SID]["trades"], tr.books[SID]["trades"]
    assert len(a) == len(b) == 1 and a[0]["net"] == b[0]["net"] and a[0]["closed_at"] == b[0]["closed_at"]
    assert rec.status["errors"] > 0 and "refused" in rec.status["last_error"] and tr.status["errors"] == 0 and "intel" not in tr.status


def test_a_recorder_that_raises_never_stops_a_book():
    feed, tr, rec, st = setup()

    def boom(*a, **kw):
        raise RuntimeError("the recorder broke")

    rec.note_signal = rec.note_trade_open = rec.note_mark = rec.note_trade_close = boom
    run_both(tr, rec, feed, (9, 15, 5), (15, 25, 0), every=30)
    assert len(tr.books[SID]["trades"]) == 1 and tr.status["errors"] == 0 and "the recorder broke" in tr.status["intel"]


def test_a_restart_keeps_the_same_records_and_their_references():
    st, cache = MemoryStore(), LeaseCache()
    feed, tr, rec, _ = setup(store=st, cache=cache)
    run_both(tr, rec, feed, (9, 14, 0), (10, 0, 0))
    before = dict(st.d["strategy_trade_history"][ID])
    asyncio.run(rec.stop())  # a deploy: the recorder stops (its queue written, its lease released) ...
    rec2 = Recorder(feed, st, cache, tr, FakeSentiment(), FakeYahoo(feed), cfg())  # ... and a new one starts
    tr.intel = rec2
    run_both(tr, rec2, feed, (10, 0, 5), (15, 25, 0), every=30)
    run_both(tr, rec2, feed, (15, 31, 0), (15, 32, 0), every=30)
    t = st.d["strategy_trade_history"][ID]
    assert len(st.d["strategy_trade_history"]) == 1 and t["open"] is False
    for k in ("signal_id", "signal_at", "decision_snapshot_id", "entry_snapshot_id"):
        assert t[k] == before[k] and t[k] is not None
    assert t["mfe_rs"] >= before["mfe_rs"] and t["mae_rs"] <= before["mae_rs"]
    assert t["exit_decision_snapshot_id"] and ID in st.d["trade_learning_records"]
    marks = [x for x in st.d["option_quote_history"].values() if x["trade_id"] == ID]
    assert t["marks"] == sum(len(x["t_offset_s"]) for x in marks) > before["marks"]  # counted across the restart, none lost
    pts = [(x["at"] + o, p) for x in marks for o, p in zip(x["t_offset_s"], x["pnl"])] + [(t["exit_at"], t["net"])]
    assert any(abs(a - t["mfe_at"]) < 0.5 and p == t["mfe_rs"] for a, p in pts) and any(abs(a - t["mae_at"]) < 0.5 and p == t["mae_rs"] for a, p in pts)


def test_a_failed_write_keeps_the_order_and_an_unreachable_database_is_waited_out():
    st = MemoryStore()
    rec = Recorder(None, st, LeaseCache(), settings=cfg())
    d = DAY.isoformat()
    st.fail = "strategy_signals"
    rec._push("put", "strategy_signals", {"_id": "s1", "day": d, "attempts": 1})
    rec._push("put", "strategy_signals", {"_id": "s1", "day": d, "attempts": 2})
    asyncio.run(rec.flush(0.0))
    assert st.d["strategy_signals"] == {} and len(rec._q) == 2
    st.fail = None
    asyncio.run(rec.flush(0.0))
    assert st.d["strategy_signals"]["s1"]["attempts"] == 2 and not rec._q  # the later version last, as queued
    st.fail = "strategy_signals"  # a record the database refuses: 3 tries, then dropped (a data-quality row); the rest goes on
    rec._push("put", "strategy_signals", {"_id": "s2", "day": d})
    rec._push("put", "trade_events", {"_id": "e1", "day": d})
    for _ in range(3):
        asyncio.run(rec.flush(0.0))
    assert "s2" not in st.d["strategy_signals"] and "e1" in st.d["trade_events"] and rec.status["dropped"] == 1
    assert [x for x in st.d["data_quality_events"].values() if x["kind"] == "write_failed"]
    st.fail = None
    put = st.put

    async def down(name, doc):
        raise ConnectionError("the database could not be reached")

    st.put = down  # unreachable: waited out, never dropped
    rec._push("put", "strategy_signals", {"_id": "s3", "day": d})
    for _ in range(5):
        asyncio.run(rec.flush(0.0))
    assert len(rec._q) == 1 and rec.status["dropped"] == 1 and rec._flush_wait_until > time.time()
    st.put = put
    asyncio.run(rec.flush(0.0))
    assert len(rec._q) == 1  # still waiting
    rec._flush_wait_until = 0.0
    asyncio.run(rec.flush(0.0))
    assert "s3" in st.d["strategy_signals"] and not rec._q


def test_a_day_closes_once_and_a_day_missed_at_its_close_is_caught_up(day):
    feed, tr, rec, st = day
    w = st.writes
    asyncio.run(rec.close_day(ep(DAY, 15, 45)))  # again (a restart after the close): nothing written twice
    assert st.writes == w and len([x for x in st.d["data_quality_events"].values() if x["kind"] == "day_summary"]) == 1
    assert len([m for m in st.d["market_snapshots"].values() if m["kind"] == "close"]) == 1
    # the server down at a day's close: the next day closes it, without a close snapshot or made-up moves
    st2, cache = MemoryStore(), LeaseCache()
    feed2, tr2, rec2, _ = setup(store=st2, cache=cache)
    run_both(tr2, rec2, feed2, (9, 4, 0), (10, 0, 0))
    asyncio.run(rec2.stop())
    nxt = DAY + timedelta(days=1)
    rec3 = Recorder(feed2, st2, cache, tr2, FakeSentiment(), FakeYahoo(feed2), cfg())
    assert asyncio.run(rec3.catch_up(ep(nxt, 9, 10))) == [DAY.isoformat()]
    dq = st2.d["data_quality_events"][f"dq:day_summary:{DAY.isoformat()}"]
    assert dq["day"] == DAY.isoformat() and dq["data"]["caught_up"] is True and "not computed" in dq["text"]
    assert not [m for m in st2.d["market_snapshots"].values() if m["kind"] == "close"]
    dm = st2.d["daily_strategy_metrics"][f"{DAY.isoformat()}:{SID}"]
    assert dm["on"] is True and dm["close_snapshot_id"] is None and dm["signals"] == 1
    assert all(x.get("subsequent") is None for x in st2.d["strategy_signals"].values())
    assert asyncio.run(rec3.catch_up(ep(nxt, 9, 12))) == []  # once


def test_a_signal_not_traded_is_kept_with_why_and_what_nifty_did_after():
    feed, tr, rec, st = setup(depth=10.0)  # 10 a level: the straddle's 65 cannot fill
    run_both(tr, rec, feed, (9, 15, 5), (9, 40, 0))
    run_both(tr, rec, feed, (15, 31, 0), (15, 32, 0), every=30)
    assert tr.books[SID]["trades"] == [] and tr.books[SID]["position"] is None
    sigs = list(st.d["strategy_signals"].values())
    assert len(sigs) == 1 and sigs[0]["attempts"] > 5  # one signal, tried again at each look (the strategy's own rule)
    assert sigs[0]["outcome"].startswith("not entered")
    rj = st.d["rejected_signals"][sigs[0]["_id"]]
    assert "order book" in rj["reason"] and rj["flags"]["low_liquidity"] is True and rj["final"] is False
    assert rj["hypothetical"]["status"] == "not computed" and rj["subsequent"]["chg_15m_pct"] == 0.0
    assert st.d["strategy_trade_history"] == {}  # never a trade


def test_a_signal_refused_at_first_and_traded_later_is_one_signal_and_not_counted_as_rejected(client):
    feed, tr, rec, st = setup(depth=10.0)
    run_both(tr, rec, feed, (9, 15, 5), (9, 25, 0))
    feed.depth = 650.0  # the book fills now: the same signal is entered at the next look
    run_both(tr, rec, feed, (9, 25, 5), (9, 30, 0))
    sigs = list(st.d["strategy_signals"].values())
    assert len(sigs) == 1 and sigs[0]["outcome"] == "traded" and sigs[0]["trade_id"] == ID and sigs[0]["attempts"] > 40
    assert sigs[0]["event_snapshot_id"] and st.d["strategy_trade_history"][ID]["signal_id"] == sigs[0]["_id"]
    rj = st.d["rejected_signals"][sigs[0]["_id"]]
    assert rj["later"] == "traded" and rj["trade_id"] == ID and rj["attempts"] < sigs[0]["attempts"]
    client.app.state.trade_intel_store = st
    d = DAY.isoformat()
    r = client.get(f"/v1/tradeintel/rejected?from={d}&to={d}", headers=KEY).json()
    assert r["count"] == 0 and r["traded_later"] == 1 and not any(r["flags"].values()) and len(r["rejected"]) == 1


def test_upstox_refusing_an_unverified_sector_key_never_costs_the_snapshot():
    feed, tr, rec, st = setup()
    feed.refuse = True
    run_both(tr, rec, feed, (9, 15, 5), (9, 25, 0))
    per = [m for m in st.d["market_snapshots"].values() if m["kind"] == "periodic"]
    assert len(per) >= 10 and all(m["breadth"]["priced"] == 50 for m in per)
    sec = st.d["sector_snapshots"][per[-1]["refs"]["sectors"]]
    assert len(sec["rows"]) == len(S.SECTORS) - len(S.UNVERIFIED_SECTORS)
    assert all(any("NIFTY Healthcare" in x for x in m["missing"]) for m in per)
    assert feed.unverified_reads == 1  # asked once, not again that day
    assert [x for x in st.d["data_quality_events"].values() if x["kind"] == "source"]


def test_the_storage_guard_stops_the_raw_series_but_never_the_trades():
    feed, tr, rec, st = setup(settings=cfg(quota_mb=0.0001, critical_pct=1e12))  # past STOP_PCT, short of the critical level
    run_both(tr, rec, feed, (9, 15, 5), (9, 25, 0))
    assert rec.status["raw"] == "stopped" and [x for x in st.d["data_quality_events"].values() if x["kind"] == "storage_guard"]
    alerts = sorted(x["_id"] for x in st.d["data_quality_events"].values() if x["kind"] == "storage_alert")
    assert alerts == [f"dq:storage_alert:{DAY.isoformat()}:{p}" for p in (70, 80, 90, 95)]  # each level once
    raw_after = sum(len(st.d[c]) for c in RAW)
    per = lambda: len([m for m in st.d["market_snapshots"].values() if m["kind"] == "periodic"])  # noqa: E731
    n0 = per()
    run_both(tr, rec, feed, (9, 25, 5), (9, 45, 0))
    assert sum(len(st.d[c]) for c in RAW) == raw_after  # no more raw
    assert 3 <= per() - n0 <= 5  # the snapshot cores every 5 minutes
    assert ID in st.d["strategy_trade_history"] and len(st.d["data_quality_events"]) and rec.health()[0]["check"] == "loop"


def test_past_the_critical_level_only_the_trades_are_written_and_they_say_their_market_is_incomplete():
    feed, tr, rec, st = setup(settings=cfg(quota_mb=0.0001))
    run_both(tr, rec, feed, (9, 15, 5), (9, 30, 0))
    assert rec.status["raw"].startswith("stopped (only") and len([m for m in st.d["market_snapshots"].values()]) <= 2
    t = st.d["strategy_trade_history"][ID]
    assert t["market_complete"] is False and "older than it" in t["data_gaps"][0]
    assert [x for x in st.d["data_quality_events"].values() if x["kind"] == "storage_guard" and x["data"]["level"] == 3]


class QuotaFull(Exception):
    code = 8000


class OverQuota(MemoryStore):
    """Atlas over its storage quota: every write refused, until `full` is False."""

    def __init__(self) -> None:
        super().__init__()
        self.full = False

    def _w(self, name: str) -> None:
        if self.full:
            raise QuotaFull("you are over your space quota, using 513 MB of 512 MB")
        super()._w(name)


def test_atlas_over_its_quota_keeps_the_trial_trading_and_its_records_waiting_until_it_takes_writes():
    st = OverQuota()
    feed, tr, rec, _ = setup(store=st)
    run_both(tr, rec, feed, (9, 14, 0), (9, 16, 0))
    st.full = True
    run_both(tr, rec, feed, (9, 16, 5), (9, 40, 0))
    assert len(tr.books[SID]["trades"]) == 0 and tr.books[SID]["position"] is not None and tr.status["errors"] == 0  # the trading as ever
    assert rec.status["storage_full"] is True and rec.status["raw"].startswith("stopped") and rec.status["dropped"] == 0
    crit = [it for it in rec._q if it[1] in ("strategy_trade_history", "strategy_signals", "trade_events")]
    assert crit and ID not in st.d["strategy_trade_history"]
    st.full = False
    rec._flush_wait_until = 0.0
    run_both(tr, rec, feed, (9, 40, 5), (9, 50, 0))
    t = st.d["strategy_trade_history"][ID]
    assert t["open"] is True and t["signal_id"] and not rec._q or len(rec._q) < 5
    out = [x for x in st.d["data_quality_events"].values() if x["kind"] == "db_outage"]
    assert len(out) == 1 and out[0]["data"]["quota"] is True and rec.status["storage_full"] is False


class Unreachable(MemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.down = False

    def _w(self, name: str) -> None:
        if self.down:
            raise ConnectionError("the database could not be reached")
        super()._w(name)


def test_a_stop_while_the_database_is_down_keeps_the_queue_in_the_wal_and_the_next_start_writes_it_once(tmp_path):
    from app.tradeintel import durable as D

    st, cache = Unreachable(), LeaseCache()
    feed, tr, rec, _ = setup(store=st, cache=cache, settings=cfg(spool_dir=str(tmp_path)))
    run_both(tr, rec, feed, (9, 14, 0), (9, 16, 0))
    st.down = True
    run_both(tr, rec, feed, (9, 16, 5), (9, 30, 0))
    assert ID not in st.d["strategy_trade_history"] and tr.books[SID]["position"] is not None
    asyncio.run(rec.stop())  # a deploy while the database is down: the queue (the minute of marks so far and the outage's row) stays in the log
    queued = len(rec._q)
    left, _ = D.read_run(str(tmp_path / rec.owner))
    assert queued > 0 and len(left) == queued and (tmp_path / rec.owner / "closed").exists()
    st.down = False
    rec2 = Recorder(feed, st, cache, tr, FakeSentiment(), FakeYahoo(feed), cfg(spool_dir=str(tmp_path)))
    tr.intel = rec2
    asyncio.run(rec2.recover(ep(DAY, 9, 30, 5)))
    # the claimed log is gone only once its records are in the new run's own log (a crash now loses nothing)
    assert rec2.status["from_spool"] == queued and sorted(p.name for p in tmp_path.iterdir()) == [rec2.owner]
    assert rec2.wal.sync() and len(D.read_run(str(tmp_path / rec2.owner))[0]) == queued + 1  # and the recovery's own row
    run_both(tr, rec2, feed, (9, 30, 5), (9, 40, 0))
    assert rec2.wal.sync() and D.read_run(str(tmp_path / rec2.owner))[0] == []  # written and acked
    t = st.d["strategy_trade_history"][ID]
    assert t["open"] is True and t["signal_id"] and not t.get("rebuilt")
    assert t["entry_snapshot_id"] is None and t["market_complete"] is False  # no snapshot could be written at the entry: said, not made up
    dq = st.d["data_quality_events"].values()
    assert [x for x in dq if x["kind"] == "spool_recovered"] and [x for x in dq if x["kind"] == "gap"] and [x for x in dq if x["kind"] == "db_outage"]
    before = {c: len(v) for c, v in st.d.items()}
    replay = D.WAL(str(tmp_path), "ti-replay")  # the same record again (a log read twice)
    replay.append(1, "ti-replay:1", 1.0, ("put", "strategy_trade_history", dict(t), 0))
    assert replay.close(clean=True)
    rec3 = Recorder(feed, st, cache, tr, FakeSentiment(), FakeYahoo(feed), cfg(spool_dir=str(tmp_path)))
    asyncio.run(rec3.recover(ep(DAY, 9, 40, 5)))
    asyncio.run(rec3.flush(ep(DAY, 9, 40, 5)))
    assert len(st.d["strategy_trade_history"]) == before["strategy_trade_history"] == 1  # one record, not two
    for r in (rec2, rec3):
        r.wal.close()


def test_a_crash_on_a_new_disk_rebuilds_the_trade_from_the_book_and_says_what_was_lost():
    st, cache = MemoryStore(), LeaseCache()
    feed, tr, rec, _ = setup(store=st, cache=cache)
    run_both(tr, rec, feed, (9, 14, 0), (9, 30, 0))
    rec._q.extend([("put", "trade_events", {"_id": f"lost:{i}", "day": DAY.isoformat()}, 0) for i in range(3)])
    asyncio.run(rec._write_run(ep(DAY, 9, 30, 1)))  # its last run row: 3 waiting; then the process dies (no stop)
    for c in ("strategy_trade_history", "trade_legs", "trade_events"):  # and say its trade records never reached the database
        st.d[c] = {k: v for k, v in st.d[c].items() if not k.startswith(ID) and v.get("trade_id") != ID}
    rec2 = Recorder(feed, st, cache, tr, FakeSentiment(), FakeYahoo(feed), cfg())
    tr.intel = rec2
    asyncio.run(rec2.recover(ep(DAY, 9, 40, 0)))
    lost = [x for x in st.d["data_quality_events"].values() if x["kind"] == "records_lost"]
    assert len(lost) == 1 and lost[0]["data"]["pending"] == 3 and rec2.status["lost_known"] == 3
    run_both(tr, rec2, feed, (9, 40, 0), (15, 25, 0), every=30)
    run_both(tr, rec2, feed, (15, 31, 0), (15, 32, 0), every=30)
    t = st.d["strategy_trade_history"][ID]
    assert t["open"] is False and t["net"] == tr.books[SID]["trades"][0]["net"] and t["rebuilt"]["why"].startswith("it was not in the database")
    assert t["market_complete"] is False and any("rebuilt" in g for g in t["data_gaps"]) and t["decision_snapshot_id"]
    assert len([x for x in st.d["trade_legs"].values() if x["trade_id"] == ID]) == 2 and ID in st.d["trade_learning_records"]
    kinds = sorted(e["kind"] for e in st.d["trade_events"].values() if e["trade_id"] == ID)
    assert kinds.count("entry") == 1 and kinds.count("exit") == 1
    assert [x for x in st.d["data_quality_events"].values() if x["kind"] == "rebuilt"]
    assert [x for x in st.d["data_quality_events"].values() if x["_id"] == f"dq:day_summary:{DAY.isoformat()}"][0]["data"]["incomplete_trades"] == 1


def test_a_recorder_down_for_twenty_minutes_leaves_a_gap_row_and_the_day_says_its_coverage():
    feed, tr, rec, st = setup()
    run_both(tr, rec, feed, (9, 14, 0), (9, 40, 0))
    run_both(tr, None, feed, (9, 40, 5), (10, 0, 0))  # the trial alone
    run_both(tr, rec, feed, (10, 0, 5), (10, 10, 0))
    run_both(tr, rec, feed, (15, 31, 0), (15, 32, 0), every=30)
    gaps = [x for x in st.d["data_quality_events"].values() if x["kind"] == "gap"]
    assert len(gaps) == 1 and 19 <= gaps[0]["data"]["minutes"] <= 21 and gaps[0]["text"].startswith("no market snapshot from 09:40")
    ds = st.d["data_quality_events"][f"dq:day_summary:{DAY.isoformat()}"]
    assert ds["data"]["coverage_pct"] < 20 and ["09:40", "10:00"] in ds["data"]["gaps"] or ["09:39", "10:00"] in ds["data"]["gaps"]


def test_a_refused_critical_record_is_kept_whole_in_its_write_failed_row():
    st = MemoryStore()
    rec = Recorder(None, st, LeaseCache(), settings=cfg())
    st.fail = "strategy_signals"
    rec._push("put", "strategy_signals", {"_id": "s9", "day": DAY.isoformat(), "why": "ORB break", "attempts": 3})
    for _ in range(3):
        asyncio.run(rec.flush(0.0))
    row = next(x for x in st.d["data_quality_events"].values() if x["kind"] == "write_failed")
    assert row["data"]["id"] == "s9" and '"why": "ORB break"' in row["data"]["doc_json"] and row["data"]["collection"] == "strategy_signals"


# --- analysis -------------------------------------------------------------------------------------------------------------


def _row(i: int, day: str, net: float, regime: str, vix: float, at: float = 0.0) -> dict:
    return confirmed({"trade_id": f"t{i}", "sid": "s", "strategy_name": "S", "day": day, "open": False, "net": net, "result": "WIN" if net > 25 else "LOSS",
            "return_pct": net / 1000, "entry_at": at, "entry_time": "09:20:00", "weekday": "Monday", "days_to_expiry": 3,
            "m_snapshot_id": f"m{i}", "m_at": at - 30, "m_available_at": at - 25, "m_regime": regime, "m_vix": vix})


def test_results_by_market_condition_show_counts_and_draw_no_conclusion_from_few():
    rows = [_row(i, f"2026-12-{1 + i % 20:02d}", 100.0 if i % 3 else -200.0, "sideways" if i < 25 else "strong bullish trend", 14.0) for i in range(30)]
    by = A.by_market(rows, ["regime", "vix"])
    g = {x["value"]: x for x in by["regime"]["groups"]}
    assert g["sideways"]["trades"] == 25 and g["sideways"]["few"] is False and g["strong bullish trend"]["few"] is True
    assert g["sideways"]["win_rate_95"][0] < g["sideways"]["win_rate"] < g["sideways"]["win_rate_95"][1]
    assert by["vix"]["groups"][0]["value"] == "12-15" and by["vix"]["groups"][0]["trades"] == 30
    assert A.wilson(0, 0) is None and A.wilson(5, 10) == (23.7, 76.3)


def test_the_dataset_is_point_in_time_split_by_day_with_an_embargo_and_says_insufficient_data():
    rows = [_row(i, f"2026-12-{1 + i // 2:02d}", 50.0, "sideways", 14.0, at=1e9 + i * 86400 / 2) for i in range(40)]
    rows[5]["m_at"] = rows[5]["entry_at"] + 60  # its snapshot after its entry: left out
    rows[5]["m_available_at"] = rows[5]["entry_at"] + 61
    rows[7]["m_snapshot_id"] = None
    ds = A.dataset(rows, 0.6, 0.2, 1)
    assert ds["left_out"] == {"snapshot_after_decision": ["t5"], "no_snapshot": ["t7"], "pit_unverified_v1": [], "label_availability_unknown": [],
                              "not_normal": []}
    sp = ds["splits"]
    assert sp["train"]["to"] < sp["valid"]["from"] and sp["valid"]["to"] < sp["test"]["from"] and len(ds["embargoed_days"]) == 2
    assert {r["split"] for r in ds["rows"]} == {"train", "valid", "test"} and all("y_net" in r and "m_vix" in r for r in ds["rows"])
    assert ds["status"] == "INSUFFICIENT DATA" and A.dataset(rows)["id"] == ds["id"]  # the same records, the same id


def test_the_suitability_is_insufficient_data_until_a_strategy_has_enough_trades():
    rows = [_row(i, "2026-12-01", 100.0, "sideways", 14.0) for i in range(5)]
    now = {"_id": "ms:x", "at": 1.0, "regime": {"primary": "sideways"}, "nifty": {"vix": {"ltp": 13.0}}}
    out = A.suitability(rows, now, {"s": "S", "other": "Other"}, 3)
    s = next(x for x in out["strategies"] if x["sid"] == "s")
    assert s["status"] == "INSUFFICIENT DATA" and s["matches"]["regime"]["trades"] == 5 and s["matches"]["regime"]["few"] is True
    assert s["matches"]["vix"]["now"] == "12-15" and s["matches"]["dte"]["now"] == "2-3 days"
    assert next(x for x in out["strategies"] if x["sid"] == "other")["trades"] == 0 and "not a validated prediction" in out["note"].lower()


# --- the API ----------------------------------------------------------------------------------------------------------------


def test_the_trade_intelligence_routes(client, day):
    feed, tr, rec, st = day
    client.app.state.trade_intel_store = st
    d = DAY.isoformat()
    q = f"?from={d}&to={d}"
    assert client.get(f"/v1/tradeintel/trades{q}").status_code == 401
    r = client.get(f"/v1/tradeintel/trades{q}", headers=KEY).json()
    assert r["count"] == 1 and r["trades"][0]["trade_id"] == ID and r["trades"][0]["m_vix"] == 13.0 and r["trades"][0]["m_breadth_pct_up"] == 0.5
    assert r["summary"]["all"]["trades"] == 1 and r["paper_only"] is True
    one = client.get(f"/v1/tradeintel/trade?id={ID}", headers=KEY).json()
    assert len(one["legs"]) == 2 and one["marks"] and one["learning"]["trade_id"] == ID
    assert one["market"]["decision"]["parts"]["breadth"]["priced"] == 50 and one["market"]["entry"]["kind"] == "event"
    assert one["market"]["decision"]["parts"]["chain_near"]["kind"] == "near"
    assert client.get("/v1/tradeintel/trade?id=nope", headers=KEY).status_code == 404
    an = client.get(f"/v1/tradeintel/analytics{q}&by=regime,vix,dte", headers=KEY).json()
    assert an["by"]["vix"]["groups"][0]["value"] == "12-15" and an["by"]["dte"]["groups"][0]["few"] is True and an["few"] == A.FEW
    c = client.get(f"/v1/tradeintel/export{q}&dataset=trades&format=csv", headers=KEY)
    assert c.status_code == 200 and c.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(c.text)))
    assert len(rows) == 1 and rows[0]["trade_id"] == ID and "m_regime" in rows[0]
    j = client.get(f"/v1/tradeintel/export{q}&dataset=signals&format=json", headers=KEY).json()
    assert len(j) == 1 and j[0]["outcome"] == "traded"
    pq = client.get(f"/v1/tradeintel/export{q}&dataset=ml&format=parquet", headers=KEY)
    assert pq.status_code in (200, 501) and (pq.status_code == 501 or pq.content[:4] == b"PAR1")
    assert client.get(f"/v1/tradeintel/export{q}&dataset=nope", headers=KEY).status_code == 400
    ds = client.get(f"/v1/tradeintel/dataset{q}", headers=KEY).json()
    assert ds["status"] == "INSUFFICIENT DATA" and ds["rows"] == 1
    v1 = client.post(f"/v1/tradeintel/dataset/version{q}", headers=KEY).json()
    v2 = client.post(f"/v1/tradeintel/dataset/version{q}", headers=KEY).json()
    assert v1["new"] is True and v2["new"] is False and v1["id"] == v2["id"]
    assert client.get("/v1/tradeintel/datasets", headers=KEY).json()["datasets"][0]["_id"] == v1["id"]
    su = client.get(f"/v1/tradeintel/suitability?to={d}", headers=KEY).json()
    mine = next(x for x in su["strategies"] if x["sid"] == SID)
    assert mine["status"] == "INSUFFICIENT DATA" and mine["trades"] == 1 and su["market_snapshot_id"]
    s = client.get("/v1/tradeintel/storage", headers=KEY).json()
    assert s["sessions"] == 1 and s["per_session_mb"] > 0 and s["collections"]["market_snapshots"]["count"] > 300
    stt = client.get("/v1/tradeintel/status", headers=KEY).json()
    assert stt["running"] is False and stt["unavailable"]["GIFT NIFTY"] and stt["definitions"]["strength"]
    sn = client.get(f"/v1/tradeintel/snapshots?day={d}", headers=KEY).json()
    assert sn["count"] > 360 and sn["snapshots"][0]["fut"] is not None
    at = client.get(f"/v1/tradeintel/snapshot?at={ep(DAY, 10, 0, 30)}&parts=constituents,indicators", headers=KEY).json()
    assert at["time"].startswith("10:00") and len(at["parts"]["constituents"]["members"]) == 50 and at["parts"]["indicators"]
    for path in ("signals", "rejected", "days", "learning", "data-quality"):
        assert client.get(f"/v1/tradeintel/{path}{q}", headers=KEY).status_code == 200, path
    assert client.get(f"/v1/tradeintel/days{q}", headers=KEY).json()["count"] == 1
    assert client.get("/v1/tradeintel/trades?from=2026-12-24&to=2026-12-01", headers=KEY).status_code == 400
    assert client.get(f"/v1/tradeintel/trades{q}&sid=nope", headers=KEY).status_code == 404
    assert client.get("/v1/tradeintel/predictions", headers=KEY).json()["status"] == "INSUFFICIENT DATA"



def test_the_research_routes(client, day):
    """The review of 24 Dec (11.1, 11.6-11.9): features, ranking, readiness, the model families' matrices, exports with
    their metadata and filters, the shadow records and the archive (off by default)."""
    feed, tr, rec, st = day
    client.app.state.trade_intel_store = st
    d = DAY.isoformat()
    q = f"?from={d}&to={d}"
    t = st.d["strategy_trade_history"][ID]
    assert not t.get("rebuilt") and t["entry_contract"] and t["decision_snapshot_id"] and t["exit_decision_snapshot_id"]  # a normal day
    # the only gap: this test looks every 30 s after 09:30 (the server every 5 s), so the premium marks are sparse
    assert t["data_gaps"] and all("premium marks" in g for g in t["data_gaps"]) and t["market_complete"] is False
    assert not [v for v in st.d["data_quality_events"].values() if v["kind"] in ("gap", "records_lost", "write_failed", "db_outage")]
    fe = client.get("/v1/tradeintel/features", headers=KEY).json()
    assert set(fe["regime_rules"]) >= {"trend_direction", "volatility", "breadth", "iv_level", "expiry", "event"} and "x_ret_5m" in fe["features"]
    assert "never a feature" in fe["retrospective"]
    rk = client.get(f"/v1/tradeintel/ranking{q}&period=day", headers=KEY).json()
    assert rk["status"] == "PRELIMINARY" and rk["periods"][0]["period"] == d and not rk["periods"][0]["ranked"]  # 1 trade: under the gate
    assert any(x["sid"] == f"{SID}|{t['version_id']}" and x["trades"] == 1 for x in rk["periods"][0]["not_ranked"])  # by rules version
    rk_s = client.get(f"/v1/tradeintel/ranking{q}&period=day&by=strategy", headers=KEY).json()
    assert any(x["sid"] == SID and x["trades"] == 1 for x in rk_s["periods"][0]["not_ranked"]) and rk_s["by"] == "strategy"
    assert client.get(f"/v1/tradeintel/ranking{q}&by=nope", headers=KEY).status_code == 400
    assert client.get(f"/v1/tradeintel/ranking{q}&weights=nope:1", headers=KEY).status_code == 400
    assert client.get(f"/v1/tradeintel/ranking{q}&period=year", headers=KEY).status_code == 400
    rd = client.get("/v1/tradeintel/ml/readiness", headers=KEY).json()
    assert rd["prediction"] == "DISABLED" and rd["sessions"] == 1
    mx = client.get(f"/v1/tradeintel/dataset/matrix{q}&family=lightgbm&rows=true", headers=KEY).json()
    assert mx["family"] == "lightgbm" and mx["prep"]["fitted_on"] == "train" and mx["readiness"]["prediction"] == "DISABLED"
    assert client.get(f"/v1/tradeintel/dataset/matrix{q}&family=nope", headers=KEY).status_code == 400
    ds = client.get(f"/v1/tradeintel/dataset{q}&feature_groups=regime&complete_only=true", headers=KEY).json()
    assert ds["filters"]["feature_groups"] == ["regime"] and all(k.startswith("rv_") for k in ds["features"])
    assert client.get(f"/v1/tradeintel/dataset{q}&feature_groups=astrology", headers=KEY).status_code == 400
    j = client.get(f"/v1/tradeintel/export{q}&dataset=trades&format=json&meta=true", headers=KEY).json()
    assert len(j["rows"]) == 1 and j["meta"]["strategy_versions"] and j["meta"]["feature_definitions"] and j["meta"]["source_timestamps"]["entry_at"]
    assert j["meta"]["data_quality"]["rows_with_gaps"] == 1 and j["meta"]["data_quality"]["sessions"][0]["day"] == d
    pq = client.get(f"/v1/tradeintel/export{q}&dataset=ml&format=parquet&family=xgboost", headers=KEY)
    assert pq.status_code == 200 and pq.content[:4] == b"PAR1"
    rows, md = A.read_parquet(pq.content)
    assert md["schema_version"] == A.DATASET_VERSION and md["filters"]["family"] == "xgboost" and md["dataset_id"].startswith("ds:")
    assert len(rows) == 1 and rows[0]["trade_id"] == ID
    assert client.get(f"/v1/tradeintel/export{q}&dataset=trades&family=xgboost", headers=KEY).status_code == 400
    sh = client.get(f"/v1/tradeintel/shadow{q}", headers=KEY).json()
    assert sh["hypothetical"] and sh["count"] == 0
    ar = client.get("/v1/tradeintel/archive", headers=KEY).json()
    assert ar["target"] == "off" and ar["deletes"] is False and ar["files"] == []
    assert client.post("/v1/tradeintel/archive/run", json={}, headers=KEY).status_code == 400
    assert client.post("/v1/tradeintel/archive/run", json={"confirm": True}, headers=KEY).status_code == 409
    stt = client.get("/v1/tradeintel/status", headers=KEY).json()
    assert stt["durability"]["refused_record"]


# --- MongoDB -------------------------------------------------------------------------------------------------------------


def test_the_records_on_mongodb():
    async def go():
        st = MongoStore()
        await st.drop_all()
        try:
            await st.ensure()
            await st.put("market_snapshots", {"_id": "a", "day": "2026-12-23", "at": 1.0, "kind": "periodic", "x": float("nan"),
                                              "d": datetime(2026, 12, 23, tzinfo=timezone.utc), "n": __import__("numpy").float64(2.5)})
            await st.put_many("market_snapshots", [{"_id": "b", "day": "2026-12-23", "at": 2.0, "kind": "event"},
                                                   {"_id": "c", "day": "2026-12-24", "at": 3.0, "kind": "periodic"}])
            a = await st.get("market_snapshots", "a")
            assert a["x"] is None and a["n"] == 2.5 and a["d"] == "2026-12-23T00:00:00+00:00"
            assert await st.add_new("strategy_versions", {"_id": "v1", "rules": 1}) is True
            assert await st.add_new("strategy_versions", {"_id": "v1", "rules": 2}) is False
            assert (await st.get("strategy_versions", "v1"))["rules"] == 1  # immutable once written
            await st.merge("market_snapshots", "b", {"refs": {"x": "y"}})
            assert (await st.get("market_snapshots", "b"))["refs"] == {"x": "y"}
            rows = await st.find("market_snapshots", {"day": {"$gte": "2026-12-23", "$lte": "2026-12-23"}, "kind": {"$in": ["periodic"]}},
                                 sort=[("at", -1)], limit=5, fields=("at",))
            assert rows == [{"_id": "a", "at": 1.0}]
            assert await st.count("market_snapshots", {"day": "2026-12-23"}) == 2
            s = await st.stats()
            assert s["collections"]["market_snapshots"]["count"] == 3 and s["data_mb"] >= 0
            # a short session recorded on MongoDB, read back as the API reads it
            feed, tr, rec, _ = setup(store=st, switch=False)
            await tr.set_on(SID, True, now=feed.now)
            tr.books[SID]["uid"] = UID
            tr._dirty.add(SID)
            await tr.save()
            for i in range(0, 8 * 60, 5):
                feed.now = ep(DAY, 9, 15, 5) + i
                await tr.tick(feed.now)
                await rec.tick(feed.now)
            t = await st.get("strategy_trade_history", ID)
            assert t["open"] is True and t["decision_snapshot_id"] and t["entry_snapshot_id"]
            flat = await A.trades_with_market(st, DAY, DAY)
            assert flat[0]["m_breadth_pct_up"] == 0.5 and flat[0]["m_vix"] == 13.0
        finally:
            await st.drop_all()

    run(go())


# --- SHADOW mode (the owner's review of 24 Dec 2026, 11.4) --------------------------------------------------------------


def _shadow_day(paper_sids, shadow_sids):
    """One morning with the paper trial, the recorder and (shadow_sids) the shadow trial on the same feed and cache."""
    from app.tradeintel.shadow import ShadowNotes

    feed, tr, rec, st = setup(switch=False)
    sh = O.ShadowTrial(feed, tr.cache, intel=ShadowNotes(rec))

    async def go():
        for sid in paper_sids:
            await O.set_mode(tr, sh, sid, "paper", now=feed.now)
        for sid in shadow_sids:
            await O.set_mode(tr, sh, sid, "shadow", now=feed.now)
        for trial in (tr, sh):  # the books' uids pinned (a trade's id carries its book's uid): the two days compare
            for b in trial.books.values():
                b["uid"] = UID
            trial._dirty.update(trial.books)
            await trial.save()
        t, end = ep(DAY, 9, 4, 0), ep(DAY, 15, 33, 0)
        while t <= end:
            feed.now = t
            for f in (tr.tick, sh.tick, rec.tick):
                await f(t)
            t += 5.0 if t < ep(DAY, 9, 30, 0) else 30.0
        await rec.flush(t, budget_s=60.0)
    asyncio.run(go())
    return feed, tr, sh, rec, st


def test_shadow_mode_records_hypothetical_outcomes_apart_and_never_changes_a_paper_book():
    other = "opt-straddle-920-sl40"
    _, tr0, _, _, st0 = _shadow_day([SID], [])
    _, tr1, sh1, rec1, st1 = _shadow_day([SID], [other])
    keep = ("id", "opened_at", "closed_at", "gross", "charges", "net", "exit_reason")
    paper0 = [{k: t[k] for k in keep} for t in tr0.books[SID]["trades"]]
    paper1 = [{k: t[k] for k in keep} for t in tr1.books[SID]["trades"]]
    assert paper0 and paper1 == paper0  # the paper book is the same with a strategy in shadow mode beside it
    assert other not in tr1.books and SID not in sh1.books  # one mode a strategy: no paper book for the shadowed one
    assert sh1.books[other]["trades"] and tr1.status["errors"] == 0 and sh1.status["errors"] == 0
    # the shadow trial's records are apart and marked hypothetical
    hist = st1.d["strategy_trade_history"]
    assert all(t["sid"] == SID for t in hist.values()) and {t["sid"] for t in st0.d["strategy_trade_history"].values()} == {SID}
    shadow = st1.d.get("shadow_trades") or {}
    assert shadow and all(t["hypothetical"] is True and t["sid"] == other and t["_id"].startswith("shadow:") for t in shadow.values())
    assert all(not t["open"] and t["net"] is not None and t["decision_snapshot_id"] for t in shadow.values())
    sigs = st1.d.get("shadow_signals") or {}
    assert sigs and all(s["hypothetical"] and s["sid"] == other for s in sigs.values())
    assert any(s.get("trade_id", "").startswith("shadow:") for s in sigs.values())
    assert not [s for s in st1.d.get("strategy_signals", {}).values() if s["sid"] == other]
    # the paper analytics and the research dataset read only the paper trades
    rows = [A.flat_trade(t, None) for t in hist.values()]
    assert {r["sid"] for r in rows} == {SID}
    assert not [k for k in st1.d.get("data_quality", {}) if k.startswith("dq:write_failed")]


def test_every_strategy_starts_off_and_its_modes_exclude_each_other():
    feed, tr, rec, st = setup(switch=False)
    sh = O.ShadowTrial(feed, tr.cache)
    assert all(O.mode_of(tr, sh, sid) == "off" for sid in tr.strats)

    async def go():
        assert await O.set_mode(tr, sh, SID, "shadow", now=feed.now) == "shadow"
        assert sh.is_on(SID) and not tr.is_on(SID)
        assert await O.set_mode(tr, sh, SID, "paper", now=feed.now) == "paper"
        assert tr.is_on(SID) and not sh.is_on(SID)
        assert await O.set_mode(tr, sh, SID, "off", now=feed.now) == "off"
        assert not tr.is_on(SID) and not sh.is_on(SID)
        with pytest.raises(ValueError):
            await O.set_mode(tr, sh, SID, "live")
    asyncio.run(go())
    # the shadow trial keeps its own keys: the paper switches and books are not its
    assert O.ShadowTrial.SWITCH_KEY != O.OptionsTrial.SWITCH_KEY and O.ShadowTrial.BOOK_KEY != O.OptionsTrial.BOOK_KEY
    assert O.ShadowTrial.LEASE_KEY != O.OptionsTrial.LEASE_KEY and O.ShadowTrial.HYPOTHETICAL and not O.OptionsTrial.HYPOTHETICAL


def test_the_mode_routes(client):
    r = client.get("/v1/trading/options-trial/modes", headers=KEY).json()
    assert set(r["modes"].values()) == {"off"} and r["choices"] == ["off", "shadow", "paper"]
    r = client.post(f"/v1/trading/options-trial/{SID}/mode", json={"mode": "shadow"}, headers=KEY).json()
    assert r["mode"] == "shadow" and r["hypothetical"]
    ov = client.get("/v1/trading/options-trial", headers=KEY).json()
    row = next(x for x in ov["strategies"] if x["id"] == SID)
    assert row["mode"] == "shadow" and row["on"] is False and ov["on"] == 0
    s = client.get("/v1/trading/options-trial/shadow", headers=KEY).json()
    assert s["hypothetical"] and s["on"] == 1 and "HYPOTHETICAL" in s["note"]
    # the paper switch takes it out of shadow mode
    assert client.post(f"/v1/trading/options-trial/{SID}/switch", json={"on": True}, headers=KEY).json()["on"] is True
    assert client.get("/v1/trading/options-trial/modes", headers=KEY).json()["modes"][SID] == "paper"
    assert client.post(f"/v1/trading/options-trial/{SID}/mode", json={"mode": "nope"}, headers=KEY).status_code == 400
    assert client.post(f"/v1/trading/options-trial/{SID}/mode", json={"mode": "off"}, headers=KEY).json()["mode"] == "off"
    assert client.post("/v1/trading/options-trial/nope/mode", json={"mode": "off"}, headers=KEY).status_code == 404
