"""The NIFTY options trial (app/trading/opt_trial.py, opt_strats.py; the owner's request of 23 Dec 2026): sixteen NIFTY
options configurations in paper books of their own, one lot a leg, filled on the order book, every charge counted,
margin checked, stale quotes refused, all off until switched on; the published rules of the Quantsapp strategies and
the straddles; the routes.

The option chain is a real one (tests/data/nifty_chain_2026-12-23.json: NIFTY's chain on staging, 23 Dec 2026). The fake feed moves its premiums
with each option's delta: a harness for the trial's mechanics, never a test of any strategy's profitability."""

from __future__ import annotations

import asyncio
import copy
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

from app.trading import costs, opt_strats as S, opt_trial as O
from app.trading.scanner import Quote
from app.trading.views import IST

from fastapi.testclient import TestClient

from app.main import create_app
from app.trading import store

from . import fakes
from .conftest import KEY, run

CHAIN = json.loads((Path(__file__).parent / "data" / "nifty_chain_2026-12-23.json").read_text())
EXPIRIES = [{"date": "2026-12-29", "lot_size": 65, "weekly": False}, {"date": "2027-01-05", "lot_size": 65, "weekly": True},
            {"date": "2027-01-12", "lot_size": 65, "weekly": True}]
FUT = "NSE_FO|FUTNIFTY"
F0 = float(CHAIN["summary"]["spot"])  # the chain's premiums are at this level of NIFTY
DAY = date(2026, 12, 23)  # a Wednesday: NSE open, not an expiry day
EXPIRY_DAY = date(2026, 12, 29)


def ep(d: date, h: int, mi: int, s: int = 0) -> float:
    return datetime(d.year, d.month, d.day, h, mi, s, tzinfo=IST).timestamp()


def session(d: date, closes) -> list:
    """1-minute bars from 09:15, one a close; each opens at the last close."""
    rows, prev = [], float(closes[0])
    for i, c in enumerate(closes):
        c = float(c)
        rows.append([ep(d, 9, 15) + 60 * i, prev, max(prev, c) + 1.0, min(prev, c) - 1.0, c, 1000.0])
        prev = c
    return rows


def daily_rows(n: int = 40, start: float = 25000.0, end: float = 25500.0, last: date = date(2026, 12, 22)) -> list:
    out, d = [], last
    days = []
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d = date.fromordinal(d.toordinal() - 1)
    days.reverse()
    for i, dd in enumerate(days):
        c = start + (end - start) * i / (n - 1) + (15 if i % 2 else -15)
        out.append([datetime(dd.year, dd.month, dd.day, tzinfo=IST).timestamp(), c - 20, c + 60, c - 60, c, 1e6])
    return out


def quote(key: str, px: float, t: float, qty: float = 650, prev: float = None, bids: bool = True, asks: bool = True) -> Quote:
    sp = max(0.05, round(px * 0.004 / 0.05) * 0.05)
    bid, ask = round(max(0.05, px - sp / 2), 2), round(px + sp / 2, 2)
    return Quote(key, px, prev or px, px, px, px, 0.0, None, bid if bids else 0.0, ask if asks else 0.0,
                 [(round(bid - i * 0.05, 2), qty) for i in range(5)] if bids else [], [(round(ask + i * 0.05, 2), qty) for i in range(5)] if asks else [], t)


class FakeCache:
    def __init__(self) -> None:
        self.d: dict = {}

    async def get(self, key):
        return copy.deepcopy(self.d.get(key))

    async def put(self, key, value):
        self.d[key] = copy.deepcopy(value)

    async def prefix(self, prefix):
        return {k: copy.deepcopy(v) for k, v in self.d.items() if k.startswith(prefix)}

    async def drop_prefix(self, prefix, keep=()):
        n = 0
        for k in [k for k in self.d if k.startswith(prefix) and k not in keep]:
            del self.d[k]
            n += 1
        return n


class LeaseCache(FakeCache):
    """FakeCache with store.Cache's atomic lease (the MongoDB one is tested on MongoDB below)."""

    async def take_lease(self, key, owner, now, until):
        cur = self.d.get(key) or {}
        if cur.get("owner") not in (None, owner) and (cur.get("until") or 0) > now:
            return False
        self.d[key] = {"owner": owner, "until": until, "at": now}
        return True

    async def release_lease(self, key, owner):
        if (self.d.get(key) or {}).get("owner") == owner:
            self.d[key] = {"owner": None, "until": 0, "at": 0}


class FakeFeed:
    """The market of one day: the futures' 1-minute path (its last trade = the forming minute's close), option premiums
    moved from the real chain by each option's delta, a 5-level book of `depth` a level."""

    def __init__(self, rows: list, daily: list, expiries=None, day: date = DAY) -> None:
        self.rows, self.daily_rows, self.exp = rows, daily, expiries or EXPIRIES
        self.now = ep(day, 9, 15)
        self.day = day
        self.depth = 650.0
        self.stale = set()  # keys whose last trade is old
        self.calendar = ((datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST), datetime(day.year, day.month, day.day, 15, 30, tzinfo=IST)), True)
        self.by_key = {}
        for r in CHAIN["rows"]:
            for t in ("ce", "pe"):
                o = r.get(t) or {}
                if o.get("key"):
                    self.by_key[o["key"]] = (r["strike"], t, o)
        self.reads = {"chain": 0, "quotes": 0, "bars": 0, "leg_bars": 0}
        self.dead = set()  # keys with no quote at all
        self.no_bid, self.no_ask = set(), set()  # keys whose book has no bids / offers
        self.fail_quotes = False  # every quotes read fails (an outage)
        self.fail_single_at = None  # the n-th one-contract read (an entry's leg) returns nothing
        self.single = 0
        self.spot_prev = None

    def fut_px(self) -> float:
        cur = [r for r in self.rows if r[0] <= self.now]
        return float(cur[-1][4]) if cur else float(self.rows[0][1])

    def premium_at(self, key: str, fut: float) -> float:
        k, t, o = self.by_key[key]
        d = o.get("delta") or (0.5 if t == "ce" else -0.5)
        return max(0.05, round((o["ltp"] + d * (fut - F0)) / 0.05) * 0.05)

    def premium(self, key: str) -> float:
        return self.premium_at(key, self.fut_px())

    def q(self, key: str) -> Quote:
        t = self.now - (100 if key in self.stale else 1)
        if key == FUT:
            return quote(key, self.fut_px(), t)
        if key == O.SPOT_KEY:
            return quote(key, self.fut_px(), t, prev=self.spot_prev)
        if key == O.VIX_KEY:
            return quote(key, 13.0, t, prev=12.5)
        return quote(key, self.premium(key), t, qty=self.depth, bids=key not in self.no_bid, asks=key not in self.no_ask)

    async def future(self):
        return {"key": FUT, "contract": "NIFTY FUT 29 DEC 26", "lot_size": 65, "expires_ms": 4e12}

    async def quotes(self, keys):
        self.reads["quotes"] += 1
        if self.fail_quotes:
            raise RuntimeError("market quotes: the read failed")
        if len(keys) == 1:
            self.single += 1
            if self.fail_single_at == self.single:
                return {}
        return {k: self.q(k) for k in keys if (k in (FUT, O.SPOT_KEY, O.VIX_KEY) or k in self.by_key) and k not in self.dead}

    async def today_bars(self, key):
        """An option's 1-minute bars today, its premium at each futures bar's open, high, low and close."""
        self.reads["leg_bars"] += 1
        out = []
        for r in self.rows:
            if r[0] <= self.now and O.day_of(r[0]) == self.day.isoformat():
                ps = [self.premium_at(key, x) for x in (r[1], r[2], r[3], r[4])]
                out.append([r[0], ps[0], max(ps), min(ps), ps[3], 100.0])
        return out

    async def bars(self, key, name):
        self.reads["bars"] += 1
        return [list(r) for r in self.rows if r[0] <= self.now]

    async def daily(self, key, today):
        return self.daily_rows

    async def timings(self, day):
        return self.calendar

    async def expiries(self):
        return self.exp

    async def chain(self, expiry):
        self.reads["chain"] += 1
        c = copy.deepcopy(CHAIN)
        for r in c["rows"]:
            for t in ("ce", "pe"):
                o = r.get(t) or {}
                if o.get("key"):
                    q = self.q(o["key"])
                    o.update({"ltp": q.ltp, "bid": q.bid, "ask": q.ask})
        return c


def history(day: date = DAY, level: float = F0, days: int = 3) -> list:
    rows = []
    d = day
    back = []
    while len(back) < days:
        d = date.fromordinal(d.toordinal() - 1)
        if d.weekday() < 5:
            back.append(d)
    for dd in reversed(back):
        rows += session(dd, [level] * 375)
    return rows


def run_day(trial: O.OptionsTrial, feed: FakeFeed, frm=(9, 15, 5), to=(15, 25, 0), every: float = 5.0) -> None:
    async def go():
        t = ep(feed.day, *frm)
        end = ep(feed.day, *to)
        while t <= end:
            feed.now = t
            try:  # as the trial's own loop: a failed look is counted and the next one goes on
                await trial.tick(t)
            except Exception as exc:  # noqa: BLE001
                trial.status["errors"] += 1
                trial.status["last_error"] = str(exc)
            t += every
    asyncio.run(go())


def trial_with(feed, *sids, cache=None, strategies=None) -> O.OptionsTrial:
    tr = O.OptionsTrial(feed, cache if cache is not None else LeaseCache(), strategies=strategies)
    for sid in sids:
        asyncio.run(tr.set_on(sid, True, now=feed.now))
    return tr


# --- the pieces -------------------------------------------------------------------------------------------------------


def test_minutes_group_into_5_and_15_from_0915_and_a_forming_group_waits():
    rows = session(DAY, np.arange(100, 100 + 23))  # 09:15-09:37
    five = O.group(rows, 5)
    assert [O.hhmm(O.minute_of(r[0])) for r in five] == ["09:15", "09:20", "09:25", "09:30"]  # 09:35 has 3 of its 5 minutes
    first = five[0]
    assert first[1] == rows[0][1] and first[4] == rows[4][4] and first[2] == max(r[2] for r in rows[:5]) and first[5] == 5000
    assert len(O.group(rows, 15)) == 1


def test_fills_walk_the_book_and_an_exit_is_never_priced_without_one():
    levels = [(100.0, 30), (100.5, 30), (101.0, 30)]
    assert O.walk(levels, 65) == pytest.approx((30 * 100 + 30 * 100.5 + 5 * 101) / 65)
    assert O.walk(levels, 100) is None
    q = quote("X", 100.0, 0, qty=20)
    assert O.exit_price(q, "buy", 65)[0] == pytest.approx((20 * q.bids[0][0] + 20 * q.bids[1][0] + 20 * q.bids[2][0] + 5 * q.bids[3][0]) / 65)
    assert O.exit_price(q, "sell", 65)[0] > q.ask - 1e-9  # a sold leg buys back from the offers
    assert O.exit_price(q, "buy", 130) == (None, "its book holds less than 130")  # never the last trade, never a made-up price
    assert O.exit_price(None, "buy", 65) == (None, "no quote")
    assert O.exit_price(quote("X", 100.0, 0, bids=False), "buy", 65) == (None, "no bid")
    assert O.exit_price(quote("X", 100.0, 0, asks=False), "sell", 65) == (None, "no offer")


def test_margin_is_the_premium_the_largest_loss_or_about_nse_s_for_a_naked_sale():
    long = [{"type": "CE", "side": "buy", "strike": 25550, "entry": 130.0, "qty": 65}]
    assert O.margin_for(long, F0)[0] == pytest.approx(130 * 65)
    spread = long + [{"type": "CE", "side": "sell", "strike": 25750, "entry": 50.0, "qty": 65}]
    assert O.margin_for(spread, F0)[0] == pytest.approx(80 * 65, abs=1)  # the debit is the largest loss
    condor = [{"type": "CE", "side": "sell", "strike": 25700, "entry": 60.0, "qty": 65}, {"type": "CE", "side": "buy", "strike": 25800, "entry": 35.0, "qty": 65},
              {"type": "PE", "side": "sell", "strike": 25400, "entry": 55.0, "qty": 65}, {"type": "PE", "side": "buy", "strike": 25300, "entry": 30.0, "qty": 65}]
    assert O.margin_for(condor, F0)[0] == pytest.approx((100 - 50) * 65, abs=1)
    straddle = [{"type": "CE", "side": "sell", "strike": 25550, "entry": 130.0, "qty": 65}, {"type": "PE", "side": "sell", "strike": 25550, "entry": 140.0, "qty": 65}]
    m, how = O.margin_for(straddle, F0)
    assert m == pytest.approx(O.MARGIN_PCT * F0 * 65 + 130 * 65) and "NSE" in how
    assert all(O.margin_for(x, F0)[1].startswith("estimated:") for x in (long, spread, condor, straddle))  # never called the broker's figure


def test_expiry_rules_and_the_chain_s_contracts():
    assert O.pick_expiry(EXPIRIES, DAY, "nearest")["date"] == "2026-12-29"
    assert O.pick_expiry(EXPIRIES, EXPIRY_DAY, "next_on_expiry_day")["date"] == "2027-01-05"
    assert O.pick_expiry(EXPIRIES, DAY, "min_dte:7")["date"] == "2027-01-05"
    assert O.pick_expiry(EXPIRIES, DAY, "today") is None and O.pick_expiry(EXPIRIES, EXPIRY_DAY, "today")["date"] == "2026-12-29"
    legs, why = O.resolve_legs([{"type": "CE", "side": "buy", "strike": {"delta": 0.5}}, {"type": "CE", "side": "sell", "strike": {"from_leg": [0, 4]}},
                                {"type": "PE", "side": "sell", "strike": {"atm": 0}}], CHAIN)
    assert why == "" and legs[1]["strike"] == legs[0]["strike"] + 200 and legs[2]["strike"] == CHAIN["summary"]["atm_strike"]
    assert abs(legs[0]["delta"] - 0.5) < 0.1
    assert O.resolve_legs([{"type": "CE", "side": "buy", "strike": {"strike": 99999}}], CHAIN)[1].startswith("no CE at strike")


def test_charges_are_brokerage_and_the_statutory_ones():
    c = O.order_charges("sell", 100 * 65)
    assert c["brokerage"] == 20 and c["stt"] == pytest.approx(0.0015 * 6500, abs=0.01) and c["total"] > 20


# --- the strategies' rules --------------------------------------------------------------------------------------------


def test_every_configuration_is_classified_and_no_experimental_one_is_called_verified():
    assert len(S.ALL) == 16 and len(set(S.IDS)) == 16
    kinds = {sid: s.describe() for sid, s in S.ALL.items()}
    exp = {sid for sid, d in kinds.items() if d["verified"] == "experimental"}
    assert exp == {"opt-supertrend-ema", "opt-sweep-choch", "opt-smc-fvg", "opt-volume-profile", "opt-vwap-rejection", "opt-bull-call-spread", "opt-bear-put-spread"}
    for sid, d in kinds.items():
        assert d["verified"] in ("verified", "partly", "experimental") and d["rules"] and d["source_status"]
        if d["verified"] == "experimental":
            assert d["source_status"] == "NO PUBLISHED SOURCE" and d["published"] is None and d["source_url"] is None
        else:
            assert d["source_url"] and d["published"]
            if d["pending"]:
                assert d["source_status"] == "SOURCE VERIFICATION PENDING"
    assert all("SOURCE VERIFICATION PENDING" in S.ALL[s].pending[0] for s in ("opt-straddle-920-sl25", "opt-straddle-920-sl40", "opt-straddle-1200-sl25"))
    assert S.ALL["opt-straddle-920-sl25"].sl == 0.25 and S.ALL["opt-straddle-920-sl40"].sl == 0.40 and S.ALL["opt-straddle-1200-sl25"].entry_min == 12 * 60


def _ctx(rows, now, daily=None, ltp=None, **kw) -> O.Ctx:
    cur = [r for r in rows if r[0] <= now]
    px = ltp if ltp is not None else cur[-1][4]
    return O.Ctx(now, {"key": FUT, "contract": "NIFTY FUT"}, px, now - 1, rows, daily or daily_rows(), **kw)


def test_pdh_pdl_buys_the_call_above_yesterday_s_high_with_atr_stop_and_target():
    daily = daily_rows()
    y_hi = daily[-1][2]
    rows = history() + session(DAY, [25520.0] * 30)
    s = S.ALL["opt-pdh-pdl"]
    st = {}
    now = ep(DAY, 9, 40, 3)
    assert s.decide(_ctx(rows, now, daily, ltp=y_hi * 1.0005), st) is None  # not yet 0.1% above
    sig = s.decide(_ctx(rows, now + 5, daily, ltp=y_hi * 1.0015), st)
    assert sig["legs"][0]["type"] == "CE" and sig["dir"] == 1
    a = st["y"]["atr"]
    assert sig["under_stop"] == pytest.approx(y_hi * 1.0015 - 0.25 * a) and sig["under_target"] == pytest.approx(y_hi * 1.0015 + 0.5 * a)
    assert s.decide(_ctx(rows, now + 10, daily, ltp=y_hi * 1.002), st) is None  # one signal a day


def test_ema_vwap_scalp_signals_on_the_cross_beyond_both_emas_and_vwap_and_exits_on_a_close_back():
    s = S.ALL["opt-ema-vwap"]
    today = [F0] * 26 + [F0 - 1 * i for i in range(1, 11)] + [F0 + 40] + [F0 + 42] * 5 + [F0 - 20]
    rows = history() + session(DAY, today)
    st, sigs = {}, []
    for i in range(20, len(today)):
        now = ep(DAY, 9, 15) + 60 * (i + 1) + 4  # 4 s after bar i closed
        c = _ctx(rows, now)
        sig = s.decide(c, st)
        if sig:
            sigs.append((i, sig))
    jump = 36
    kinds = [(i, sg["legs"][0]["type"]) for i, sg in sigs]
    assert kinds[0] == (26, "PE")  # the first dip: EMA 9 below EMA 21, the close under both and VWAP
    assert (jump, "CE") in kinds
    sig = dict(sigs)[jump]
    assert sig["under_stop"] == pytest.approx(rows[len(rows) - len(today) + jump][3] - O.TICK)
    pos = {"dir": 1, "meta": sig["meta"]}
    assert s.manage(_ctx(rows, ep(DAY, 9, 15) + 60 * (jump + 3) + 4), pos) is None  # closes still above VWAP
    assert "back across VWAP" in s.manage(_ctx(rows, ep(DAY, 9, 15) + 60 * (len(today)) + 4), pos)


def test_a_bar_signal_on_a_late_read_is_passed_over():
    s = S.ALL["opt-ema-vwap"]
    today = [F0] * 26 + [F0 - 1 * i for i in range(1, 11)]
    rows = history() + session(DAY, today)
    st = {}
    late = ep(DAY, 9, 15) + 60 * 27 + 200  # bar 26 closed 200 s ago
    assert s.decide(_ctx(rows[: len(rows) - len(today) + 27], late), st) is None


def test_iron_fly_wings_are_one_straddle_price_away_snapped_to_a_strike():
    s = S.ALL["opt-iron-fly"]
    atm, fwd, straddle = S.parity(CHAIN)
    assert abs(atm - CHAIN["summary"]["atm_strike"]) <= 50 and 150 < straddle < 400
    c = _ctx(history() + session(DAY, [F0] * 25), ep(DAY, 9, 35, 2))
    st = {}
    sig = s.decide(c, st)
    assert sig["leg_stop_pct"] == 0.30 and sig["expiry"] == "nearest" and "target" not in sig
    specs, why = sig["pick"](CHAIN, c)
    ks = [x["strike"]["strike"] for x in specs]
    assert ks[0] == ks[1] == atm
    assert abs(ks[2] - (atm + straddle)) <= 25 and abs(ks[3] - (atm - straddle)) <= 25
    assert s.decide(c, st) is None  # one a day
    late = {}
    assert s.decide(_ctx(history() + session(DAY, [F0] * 40), ep(DAY, 9, 45)), late) is None and "missed" in late["skipped"]


def test_iron_condor_trades_the_expiry_day_s_morning_range_with_its_filters():
    s = S.ALL["opt-iron-condor"]
    assert s.exit_min == 14 * 60 + 30
    today = [F0 + 30 * np.sin(i / 5) for i in range(31)]
    rows = history(EXPIRY_DAY) + session(EXPIRY_DAY, today)
    daily = daily_rows(last=date(2026, 12, 28), end=F0)
    c = _ctx(rows, ep(EXPIRY_DAY, 9, 45, 3), daily)
    st = {}
    sig = s.decide(c, st)
    assert sig["expiry"] == "today" and sig["target"] == {"of": "credit", "pct": 0.60} and "stop" not in sig
    hi, lo = max(r[2] for r in rows[-31:-1]), min(r[3] for r in rows[-31:-1])
    specs, why = sig["pick"](CHAIN, c)
    assert why == "", why
    sc, sp, wc, wp = (x["strike"]["strike"] for x in specs)
    carry = c.ltp - S.parity(CHAIN)[1]
    assert sc == round((hi - carry) / 50) * 50 + 50 and sp == round((lo - carry) / 50) * 50 - 50
    assert wc == sc + 100 and wp == sp - 100
    # the filters: an open outside yesterday's range, a put/call ratio outside 0.7-1.4
    far = daily_rows(last=date(2026, 12, 28), start=24000, end=24200)
    assert "outside yesterday's range" in sig["pick"](CHAIN, _ctx(rows, c.now, far))[1]
    skew = copy.deepcopy(CHAIN)
    skew["summary"]["pcr_oi"] = 1.6
    assert "put/call" in sig["pick"](skew, c)[1]


def test_orb_skips_a_day_with_a_wide_gap_and_signals_a_breakout_of_the_range():
    s = S.ALL["opt-orb-30"]
    daily = daily_rows(end=F0)
    gap = history() + session(DAY, [F0 * 1.02] * 40)
    st = {}
    assert s.decide(_ctx(gap, ep(DAY, 9, 45, 3), daily), st) is None and "gap" in st["skipped"]
    path = [F0 + 40 * np.sin(i / 3) for i in range(30)] + [F0 + 20] * 5 + [F0 + 60] * 5  # a range of about 0.3%
    rows = history() + session(DAY, path)
    st = {}
    sig = None
    for i in range(30, 40):
        sig = s.decide(_ctx(rows, ep(DAY, 9, 15) + 60 * (i + 1) + 3, daily), st) or sig
    hi = max(r[2] for r in rows[-40:-10])
    assert sig and sig["dir"] == 1 and sig["expiry"] == "min_dte:2" and sig["under_target"] == pytest.approx(hi + (hi - min(r[3] for r in rows[-40:-10])))
    assert sig["prem_stop_pct"] == 0.35
    # its IV-rank filter is never skipped: without an IV rank its contract picker refuses
    specs, why = sig["pick"](CHAIN, _ctx(rows, ep(DAY, 9, 55, 3), daily))
    assert specs == [] and "IV-rank filter cannot be applied" in why


# --- the trial, a day at a time -----------------------------------------------------------------------------------------


def test_everything_starts_off_and_nothing_trades_until_switched_on():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = O.OptionsTrial(feed, FakeCache())
    run_day(tr, feed, to=(9, 30, 0))
    assert tr.books == {} and feed.reads["quotes"] == 0 and feed.reads["chain"] == 0
    assert tr.status["note"] == "no strategy of the options trial is switched on"


def test_the_920_straddle_sells_one_lot_a_leg_stops_a_leg_on_its_own_and_squares_off_at_1515():
    path = [F0] * 105 + list(np.linspace(F0, F0 + 160, 60)) + [F0 + 160] * 210  # up 160 points 11:00-12:00
    feed = FakeFeed(history() + session(DAY, path), daily_rows())
    tr = trial_with(feed, "opt-straddle-920-sl25")
    run_day(tr, feed)
    b = tr.books["opt-straddle-920-sl25"]
    assert b["position"] is None and len(b["trades"]) == 1
    t = b["trades"][0]
    ce, pe = sorted(t["legs"], key=lambda l: l["type"])
    assert ce["qty"] == pe["qty"] == 65 and ce["side"] == pe["side"] == "sell" and ce["strike"] == pe["strike"] == CHAIN["summary"]["atm_strike"]
    assert O.hhmm(O.minute_of(t["opened_at"])) == "09:20"
    assert ce["exit_reason"].startswith("leg stop") and ce["exit"] >= ce["stop"] == pytest.approx(ce["entry"] * 1.25, abs=0.01)
    assert pe["exit_reason"] == "time 15:15" and O.hhmm(O.minute_of(pe["exit_at"])) == "15:15"
    assert ce["entry"] <= ce["entry_bid"] + 1e-9  # sold into the bids
    assert t["net"] == pytest.approx(t["gross"] - t["charges"]) and t["charges"] > 4 * 20 and t["brokerage"] == 80
    summ = O.summary(b)
    assert summ["trades"] == 1 and summ["net"] == t["net"] and summ["daily"][0]["cumulative"] == t["net"]
    assert summ["statutory"] == pytest.approx(t["charges"] - 80, abs=0.02)


def test_the_iron_condor_enters_at_0945_on_the_expiry_day_with_four_legs_and_is_out_by_1430():
    path = [F0 + 30 * np.sin(i / 5) for i in range(375)]
    feed = FakeFeed(history(EXPIRY_DAY) + session(EXPIRY_DAY, path), daily_rows(last=date(2026, 12, 28), end=F0), day=EXPIRY_DAY)
    tr = trial_with(feed, "opt-iron-condor")
    run_day(tr, feed, frm=(9, 44, 0), to=(14, 35, 0), every=10)
    b = tr.books["opt-iron-condor"]
    assert b["position"] is None and len(b["trades"]) == 1, b["events"][-3:]
    t = b["trades"][0]
    assert O.hhmm(O.minute_of(t["opened_at"])) == "09:45" and len(t["legs"]) == 4 and t["expiry"] == "2026-12-29"
    sells = sorted(l["strike"] for l in t["legs"] if l["side"] == "sell")
    buys = sorted(l["strike"] for l in t["legs"] if l["side"] == "buy")
    assert buys == [sells[0] - 100, sells[1] + 100]
    assert t["exit_reason"].startswith("target") or t["exit_reason"] == "time 14:30"
    assert t["margin"] == pytest.approx(100 * 65 - (sum(l["entry"] for l in t["legs"] if l["side"] == "sell") - sum(l["entry"] for l in t["legs"] if l["side"] == "buy")) * 65, abs=1)


def test_a_stale_or_thin_contract_is_never_traded_and_the_entry_is_tried_again_in_its_window():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    atm = CHAIN["summary"]["atm_strike"]
    ce_key = next(r["ce"]["key"] for r in CHAIN["rows"] if r["strike"] == atm)
    feed.stale.add(ce_key)
    tr = trial_with(feed, "opt-straddle-920-sl25")
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 22, 0))
    b = tr.books["opt-straddle-920-sl25"]
    assert b["position"] is None and any("stale" in e["text"] for e in b["events"])
    feed.stale.clear()
    feed.depth = 10.0  # 50 a side in 5 levels: less than a lot
    run_day(tr, feed, frm=(9, 22, 5), to=(9, 23, 0))
    assert b["position"] is None and any("hold less than 65" in e["text"] for e in b["events"])
    feed.depth = 650.0
    run_day(tr, feed, frm=(9, 23, 5), to=(9, 24, 0))
    assert b["position"] is not None and O.hhmm(O.minute_of(b["position"]["opened_at"])) == "09:23"
    n = len([e for e in b["events"] if e["kind"] == "skip"])
    assert n <= 3  # said once each, not every look


def test_an_entry_the_book_s_capital_cannot_carry_is_refused(monkeypatch):
    monkeypatch.setattr(O, "CAPITAL", 50_000.0)
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, "opt-straddle-920-sl25")
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 30, 0))
    b = tr.books["opt-straddle-920-sl25"]
    assert b["position"] is None and b["trades"] == [] and any("insufficient capital" in e["text"] for e in b["events"])
    assert b["state"][DAY.isoformat()]["skips"] == 1  # final: not tried again every look


class MarginFeed(FakeFeed):
    """The fake market with Upstox's margin calculator: it answers `answer` (or raises `error`); every call is kept."""

    def __init__(self, *a, answer=None, error=None, **k) -> None:
        super().__init__(*a, **k)
        self.answer, self.error, self.asked = answer, error, []

    async def margin(self, legs):
        self.asked.append([dict(l) for l in legs])
        if self.error is not None:
            raise self.error
        return self.answer


UPSTOX_ANSWER = {"margins": [{"span_margin": 120000.0, "exposure_margin": 33000.0, "net_buy_premium": 0.0, "total_margin": 153000.0}] * 2,
                 "required_margin": 306000.0, "final_margin": 185000.0}


def test_a_sold_structure_is_checked_on_upstox_s_margin_calculator_and_blocks_its_final_margin():
    feed = MarginFeed(history() + session(DAY, [F0] * 375), daily_rows(), answer=UPSTOX_ANSWER)
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 21, 0))
    b = tr.books[SID]
    pos = b["position"]
    assert pos is not None and len(feed.asked) == 1
    asked = feed.asked[0]
    assert sorted(l["side"] for l in asked) == ["sell", "sell"] and all(l["qty"] == 65 and l["price"] > 0 and l["key"] for l in asked)  # both legs together
    assert pos["margin"] == 185000.0 and pos["margin_basis"] == "upstox" and pos["margin_how"] == O.UPSTOX_HOW
    up = pos["upstox_margin"]
    assert up == {"final": 185000.0, "required": 306000.0, "product": "I",
                  "legs": [{"span": 120000.0, "exposure": 33000.0, "premium": 0.0, "additional": 0.0, "total": 153000.0}] * 2}
    assert O.position_out(pos, tr.quotes)["upstox_margin"] == up and tr.status["margin"]["source"] == "upstox"
    run_day(tr, feed, frm=(9, 21, 5), to=(15, 25, 0), every=30)
    t = b["trades"][-1]
    assert t["margin"] == 185000.0 and t["margin_basis"] == "upstox" and t["upstox_margin"] == up and t["margin_how"] == O.UPSTOX_HOW
    row = O.day_report(b, tr.strats[SID], DAY.isoformat())["trades"][-1]
    assert row["upstox_margin"] == up and row["margin_how"] == O.UPSTOX_HOW and row["margin_basis"] == "upstox"
    assert len(feed.asked) == 1  # asked once, at the entry


def test_upstox_s_margin_is_what_the_capital_check_uses_and_a_larger_one_than_the_book_refuses_the_entry():
    feed = MarginFeed(history() + session(DAY, [F0] * 375), daily_rows(), answer={"margins": [], "required_margin": 700000.0, "final_margin": 650000.0})
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 30, 0))
    b = tr.books[SID]
    assert b["position"] is None and b["trades"] == []
    assert any("insufficient capital" in e["text"] and "Upstox's margin calculator" in e["text"] and "Rs 650," in e["text"] for e in b["events"])
    assert O.margin_for([{"side": "sell", "type": t, "qty": 65, "entry": 100.0, "strike": 25500.0} for t in ("CE", "PE")], F0)[0] < O.CAPITAL  # the estimate fits


def test_when_upstox_s_margin_cannot_be_read_the_estimate_is_used_and_the_trade_says_so():
    from app.market.upstox import UpstoxError

    feed = MarginFeed(history() + session(DAY, [F0] * 375), daily_rows(), error=UpstoxError("Upstox's margin calculator refused this token (401)", 401))
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 21, 0))
    pos = tr.books[SID]["position"]
    assert pos is not None and pos["margin_basis"] == "estimated" and pos["upstox_margin"] is None
    assert pos["margin"] == pytest.approx(O.margin_for(pos["legs"], pos["under_entry"])[0], abs=0.01)
    assert pos["margin_how"].startswith("estimated:") and "refused this server's token" in pos["margin_how"]
    assert tr.status["margin"]["source"] == "estimated" and "refused" in tr.status["margin"]["why"]
    legs, n = pos["legs"], len(feed.asked)
    assert n == 1
    assert asyncio.run(tr._upstox_margin(legs, feed.now + 60)) == (None, tr._margin_off_why) and len(feed.asked) == n  # not asked again soon
    feed.error, feed.answer = None, {"final_margin": 100000.0}
    up, why = asyncio.run(tr._upstox_margin(legs, feed.now + O.MARGIN_OFF_S + 1))
    assert up["final"] == 100000.0 and up["legs"] == [] and why is None and len(feed.asked) == n + 1
    for bad in ({"status": "error"}, {"final_margin": 0}, {"final_margin": "185000"}, {"final_margin": True}, None):
        feed.answer = bad
        assert asyncio.run(tr._upstox_margin(legs, feed.now + O.MARGIN_OFF_S + 2)) == (None, "Upstox's margin answer had no final margin")
    feed.error = RuntimeError("connection reset")
    up, why = asyncio.run(tr._upstox_margin(legs, feed.now + O.MARGIN_OFF_S + 3))
    assert up is None and "could not be read: connection reset" in why and tr._margin_off_until < feed.now + O.MARGIN_OFF_S + 3 + 60  # not switched off for long


def test_a_bought_option_alone_blocks_its_premium_and_upstox_is_not_asked():
    feed = MarginFeed(history() + session(DAY, [F0] * 375), daily_rows(), answer=UPSTOX_ANSWER)
    tr = trial_with(feed)
    legs = [{"key": "NSE_FO|1", "side": "buy", "type": "CE", "qty": 65, "entry": 120.0, "strike": 25500.0}]
    assert asyncio.run(tr._upstox_margin(legs, feed.now)) == (None, None) and feed.asked == []
    assert O.OptionsTrial._margin(legs, F0, None, None) == (pytest.approx(120.0 * 65), O.PREMIUM_HOW, "premium")
    plain = trial_with(FakeFeed(history() + session(DAY, [F0] * 375), daily_rows()))  # a feed without the calculator: the estimate, nothing said
    sold = [{**legs[0], "side": "sell"}]
    assert asyncio.run(plain._upstox_margin(sold, feed.now)) == (None, None)
    m, how, basis = O.OptionsTrial._margin(sold, F0, None, None)
    assert basis == "estimated" and how.startswith("estimated:") and "(" not in how.split(")")[-1]


def test_the_margin_check_asks_upstox_once_for_a_sample_iron_fly_and_saves_nothing():
    feed = MarginFeed(history() + session(DAY, [F0] * 375), daily_rows(),
                      answer={"margins": [{"total_margin": 1.0}] * 4, "required_margin": 310000.0, "final_margin": 48000.0})
    cache = LeaseCache()
    tr = trial_with(feed, cache=cache)
    before = copy.deepcopy(cache.d)
    out = asyncio.run(tr.margin_check(now=ep(DAY, 16, 0, 0)))
    assert out["ok"] is True and out["upstox"]["final"] == 48000.0 and out["upstox"]["required"] == 310000.0 and len(out["upstox"]["legs"]) == 4
    assert [l["side"] for l in out["legs"]] == ["sell", "sell", "buy", "buy"] and all(l["qty"] == 65 for l in out["legs"])
    sells = {l["symbol"].split()[-2] for l in out["legs"] if l["side"] == "sell"}
    assert len(sells) == 1 and out["estimate"] is not None and out["real_orders"] is False and out["paper_only"] is True
    assert len(feed.asked) == 1 and cache.d == before and all(not b.get("trades") for b in tr.books.values())
    feed.error = RuntimeError("Upstox's margin calculator refused this token (401)")
    bad = asyncio.run(tr.margin_check(now=ep(DAY, 16, 0, 5)))
    assert bad["ok"] is False and "refused this token" in bad["why"]


def test_the_calendar_of_24_dec_2026_and_the_next_expiry():
    """24 Dec 2026 is a Thursday (NSE's holiday is Christmas, Friday 25 Dec); the trial reads the exchange's own calendar
    at runtime and makes no entry until Upstox confirms the day. The nearest NIFTY expiry from 24 Dec is Tuesday 29 Dec
    (Upstox's expiry list on staging, 23 Dec), so the iron condor ("today") does not trade on 24 Dec."""
    d = date(2026, 12, 24)
    assert d.weekday() == 3 and date(2026, 12, 25).weekday() == 4
    for rule in ("nearest", "next_on_expiry_day", "min_dte:2"):
        assert O.pick_expiry(EXPIRIES, d, rule)["date"] == "2026-12-29"
    assert O.pick_expiry(EXPIRIES, d, "today") is None
    assert O.pick_expiry(EXPIRIES, date(2026, 12, 29), "today")["date"] == "2026-12-29"


def test_no_trade_on_a_holiday_or_before_the_calendar_is_confirmed():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    feed.calendar = (None, True)
    tr = trial_with(feed, "opt-straddle-920-sl25")
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 22, 0), every=30)
    assert tr.books["opt-straddle-920-sl25"]["position"] is None and "closed" in tr.status["note"] and feed.reads["quotes"] == 0
    feed2 = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    feed2.calendar = (feed2.calendar[0], False)  # regular hours assumed: the calendar could not be read
    tr2 = trial_with(feed2, "opt-straddle-920-sl25")
    run_day(tr2, feed2, frm=(9, 19, 0), to=(9, 22, 0))
    assert tr2.books["opt-straddle-920-sl25"]["position"] is None and not tr2.status["calendar"]["confirmed"]


def test_a_restart_never_trades_the_same_signal_twice_and_one_instance_holds_the_books():
    cache = FakeCache()
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, "opt-straddle-920-sl25", cache=cache)
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 21, 0))
    assert tr.books["opt-straddle-920-sl25"]["position"] is not None
    asyncio.run(tr.save(force=True))
    # a second instance (a deploy): waits while the first holds the lease
    tr2 = O.OptionsTrial(feed, cache)
    feed.now = ep(DAY, 9, 21, 5)
    asyncio.run(tr2.tick(feed.now))
    assert "another server instance" in tr2.status["note"]
    asyncio.run(tr.stop())  # the old instance stops: its lease is let go
    run_day(tr2, feed, frm=(9, 21, 10), to=(15, 25, 0), every=30)
    b = tr2.books["opt-straddle-920-sl25"]
    assert len(b["trades"]) == 1 and b["position"] is None  # the same straddle, closed at 15:15; no second entry


def test_switching_off_stops_entries_but_an_open_position_still_leaves_on_its_rules():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, "opt-straddle-920-sl25")
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 21, 0))
    asyncio.run(tr.set_on("opt-straddle-920-sl25", False, now=feed.now))
    run_day(tr, feed, frm=(9, 21, 5), to=(15, 25, 0), every=30)
    b = tr.books["opt-straddle-920-sl25"]
    assert len(b["trades"]) == 1 and b["trades"][0]["exit_reason"] == "time 15:15"
    assert O.status_of(tr, "opt-straddle-920-sl25", feed.now)["state"] == "off"


def test_all_sixteen_on_through_a_whole_day_leave_flat_with_every_trade_accounted_for():
    rng = np.random.default_rng(7)
    path = F0 + np.cumsum(rng.normal(0, 6, 375))
    feed = FakeFeed(history(level=F0) + session(DAY, path), daily_rows(end=F0))
    tr = trial_with(feed, *S.IDS)
    run_day(tr, feed, every=15)
    assert not tr.status["errors"]
    traded = 0
    for sid, b in tr.books.items():
        assert not [e for e in b["events"] if e["kind"] == "error"], (sid, b["events"][-3:])
        assert b["position"] is None, sid
        st = b["state"][DAY.isoformat()]
        assert len(b["trades"]) == st["trades"] <= S.ALL[sid].max_trades
        for t in b["trades"]:
            traded += 1
            assert t["net"] == pytest.approx(t["gross"] - t["charges"]) and t["exit_reason"]
            assert all(l["qty"] == 65 for l in t["legs"]) and O.minute_of(t["closed_at"]) <= O.FLAT_MIN
    assert traded >= 3  # at least the timed ones (the straddles, the iron fly)
    assert feed.reads["chain"] < 60  # the chain is read for entries only


# --- stops, exits and gaps (the review of 23 Dec: P0) -----------------------------------------------------------------


SID = "opt-straddle-920-sl25"


class _BuyCall(S.Strategy):
    """A harness strategy (never in the trial): buys the at-the-money call at 09:30 with a futures stop and target."""

    sid, name, short, verified = "t-buy-call", "harness", "harness", "experimental"

    def __init__(self, stop: float, target: float = None) -> None:
        self.stop_at, self.target_at = stop, target

    def decide(self, c, st):
        if c.minute >= 9 * 60 + 30 and not st.get("done"):
            st["done"] = True
            return {"why": "harness", "legs": [{"type": "CE", "side": "buy", "strike": {"atm": 0}}], "dir": 1, "expiry": "nearest",
                    "under_stop": self.stop_at, "under_target": self.target_at}
        return None


def test_no_exit_price_is_made_up_at_1515_when_a_leg_has_no_quote_and_it_closes_at_the_next_executable_one():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(15, 14, 55))
    b = tr.books[SID]
    keys = [l["key"] for l in b["position"]["legs"]]
    feed.dead.update(keys)  # neither leg has a quote at 15:15
    run_day(tr, feed, frm=(15, 15, 0), to=(15, 16, 0))
    assert b["position"] is not None and b["trades"] == []
    assert all(l.get("exit") is None and l["closing"] == "time 15:15" for l in b["position"]["legs"])
    assert O.status_of(tr, SID, feed.now)["label"] == "Exit pending"
    waits = [e for e in b["events"] if "no price is made up" in e["text"]]
    assert len(waits) == 2  # said once a leg, not every look
    out = O.position_out(b["position"], tr.quotes)
    assert all(l["closing"] for l in out["legs"])
    feed.dead.clear()
    run_day(tr, feed, frm=(15, 16, 5), to=(15, 16, 5))
    assert b["position"] is None and len(b["trades"]) == 1
    t = b["trades"][0]
    assert t["exit_reason"] == "time 15:15" and all(l["exit_at"] == ep(DAY, 15, 16, 5) for l in t["legs"])
    for l in t["legs"]:  # bought back at the book's offer at that moment
        assert l["exit"] == pytest.approx(feed.q(l["key"]).asks[0][0])
    assert t["net"] == pytest.approx(t["gross"] - t["charges"])


def test_a_leg_with_no_offer_waits_and_the_other_leg_s_rules_go_on():
    path = [F0] * 105 + [F0 + 300] * 270  # a gap up at 11:00: the call's stop is crossed
    feed = FakeFeed(history() + session(DAY, path), daily_rows())
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(10, 59, 55))
    b = tr.books[SID]
    ce = next(l for l in b["position"]["legs"] if l["type"] == "CE")
    feed.no_ask.add(ce["key"])  # nobody offers the call: it cannot be bought back
    run_day(tr, feed, frm=(11, 0, 5), to=(11, 2, 0))
    assert ce["key"] in [l["key"] for l in b["position"]["legs"] if l.get("exit") is None]
    leg = next(l for l in b["position"]["legs"] if l["type"] == "CE")
    assert leg["closing"].startswith("leg stop") and leg.get("exit") is None  # the stop is decided, its exit waits
    feed.no_ask.clear()
    run_day(tr, feed, frm=(11, 2, 5), to=(11, 2, 5))
    leg = next(l for l in b["position"]["legs"] if l["type"] == "CE")
    assert leg["exit"] == pytest.approx(feed.q(leg["key"]).asks[0][0]) and leg["exit_at"] == ep(DAY, 11, 2, 5)
    run_day(tr, feed, frm=(11, 2, 10), to=(15, 25, 0), every=30)
    t = b["trades"][0]
    assert next(l for l in t["legs"] if l["type"] == "PE")["exit_reason"] == "time 15:15"


def test_a_manual_exit_closes_every_open_leg_at_the_next_look_at_its_book_s_price_and_is_marked_manual():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(10, 0, 0))
    b = tr.books[SID]
    assert b["position"] is not None
    with pytest.raises(ValueError):
        asyncio.run(tr.request_exit("opt-iron-fly"))  # it holds nothing
    ce = next(l for l in b["position"]["legs"] if l["type"] == "CE")
    feed.no_ask.add(ce["key"])  # nobody offers the call for a moment
    feed.now = ep(DAY, 10, 0, 2)
    out = asyncio.run(tr.request_exit(SID, now=feed.now))
    assert out["position"] == b["position"]["id"] and O.position_out(b["position"], tr.quotes)["manual_exit"] == feed.now
    assert all(l.get("exit") is None for l in b["position"]["legs"])  # nothing is closed by the request itself
    run_day(tr, feed, frm=(10, 0, 5), to=(10, 0, 5))
    pos = b["position"]
    pe = next(l for l in pos["legs"] if l["type"] == "PE")
    assert pe["exit_reason"] == O.MANUAL_EXIT and pe["exit"] == pytest.approx(feed.q(pe["key"]).asks[0][0])  # bought back at the offer
    leg = next(l for l in pos["legs"] if l["type"] == "CE")
    assert leg.get("exit") is None and leg["closing"] == O.MANUAL_EXIT  # no offer: it waits, no price is made up
    assert O.status_of(tr, SID, feed.now)["label"] == "Exit pending"
    feed.no_ask.clear()
    run_day(tr, feed, frm=(10, 0, 10), to=(10, 0, 10))
    assert b["position"] is None
    t = b["trades"][-1]
    assert t["manual"] is True and t["exit_reason"] == O.MANUAL_EXIT and t["net"] == pytest.approx(t["gross"] - t["charges"])
    row = O.day_report(b, tr.strats[SID], DAY.isoformat())["trades"][-1]
    assert row["manual"] is True and row["time_exit"] == "15:15" and row["exit_reason"] == O.MANUAL_EXIT
    assert any("manual exit asked" in e["text"] for e in b["events"]) and tr.is_on(SID)  # the strategy stays on
    run_day(tr, feed, frm=(10, 0, 15), to=(15, 25, 0), every=30)
    assert len(b["trades"]) == 1  # one 9:20 straddle a day: no second entry after the manual exit


def test_a_price_gap_through_a_stop_fills_at_the_next_executable_price_never_at_the_stop():
    path = [F0] * 105 + [F0 + 300] * 270  # NIFTY jumps 300 points in one minute
    feed = FakeFeed(history() + session(DAY, path), daily_rows())
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(11, 0, 5))
    b = tr.books[SID]
    ce = next(l for l in b["position"]["legs"] if l["type"] == "CE")
    assert ce["exit_reason"].startswith("leg stop") and ce["exit_at"] == ep(DAY, 11, 0, 0)  # the first look after the jump
    assert ce["exit"] == pytest.approx(feed.q(ce["key"]).asks[0][0]) and ce["exit"] > ce["stop"] * 1.5  # the gap's price, worse than the stop


def test_a_futures_stop_touched_between_looks_is_caught_on_the_finished_1_minute_bar():
    rows = history() + session(DAY, [F0] * 375)
    i = len(rows) - 375 + 45  # the 10:00 bar dips 40 points and closes back at F0: no look sees the dip
    rows[i][3] = F0 - 40
    feed = FakeFeed(rows, daily_rows())
    strat = _BuyCall(stop=F0 - 20)
    tr = trial_with(feed, strat.sid, strategies={strat.sid: strat})
    run_day(tr, feed, frm=(9, 30, 30), to=(10, 1, 0), every=60)  # looks at hh:mm:30, each sees the last trade at F0
    b = tr.books[strat.sid]
    assert b["position"] is not None  # the 10:00 bar has not finished yet
    run_day(tr, feed, frm=(10, 1, 30), to=(10, 1, 30))
    assert b["position"] is None
    t = b["trades"][0]
    assert "10:00" in t["exit_reason"] and "1-minute bar" in t["exit_reason"] and t["legs"][0]["exit_at"] == ep(DAY, 10, 1, 30)
    assert t["legs"][0]["exit"] == pytest.approx(feed.q(t["legs"][0]["key"]).bids[0][0])  # the bid then, not a price at the stop


def test_a_leg_stop_crossed_during_a_quote_outage_is_caught_on_the_leg_s_own_bars():
    up = list(np.linspace(F0, F0 + 250, 10)) + list(np.linspace(F0 + 250, F0, 20))  # 11:00-11:30 up and back
    path = [F0] * 105 + up + [F0] * (375 - 105 - len(up))
    feed = FakeFeed(history() + session(DAY, path), daily_rows())
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(10, 59, 55))
    b = tr.books[SID]
    ce = next(l for l in b["position"]["legs"] if l["type"] == "CE")
    feed.fail_quotes = True  # no quote is read 11:00-11:35 (the market data service fails)
    run_day(tr, feed, frm=(11, 0, 0), to=(11, 35, 0))
    # the look goes on without quotes (Phase 3: exits are still checked on the bars and time rules); no price is made up
    assert tr.status.get("quotes_failed_at") and ce.get("exit") is None
    feed.fail_quotes = False
    run_day(tr, feed, frm=(11, 35, 5), to=(11, 35, 5))
    assert feed.reads["leg_bars"] >= 1
    assert ce["exit_reason"].startswith("leg stop") and "while prices were not read" in ce["exit_reason"]
    assert ce["exit_at"] == ep(DAY, 11, 35, 5) and ce["exit"] == pytest.approx(feed.q(ce["key"]).asks[0][0])
    pe = next(l for l in b["position"]["legs"] if l["type"] == "PE")
    assert pe.get("exit") is None  # its own stop was never crossed


def test_without_a_futures_quote_nothing_is_entered_but_open_positions_are_still_checked():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    feed.dead.add(FUT)
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 25, 0))
    assert tr.books[SID]["position"] is None  # no futures quote: no entry
    feed.dead.clear()
    run_day(tr, feed, frm=(9, 25, 5), to=(15, 0, 0), every=30)
    assert tr.books[SID]["position"] is not None
    feed.dead.add(FUT)  # the futures' quote goes missing for the rest of the day
    run_day(tr, feed, frm=(15, 0, 30), to=(15, 16, 0), every=30)
    b = tr.books[SID]
    assert b["position"] is None and b["trades"][0]["exit_reason"] == "time 15:15"  # its square-off still happened


def test_a_stop_crossed_while_the_server_was_down_is_caught_after_the_restart():
    up = list(np.linspace(F0, F0 + 250, 10)) + list(np.linspace(F0 + 250, F0, 20))
    path = [F0] * 105 + up + [F0] * (375 - 105 - len(up))
    cache = LeaseCache()
    feed = FakeFeed(history() + session(DAY, path), daily_rows())
    tr = trial_with(feed, SID, cache=cache)
    run_day(tr, feed, frm=(9, 19, 0), to=(10, 59, 55))
    asyncio.run(tr.stop())  # down 11:00-11:40 (a deploy, a crash after its last save)
    tr2 = O.OptionsTrial(feed, cache)
    run_day(tr2, feed, frm=(11, 40, 0), to=(11, 40, 0))
    ce = next(l for l in tr2.books[SID]["position"]["legs"] if l["type"] == "CE")
    assert "while prices were not read" in ce["exit_reason"] and ce["exit_at"] == ep(DAY, 11, 40, 0)
    assert ce["exit"] == pytest.approx(feed.q(ce["key"]).asks[0][0])  # its offer when the server was back, not the stop
    assert len(tr2.books[SID]["trades"]) == 0 and tr2.books[SID]["state"][DAY.isoformat()]["trades"] == 1  # the same position, not a new entry


def test_a_structure_whose_last_leg_is_rejected_is_unwound_at_once_and_accounted_as_a_trade():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    feed.fail_single_at = 4  # the iron fly's legs go one by one, hedges first: the second sale gets no quote
    tr = trial_with(feed, "opt-iron-fly")
    run_day(tr, feed, frm=(9, 34, 0), to=(9, 35, 5))
    b = tr.books["opt-iron-fly"]
    assert b["position"] is None and len(b["trades"]) == 1  # never left unhedged after the look
    t = b["trades"][0]
    assert t["incomplete"].startswith("entry not completed: no quote for NIFTY") and len(t["legs"]) == 3
    assert [l["side"] for l in t["legs"]] == ["buy", "buy", "sell"]  # the hedges first
    assert all(l["exit_at"] == t["opened_at"] and "filled legs closed" in l["exit_reason"] for l in t["legs"])  # the same look
    for l in t["legs"]:
        q = feed.q(l["key"])
        assert l["exit"] == pytest.approx(q.bids[0][0] if l["side"] == "buy" else q.asks[0][0])
        assert l["charges"] == pytest.approx(O.order_charges(l["side"], l["entry"] * 65)["total"]
                                             + O.order_charges("sell" if l["side"] == "buy" else "buy", l["exit"] * 65)["total"], abs=0.02)
    assert t["net"] == pytest.approx(t["gross"] - t["charges"]) and t["net"] < 0  # the spread and the charges, paid
    assert b["charges"] == pytest.approx(t["charges"]) and b["realized"] == t["net"]
    assert any("entry not completed" in r["why"] for r in b["rejected"][DAY.isoformat()])
    assert O.summary(b)["incomplete_entries"] == 1
    run_day(tr, feed, frm=(9, 35, 10), to=(10, 0, 0))
    assert len(b["trades"]) == 1  # one a day, as its rule


def test_expired_legs_are_settled_at_their_intrinsic_value_on_the_expiry_day_s_close():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows(last=date(2026, 12, 22)))
    tr = trial_with(feed, "opt-iron-fly")
    run_day(tr, feed, frm=(9, 34, 0), to=(9, 35, 5))
    b = tr.books["opt-iron-fly"]
    pos = b["position"]
    for l in pos["legs"]:  # as if its exits found no bid / offer on its expiry day, 22 Dec
        l["closing"] = "time 15:15"
    pos["expiry"] = "2026-12-22"
    feed.spot_prev = 25600.0  # NIFTY's close on 22 Dec, read as the index's previous close on 23 Dec
    run_day(tr, feed, frm=(9, 35, 10), to=(9, 35, 10))
    assert b["position"] is None
    t = b["trades"][0]
    for l in t["legs"]:
        intrinsic = max(0.0, 25600.0 - l["strike"]) if l["type"] == "CE" else max(0.0, l["strike"] - 25600.0)
        assert l["exit"] == pytest.approx(intrinsic) and l["exit_reason"].startswith("expired")
    assert t["net"] == pytest.approx(t["gross"] - t["charges"])


def test_the_orb_is_blocked_until_its_iv_history_exists_and_its_rules_are_unchanged():
    s = S.ALL["opt-orb-30"]
    assert s.blocked({"iv_days": 10}).startswith("WAITING_FOR_IV_HISTORY") and s.blocked({"iv_days": 252}) is None
    assert any(p.startswith("WAITING_FOR_IV_HISTORY") for p in s.pending) and s.version == 1 and s.IVR == 0.80 and s.IVR_N == 252
    assert all(S.ALL[x].blocked({"iv_days": 0}) is None for x in S.IDS if x != "opt-orb-30")
    path = [F0 + 40 * np.sin(i / 3) for i in range(30)] + [F0 + 20] * 5 + [F0 + 60] * 340  # a breakout of the range
    feed = FakeFeed(history() + session(DAY, path), daily_rows(end=F0))
    cache = LeaseCache()
    cache.d[O.IV_KEY] = {"2026-12-22": 0.12}
    tr = trial_with(feed, "opt-orb-30", cache=cache)
    run_day(tr, feed, frm=(9, 44, 0), to=(10, 30, 0))
    b = tr.books["opt-orb-30"]
    assert b["trades"] == [] and b["position"] is None and feed.reads["chain"] == 0
    st = O.status_of(tr, "opt-orb-30", feed.now)
    assert st["state"] == "blocked" and st["label"] == "Waiting for IV history" and "1 are recorded" in st["text"]
    assert len([e for e in b["events"] if e["kind"] == "blocked"]) == 1


def test_sixteen_books_of_rs_5_lakh_each_one_lot_a_leg_and_independent():
    rng = np.random.default_rng(11)
    feed = FakeFeed(history(level=F0) + session(DAY, F0 + np.cumsum(rng.normal(0, 6, 375))), daily_rows(end=F0))
    tr = trial_with(feed, *S.IDS)
    run_day(tr, feed, every=15)
    assert sorted(tr.books) == sorted(S.IDS) and len(S.IDS) == 16
    assert O.CAPITAL == 500_000.0 and O.LOTS == 1
    for sid, b in tr.books.items():
        assert b["capital"] == O.CAPITAL and b["sid"] == sid
        assert b["realized"] == pytest.approx(sum(t["net"] for t in b["trades"]), abs=0.01) if b["trades"] else b["realized"] == 0.0
        assert all(l["qty"] == t["lot_size"] * 1 == 65 for t in b["trades"] for l in t["legs"])
        assert O.summary(b)["value"] == pytest.approx(O.CAPITAL + sum(t["net"] for t in b["trades"]), abs=0.05)
    total = sum(O.summary(b)["value"] for b in tr.books.values())
    assert total == pytest.approx(16 * O.CAPITAL + sum(t["net"] for b in tr.books.values() for t in b["trades"]), abs=1)


def test_the_day_report_has_each_trade_s_entry_exit_stop_target_pnl_charges_hold_and_refusals():
    feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
    atm = CHAIN["summary"]["atm_strike"]
    feed.stale.add(next(r["ce"]["key"] for r in CHAIN["rows"] if r["strike"] == atm))
    tr = trial_with(feed, SID)
    run_day(tr, feed, frm=(9, 19, 0), to=(9, 21, 0))
    feed.stale.clear()
    run_day(tr, feed, frm=(9, 21, 5), to=(15, 25, 0), every=30)
    rep = O.day_report(tr.books[SID], S.ALL[SID], DAY.isoformat())
    assert rep["count"] == 1 and rep["started"] and rep["win_rate"] in (0.0, 100.0)
    row = rep["trades"][0]
    assert row["entry_time"] == "09:21" and row["exit_time"] == "15:15" and not row["open"]
    assert "leg stops" in row["stop_loss"] and row["target"] is None  # the 9:20 straddle has no target
    assert row["net"] == pytest.approx(row["gross"] - row["charges"]) and row["held_min"] > 0
    assert all(l["entry"] and l["exit"] and l["stop"] for l in row["legs"])
    assert rep["net"] == row["net"] and rep["day_drawdown"] <= 0 and rep["book_drawdown"] <= 0
    assert any("stale" in r["why"] for r in rep["rejected"])
    empty = O.day_report(None, S.ALL["opt-iron-fly"], DAY.isoformat())
    assert empty["count"] == 0 and empty["started"] is False


# --- MongoDB: the books, the lease, a restart -------------------------------------------------------------------------


def test_the_books_live_on_mongodb_and_a_restart_goes_on_from_them():
    async def go():
        cache = store.Cache()
        feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
        tr = O.OptionsTrial(feed, cache)
        await tr.set_on(SID, True, now=feed.now)
        for t in np.arange(ep(DAY, 9, 19, 0), ep(DAY, 9, 21, 0), 5.0):
            feed.now = float(t)
            await tr.tick(float(t))
        assert tr.books[SID]["position"] is not None
        await tr.stop()  # a deploy: the old instance saves and lets its lease go
        lease = await cache.get(O.LEASE_KEY)
        assert lease["owner"] is None
        tr2 = O.OptionsTrial(feed, store.Cache())
        for t in np.arange(ep(DAY, 9, 21, 5), ep(DAY, 15, 25, 0), 30.0):
            feed.now = float(t)
            await tr2.tick(float(t))
        b = await store.Cache().get(O.BOOK_KEY + SID)
        assert len(b["trades"]) == 1 and b["position"] is None and b["trades"][0]["exit_reason"] == "time 15:15"
        assert (await store.Cache().get(O.SWITCH_KEY))[SID]["on"] is True
        return True

    assert run(go())


def test_the_lease_on_mongodb_is_atomic_two_instances_never_both_hold_it():
    async def go():
        c = store.Cache()
        res = await asyncio.gather(*(c.take_lease("optrial:test-lease", f"inst-{i}", 1000.0, 1030.0) for i in range(8)))
        assert sum(res) == 1
        holder = (await c.get("optrial:test-lease"))["owner"]
        assert await c.take_lease("optrial:test-lease", holder, 1010.0, 1040.0)  # its owner renews
        assert not await c.take_lease("optrial:test-lease", "other", 1020.0, 1050.0)  # still held
        assert await c.take_lease("optrial:test-lease", "other", 1041.0, 1071.0)  # expired: taken over
        await c.release_lease("optrial:test-lease", holder)  # not its owner any more: nothing changes
        assert (await c.get("optrial:test-lease"))["owner"] == "other"
        await c.release_lease("optrial:test-lease", "other")
        assert (await c.get("optrial:test-lease"))["owner"] is None
        return True

    assert run(go())


def test_two_instances_racing_on_mongodb_trade_the_books_once():
    async def go():
        feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
        a, b = O.OptionsTrial(feed, store.Cache()), O.OptionsTrial(feed, store.Cache())
        await a.set_on(SID, True, now=feed.now)
        for t in np.arange(ep(DAY, 9, 19, 0), ep(DAY, 9, 25, 0), 5.0):
            feed.now = float(t)
            await asyncio.gather(a.tick(float(t)), b.tick(float(t)))
        bk = await store.Cache().get(O.BOOK_KEY + SID)
        held = [x for x in (a, b) if x.status.get("lease") == "this instance"]
        assert len(held) == 1
        assert bk["state"][DAY.isoformat()]["trades"] == 1 and len([e for e in bk["events"] if e["kind"] == "entry"]) == 1
        return True

    assert run(go())


# --- the routes -------------------------------------------------------------------------------------------------------


def test_the_options_trial_routes(client):
    r = client.get("/v1/trading/options-trial", headers=KEY).json()
    assert len(r["strategies"]) == 16 and r["on"] == 0 and r["paper_only"] and r["real_orders"] is False
    assert [row["status"] for row in r["comparison"]] == ["Off"] * 16 and r["comparison"][0]["lots"] == 1
    assert client.get("/v1/trading/options-trial", headers={}).status_code in (401, 403)
    r = client.post("/v1/trading/options-trial/opt-iron-fly/switch", json={"on": True}, headers=KEY).json()
    assert r["on"] is True
    d = client.get("/v1/trading/options-trial/opt-iron-fly", headers=KEY).json()
    assert d["on"] and d["book"]["trades"] == 0 and d["book"]["capital"] == O.CAPITAL and d["verified"] == "partly"
    assert d["status"]["label"] == "On" and d["source_status"] == "SOURCE VERIFICATION PENDING"
    assert client.post("/v1/trading/options-trial/switch-all", json={"on": True}, headers=KEY).status_code == 400
    assert client.post("/v1/trading/options-trial/switch-all", json={"on": False, "confirm": True}, headers=KEY).json()["on"] is False
    assert client.get("/v1/trading/options-trial", headers=KEY).json()["on"] == 0
    assert client.post("/v1/trading/options-trial/opt-iron-fly/reset", json={}, headers=KEY).status_code == 400
    r = client.post("/v1/trading/options-trial/opt-iron-fly/reset", json={"confirm": True}, headers=KEY).json()
    assert r["archived"]
    assert len(client.get("/v1/trading/options-trial/opt-iron-fly", headers=KEY).json()["archived"]) == 1
    assert client.get("/v1/trading/options-trial/nope", headers=KEY).status_code == 404
    assert client.get("/v1/trading/options-trial", headers=KEY).json()["can_exit"] is False  # no trial runs in the test app
    assert client.post("/v1/trading/options-trial/opt-iron-fly/exit", json={}, headers=KEY).status_code == 400
    r = client.post("/v1/trading/options-trial/opt-iron-fly/exit", json={"confirm": True}, headers=KEY)
    assert r.status_code == 409 and "not running the options trial" in r.json()["detail"]
    assert client.post("/v1/trading/options-trial/nope/exit", json={"confirm": True}, headers=KEY).status_code == 404
    assert client.get("/v1/trading/options-trial/margin-check", headers=KEY).status_code == 409  # no running trial here (not a strategy id)


def test_the_daily_summary_route():
    async def seed():
        feed = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())
        tr = O.OptionsTrial(feed, store.Cache())
        await tr.set_on(SID, True, now=feed.now)
        for t in np.arange(ep(DAY, 9, 19, 0), ep(DAY, 15, 25, 0), 30.0):
            feed.now = float(t)
            await tr.tick(float(t))
        await tr.stop()

    run(seed())
    app = create_app(services=fakes.services(llm=fakes.ScriptLLM(), ml=fakes.FakeML()), run_scheduler=False)
    with TestClient(app) as client:
        r = client.get("/v1/trading/options-trial/daily", params={"day": DAY.isoformat()}, headers=KEY)
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["day"] == DAY.isoformat() and len(d["strategies"]) == 16 and d["paper_only"] and d["real_orders"] is False
        row = next(x for x in d["strategies"] if x["id"] == SID)
        assert row["count"] == 1 and row["trades"][0]["entry_time"] == "09:20" and row["trades"][0]["exit_time"] == "15:15"
        assert {"gross", "charges", "net", "win_rate", "day_drawdown", "book_drawdown", "avg_hold_min", "rejected"} <= set(row)
        assert d["total"]["count"] == 1 and d["total"]["net"] == row["net"] and DAY.isoformat() in d["days"]
        orb = next(x for x in d["strategies"] if x["id"] == "opt-orb-30")
        assert orb["started"] is False and orb["status"]["state"] == "off"
        assert client.get("/v1/trading/options-trial/daily", params={"day": "24-12-2026"}, headers=KEY).status_code == 400
        assert client.get("/v1/trading/options-trial/daily", headers={}).status_code in (401, 403)
        ov = client.get("/v1/trading/options-trial", headers=KEY).json()
        assert ov["running"] is False  # the test app runs no scheduler: nothing trades from the routes


def test_no_options_trial_path_can_place_modify_or_cancel_an_order(monkeypatch, client):
    """Every broker's order calls and every HTTP write raise: a whole day of all sixteen and every route still work."""
    from app.trading import broker
    import httpx

    async def aboom(*a, **k):
        raise AssertionError("an order or an HTTP write was attempted")

    for cls in (broker.PaperBroker, broker.UpstoxBroker, broker.ShutBroker):
        for m in ("place", "modify", "cancel"):
            monkeypatch.setattr(cls, m, aboom)
    for m in ("post", "put", "patch", "delete"):  # the server's HTTP calls are async (httpx.AsyncClient); the test client is not
        monkeypatch.setattr(httpx.AsyncClient, m, aboom)
    rng = np.random.default_rng(5)
    feed = FakeFeed(history(level=F0) + session(DAY, F0 + np.cumsum(rng.normal(0, 8, 375))), daily_rows(end=F0))
    tr = trial_with(feed, *S.IDS)
    run_day(tr, feed, every=15)
    assert not tr.status["errors"] and sum(len(b["trades"]) for b in tr.books.values()) >= 3
    for path, body in (("/v1/trading/options-trial/opt-iron-fly/switch", {"on": True}), ("/v1/trading/options-trial/switch-all", {"on": False, "confirm": True}),
                       ("/v1/trading/options-trial/opt-iron-fly/reset", {"confirm": True})):
        assert client.post(path, json=body, headers=KEY).status_code == 200
    for path in ("/v1/trading/options-trial", "/v1/trading/options-trial/opt-iron-fly", "/v1/trading/options-trial/daily"):
        assert client.get(path, headers=KEY).status_code == 200
    assert client.post("/v1/trading/options-trial/opt-iron-fly/exit", json={"confirm": True}, headers=KEY).status_code == 409  # refused, nothing sent
    feed2 = FakeFeed(history() + session(DAY, [F0] * 375), daily_rows())  # the owner's manual exit: paper, through the same exits
    tr2 = trial_with(feed2, SID)
    run_day(tr2, feed2, frm=(9, 19, 0), to=(10, 0, 0))
    asyncio.run(tr2.request_exit(SID, now=feed2.now))
    run_day(tr2, feed2, frm=(10, 0, 5), to=(10, 0, 5))
    assert tr2.books[SID]["position"] is None and tr2.books[SID]["trades"][-1]["manual"] is True and not tr2.status["errors"]


def test_the_live_feed_only_reads_market_data():
    """UpstoxFeed's every call: the market data client's reads (GET) and its margin calculator, never anything else (the
    client itself refuses any other request that is not a read: test_upstox)."""
    calls = []

    class Market:
        _timings = {DAY: True}

        async def index_future(self, u):
            calls.append(("index_future", u))
            return {"key": FUT}

        async def full_quotes(self, keys):
            calls.append(("full_quotes", tuple(keys)))
            return {}

        async def key_bars(self, key, interval, days, name="", today_ttl=0):
            calls.append(("key_bars", key))
            return []

        async def _get(self, path, params=None, timeout=20.0):
            calls.append(("GET", path))
            return {"candles": []}

        async def timings(self, day):
            calls.append(("timings", day))
            return None

        async def margin(self, legs, product="I"):
            calls.append(("margin", product, tuple(l["key"] for l in legs)))
            return {"final_margin": 1.0}

    class Options:
        async def expiries(self, u):
            calls.append(("expiries", u))
            return {"expiries": []}

        async def chain(self, u, e):
            calls.append(("chain", e))
            return {}

    f = O.UpstoxFeed(Market(), Options())

    async def go():
        await f.future()
        await f.quotes(["NSE_FO|1"])
        await f.bars(FUT, "x")
        await f.daily(FUT, DAY)
        await f.today_bars("NSE_FO|1")
        assert (await f.timings(DAY))[1] is True and (await f.timings(date(2026, 12, 24)))[1] is False
        await f.expiries()
        await f.chain("2026-12-29")
        await f.margin([{"key": "NSE_FO|1", "qty": 65, "side": "sell", "price": 100.0}])

    asyncio.run(go())
    gets = [c[1] for c in calls if c[0] == "GET"]
    assert gets and all(g.startswith("/v3/historical-candle/") for g in gets)
    assert {c[0] for c in calls} <= {"index_future", "full_quotes", "key_bars", "GET", "timings", "expiries", "chain", "margin"}
    assert ("margin", "I", ("NSE_FO|1",)) in calls  # Upstox's margin calculator, intraday: it computes, it places nothing
    from app.market import upstox

    assert not [n for n in dir(upstox.UpstoxMarketData) if n.lower().startswith(("_post", "post", "_put", "place", "order"))]


def test_nothing_in_the_options_trial_can_reach_the_broker():
    import app.routes.opt_trial as routes
    for mod in (O, S, routes):
        src = Path(mod.__file__).read_text()
        assert "broker" not in src.replace("brokerage", "").replace("the broker);", "").replace("the broker's figure", "").replace("what a broker asks", "")
        assert "place_order" not in src and "real_orders\": True" not in src
    assert costs.charges  # the costs module is the only trading module the engine uses for money
