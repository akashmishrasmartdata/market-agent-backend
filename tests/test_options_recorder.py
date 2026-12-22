"""The option chain recorder and the stricter contract checks (owner's review of 22 Dec 2026, P1 options)."""

import asyncio
import time
from datetime import datetime, timedelta

from app.intelligence import options_intelligence as oi
from app.intelligence import options_recorder as rec
from app.intelligence.base import IST
from app.market.options import analyse


class MemCache:
    def __init__(self):
        self.d = {}

    async def get(self, k):
        return self.d.get(k)

    async def put(self, k, v):
        self.d[k] = v

    async def prefix(self, p):
        return {k: v for k, v in self.d.items() if k.startswith(p)}

    async def drop_prefix(self, p, keep=()):
        gone = [k for k in self.d if k.startswith(p) and k not in set(keep)]
        for k in gone:
            del self.d[k]
        return len(gone)


def _rows(spot=26000.0, step=50.0, n=21):
    out = []
    for i in range(n):
        k = spot + (i - n // 2) * step
        side = lambda ltp, iv: {"instrument_key": f"NSE_FO|{int(k)}", "market_data": {"ltp": ltp, "close_price": ltp, "oi": 6500.0 * (1 + i), "prev_oi": 6500.0 * i,  # noqa: E731
                                                                                       "volume": 1000.0, "bid_price": ltp - 0.5, "ask_price": ltp + 0.5, "bid_qty": 650, "ask_qty": 975},
                                "option_greeks": {"iv": iv, "delta": 0.5, "gamma": 0.001, "theta": -12.0, "vega": 10.0}}
        out.append({"strike_price": k, "underlying_spot_price": spot, "call_options": side(max(1.0, spot - k + 100), 12.0), "put_options": side(max(1.0, k - spot + 100), 13.0)})
    return out


class FakeOptions:
    def __init__(self):
        self.n = 0

    async def chain(self, name, expiry=None):
        self.n += 1
        exp = (datetime.now(IST).date() + timedelta(days=6))
        c = analyse(_rows(), exp, datetime.now(IST))
        return {"underlying": name, "expiry": exp.isoformat(), "lot_size": 65, "as_of": f"t{self.n}", **c}


class FakeMarket:
    FUT = "NSE_FO|FUT1"

    def __init__(self, oi=1.2e7, ltp=26050.0):
        self.oi, self.ltp = oi, ltp

    async def index_future(self, u):
        return {"key": self.FUT, "contract": f"{u} FUT", "lot_size": 65}

    async def full_quotes(self, keys):
        out = {}
        for k in keys:
            if k == rec.VIX_KEY:
                out[k] = {"last_price": 14.2}
            elif k == self.FUT:
                out[k] = {"last_price": self.ltp, "oi": self.oi, "ohlc": {"close": self.ltp - 20}}
        return out


def _at(day: str, hhmm: str) -> float:
    return datetime.fromisoformat(f"{day}T{hhmm[:2]}:{hhmm[2:]}:00+05:30").timestamp()


def test_the_recorder_keeps_snapshots_iv_futures_oi_and_vix():
    cache, opts = MemCache(), FakeOptions()
    r = rec.Recorder(opts, FakeMarket(), cache, underlyings=("NIFTY",))
    day = "2026-12-21"
    out = asyncio.run(r.record_once(_at(day, "1000")))
    assert out["NIFTY"]["ok"] and out["NIFTY"]["strikes"] == 2 * rec.STRIKES_EACH_SIDE + 1
    snap = cache.d[f"{rec.SNAP_KEY}NIFTY:{day}:1000"]
    leg = snap["strikes"][rec.STRIKES_EACH_SIDE]["ce"]
    assert snap["vix"] == 14.2 and snap["atm_strike"] == 26000.0 and snap["lot_size"] == 65
    assert leg["bid"] and leg["ask"] and leg["bid_qty"] == 650 and leg["ask_qty"] == 975 and leg["spread_pct"] > 0
    assert {"oi", "chg_oi", "volume", "iv", "delta", "gamma", "theta", "vega"} <= set(leg)
    asyncio.run(r.record_once(_at(day, "1005")))
    assert len(cache.d[f"{rec.IV_INTRADAY_KEY}NIFTY:{day}"]) == 2
    assert cache.d[rec.IV_DAILY_KEY + "NIFTY"][day] == 12.5
    assert cache.d[rec.FUT_OI_KEY + "NIFTY"][day]["oi"] == 1.2e7 and cache.d[rec.VIX_DAILY_KEY][day] == 14.2
    st = asyncio.run(rec.status(cache, ("NIFTY",)))
    assert st["underlyings"]["NIFTY"]["snapshot_days"] == 1 and st["underlyings"]["NIFTY"]["snapshots"] == 2
    assert "not claimed" in st["historical_accuracy"]


def test_an_unchanged_chain_is_not_recorded_twice_and_old_days_are_dropped():
    cache, opts = MemCache(), FakeOptions()
    r = rec.Recorder(opts, FakeMarket(), cache, underlyings=("NIFTY",))
    old = (datetime.now(IST).date() - timedelta(days=rec.KEEP_DAYS + 5)).isoformat()
    asyncio.run(r.record_once(_at(old, "1000")))
    r._last_as_of["NIFTY"] = f"t{opts.n + 1}"  # the next chain read has the same time as the last snapshot
    assert asyncio.run(r.record_once(_at(old, "1005")))["NIFTY"]["ok"] is False
    assert asyncio.run(r.prune(time.time())) >= 1
    assert not [k for k in cache.d if k.startswith(rec.SNAP_KEY)]
    assert old not in (cache.d.get(rec.INDEX_KEY + "NIFTY") or {})


def test_futures_buildup_needs_a_recorded_previous_day():
    cache = MemCache()
    none = asyncio.run(rec.futures_buildup(cache, "NIFTY", "2026-12-22", 26100.0, 1.3e7))
    assert none["buildup"] is None and "previous-day" in none["why"]
    asyncio.run(cache.put(rec.FUT_OI_KEY + "NIFTY", {"2026-12-21": {"oi": 1.2e7, "ltp": 26000.0}}))
    got = asyncio.run(rec.futures_buildup(cache, "NIFTY", "2026-12-22", 26100.0, 1.3e7))
    assert got["buildup"] == "LONG_BUILDUP" and got["previous_day"] == "2026-12-21"


def _leg(now, **kw):
    return {"key": "NSE_FO|1", "ltp": 100.0, "bid": 99.5, "ask": 100.5, "oi": 65000, "volume": 500, "time": now - 5, "quote_time": now - 1, **kw}


def test_contract_check_separates_quote_and_trade_ages_and_checks_strike_and_expiry():
    now = time.time()
    exp = (datetime.fromtimestamp(now, IST).date() + timedelta(days=6)).isoformat()
    ok = oi.check_contract(_leg(now), 65, exp, now=now, spot=26010, strike=26000, step=50, kind="CE")
    assert ok["ok"], ok["failed"]
    assert ok["trade_age_s"] == 5 and ok["quote_age_s"] == 1 and ok["moneyness"]["label"] == "ATM" and ok["expiry_risk"]["level"] == "normal"
    stale_book = oi.check_contract(_leg(now, quote_time=now - 60), 65, exp, now=now)
    assert not stale_book["ok"] and any("bid and ask" in x for x in stale_book["failed"])
    far = oi.check_contract(_leg(now), 65, exp, now=now, spot=26200, strike=26000, step=50, kind="CE")
    assert not far["ok"] and any("strikes from the spot" in x for x in far["failed"])
    itm = oi.check_contract(_leg(now), 65, exp, now=now, spot=26030, strike=26000, step=50, kind="CE")
    assert itm["moneyness"]["label"] == "ITM"
    today = datetime.fromtimestamp(now, IST).date().isoformat()
    exp_day = oi.check_contract(_leg(now), 65, today, now=now)
    assert any("expiry day" in x for x in exp_day["failed"]) and exp_day["expiry_risk"]["level"] == "high"


def test_depth_and_premium_economics():
    asks = [(100.5, 650), (101.0, 1300), (101.5, 650)]
    fine = oi.depth_check(asks, 1300)
    assert fine["ok"] and fine["walks_levels"] and fine["worst_price"] == 101.0
    assert abs(fine["avg_fill"] - (650 * 100.5 + 650 * 101.0) / 1300) < 0.01
    big = oi.depth_check(asks, 5000)
    assert not big["ok"] and "over the 2,600" in big["why"]
    assert not oi.depth_check([], 65)["ok"]
    e = oi.premium_economics(100.5, 99.5, 100.5, charges_pu=0.8, risk_pu=10.0, theta=-12.0, hold_minutes=75)
    assert e["spread_cost_pu"] == 1.0 and e["theta_decay_pu"] == 2.4 and e["total_r"] == round((1.0 + 0.8 + 2.4) / 10, 3)
    o = oi.premium_outcome(100.0, 112.0, 10.0, delta=0.5, underlying_move=30.0, charges_pu=0.8)
    assert o["net_r"] == 1.12 and o["delta_implied_pu"] == 15.0 and o["decay_iv_spread_pu"] == -3.0
