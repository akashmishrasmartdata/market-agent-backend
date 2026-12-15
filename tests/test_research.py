"""Option chains (from Upstox's shapes, no network) and intraday research (validation, forecast, its verdict)."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import db, intraday, validation
from app.main import create_app
from app.market.options import OptionChains, OptionsError, analyse, max_pain
from app.market.upstox import Instrument

from . import fakes
from .conftest import KEY, run

IST = intraday.IST
NOW = datetime(2026, 12, 14, 10, 0, tzinfo=IST)


def chain_row(strike, spot, ce_oi, pe_oi, ce_prev=None, pe_prev=None, ce_ltp=10.0, pe_ltp=10.0, iv=15.0):
    side = lambda oi, prev, ltp: {  # noqa: E731
        "instrument_key": f"NSE_FO|{int(strike)}", "market_data": {"ltp": ltp, "volume": oi * 3, "oi": oi, "close_price": ltp + 1, "prev_oi": prev if prev is not None else oi},
        "option_greeks": {"iv": iv, "delta": 0.5, "gamma": 0.001, "theta": -10, "vega": 5},
    }
    return {"expiry": "2026-12-15", "strike_price": strike, "underlying_spot_price": spot, "call_options": side(ce_oi, ce_prev, ce_ltp), "put_options": side(pe_oi, pe_prev, pe_ltp)}


ROWS = [
    chain_row(25700, 25864.25, 100, 900, pe_prev=600),
    chain_row(25800, 25864.25, 300, 1200, ce_ltp=120.0, pe_ltp=55.0),
    chain_row(25900, 25864.25, 800, 700, ce_ltp=60.0, pe_ltp=95.0, iv=16.0),
    chain_row(26000, 25864.25, 1500, 200, ce_prev=1000),
    chain_row(26100, 25864.25, 600, 50),
]


def test_max_pain_is_the_strike_with_the_least_payout():
    strikes, ce, pe = [100.0, 110.0, 120.0], [0.0, 10.0, 50.0], [50.0, 10.0, 0.0]
    pay = {k: sum(c * max(0, k - s) + p * max(0, s - k) for s, c, p in zip(strikes, ce, pe)) for k in strikes}
    assert max_pain(strikes, ce, pe) == min(pay, key=pay.get) == 110.0


def test_the_chain_summary():
    out = analyse(ROWS, date(2026, 12, 15), NOW)
    s = out["summary"]
    assert s["spot"] == 25864.25 and s["atm_strike"] == 25900
    assert s["pcr_oi"] == round(3050 / 3300, 3) and s["total_ce_oi"] == 3300 and s["total_pe_oi"] == 3050
    assert s["support"] == 25800 and s["resistance"] == 26000  # most put OI at/below the spot, most call OI at/above
    assert s["ce_chg_oi"] == 500 and s["pe_chg_oi"] == 300 and s["most_ce_added"][0] == {"strike": 26000, "chg_oi": 500.0}
    assert s["atm_iv"] == 16.0 and s["atm_straddle"] == 155.0
    dte = (datetime(2026, 12, 15, 15, 30, tzinfo=IST) - NOW).total_seconds() / 86400
    assert s["days_to_expiry"] == round(dte, 2)
    assert s["expected_move"] == round(25864.25 * 0.16 * math.sqrt(dte / 365), 2)
    assert s["max_pain"] == max_pain([r["strike_price"] for r in ROWS], [r["call_options"]["market_data"]["oi"] for r in ROWS], [r["put_options"]["market_data"]["oi"] for r in ROWS])
    assert [r["strike"] for r in out["rows"]] == [25700, 25800, 25900, 26000, 26100] and out["rows"][0]["pcr"] == 9.0
    assert any("not a forecast" in n for n in out["notes"])


class FakeUpstox:
    def __init__(self):
        self.calls = []

    async def _get(self, path, params=None):
        self.calls.append((path, dict(params or {})))
        if path == "/v2/option/contract":
            return [
                {"expiry": "2026-12-08", "lot_size": 65, "weekly": True},  # past
                {"expiry": "2026-12-15", "lot_size": 65, "weekly": True},
                {"expiry": "2026-12-29", "lot_size": 65, "weekly": False},
                {"expiry": "2026-12-15", "lot_size": 65, "weekly": True},
            ]
        return ROWS

    async def _resolve(self, symbol):
        return Instrument("NSE_EQ|INE002A01018", "NSE", "RELIANCE INDUSTRIES LTD", "INR") if symbol == "RELIANCE.NS" else None


def test_option_chains_with_upstox_shapes(monkeypatch):
    import app.market.options as options

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(options, "datetime", Clock)
    up = FakeUpstox()
    oc = OptionChains(up)

    async def go():
        e = await oc.expiries("nifty")
        c1 = await oc.chain("^NSEI", None, NOW)
        c2 = await oc.chain("NIFTY", "2026-12-15", NOW)  # cached: one request
        stock = await oc.expiries("RELIANCE")
        with pytest.raises(OptionsError, match="no expiry on 2026-12-22"):
            await oc.chain("NIFTY", "2026-12-22")
        with pytest.raises(OptionsError, match="has no options here"):
            await oc.underlying("GOLD.MCX")
        return e, c1, c2, stock

    e, c1, c2, stock = run(go())
    assert e["underlying"] == "NIFTY" and [x["date"] for x in e["expiries"]] == ["2026-12-15", "2026-12-29"] and e["symbol"] == "^NSEI"
    assert c1["expiry"] == "2026-12-15" and c1["lot_size"] == 65 and c1["summary"]["atm_strike"] == 25900
    assert sum(1 for p, _ in up.calls if p == "/v2/option/chain") == 1
    assert stock["key"] == "NSE_EQ|INE002A01018" and stock["symbol"] == "RELIANCE.NS"


def test_option_routes_without_upstox_say_what_to_do(client):
    r = client.get("/v1/options/chain?underlying=NIFTY", headers=KEY)
    assert r.status_code == 400 and "UPSTOX_ACCESS_TOKEN" in r.json()["detail"]
    assert client.get("/v1/options/underlyings", headers=KEY).json()["indices"][0] == {"id": "NIFTY", "name": "Nifty 50", "symbol": "^NSEI"}


# --- intraday ---------------------------------------------------------------------------------------------------------


def test_stand_in_dates_and_bar_times():
    d = intraday.stand_in_dates(7)
    assert d[0] == "2001-01-01" and d[5] == "2001-01-08" and len(set(d)) == 7  # weekdays only
    fri = int(datetime(2026, 12, 11, 15, 0, tzinfo=IST).timestamp())
    times = [datetime.fromtimestamp(t, IST).strftime("%a %H:%M") for t in intraday.next_bar_times(fri, "15m", "NSE", 3)]
    assert times == ["Fri 15:15", "Mon 09:15", "Mon 09:30"]
    hour = [datetime.fromtimestamp(t, IST).strftime("%H:%M") for t in intraday.next_bar_times(int(datetime(2026, 12, 14, 14, 15, tzinfo=IST).timestamp()), "1h", "NSE", 3)]
    assert hour == ["15:15", "09:15", "10:15"]
    assert intraday.session_part(int(datetime(2026, 12, 14, 9, 45, tzinfo=IST).timestamp()), "NSE") == "opening hour"
    assert intraday.session_part(int(datetime(2026, 12, 14, 12, 0, tzinfo=IST).timestamp()), "NSE") == "midday"
    assert intraday.session_part(int(datetime(2026, 12, 14, 14, 45, tzinfo=IST).timestamp()), "NSE") == "last hour"
    now = datetime(2026, 12, 14, 10, 7, tzinfo=IST).timestamp()
    bars = [[int(now) - 900, 1, 1, 1, 1, 1], [int(now) - 420, 1, 1, 1, 1, 1]]
    assert intraday.finished(bars, "15m", now) == bars[:1]  # the 10:00 bar is still forming at 10:07
    close_bar = [int(datetime(2026, 12, 14, 15, 30, tzinfo=IST).timestamp()), 1, 1, 1, 1, 0]
    last = [int(datetime(2026, 12, 14, 15, 15, tzinfo=IST).timestamp()), 1, 1, 1, 1, 0]
    assert intraday.in_session([last, close_bar], "NSE") == [last]  # Upstox's 15:30 closing-price bar is not a trading interval


def session_bars(n: int, minutes: int = 15, seed: int = 3) -> list:
    """n bars of NSE sessions (9:15-15:30 IST, weekdays), oldest first, ending before NOW."""
    rng = np.random.default_rng(seed)
    times, d = [], date(2026, 12, 11)
    per_day = (6 * 60 + 15) // minutes
    while len(times) < n:
        if d.weekday() < 5:
            start = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST)
            day = [int((start + timedelta(minutes=minutes * i)).timestamp()) for i in range(per_day)]
            times = day + times
        d -= timedelta(days=1)
    times = times[-n:]
    close = 25000 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    return [[t, c * 0.9995, c * 1.001, c * 0.999, c, 1000.0] for t, c in zip(times, close)]


class IntradayMarket(fakes.FakeMarket):
    def __init__(self, n: int = 700):
        super().__init__()
        self.bars = session_bars(n)
        self.asked = []

    async def intraday_bars(self, symbol, interval, days=None):
        self.asked.append((symbol, interval, days))
        if symbol.startswith("BAD"):
            from app.market.data import MarketDataError

            raise MarketDataError(f"{symbol}: intraday charts come from Upstox, which does not carry it")
        return Instrument(f"NSE_EQ|{symbol}", "NSE", symbol, "INR"), self.bars


def test_intraday_validation_uses_the_daily_scoring_on_bars():
    m, ml = IntradayMarket(700), fakes.FakeML()
    p = intraday.IntradayParams(interval="15m", symbols=["^NSEI", "BAD.NS"], horizons=[1, 4], origins=6)

    rep = run(intraday.run(m, ml, p))
    assert m.asked[0] == ("^NSEI", "15m", 120) and rep["data"]["symbols_used"] == ["^NSEI"]
    assert rep["data"]["skipped"][0]["symbol"] == "BAD.NS"
    h1 = rep["horizons"]["1"]["models"]
    assert {"random_walk", "drift", "momentum", "kronos-mini", "chronos-2", "lightgbm-direction", "xgboost-direction"} <= set(h1)
    assert h1["kronos-mini"]["n"] == 6 and h1["kronos-mini"]["mase"] == 0  # the fake knows the future
    assert set(rep["horizons"]["4"]["by_regime"]) <= set(intraday.SESSION_PARTS) and rep["horizons"]["4"]["by_regime"]
    assert set(rep["data"]["regime_counts"]) == set(intraday.SESSION_PARTS)
    assert any(f.startswith("1 bar(s): best price forecast kronos-mini") for f in rep["findings"])
    assert rep["intraday"] == {"interval": "15m", "bar_minutes": 15, "horizon_minutes": {"1": 15, "4": 60}, "days": 120}
    call = ml.evaluate_calls[0]
    assert call["n"] < 700 and max(call["cuts"]) + 4 <= call["n"]  # only what the models read, every cut-off has its horizon after it
    assert intraday.IntradayParams(interval="5m").horizons == [1, 3, 6, 12]


async def save_intraday_run(report: dict, interval: str = "15m") -> str:
    async with db.sessions()() as s:
        row = db.ValidationRun(status="done", params={"kind": "intraday", "interval": interval, "symbols": ["^NSEI"]}, report=report, finished_at=db.now())
        s.add(row)
        await s.commit()
        return row.id


def test_the_forecast_carries_its_validation_verdict():
    m, ml = IntradayMarket(700), fakes.FakeML()

    async def go():
        before = await intraday.forecast(m, ml, "^NSEI", "15m", 4)
        no_edge = {
            "data": {"symbols_used": ["^NSEI"], "period": {"from": "2026-08-17T09:15:00+05:30", "to": "2026-12-11T15:00:00+05:30"}},
            "horizons": {"4": {"models": {"random_walk": {"n": 30, "mase": 1.0}, "kronos-mini": {"n": 30, "mase": 1.04, "mase_ci": [0.98, 1.1]},
                                          "lightgbm-direction": {"n": 300, "balanced_accuracy": 0.505, "balanced_accuracy_ci": [0.47, 0.54]}}, "by_regime": {}}},
            "by_symbol": {}, "findings": ["4 bar(s): best price forecast kronos-mini (MASE 1.040): not reliably better than the random walk."],
        }
        await save_intraday_run(no_edge)
        after = await intraday.forecast(m, ml, "^NSEI", "15m", 4)
        daily = await validation.latest_report()  # an intraday run is never taken for the daily one
        return before, after, daily

    before, after, daily = run(go())
    assert before["validation"]["validated"] is False and before["signal"] == "Not validated yet: for study only"
    last = m.bars[-1][0]
    assert before["last_bar"]["time"] == last and [p["time"] for p in before["points"]] == intraday.next_bar_times(last, "15m", "NSE", 4)
    assert ml.forecast_calls[0]["future_dates"][0] > "2001-01-01"  # stand-in dates continue the bars' own
    v = after["validation"]
    assert v["validated"] and not v["proven"] and v["horizon_bars"] == 4 and v["best_price_model"] == "kronos-mini"
    assert "do not trade it" in v["text"] and after["signal"].startswith("No proven edge")
    assert daily is None


def test_intraday_routes(client):
    r = client.get("/v1/intraday/forecast?symbol=^NSEI", headers=KEY)
    assert r.status_code == 400 and "Upstox" in r.json()["detail"]
    s = client.post("/v1/validation/intraday-runs", headers=KEY, json={"interval": "15m"})
    assert s.status_code == 400 and "UPSTOX_ACCESS_TOKEN" in s.json()["detail"]
    v = client.get("/v1/intraday/verdict?interval=5m&ahead=3", headers=KEY).json()
    assert v["validated"] is False


def test_intraday_run_through_the_api():
    m = IntradayMarket(700)
    app = create_app(services=fakes.services(market=m), run_scheduler=False)
    with TestClient(app) as c:
        r = c.post("/v1/validation/intraday-runs", headers=KEY, json={"interval": "15m", "symbols": ["^NSEI"], "horizons": [1, 2], "origins": 4})
        assert r.status_code == 202
        rid = r.json()["id"]
        for _ in range(100):
            got = c.get(f"/v1/validation/runs/{rid}", headers=KEY).json()
            if got["status"] != "running":
                break
        assert got["status"] == "done", got.get("error")
        assert got["params"]["kind"] == "intraday" and got["params"]["interval"] == "15m"
        assert got["report"]["intraday"]["bar_minutes"] == 15
        f = c.get("/v1/intraday/forecast?symbol=^NSEI&interval=15m&ahead=2", headers=KEY)
        assert f.status_code == 200 and f.json()["validation"]["validated"] is True
