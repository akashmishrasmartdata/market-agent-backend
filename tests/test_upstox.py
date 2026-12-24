"""Upstox market data: symbol mapping, the front futures contract (MCX, NSE currency), candles, live prices, falling back
to Yahoo, and Indian markets only."""

from __future__ import annotations

import asyncio
import gzip
import json
import time
from datetime import date, datetime, timedelta, timezone
from typing import Optional
from urllib.parse import unquote

import httpx
import pytest

from app import config
from app.market import symbols
from app.market.data import LiveQuote, MarketDataError, YahooMarketData, resolve
from app.market.upstox import IST, Instrument, UpstoxMarketData, bars_from, candles_from, front, live_from, parse_book, pieces, session_open

from .fakes import FakeMarket

NOW_MS = int(time.time() * 1000)
DAY_MS = 86_400_000

NSE = [
    {"segment": "NSE_EQ", "instrument_type": "N0", "trading_symbol": "RELIANCE", "instrument_key": "NSE_EQ|BOND1", "name": "RELIANCE BOND"},
    {"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "RELIANCE", "instrument_key": "NSE_EQ|INE002A01018", "name": "RELIANCE INDUSTRIES LTD", "short_name": "Reliance Industries"},
    {"segment": "NSE_INDEX", "instrument_type": "INDEX", "trading_symbol": "NIFTY", "instrument_key": "NSE_INDEX|Nifty 50", "name": "Nifty 50"},
    {"segment": "NCD_FO", "instrument_type": "FUT", "underlying_symbol": "USDINR", "trading_symbol": "USDINR FUT WEEKLY", "instrument_key": "NCD_FO|7", "expiry": NOW_MS + 4 * DAY_MS, "weekly": True},
    {"segment": "NCD_FO", "instrument_type": "FUT", "underlying_symbol": "USDINR", "trading_symbol": "USDINR FUT MONTHLY", "instrument_key": "NCD_FO|8", "expiry": NOW_MS + 15 * DAY_MS, "weekly": False},
]
BSE = [{"segment": "BSE_EQ", "instrument_type": "A", "trading_symbol": "RELIANCE", "exchange_token": "500325", "instrument_key": "BSE_EQ|INE002A01018", "name": "RELIANCE INDUSTRIES LTD."}]
MCX = [
    {"segment": "MCX_FO", "instrument_type": "FUT", "underlying_symbol": "GOLD", "trading_symbol": "GOLD FUT OLD", "instrument_key": "MCX_FO|1", "last_trading_date": NOW_MS - DAY_MS},
    {"segment": "MCX_FO", "instrument_type": "FUT", "underlying_symbol": "GOLD", "trading_symbol": "GOLD FUT NEXT", "instrument_key": "MCX_FO|3", "last_trading_date": NOW_MS + 90 * DAY_MS},
    {"segment": "MCX_FO", "instrument_type": "FUT", "underlying_symbol": "GOLD", "trading_symbol": "GOLD FUT FRONT", "instrument_key": "MCX_FO|2", "last_trading_date": NOW_MS + 30 * DAY_MS},
    {"segment": "MCX_FO", "instrument_type": "CE", "underlying_symbol": "GOLD", "trading_symbol": "GOLD CE", "instrument_key": "MCX_FO|9", "last_trading_date": NOW_MS + DAY_MS},
]
CANDLES = [  # newest first, as Upstox may send them
    ["2026-12-11T00:00:00+05:30", 1290.0, 1295.0, 1280.0, 1284.7, 5_000_000, 0],
    ["2026-12-10T00:00:00+05:30", 1270.0, 1285.0, 1268.0, 1278.6, 4_000_000, 0],
    ["2026-12-09T00:00:00+05:30", 1260.0, 1272.0, 1255.0, 1270.1, 3_000_000, 0],
]

TODAY = [  # today's 5-minute bars so far, newest first
    ["2026-12-14T09:20:00+05:30", 1286.7, 1288.0, 1285.9, 1287.5, 90_000, 0],
    ["2026-12-14T09:15:00+05:30", 1285.5, 1290.6, 1285.0, 1286.7, 120_000, 0],
]


def upstox_server(seen: list, refuse: bool = False):
    """A stand-in for Upstox: the instrument files, daily candles and full market quotes."""

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        url = str(request.url)
        if url.startswith("https://assets.upstox.com/"):
            rows = {"NSE": NSE, "BSE": BSE, "MCX": MCX}[url.rsplit("/", 1)[1].split(".")[0]]
            return httpx.Response(200, content=gzip.compress(json.dumps(rows).encode()))
        if refuse:
            return httpx.Response(401, json={"status": "error", "errors": [{"errorCode": "UDAPI100050", "message": "Invalid token used to access API"}]})
        assert request.headers["authorization"] == "Bearer test-token"
        path = unquote(request.url.path)
        if path == "/v3/feed/market-data-feed/authorize":
            return httpx.Response(200, json={"status": "success", "data": {"authorized_redirect_uri": "wss://feed.test/feeds?code=one-time"}})
        if path.startswith("/v3/historical-candle/intraday/"):
            return httpx.Response(200, json={"status": "success", "data": {"candles": TODAY}})
        if path.startswith("/v3/historical-candle/"):
            return httpx.Response(200, json={"status": "success", "data": {"candles": CANDLES}})
        if path == "/v2/market-quote/quotes":
            data = {}
            for key in request.url.params["instrument_key"].split(","):
                price = 126730.0 if key.startswith("MCX") else 1282.5
                data[key.replace("|", ":")] = {"instrument_token": key, "last_price": price, "net_change": -2.2 if price < 2000 else -958.0, "last_trade_time": str(NOW_MS - 3000)}
            return httpx.Response(200, json={"status": "success", "data": data})
        return httpx.Response(404, json={"status": "error", "errors": [{"message": f"no route {path}"}]})

    return httpx.MockTransport(handle)


def market(refuse: bool = False, fallback=None):
    seen: list = []
    return UpstoxMarketData("test-token", fallback=fallback or FakeMarket(), transport=upstox_server(seen, refuse)), seen


# --- pure helpers ---------------------------------------------------------------------------------------------------


def test_instrument_files_map_symbols_and_pick_the_front_contract():
    nse, bse, mcx = parse_book(NSE), parse_book(BSE), parse_book(MCX)
    assert nse["eq"]["RELIANCE"] == ("NSE_EQ|INE002A01018", "Reliance Industries")  # the equity line wins over the bond
    assert bse["eq"]["RELIANCE"][0] == bse["eq"]["500325"][0] == "BSE_EQ|INE002A01018"
    gold = mcx["fut"]["GOLD"]
    assert [c[2] for c in gold] == ["GOLD FUT OLD", "GOLD FUT FRONT", "GOLD FUT NEXT"]  # options left out, soonest first
    now = datetime.now(timezone.utc)
    assert front(gold, now)[1] == "MCX_FO|2"
    assert front(gold, now + timedelta(days=31))[1] == "MCX_FO|3"  # rolled after the front's last trading day
    assert front(gold, now + timedelta(days=91)) is None
    assert [c[1] for c in nse["fut"]["USDINR"]] == ["NCD_FO|8"]  # NSE currency futures: the monthly, not the weekly


def test_daily_candles_oldest_first_without_a_running_session():
    inst = Instrument("NSE_EQ|X", "NSE", "X", "INR")
    after = datetime(2026, 12, 11, 16, 0, tzinfo=IST)
    c = candles_from("X.NS", inst, CANDLES, after)
    assert c.dates == [date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11)] and c.close[-1] == 1284.7 and not c.dropped_in_progress
    during = datetime(2026, 12, 11, 13, 0, tzinfo=IST)
    c = candles_from("X.NS", inst, CANDLES, during)
    assert c.dates[-1] == date(2026, 12, 10) and c.dropped_in_progress
    gold = Instrument("MCX_FO|2", "MCX", "Gold futures (MCX)", "INR", "per 10 g", "GOLD FUT 05 FEB 27")
    c = candles_from("GOLD.MCX", gold, CANDLES, datetime(2026, 12, 11, 20, 0, tzinfo=IST))  # MCX trades until late
    assert c.dropped_in_progress and c.unit == "per 10 g" and c.name == "Gold futures (MCX) · GOLD FUT 05 FEB 27"
    with pytest.raises(MarketDataError):
        candles_from("X.NS", inst, CANDLES[:1], after)
    placeholder = [["2026-12-0%dT00:00:00+05:30" % d, 92.785, 92.785, 92.785, 92.785, 0, 0] for d in (3, 4, 7, 8)]
    usd = Instrument("NCD_FO|8", "CDS", "US dollar futures (NSE)", "INR", "per $1", "USDINR FUT 29 DEC 26")
    c = candles_from("USDINR.CDS", usd, placeholder + CANDLES, datetime(2026, 12, 11, 18, 0, tzinfo=IST))  # NSE currency closes at 17:00
    assert c.dates[0] == date(2026, 12, 9) and len(c) == 3  # the untraded days before the first trade are left out
    assert len(candles_from("^NSEI", Instrument("NSE_INDEX|Nifty 50", "NSE", "Nifty 50", ""), placeholder + CANDLES, after)) == 7  # indices have no volume


def test_live_price_previous_close_and_whether_the_market_is_open():
    inst = Instrument("NSE_EQ|X", "NSE", "X", "INR")
    open_time = datetime(2026, 12, 14, 13, 15, tzinfo=IST)
    traded = int((open_time - timedelta(seconds=5)).timestamp() * 1000)
    q = live_from({"last_price": 1282.5, "net_change": -2.2, "last_trade_time": str(traded)}, "X.NS", inst, open_time)
    assert (q.price, round(q.previous_close, 2), q.market_open) == (1282.5, 1284.7, True)
    assert live_from({"last_price": 100.0, "cp": 98.0, "net_change": 5}, "X.NS", inst, open_time).previous_close == 98.0  # cp first
    stale = int((open_time - timedelta(hours=2)).timestamp() * 1000)  # a holiday: hours say open, the last trade says not
    assert not live_from({"last_price": 1.0, "net_change": 0, "last_trade_time": stale}, "X.NS", inst, open_time).market_open
    assert not session_open("NSE", datetime(2026, 12, 13, 11, 0, tzinfo=IST))  # Sunday
    assert session_open("MCX", datetime(2026, 12, 14, 21, 0, tzinfo=IST)) and not session_open("NSE", datetime(2026, 12, 14, 21, 0, tzinfo=IST))
    assert session_open("CDS", datetime(2026, 12, 14, 16, 30, tzinfo=IST)) and not session_open("NSE", datetime(2026, 12, 14, 16, 30, tzinfo=IST))
    assert live_from({"last_price": 0}, "X.NS", inst, open_time) is None and live_from({}, "X.NS", inst, open_time) is None


# --- the source -------------------------------------------------------------------------------------------------------


def test_upstox_gives_nse_indices_mcx_and_currency_futures_and_nothing_abroad():
    m, seen = market()
    rel = asyncio.run(m.candles("RELIANCE.NS"))
    assert rel.close[-1] == 1284.7 and rel.currency == "INR" and rel.name == "Reliance Industries"
    path = unquote([r for r in seen if "historical-candle" in r.url.path][0].url.path)
    assert path.startswith("/v3/historical-candle/NSE_EQ|INE002A01018/days/1/")
    nifty = asyncio.run(m.candles("^NSEI"))
    assert nifty.currency == "" and "NSE_INDEX|Nifty 50" in unquote(seen[-1].url.path)
    gold = asyncio.run(m.candles("GOLD.MCX"))
    assert gold.unit == "per 10 g" and "GOLD FUT FRONT" in gold.name and "MCX_FO|2" in unquote(seen[-1].url.path)
    n = len(seen)
    asyncio.run(m.candles("RELIANCE.NS"))
    assert len(seen) == n  # cached
    usd = asyncio.run(m.candles("USDINR.CDS"))
    assert usd.unit == "per $1" and "USDINR FUT MONTHLY" in usd.name and "NCD_FO|8" in unquote(seen[-1].url.path)
    for abroad in ("AAPL", "^GSPC", "GC=F"):
        with pytest.raises(MarketDataError, match="not traded in India"):
            asyncio.run(m.candles(abroad))

    t = datetime.now(timezone.utc)
    m.yahoo.live_quotes = {"AAPL": LiveQuote("AAPL", 31000.0, 31500.0, t, "INR", False)}
    live = asyncio.run(m.live(["RELIANCE.NS", "GOLD.MCX", "USDINR.CDS", "AAPL", "RELIANCE.NS"]))
    assert live["RELIANCE.NS"].price == 1282.5 and round(live["RELIANCE.NS"].previous_close, 2) == 1284.7
    assert live["GOLD.MCX"].price == 126730.0 and live["GOLD.MCX"].unit == "per 10 g"
    assert live["USDINR.CDS"].unit == "per $1" and "AAPL" not in live  # nothing abroad, not even from Yahoo
    quote_calls = [r for r in seen if r.url.path == "/v2/market-quote/quotes"]
    assert len(quote_calls) == 1 and set(quote_calls[0].url.params["instrument_key"].split(",")) == {"NSE_EQ|INE002A01018", "MCX_FO|2", "NCD_FO|8"}
    asyncio.run(m.live(["RELIANCE.NS"]))
    assert len([r for r in seen if r.url.path == "/v2/market-quote/quotes"]) == 1  # kept LIVE_CACHE_SECONDS
    assert m.describe()["ok"] and m.describe()["provider"] == "upstox"


def test_a_refused_token_falls_back_to_yahoo_for_nse_and_is_said_for_mcx():
    m, _ = market(refuse=True)
    rel = asyncio.run(m.candles("RELIANCE.NS"))
    assert rel.symbol == "RELIANCE.NS" and len(rel) > 100  # the fallback's history
    with pytest.raises(MarketDataError, match="Analytics Token"):
        asyncio.run(m.candles("GOLD.MCX"))
    assert asyncio.run(m.live(["GOLD.MCX"])) == {}  # no MCX price rather than a wrong one
    d = m.describe()
    assert not d["ok"] and "expired or revoked" in d["error"]


def test_yahoo_alone_refuses_futures_symbols():
    for sym in ("GOLD.MCX", "USDINR.CDS"):
        with pytest.raises(MarketDataError, match="UPSTOX_ACCESS_TOKEN"):
            asyncio.run(YahooMarketData().candles(sym))


def test_search_keeps_to_indian_listings():
    m, _ = market()

    async def found(q):
        return [x["symbol"] for x in await m.search(q)]

    m.yahoo.search = lambda q: _async([{"symbol": "TATAMOTORS.NS"}, {"symbol": "TTM"}, {"symbol": "TATAMOTORS.BO"}])
    assert asyncio.run(found("tata")) == ["TATAMOTORS.NS", "TATAMOTORS.BO"]
    m.yahoo.search = lambda q: _async([])
    assert asyncio.run(found("zinc")) == ["ZINC.MCX"] and "^CNXPHARMA" in asyncio.run(found("pharma"))
    assert asyncio.run(found("yen")) == ["JPYINR.CDS"]


async def _async(value):
    return value


def test_with_upstox_gold_means_the_mcx_price(monkeypatch, client):
    from .test_api import KEY

    assert symbols.alias("gold")["symbol"] == "GC=F"
    assert client.get("/v1/market/universe", headers=KEY).json()["tiles"][-3:] == ["GC=F", "SI=F", "BZ=F"]
    monkeypatch.setattr(config, "UPSTOX_ACCESS_TOKEN", "x")
    assert symbols.alias("gold")["symbol"] == "GOLD.MCX" and symbols.alias("comex gold") is None
    assert symbols.alias("mcx crude oil")["symbol"] == "CRUDEOIL.MCX" and symbols.alias("dollar")["symbol"] == "USDINR.CDS"
    assert symbols.alias("usdinr")["kind"] == "currency" and symbols.alias("sensex")["symbol"] == "^BSESN"
    u = client.get("/v1/market/universe", headers=KEY).json()
    assert u["tiles"][-4:] == ["USDINR.CDS", "GOLD.MCX", "SILVER.MCX", "CRUDEOIL.MCX"] and u["commodities"][0] == "GOLD.MCX"
    assert u["currencies"] == ["USDINR.CDS", "EURINR.CDS", "GBPINR.CDS", "JPYINR.CDS"] and u["global"] == []
    assert "^CNXPHARMA" in u["indices"] and not any(s.endswith(("=F", "=X")) for k in ("tiles", "indices", "commodities") for s in u[k])
    assert u["names"]["GOLD.MCX"] == "Gold futures (MCX)" and u["names"]["^BSEBANKEX"] == "BSE Bankex"
    assert [s for s, _ in symbols.macro_list()] == ["^NSEI", "^BSESN", "^INDIAVIX", "USDINR.CDS", "GOLD.MCX", "SILVER.MCX", "CRUDEOIL.MCX"]

    fake = FakeMarket()
    for text in ("comex gold", "^GSPC", "^IXIC", "BZ=F"):
        with pytest.raises(MarketDataError, match="not traded in India"):
            asyncio.run(resolve(fake, text))
    assert asyncio.run(resolve(fake, "rupee"))["symbol"] == "USDINR.CDS"
    assert asyncio.run(resolve(fake, "RELIANCE.NS"))["symbol"] == "RELIANCE.NS"


def test_chart_bars_in_pieces_and_today_from_the_intraday_endpoint():
    spans = pieces(date(2026, 9, 15), date(2026, 12, 14), 28)
    assert spans[0] == (date(2026, 11, 17), date(2026, 12, 14)) and spans[-1][0] == date(2026, 9, 15)
    assert all(a <= b and (b - a).days < 28 for a, b in spans)
    assert all(spans[k + 1][1] == spans[k][0] - timedelta(days=1) for k in range(len(spans) - 1))  # no gap, no overlap
    nine_twenty = int(datetime(2026, 12, 14, 9, 20, tzinfo=IST).timestamp())
    assert list(bars_from(TODAY)) == [nine_twenty, nine_twenty - 300] and bars_from([["bad"], ["2026-12-14T09:15:00+05:30", 1, 1, 1, 0]]) == {}

    m, seen = market()
    inst, bars = asyncio.run(m.intraday_bars("RELIANCE.NS", "5m"))
    paths = [unquote(r.url.path) for r in seen if "historical-candle" in r.url.path]
    assert [p for p in paths if "/intraday/" in p] == ["/v3/historical-candle/intraday/NSE_EQ|INE002A01018/minutes/5"]
    assert len([p for p in paths if "/intraday/" not in p]) == 2  # 30 days: two requests of at most 28
    assert [b[0] for b in bars] == sorted(b[0] for b in bars) and bars[-1] == [nine_twenty, 1286.7, 1288.0, 1285.9, 1287.5, 90000.0]
    n = len(seen)
    asyncio.run(m.intraday_bars("RELIANCE.NS", "5m"))
    assert len(seen) == n  # kept
    assert asyncio.run(m.today_bar("RELIANCE.NS"))[4] == 1287.5  # the newest row the intraday endpoint gives


def test_chart_bars_route_daily_everywhere_intraday_with_upstox(client):
    from .test_api import KEY

    r = client.get("/v1/market/bars", params={"symbol": "^NSEI", "interval": "1d"}, headers=KEY).json()
    assert r["interval"] == "1d" and len(r["bars"]) > 100 and len(r["bars"][0]) == 6 and r["session_open"] is None
    t = datetime.fromtimestamp(r["bars"][-1][0], IST)
    assert (t.hour, t.minute) == (0, 0)  # a daily bar's time is midnight IST
    r = client.get("/v1/market/bars", params={"symbol": "^NSEI", "interval": "5m"}, headers=KEY)
    assert r.status_code == 400 and "UPSTOX_ACCESS_TOKEN" in r.json()["detail"]
    assert client.get("/v1/market/bars", params={"symbol": "^NSEI", "interval": "2m"}, headers=KEY).status_code == 422


# --- the request budget: the trader's bar refreshes can never lock the prices out --------------------------------------


def _limited(status: dict, headers: Optional[dict] = None, error: Optional[dict] = None):
    """An Upstox that answers 429 to the kinds status names as limited: status["quotes"], status["candles"]."""
    seen: list = []
    inner = upstox_server(seen)

    async def handle(request: httpx.Request) -> httpx.Response:
        quote, bars = "/v2/market-quote/" in request.url.path, "historical-candle" in request.url.path
        if status.get("quotes") and quote or status.get("candles") and bars:
            seen.append(request)
            return httpx.Response(429, headers=headers or {}, json={"status": "error", "errors": [error or {"message": "Too many requests"}]})
        return await inner.handle_async_request(request)

    return UpstoxMarketData("test-token", fallback=FakeMarket(), transport=httpx.MockTransport(handle)), seen


def _bar_calls(seen: list) -> int:
    return len([r for r in seen if "historical-candle" in r.url.path])


def test_a_refused_bar_request_holds_back_only_bars_and_only_a_bar_probe_ends_the_wait():
    from app.market import upstox as U

    status = {"candles": True}
    m, seen = _limited(status)
    with pytest.raises(MarketDataError):
        asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))
    r = m.requests()
    assert m.refused == 1 and r["refused_by_kind"] == {"candles": 1} and r["waiting_by_kind"].keys() == {"candles"} and r["waiting_s"] > 0
    assert r["last_refusal"]["kind"] == "candles" and "historical-candle" in r["last_refusal"]["path"]
    n = _bar_calls(seen)
    with pytest.raises(MarketDataError, match="for bars; asking again in"):
        asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "1m", name="RELIANCE.NS"))  # bars: not even sent while they wait
    assert _bar_calls(seen) == n and m.held >= 1
    got = asyncio.run(m.live(["RELIANCE.NS"]))  # the prices still flow while the bars wait
    assert got["RELIANCE.NS"].price == 1282.5  # Upstox's price (the fallback has none of this)
    assert m.requests()["waiting_by_kind"].keys() == {"candles"}  # a quote's answer does not release the bars
    status["candles"] = False
    with pytest.raises(MarketDataError):
        asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "1m", name="RELIANCE.NS"))  # still within the probe interval
    assert _bar_calls(seen) == n
    m._probe["candles"] = time.time() - U.PROBE_SECONDS - 1
    assert asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "1m", name="RELIANCE.NS"))  # the probe: answered, so the bars' wait ends
    assert m.requests()["waiting_s"] == 0 and m.requests()["waiting_by_kind"] == {}
    assert asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))  # bars flow again


def test_a_refused_quote_holds_back_every_kind_and_only_a_quote_probes():
    from app.market import upstox as U

    status = {"quotes": True, "candles": True}
    m, seen = _limited(status)
    asyncio.run(m.live(["RELIANCE.NS"]))  # refused: Yahoo answers for the moment
    assert m.requests()["refused_by_kind"] == {"quotes": 1} and "all" in m.requests()["waiting_by_kind"]
    status.update(quotes=False, candles=False)
    m._probe["candles"] = time.time() - U.PROBE_SECONDS - 1
    n = len(seen)
    with pytest.raises(MarketDataError, match="asking again in"):
        asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))  # no bar probe while the prices are refused
    assert len(seen) == n
    m._probe["quotes"] = time.time() - U.QUOTE_PROBE_SECONDS - 1
    got = asyncio.run(m.live(["RELIANCE.NS"]))  # a quote probe: answered, so every kind's wait ends
    assert got["RELIANCE.NS"].price == 1282.5 and m.requests()["waiting_s"] == 0
    assert asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "1m", name="RELIANCE.NS"))


def test_a_refusal_keeps_what_upstox_said_and_waits_its_retry_after():
    m, _ = _limited({"candles": True}, headers={"Retry-After": "120"}, error={"errorCode": "UDAPI10005", "message": "Too Many Request Sent"})
    with pytest.raises(MarketDataError):
        asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))
    last = m.describe()["requests"]["last_refusal"]
    assert last["detail"] == "UDAPI10005 Too Many Request Sent" and last["retry_after"] == 120.0 and last["wait_s"] == 120
    assert last["at"].endswith("+00:00") and 110 <= m.requests()["waiting_by_kind"]["candles"] <= 120
    assert "for bars" in (m.last_error or "") and "prices still flow" in m.last_error


def test_a_burst_waits_its_turn_under_the_per_second_limit():
    from app.market import upstox as U

    m, seen = market()
    start = time.time()
    m._sent = [(start - 0.7, "candles")] * U.PER_SECOND  # a full second's worth went out 0.7 s ago
    asyncio.run(m.live(["RELIANCE.NS"]))
    sent_at = m._sent[-1][0]
    assert sent_at >= start - 0.7 + 1.0 - 0.01  # held until the oldest of them was a second old, then sent
    assert m._sent[-1][1] == "quotes" and len(m._sent) == U.PER_SECOND + 1

    async def burst():
        m._sent = []
        await asyncio.gather(*[m._admit("candles") for _ in range(U.PER_SECOND * 2 + 5)])

    t0 = time.time()
    asyncio.run(burst())
    times = sorted(t for t, _ in m._sent)
    for i in range(len(times) - U.PER_SECOND):
        assert times[i + U.PER_SECOND] - times[i] >= 1.0 - 0.01  # never more than PER_SECOND in any second
    assert time.time() - t0 >= 1.0


def test_a_restart_counts_the_requests_sent_before_it_and_keeps_upstoxs_wait():
    from app.market import upstox as U

    now = time.time()
    old, _ = market()
    old._sent = [(now - 900 + k * 0.5, "candles") for k in range(U.LIMIT_30_MIN - U.QUOTE_RESERVE_30_MIN)] + [(now - 5, "quotes")]
    old._cool["options"] = now + 40
    snap = json.loads(json.dumps(old.log_snapshot(now)))  # as the store keeps it
    new, seen = market()
    stale = {"at": now - 4000, "sent": {"candles": [[int(now - 3990), 900]]}, "cool": {"candles": now + 100}}
    assert new.seed_log([snap, stale], now) == U.LIMIT_30_MIN - U.QUOTE_RESERVE_30_MIN + 1  # the stale one is not counted
    r = new.requests()
    assert r["by_kind_30_min"] == {"candles": U.LIMIT_30_MIN - U.QUOTE_RESERVE_30_MIN, "quotes": 1}
    assert r["waiting_by_kind"].keys() == {"options"} and 30 <= r["waiting_by_kind"]["options"] <= 40  # Upstox's wait, kept
    n = len(seen)
    with pytest.raises(MarketDataError, match="at their limit"):
        asyncio.run(new.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))  # the reload waits: the last process used the budget
    assert len(seen) == n
    assert asyncio.run(new.live(["RELIANCE.NS"]))["RELIANCE.NS"].price == 1282.5  # prices still go


def test_the_request_log_is_saved_and_read_across_a_restart():
    from app.main import UpstoxLog

    class Box:  # the store's cache, in memory
        def __init__(self) -> None:
            self.d: dict = {}

        async def prefix(self, p: str) -> dict:
            return {k: v for k, v in self.d.items() if k.startswith(p)}

        async def drop_prefix(self, p: str, keep=()) -> int:
            gone = [k for k in self.d if k.startswith(p) and k not in keep]
            for k in gone:
                del self.d[k]
            return len(gone)

        async def put(self, k: str, v) -> None:
            self.d[k] = json.loads(json.dumps(v))

    box = Box()
    box.d["upstox:requests:old"] = {"at": time.time() - 4000, "sent": {"candles": [[int(time.time() - 3990), 5]]}, "cool": {}}
    a, _ = market()
    la = UpstoxLog(a, box)

    async def first():
        await la.seed()
        a._sent = [(time.time() - 30, "candles")] * 7
        la.start()
        await asyncio.sleep(0)
        await la.stop()  # saved at shutdown

    asyncio.run(first())
    assert list(box.d) == [la.key] and a.requests()["last_30_min"] == 7
    b, _ = market()
    lb = UpstoxLog(b, box)
    asyncio.run(lb.seed())
    assert b.requests()["by_kind_30_min"] == {"candles": 7} and box.d == {}  # counted once, in b's own log from now on
    asyncio.run(lb.save())
    assert list(box.d) == [lb.key] and sum(n for _, n in box.d[lb.key]["sent"]["candles"]) == 7


def test_bars_keep_a_reserve_of_the_budget_for_quotes_and_the_counts_show():
    from app.market import upstox as U

    m, seen = market()
    now = time.time()
    m._sent = [(now - 100 + k * 0.01, "candles") for k in range(U.LIMIT_30_MIN - U.QUOTE_RESERVE_30_MIN)]
    n = len(seen)
    with pytest.raises(MarketDataError, match="at their limit"):
        asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))
    assert len(seen) == n  # not sent
    assert asyncio.run(m.live(["RELIANCE.NS"]))["RELIANCE.NS"].price == 1282.5  # quotes still go
    r = m.describe()["requests"]
    assert r["last_30_min"] == U.LIMIT_30_MIN - U.QUOTE_RESERVE_30_MIN + 1 and r["by_kind_30_min"]["quotes"] == 1 and r["held"] >= 1
    m._sent = [(now - 1900, "candles")] * 5  # older than 30 minutes: dropped
    assert m.requests()["last_30_min"] == 0


def test_index_bars_and_the_options_trial_keep_a_reserve_a_reload_of_stock_bars_cannot_use():
    from app.market import upstox as U

    m, seen = market()
    now = time.time()
    m._sent = [(now - 100 + k * 0.01, "candles") for k in range(U.LIMIT_30_MIN - U.QUOTE_RESERVE_30_MIN - U.PRIORITY_RESERVE_30_MIN)]
    n = _bar_calls(seen)
    with pytest.raises(MarketDataError, match="at their limit"):
        asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))  # a stock's bars: over their share
    assert _bar_calls(seen) == n

    async def trial_bars(interval: str = "5m"):
        with U.priority():  # what the options trial's feed does (app/trading/opt_trial.py UpstoxFeed)
            return await m.key_bars("NSE_EQ|INE002A01018", interval, name="RELIANCE.NS")

    assert asyncio.run(trial_bars()) and _bar_calls(seen) > n  # inside priority(): the reserve
    assert not U.PRIORITY.get()  # and only inside it
    assert asyncio.run(m.key_bars("NSE_INDEX|Nifty 50", "5m", name="^NSEI"))  # index bars: the reserve too
    m._sent += [(now - 50, "candles")] * U.PRIORITY_RESERVE_30_MIN  # the reserve used up as well
    with pytest.raises(MarketDataError, match="at their limit"):
        asyncio.run(trial_bars("15m"))  # not asked for yet (5m is kept)
    assert asyncio.run(m.live(["RELIANCE.NS"]))["RELIANCE.NS"].price == 1282.5  # the quotes' own reserve still answers


def test_earlier_days_bars_are_fetched_once_a_day():
    m, seen = market()
    asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))
    slot = next(iter(m._bars))
    m._bars[slot] = (m._bars[slot][0], time.time() - 480, m._bars[slot][2])  # fetched 8 minutes ago, asked for since
    m._today.clear()
    n = len([r for r in seen if "/intraday/" not in r.url.path and "historical-candle" in r.url.path])
    asyncio.run(m.key_bars("NSE_EQ|INE002A01018", "5m", name="RELIANCE.NS"))
    assert len([r for r in seen if "/intraday/" not in r.url.path and "historical-candle" in r.url.path]) == n  # not again
    assert len([r for r in seen if "/intraday/" in r.url.path]) == 2  # today's bars: again


def test_the_margin_calculator_gets_every_leg_together_and_is_the_client_s_only_request_that_is_not_a_read():
    from app.market import upstox as U

    seen: list = []
    answer = {"status": "success", "data": {"margins": [{"net_buy_premium": 1985.75, "total_margin": 1985.75},
                                                          {"span_margin": 120000.0, "exposure_margin": 33000.0, "total_margin": 153000.0}],
                                            "required_margin": 154985.75, "final_margin": 41000.0}}

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=answer)

    m = UpstoxMarketData("test-token", fallback=FakeMarket(), transport=httpx.MockTransport(handle))
    legs = [{"key": "NSE_FO|1", "qty": 65, "side": "buy", "price": 30.55}, {"key": "NSE_FO|2", "qty": 65, "side": "sell", "price": 112.05}]
    assert asyncio.run(m.margin(legs)) == answer["data"]
    (r,) = seen
    assert r.method == "POST" and r.url.path == U.MARGIN_PATH == "/v2/charges/margin" and r.headers["authorization"] == "Bearer test-token"
    assert json.loads(r.content) == {"instruments": [
        {"instrument_key": "NSE_FO|1", "quantity": 65, "product": "I", "transaction_type": "BUY", "price": 30.55},
        {"instrument_key": "NSE_FO|2", "quantity": 65, "product": "I", "transaction_type": "SELL", "price": 112.05}]}
    assert [k for _, k in m._sent] == ["margin"]  # counted in the request budget, as its own kind
    for method, path in (("POST", "/v2/order/place"), ("PUT", "/v2/order/modify"), ("DELETE", "/v2/order/cancel"), ("POST", "/v2/charges/brokerage"),
                         ("POST", "/v3/order/place"), ("PATCH", U.MARGIN_PATH)):
        with pytest.raises(U.UpstoxError, match="refused: the market data client sends no"):
            asyncio.run(m._ask(method, path, body={}))
    assert len(seen) == 1  # none of them was sent
    assert m.last_error is None


def test_a_margin_calculator_that_refuses_the_token_or_the_rate_is_not_the_market_data_s_problem():
    for status in (401, 403):
        m = UpstoxMarketData("test-token", fallback=FakeMarket(), transport=httpx.MockTransport(
            lambda r, s=status: httpx.Response(s, json={"status": "error", "errors": [{"message": "Invalid token used to access API"}]})))
        with pytest.raises(Exception) as e:
            asyncio.run(m.margin([{"key": "NSE_FO|2", "qty": 65, "side": "sell", "price": 112.05}]))
        assert e.value.status == status and "margin calculator refused this token" in str(e.value)
        assert m.last_error is None and m.describe().get("error") is None  # the market data's token is not marked expired
    m2 = UpstoxMarketData("test-token", fallback=FakeMarket(), transport=httpx.MockTransport(
        lambda r: httpx.Response(429, json={"status": "error", "errors": [{"message": "Too many requests"}]}) if r.url.path == "/v2/charges/margin"
        else httpx.Response(200, json={"status": "success", "data": {}})))
    with pytest.raises(Exception):
        asyncio.run(m2.margin([{"key": "NSE_FO|2", "qty": 65, "side": "sell", "price": 112.05}]))
    assert m2.requests()["waiting_by_kind"].keys() == {"margin"}  # only the margin figures wait; prices and bars do not
