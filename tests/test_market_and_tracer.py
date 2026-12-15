"""Market data helpers (today's unfinished candle, trading days, names to symbols, RSS) and the number tracer."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone

import numpy as np
import pytest

from app.agent import tracer
from app.market import symbols
from app.market.data import Candles, LiveQuote, MarketDataError, in_progress, in_rupees, live_in_rupees, next_trading_days, parse_spark, resolve
from app.market.news import parse_rss

from .fakes import FakeMarket

# NSE on 2026-12-10: 09:15-15:30 IST = 03:45-10:00 UTC
META = {"exchangeTimezoneName": "Asia/Kolkata", "currentTradingPeriod": {"regular": {"start": 1796874300, "end": 1796896800}}}


def test_todays_candle_is_unfinished_while_the_market_is_open():
    day = date(2026, 12, 10)
    assert datetime.fromtimestamp(1796874300, timezone.utc).date() == day
    assert in_progress(day, META, datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc))  # 11:30 IST
    assert in_progress(day, META, datetime(2026, 12, 10, 10, 5, tzinfo=timezone.utc))  # 5 min after the close
    assert not in_progress(day, META, datetime(2026, 12, 10, 10, 30, tzinfo=timezone.utc))
    assert not in_progress(date(2026, 12, 9), META, datetime(2026, 12, 10, 6, 0, tzinfo=timezone.utc))


def test_session_times_as_timestamps_like_yfinance_1x():
    import pandas as pd

    meta = {
        "exchangeTimezoneName": "America/New_York",
        "currentTradingPeriod": {"regular": {"start": pd.Timestamp("2026-12-11 00:00:00-0500", tz="America/New_York"), "end": pd.Timestamp("2026-12-11 23:59:00-0500", tz="America/New_York")}},
    }
    assert in_progress(date(2026, 12, 11), meta, datetime(2026, 12, 11, 7, 36, tzinfo=timezone.utc))
    assert not in_progress(date(2026, 12, 10), meta, datetime(2026, 12, 11, 7, 36, tzinfo=timezone.utc))
    assert not in_progress(date(2026, 12, 11), meta, datetime(2026, 12, 12, 5, 30, tzinfo=timezone.utc))


def test_without_trading_period_nse_hours_are_used():
    day = date(2026, 12, 10)
    assert in_progress(day, {}, datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc))  # 14:30 IST
    assert not in_progress(day, {}, datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc))  # 16:30 IST


def test_next_trading_days_skip_weekends():
    assert next_trading_days(date(2026, 12, 11), 3) == [date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)]


@pytest.mark.parametrize(
    "text,symbol",
    [("Nifty 50", "^NSEI"), ("bank nifty", "^NSEBANK"), ("gold", "GC=F"), ("RELIANCE.NS", "RELIANCE.NS"), ("^NSEI", "^NSEI"), ("Tata Motors", "TATAMOTORS.NS"), ("ZOMATO", "ZOMATO.NS")],
)
def test_resolve(text, symbol):
    assert asyncio.run(resolve(FakeMarket(), text))["symbol"] == symbol


def test_resolve_unknown_name():
    with pytest.raises(MarketDataError):
        asyncio.run(resolve(FakeMarket(), "a company that does not exist"))


def test_symbol_shapes():
    assert symbols.is_symbol("M&M.NS") and symbols.is_symbol("GC=F") and symbols.is_symbol("^NSEBANK")
    assert not symbols.is_symbol("Reliance Industries")
    assert symbols.kind_of("^NSEI") == "index" and symbols.kind_of("SI=F") == "commodity" and symbols.kind_of("TCS.NS") == "stock"


RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Reliance shares jump 3% - Mint</title><link>https://a</link><pubDate>Thu, 10 Dec 2026 05:00:00 GMT</pubDate><source>Mint</source></item>
<item><title>Old news about Reliance - ET</title><link>https://b</link><pubDate>Mon, 01 Jun 2026 05:00:00 GMT</pubDate></item>
<item><title>Reliance Industries Limited (RELIANCE.NS) Stock Price, News, Quote &amp; History - Yahoo Finance</title><link>https://c</link><pubDate>Thu, 10 Dec 2026 06:00:00 GMT</pubDate><source>Yahoo Finance</source></item>
<item><title>NIFTY 50 (^NSEI) charts, data and news - Yahoo Finance</title><link>https://d</link><pubDate>Thu, 10 Dec 2026 06:00:00 GMT</pubDate></item>
</channel></rss>"""


def test_rss_titles_and_age_without_quote_pages():
    items = parse_rss(RSS, days=7, now=datetime(2026, 12, 11, tzinfo=timezone.utc))
    assert [i["title"] for i in items] == ["Reliance shares jump 3%"]
    assert items[0]["source"] == "Mint"


# --- rupees --------------------------------------------------------------------------------------------------------


def _usd(symbol, days, close, currency="USD"):
    x = np.array(close, float)
    return Candles(symbol, days, x, x * 1.01, x * 0.99, x, np.ones(len(x)), currency=currency, name=symbol)


def test_gold_becomes_rupees_per_10_grams_at_each_days_rate():
    days = [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9)]
    fx = _usd("INR=X", [date(2026, 12, 5), date(2026, 12, 8)], [80.0, 90.0], currency="INR")  # no rate on the 7th
    g = in_rupees(_usd("GC=F", days, [2000.0, 2000.0, 2100.0]), fx)
    per10g = 10 / symbols.TROY_OUNCE_GRAMS
    # The 7th uses the last rate before it (the 5th); the 9th the 8th's.
    assert np.allclose(g.close, [2000 * 80 * per10g, 2000 * 90 * per10g, 2100 * 90 * per10g])
    assert np.allclose(g.high, g.close * 1.01) and np.array_equal(g.volume, np.ones(3))
    assert (g.currency, g.unit, g.converted_from) == ("INR", "per 10 g", "USD")
    # A tail or a backtest's view keeps the rupees.
    assert g.tail(2).unit == "per 10 g" and g.upto(days[0]).currency == "INR"


def test_silver_per_kg_crude_per_barrel_and_pence():
    days = [date(2026, 12, 8)]
    fx = _usd("INR=X", days, [90.0], currency="INR")
    assert np.isclose(in_rupees(_usd("SI=F", days, [31.1034768]), fx).close[0], 90 * 1000)  # 1 kg = 32.15 oz
    crude = in_rupees(_usd("BZ=F", days, [80.0]), fx)
    assert np.isclose(crude.close[0], 7200) and crude.unit == "per barrel"
    gbp = _usd("GBPINR=X", days, [110.0], currency="INR")
    shell = in_rupees(_usd("SHEL.L", days, [2500.0], currency="GBp"), gbp)  # 2,500 pence = 25 pounds
    assert np.isclose(shell.close[0], 25 * 110) and shell.converted_from == "GBP" and shell.unit == ""


def test_indices_are_points_and_rates_come_from_yahoo_pairs():
    assert symbols.is_points("^NSEI") and symbols.is_points("^TNX") and not symbols.is_points("GC=F")
    assert symbols.fx_symbol("USD") == "INR=X" and symbols.fx_symbol("EUR") == "EURINR=X"


class _UsStock(FakeMarket):
    def __init__(self, rate: bool = True) -> None:
        days = [date(2026, 12, 8)]
        super().__init__(overrides={"INR=X": _usd("INR=X", days, [90.0], currency="INR")} if rate else {})
        self.rate = rate

    async def candles(self, symbol: str) -> Candles:
        if symbol == "INR=X" and not self.rate:
            raise MarketDataError("no rate")
        return await super().candles(symbol)

    async def search(self, query: str):
        return [{"symbol": "AAPL", "name": "Apple Inc.", "exchange": "NMS", "kind": "stock"}]

    async def info(self, symbol: str) -> dict:
        return {"longName": "Apple Inc.", "currency": "USD", "financialCurrency": "USD", "marketCap": 4e12, "totalRevenue": 4e11, "trailingEps": 7.5, "trailingPE": 37.0}


def test_fundamentals_of_a_foreign_company_are_in_rupees():
    from app.agent.skills import SKILLS, SkillContext, run_skill
    from . import fakes

    def snap(market):
        ctx = SkillContext(market=market, news=fakes.FakeNews(), ml=fakes.FakeML(finbert=False))
        return asyncio.run(run_skill(SKILLS["fundamental.snapshot"], ctx, {"symbol": "apple"})).data

    d = snap(_UsStock())
    assert d["currency"] == "INR" and d["converted_from"] == "USD"
    assert d["facts"] == {"market_cap": 4e12 * 90, "revenue_ttm": 4e11 * 90, "eps_trailing": 7.5 * 90, "pe_trailing": 37.0}
    # Without an exchange rate the amounts stay in dollars, and say so.
    d = snap(_UsStock(rate=False))
    assert d["currency"] == "USD" and d["facts"]["market_cap"] == 4e12 and "converted_from" not in d
    # An Indian company is already in rupees.
    d = snap(FakeMarket())
    assert d["currency"] == "INR" and d["facts"]["market_cap"] == 1.9e13 and "converted_from" not in d


# --- the tracer ---------------------------------------------------------------------------------------------------

SOURCE = '{"close":25912.35,"prob_up":0.6812,"rsi_14":61.4,"range":[25700.1,26150.9]}'


def test_numbers_from_tools_pass_in_any_form():
    reply = "Nifty closed at 25,912.35. Chance of rising: 68%. RSI 61. Range 25,700 to 26,151 over the next 5 days in 2026."
    assert tracer.untraced(reply, [SOURCE]) == []


def test_invented_numbers_are_caught():
    assert tracer.untraced("It could reach 27,500 by March; target 112.", [SOURCE]) == ["27,500", "112"]


def test_drop_sentences_removes_only_the_bad_ones():
    out = tracer.drop_sentences("Close was 25,912.35. It may hit 27,500 soon. Stay careful.", ["27,500"])
    assert "27,500" not in out and "25,912.35" in out and "Stay careful." in out


def test_yahoo_is_asked_again_when_it_answers_with_nothing(monkeypatch):
    import pandas as pd
    import yfinance

    from app.market import data as data_mod

    idx = pd.to_datetime(["2026-12-08", "2026-12-09", "2026-12-10"]).tz_localize("Asia/Kolkata")
    full = pd.DataFrame({"Open": [1.0, 2, 3], "High": [1.0, 2, 3], "Low": [1.0, 2, 3], "Close": [1.0, 2, 3], "Volume": [5.0, 5, 5]}, index=idx)
    answers = [pd.DataFrame(), RuntimeError("Too Many Requests"), full]

    class Ticker:
        history_metadata = {}

        def __init__(self, symbol):
            pass

        def history(self, **kwargs):
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return a

    monkeypatch.setattr(yfinance, "Ticker", Ticker)
    monkeypatch.setattr(data_mod, "RETRY_PAUSES", (0, 0, 0))
    c = data_mod.YahooMarketData()._fetch_candles("^NSEI")
    assert len(c) == 3 and c.dates[-1] == date(2026, 12, 10) and answers == []

    answers[:] = [pd.DataFrame(), pd.DataFrame(), pd.DataFrame()]
    with pytest.raises(MarketDataError, match="no price history"):
        data_mod.YahooMarketData()._fetch_candles("^NSEI")


# --- live prices --------------------------------------------------------------------------------------------------

def _spark(symbol, price, prev, t, currency="INR", start=1000, end=2000):
    meta = {"symbol": symbol, "currency": currency, "regularMarketPrice": price, "chartPreviousClose": prev, "regularMarketTime": t,
            "currentTradingPeriod": {"regular": {"start": start, "end": end}}}
    return {"symbol": symbol, "response": [{"meta": meta}]}


def test_spark_gives_the_latest_trade_and_whether_the_market_is_open():
    q = parse_spark(_spark("RELIANCE.NS", 1282.0, 1284.7, 1500), now=1600)
    assert (q.price, q.previous_close, q.currency, q.market_open) == (1282.0, 1284.7, "INR", True)
    assert q.time == datetime.fromtimestamp(1500, timezone.utc)
    x = q.out()
    assert x["change"] == -2.7 and abs(x["change_pct"] - 100 * (1282 / 1284.7 - 1)) < 1e-3
    assert parse_spark(_spark("^NSEI", 25858.0, 25921.8, 1500), now=2500).market_open is False  # after the close
    assert parse_spark(_spark("^NSEI", 25858.0, 25921.8, 1500)).currency == ""  # points
    assert parse_spark({"symbol": "X", "response": [{"meta": {}}]}) is None and parse_spark({}) is None
    assert parse_spark(_spark("X", 0, 10, 1500)) is None


def test_live_gold_in_rupees_at_the_live_rate():
    t = datetime(2026, 12, 14, 7, 35, tzinfo=timezone.utc)
    gold = LiveQuote("GC=F", 3725.0, 3743.7, t, "USD", True)
    fx = LiveQuote("INR=X", 92.0, 92.3, t, "INR", True)
    g = live_in_rupees(gold, fx)
    per10g = 10 / symbols.TROY_OUNCE_GRAMS
    assert np.isclose(g.price, 3725 * 92 * per10g) and np.isclose(g.previous_close, 3743.7 * 92.3 * per10g)
    assert (g.currency, g.unit, g.converted_from) == ("INR", "per 10 g", "USD")


def test_quotes_show_the_live_price_over_the_last_close():
    from app.routes.market import merge_live

    t = datetime(2026, 12, 14, 7, 45, tzinfo=timezone.utc)
    rows = [
        {"symbol": "^NSEI", "currency": "", "close": 25921.8, "high_52w": 26373.0, "low_52w": 22180.0},
        {"symbol": "GC=F", "currency": "INR", "close": 111631.6, "high_52w": 165305.0, "low_52w": 102201.0},
        {"symbol": "BAD.NS", "error": "no price history"},
    ]
    merge_live(rows, {
        "^NSEI": LiveQuote("^NSEI", 26500.0, 25921.8, t, "", True),
        "GC=F": LiveQuote("GC=F", 3725.0, 3743.7, t, "USD", True),  # no live rate: still in dollars, so not shown
    })
    assert rows[0]["close"] == 26500.0 and rows[0]["market_open"] and rows[0]["price_time"] == t.isoformat()
    assert rows[0]["high_52w"] == 26500.0 and rows[0]["change"] == 578.2
    assert rows[1]["close"] == 111631.6 and "price_time" not in rows[1]
    assert rows[2] == {"symbol": "BAD.NS", "error": "no price history"}


def test_the_quote_skill_gives_the_live_price_with_its_time():
    from app.agent.skills import SKILLS, SkillContext, run_skill
    from . import fakes

    t = datetime(2026, 12, 14, 7, 45, tzinfo=timezone.utc)
    market = FakeMarket(live_quotes={"RELIANCE.NS": LiveQuote("RELIANCE.NS", 1283.0, 1284.7, t, "INR", True)})
    ctx = SkillContext(market=market, news=fakes.FakeNews(), ml=fakes.FakeML(finbert=False))
    d = asyncio.run(run_skill(SKILLS["market.quote"], ctx, {"symbol": "RELIANCE.NS"})).data
    assert d["live"] == {"price": 1283.0, "change_pct_from_previous_close": round(100 * (1283 / 1284.7 - 1), 2), "time_utc": t.isoformat(), "market_open": True}
    ctx = SkillContext(market=FakeMarket(), news=fakes.FakeNews(), ml=fakes.FakeML(finbert=False))
    assert "live" not in asyncio.run(run_skill(SKILLS["market.quote"], ctx, {"symbol": "RELIANCE.NS"})).data
