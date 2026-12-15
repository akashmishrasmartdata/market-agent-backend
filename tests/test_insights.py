"""Fundamental health (scoring, missing fields, banks, non-stocks) and news sentiment (score, shock detection, the ML
server down). No network: Yahoo, the news and the ML server are fakes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

from app.analysis.fundamentals import FundamentalHealth, assess, lin
from app.market.data import MarketDataError
from app.market.sentiment import NewsSentiment, analyse
from app.ml_server import MlServerError

from . import fakes
from .conftest import KEY

# Yahoo's answer for RELIANCE.NS on 14 Dec 2026 (the fields the score reads).
RELIANCE = {
    "longName": "Reliance Industries Limited", "quoteType": "EQUITY", "sector": "Energy", "industry": "Oil & Gas Refining & Marketing",
    "currency": "INR", "financialCurrency": "INR", "returnOnEquity": 0.08759, "returnOnAssets": 0.03898, "profitMargins": 0.06848,
    "operatingMargins": 0.1122, "revenueGrowth": 0.298, "earningsGrowth": 0.407, "debtToEquity": 44.325, "currentRatio": 1.135,
    "trailingPE": 21.15524, "priceToBook": 1.8393329, "enterpriseToEbitda": 11.603, "dividendYield": 0.47, "payoutRatio": 0.0989,
    "freeCashflow": 118661251072, "operatingCashflow": 1860580016128, "totalRevenue": 10.0e12, "marketCap": 17371633811456,
    "mostRecentQuarter": 1790726400, "trailingEps": 60.68,
}
HDFCBANK = {
    "longName": "HDFC Bank Limited", "quoteType": "EQUITY", "sector": "Financial Services", "industry": "Banks - Regional", "currency": "INR",
    "financialCurrency": "INR", "returnOnEquity": 0.11005, "returnOnAssets": 0.01663, "profitMargins": 0.26532, "operatingMargins": 0.366,
    "revenueGrowth": 0.808, "earningsGrowth": 0.213, "trailingPE": 19.13, "priceToBook": 2.216, "dividendYield": 1.5, "operatingCashflow": -4.1e12,
    "marketCap": 1.35e13, "mostRecentQuarter": 1790726400, "trailingEps": 45.75,
}


# --- fundamentals ------------------------------------------------------------------------------------------------------


def test_lin_maps_between_poor_and_good():
    assert lin(0.10, 0.0, 0.20) == 50.0 and lin(-1, 0.0, 0.20) == 0.0 and lin(9, 0.0, 0.20) == 100.0
    assert lin(36, 60.0, 12.0) == 50.0  # lower is better


def test_full_company_gets_a_score_grade_and_five_parts():
    r = assess(RELIANCE)
    assert r["status"] == "ok" and r["parts_scored"] == 5 and r["parts_applicable"] == 5
    assert 0 < r["score"] < 100 and r["grade"] in "ABCDE"
    parts = {p["key"]: p for p in r["parts"]}
    assert set(parts) == {"profitability", "growth", "balance_sheet", "valuation", "cash"}
    for p in parts.values():
        assert p["numbers"] and p["sentence"].endswith(".") and 0 <= p["score"] <= 100
    roe = next(n for n in parts["profitability"]["numbers"] if n["key"] == "return_on_equity")
    assert roe["display"] == "8.8%"
    assert parts["growth"]["score"] == 100.0  # +29.8% revenue, +40.7% earnings
    assert "Debt/equity 0.44x" in parts["balance_sheet"]["sentence"]
    assert "0.47%" in parts["cash"]["sentence"]
    assert r["latest_quarter"] == "2026-09-30" and r["data_age_days"] is not None
    assert "from 5 of 5 parts" in r["summary"]


def test_bank_balance_sheet_is_not_applicable():
    r = assess(HDFCBANK)
    parts = {p["key"]: p for p in r["parts"]}
    assert r["financial"] and parts["balance_sheet"]["status"] == "not_applicable" and "banks" in parts["balance_sheet"]["sentence"]
    assert r["parts_applicable"] == 4 and r["parts_scored"] == 4 and r["status"] == "ok"
    assert any(n["key"] == "return_on_assets" for n in parts["profitability"]["numbers"])
    assert not any(n["key"] == "ocf_to_revenue" for n in parts["cash"]["numbers"])  # a bank's cash flow says little


def test_missing_fields_score_only_what_is_present():
    r = assess({"trailingPE": 24.6, "marketCap": 1.9e13, "currency": "INR"})
    assert r["status"] == "not_enough_data" and r["score"] is None and r["parts_scored"] == 1
    assert "only 1 of 5 parts" in r["summary"]
    assert {p["key"]: p["status"] for p in r["parts"]}["growth"] == "not_enough_data"
    partial = assess({**{k: RELIANCE[k] for k in ("returnOnEquity", "trailingPE", "priceToBook")}})
    assert partial["status"] == "ok" and partial["parts_scored"] == 2
    assert "(growth, balance sheet, cash & dividends: not enough data)" in partial["summary"]


def test_loss_making_company_scores_zero_on_pe():
    r = assess({**RELIANCE, "trailingEps": -4.2, "trailingPE": None})
    v = next(p for p in r["parts"] if p["key"] == "valuation")
    assert v["sentence"].startswith("Loss-making") and v["numbers"][0]["key"] == "eps_trailing"


class InfoMarket(fakes.FakeMarket):
    def __init__(self, infos: dict, fail: bool = False) -> None:
        super().__init__()
        self.infos, self.fail, self.info_calls = infos, fail, 0

    async def info(self, symbol: str) -> dict:
        self.info_calls += 1
        if self.fail:
            raise MarketDataError("Yahoo Finance is down")
        return self.infos.get(symbol, {})


def test_health_engine_not_applicable_unavailable_and_cached():
    async def go():
        m = InfoMarket({"RELIANCE.NS": RELIANCE, "GOLDBEES.NS": {"quoteType": "EQUITY", "longName": "Nippon India ETF Gold BeES"}})
        eng = FundamentalHealth(m)
        for sym, why in (("^NSEI", "an index"), ("GOLDBEES.NS", "an ETF"), ("GOLD.MCX", "a futures contract"), ("USDINR.CDS", "a futures contract")):
            r = await eng.health(sym)
            assert r["status"] == "not_applicable" and r["applicable"] is False and why in r["reason"], (sym, r)
        assert await eng.score("NIFTY") is None
        s1 = await eng.score("RELIANCE")  # a bare NSE symbol, as the trading engine writes it
        s2 = await eng.score("RELIANCE.NS")
        assert s1 == s2 and 0 < s1 < 100 and m.info_calls == 1  # cached
        down = FundamentalHealth(InfoMarket({}, fail=True))
        r = await down.health("TCS.NS")
        assert r["status"] == "unavailable" and "Try again" in r["reason"] and await down.score("TCS.NS") is None

    asyncio.run(go())


def test_fundamentals_api(client):
    r = client.get("/v1/fundamentals/RELIANCE.NS", headers=KEY)
    assert r.status_code == 200
    body = r.json()  # the fake company facts carry only a P/E and a market cap
    assert body["status"] == "not_enough_data" and body["score"] is None and body["parts_scored"] == 1 and body["reason"]
    r = client.get("/v1/fundamentals/%5ENSEI", headers=KEY)
    assert r.status_code == 200 and r.json()["status"] == "not_applicable"


# --- news sentiment ----------------------------------------------------------------------------------------------------

NOW = datetime(2026, 12, 14, 8, 0, tzinfo=timezone.utc)


def item(title: str, minutes_ago: float, score=None, now: datetime = NOW) -> dict:
    it = {"title": title, "source": "Mint", "published": (now - timedelta(minutes=minutes_ago)).isoformat(), "link": ""}
    if score is not None:
        it["score"] = score
        it["label"] = "positive" if score > 0.15 else "negative" if score < -0.15 else "neutral"
    return it


def week_of_news(n: int = 14, now: datetime = NOW, score: float = 0.1) -> list:
    """Normal news: about one headline every 12 hours over the past week."""
    return [item(f"Routine update {i}", 120 + i * 12 * 60, score, now) for i in range(n)]


def test_burst_of_headlines_is_a_shock():
    items = week_of_news() + [item(f"Breaking: exchange probe {i}", 5 + i * 8, 0.0) for i in range(6)]
    r = analyse(items, NOW, capped=False, model_ok=True)
    s = r["shock"]
    assert s["active"] and s["burst"] and s["cluster"] is None and s["headlines_1h"] == 6
    assert "6 headlines in the last hour against about 0.1 an hour normally" in s["reason"]
    assert r["counts"]["last_1h"] == 6 and r["counts"]["last_24h"] == 6 + 2


def test_strongly_negative_cluster_is_a_shock():
    items = week_of_news() + [item("Company X shares crash on fraud report", 10, -0.9), item("Auditor resigns at Company X", 30, -0.7)]
    s = analyse(items, NOW, capped=False, model_ok=True)["shock"]
    assert s["active"] and not s["burst"] and s["cluster"] == "negative" and s["direction"] == "negative"
    assert "2 strongly negative headlines in the last hour (average -0.80)" in s["reason"]
    pos = analyse(week_of_news() + [item("Record order win", 10, 0.8), item("Upgrade to buy", 20, 0.7)], NOW, False, True)["shock"]
    assert pos["cluster"] == "positive"


def test_quiet_news_is_no_shock_and_a_busy_name_needs_more():
    s = analyse(week_of_news() + [item("One headline", 20, -0.9)], NOW, False, True)["shock"]
    assert not s["active"] and s["reason"].startswith("No unusual news: 1 headline in the last hour")
    # A capped feed (100 items over a few hours) measures the normal rate over what it covers: 5 an hour, so 6 is normal.
    busy = [item(f"Market chatter {i}", 70 + i * 12, 0.0) for i in range(40)] + [item(f"Now {i}", i * 9, 0.0) for i in range(6)]
    s = analyse(busy, NOW, capped=True, model_ok=True)["shock"]
    assert not s["burst"] and s["normal_per_hour"] > 4


def test_score_is_recency_weighted_and_labelled():
    r = analyse([item("Fresh good news", 30, 0.8), item("Old bad news", 6 * 24 * 60, -0.8)], NOW, False, True)
    assert r["score"] > 0.6 and r["label"] == "positive"
    assert analyse([], NOW, False, True)["label"] == "no_news"


class KeywordML(fakes.FakeML):
    """FinBERT stand-in: negative for 'probe'/'falls', positive for 'rise'/'record', else neutral."""

    def __init__(self, down: bool = False) -> None:
        super().__init__()
        self.down_now, self.calls = down, []

    async def sentiment(self, texts):
        self.calls.append(list(texts))
        if self.down_now:
            raise MlServerError("the ML server could not be reached (ConnectError)")
        res = []
        for t in texts:
            low = t.lower()
            s = -0.8 if ("probe" in low or "falls" in low) else 0.7 if ("rise" in low or "record" in low) else 0.0
            res.append({"label": "negative" if s < 0 else "positive" if s > 0 else "neutral", "score": s})
        return {"model": "finbert", "results": res, "summary": {}}


class CountingNews(fakes.FakeNews):
    def __init__(self, items) -> None:
        super().__init__(items)
        self.calls = 0

    async def headlines(self, query, days, limit, must_contain=None):
        self.calls += 1
        return await super().headlines(query, days, limit, must_contain)


def test_sentiment_engine_shock_score_and_cache():
    async def go():
        now = datetime.now(timezone.utc)
        items = week_of_news(now=now) + [item("SEBI probe into Reliance unit", 5, now=now), item("Reliance falls 4% on probe news", 15, now=now)]
        news, ml = CountingNews(items), KeywordML()
        eng = NewsSentiment(fakes.FakeMarket(), news, ml)
        shock = await eng.shock("RELIANCE")
        assert shock and shock["cluster"] == "negative" and "strongly negative" in shock["reason"]
        score = await eng.score("RELIANCE.NS")
        assert score is not None and score < 0
        assert news.calls == 1 and len(ml.calls) == 1  # one fetch, cached for 10 minutes
        full = await eng.sentiment("RELIANCE.NS")
        assert full["label"] == "negative" and full["model_ok"] and full["scored_by"].startswith("FinBERT")
        assert full["counts"]["last_1h"] == 2 and full["headlines"][0]["score"] == -0.8 and full["top"][0]["score"] == -0.8
        # A new fetch scores only the new headline.
        eng._cache.clear()
        news.items = items + [item("Reliance shares rise in late trade", 1, now=now)]
        await eng.sentiment("RELIANCE.NS")
        assert ml.calls[-1] == ["Reliance shares rise in late trade"]
        market = await eng.sentiment(None)
        assert market["scope"] == "market" and market["symbol"] is None and market["query"]
        quiet = NewsSentiment(fakes.FakeMarket(), fakes.FakeNews(week_of_news(now=now)), KeywordML())
        assert await quiet.shock("TCS") is None

    asyncio.run(go())


def test_ml_server_down_means_unknown_not_an_error():
    async def go():
        now = datetime.now(timezone.utc)
        burst = week_of_news(now=now) + [item(f"Breaking headline {i}", 3 + i * 9, now=now) for i in range(5)]
        eng = NewsSentiment(fakes.FakeMarket(), fakes.FakeNews(burst), KeywordML(down=True))
        r = await eng.sentiment("RELIANCE.NS")
        assert r["label"] == "unknown" and r["score"] is None and r["model_ok"] is False and r["scored_by"] is None
        assert "did not answer" in r["note"] and all(h["score"] is None for h in r["headlines"])
        assert r["shock"]["burst"] and "sentiment model is down" in r["shock"]["reason"]
        assert await eng.score("RELIANCE.NS") is None
        assert (await eng.shock("RELIANCE.NS"))["direction"] == "unknown"

        class BrokenNews:
            async def headlines(self, *a, **k):
                raise RuntimeError("feed down")

        r = await NewsSentiment(fakes.FakeMarket(), BrokenNews(), KeywordML()).sentiment("TCS.NS")
        assert r["label"] == "unknown" and "could not be read" in r["note"]

    asyncio.run(go())


def test_news_sentiment_api_survives_finbert_off(client):
    r = client.get("/v1/news/sentiment", params={"symbol": "RELIANCE.NS"}, headers=KEY)
    assert r.status_code == 200 and r.json()["label"] in ("positive", "neutral", "negative") and r.json()["model_ok"]
    client.ml.finbert = False
    client.app.state.runtime.s.sentiment._cache.clear()
    client.app.state.runtime.s.sentiment._scores.clear()
    r = client.get("/v1/news/sentiment", params={"symbol": "RELIANCE.NS"}, headers=KEY)
    assert r.status_code == 200 and r.json()["label"] == "unknown" and r.json()["headlines"]
    r = client.get("/v1/news/sentiment", headers=KEY)
    assert r.status_code == 200 and r.json()["scope"] == "market"
