"""The events calendar: restriction windows (results day, after-hours results, RBI, CPI, expiry), Yahoo / Upstox
parsing and refresh, the per-day cache, and the CRUD API. No network: Yahoo and Upstox are fakes."""

from __future__ import annotations

from datetime import date, datetime, time as dtime, timedelta, timezone

import pytest

from app import db
from app.market import events as ev
from app.market.data import MarketDataError
from app.market.events import IST, EventsCalendar, add_market_minutes, default_window, sub_market_minutes, window_of, yahoo_events

from .conftest import KEY, run


def ist(y, m, d, h, mi) -> datetime:
    return datetime(y, m, d, h, mi, tzinfo=IST)


THU, FRI, SAT, MON = date(2027, 1, 14), date(2027, 1, 15), date(2027, 1, 16), date(2027, 1, 18)


# --- market minutes and default windows (pure) -------------------------------------------------------------------------


def test_market_minutes_skip_closed_hours_weekends_and_holidays():
    assert add_market_minutes(ist(2027, 1, 14, 15, 0), 45) == ist(2027, 1, 15, 9, 30)  # 30 left today, 15 tomorrow
    assert add_market_minutes(ist(2027, 1, 15, 17, 0), 30) == ist(2027, 1, 18, 9, 45)  # Friday evening -> Monday
    assert add_market_minutes(ist(2027, 1, 14, 16, 0), 30, {FRI}) == ist(2027, 1, 18, 9, 45)  # Friday a holiday
    assert sub_market_minutes(ist(2027, 2, 5, 10, 0), 15) == ist(2027, 2, 5, 9, 45)
    assert sub_market_minutes(ist(2027, 1, 18, 9, 20), 15) == ist(2027, 1, 15, 15, 20)  # back into Friday's close
    assert add_market_minutes(ist(2027, 1, 14, 16, 0), 0) == ist(2027, 1, 14, 16, 0)


def test_default_windows_by_kind():
    assert default_window("results", "RELIANCE.NS", None, "high") == (0, 30)  # whole day + next open's 30 min
    assert default_window("results", "RELIANCE.NS", "16:30", "high") == (375, 30)  # after the close
    assert default_window("results", "RELIANCE.NS", "12:15", "high") == (180, 195)  # during the session: all of it
    assert default_window("results", "RELIANCE.NS", "08:00", "high") == (0, 375)  # before the open: all of the session
    assert default_window("results", "RELIANCE.NS", None, "medium", tentative=True) == (None, None)
    assert default_window("expiry", "^NSEI", "15:30", "medium") == (None, None)
    assert default_window("dividend", "ITC.NS", None, "low") == (None, None)
    assert default_window("split", "ITC.NS", None, "high") == (0, 0)
    assert default_window("rbi_policy", None, "10:00", "high") == (15, 45)
    assert default_window("rbi_policy", None, None, "low") == (None, None)
    assert default_window("cpi", None, "16:00", "medium") == (0, 15)
    assert default_window("budget", None, None, "high") == (0, 0)
    assert default_window("custom", None, "11:00", "medium") == (None, None)


def test_window_text_reads_plainly():
    w = window_of(THU, None, 0, 30)
    assert w == (ist(2027, 1, 14, 9, 15), ist(2027, 1, 15, 9, 45))
    assert ev.restriction_text("RELIANCE.NS", "high", w) == "No new trades in RELIANCE (and its futures and options): all of Thu 14 Jan, then until 09:45 IST on Fri 15 Jan."
    rbi = window_of(date(2027, 2, 5), "10:00", 15, 45)
    assert ev.restriction_text(None, "high", rbi) == "No new trades in any instrument: 09:45-10:45 IST on Fri 5 Feb."
    cpi = window_of(THU, "16:00", 0, 15)
    assert "from the next open until 09:30 IST on Fri 15 Jan" in ev.restriction_text(None, "medium", cpi)
    assert ev.restriction_text("^NSEI", "medium", None).startswith("Information only")


def test_symbol_forms_match():
    assert ev.symbol_key("RELIANCE") == ev.symbol_key("reliance.ns") == ev.symbol_key("RELIANCE.BO") == "RELIANCE"
    assert ev.symbol_key("^NSEI") == ev.symbol_key("NIFTY") == "NIFTY"
    assert ev.canonical("NIFTY") == "^NSEI" and ev.canonical("RELIANCE") == "RELIANCE.NS" and ev.canonical("^NSEBANK") == "^NSEBANK"
    assert ev.is_index("BANKNIFTY") and not ev.is_index("RELIANCE")


# --- restriction() against the database --------------------------------------------------------------------------------


def test_results_day_blocks_the_stock_all_day_and_the_next_open():
    async def go():
        cal = EventsCalendar()
        await cal.create({"kind": "results", "symbol": "RELIANCE", "date": THU, "title": "Reliance Industries: results"})
        r = await cal.restriction("RELIANCE", "equity", ist(2027, 1, 14, 11, 0))
        assert r and r["event"]["kind"] == "results" and r["scope"] == "symbol"
        assert r["until"] == ist(2027, 1, 15, 9, 45).isoformat()
        assert "No new trades in RELIANCE until 09:45 IST on Fri 15 Jan" in r["why"]
        assert await cal.restriction("RELIANCE.NS", "option", ist(2027, 1, 14, 15, 0))  # its options too
        assert await cal.restriction("INFY", "equity", ist(2027, 1, 14, 11, 0)) is None  # another stock is free
        assert await cal.restriction(None, "equity", ist(2027, 1, 14, 11, 0)) is None  # not a market-wide event
        nxt = await cal.restriction("RELIANCE", "equity", ist(2027, 1, 15, 9, 30))
        assert nxt and "after the last session closed" in nxt["why"]
        assert await cal.restriction("RELIANCE", "equity", ist(2027, 1, 15, 9, 46)) is None

    run(go())


def test_after_hours_results_block_the_day_and_the_next_sessions_first_30_minutes():
    async def go():
        cal = EventsCalendar()
        e = await cal.create({"kind": "results", "symbol": "INFY.NS", "date": THU, "time": "16:30", "title": "Infosys: Q3 results"})
        assert (e["restrict_before_minutes"], e["restrict_after_minutes"]) == (375, 30) and not e["restrict_custom"]
        assert await cal.restriction("INFY", "equity", ist(2027, 1, 14, 9, 20))
        assert await cal.restriction("INFY", "equity", ist(2027, 1, 15, 9, 20))
        assert await cal.restriction("INFY", "equity", ist(2027, 1, 15, 9, 46)) is None
        assert await cal.restriction("INFY", "equity", ist(2027, 1, 13, 15, 0)) is None  # the day before is free
        # A Friday holiday: the next session is Monday.
        cal.holidays = {FRI}
        cal.changed()
        assert await cal.restriction("INFY", "equity", ist(2027, 1, 18, 9, 30))

    run(go())


def test_weekend_results_block_mondays_open():
    async def go():
        cal = EventsCalendar()
        await cal.create({"kind": "results", "symbol": "TCS.NS", "date": SAT, "title": "TCS: results"})
        assert await cal.restriction("TCS", "equity", ist(2027, 1, 18, 9, 40))
        assert await cal.restriction("TCS", "equity", ist(2027, 1, 18, 9, 50)) is None

    run(go())


def test_rbi_policy_window_blocks_every_instrument_around_its_time():
    async def go():
        cal = EventsCalendar()
        await cal.create({"kind": "rbi_policy", "date": date(2027, 2, 5), "time": "10:00", "title": "RBI policy", "impact": "high"})
        assert await cal.restriction("TCS", "equity", ist(2027, 2, 5, 9, 40)) is None
        r = await cal.restriction("TCS", "equity", ist(2027, 2, 5, 9, 50))
        assert r and r["scope"] == "all" and r["until"] == ist(2027, 2, 5, 10, 45).isoformat()
        assert "No new trades in any instrument until 10:45 IST" in r["why"] and "RBI" in r["why"]
        assert await cal.restriction("NIFTY", "option", ist(2027, 2, 5, 10, 44))
        assert await cal.restriction(None, "future", ist(2027, 2, 5, 10, 0))
        assert await cal.restriction("NIFTY", "option", ist(2027, 2, 5, 10, 46)) is None

    run(go())


def test_medium_macro_event_blocks_index_instruments_only():
    async def go():
        cal = EventsCalendar()
        await cal.create({"kind": "cpi", "date": THU, "time": "16:00", "title": "CPI", "impact": "medium"})
        assert await cal.restriction("NIFTY", "option", ist(2027, 1, 15, 9, 20))
        assert await cal.restriction("^NSEBANK", "future", ist(2027, 1, 15, 9, 29))
        assert await cal.restriction("RELIANCE", "equity", ist(2027, 1, 15, 9, 20)) is None
        assert await cal.restriction("NIFTY", "option", ist(2027, 1, 15, 9, 31)) is None

    run(go())


def test_expiry_day_is_information_only():
    async def go():
        cal = EventsCalendar()
        e = await cal.create({"kind": "expiry", "symbol": "NIFTY", "date": date(2027, 1, 19), "time": "15:30", "title": "Nifty 50 weekly F&O expiry"})
        assert e["symbol"] == "^NSEI" and e["restriction"]["blocks"] is False
        assert await cal.restriction("NIFTY", "option", ist(2027, 1, 19, 15, 0)) is None
        assert await cal.restriction("NIFTY", "option", ist(2027, 1, 19, 9, 15)) is None

    run(go())


def test_restriction_is_cached_per_day_and_refreshed_after_a_change(monkeypatch):
    async def go():
        cal = EventsCalendar()
        await cal.create({"kind": "rbi_policy", "date": date(2027, 2, 5), "time": "10:00", "title": "RBI policy", "impact": "high"})
        assert await cal.restriction("TCS", "equity", ist(2027, 2, 5, 10, 0))
        real = db.sessions

        def no_db():
            raise AssertionError("the database was read again")

        monkeypatch.setattr(ev.db, "sessions", no_db)
        for minute in range(46, 60):  # every bar of the morning: no database read
            await cal.restriction("TCS", "equity", ist(2027, 2, 5, 10, minute))
        monkeypatch.setattr(ev.db, "sessions", real)
        cal.changed()
        assert cal._index == {}
        assert await cal.restriction("TCS", "equity", ist(2027, 2, 5, 10, 0))

    run(go())


# --- Yahoo and Upstox --------------------------------------------------------------------------------------------------


def _epoch(d: date, h: int = 10) -> int:
    return int(datetime.combine(d, dtime(h, 0), timezone.utc).timestamp())


def test_yahoo_events_from_company_facts():
    today = date(2026, 12, 14)
    reliance = {  # Yahoo's real answer for RELIANCE.NS on 14 Dec 2026
        "longName": "Reliance Industries Limited", "earningsTimestamp": 1793354400, "earningsTimestampStart": 1800007200,
        "earningsTimestampEnd": 1800007200, "isEarningsDateEstimate": True, "exDividendDate": 1780617600, "lastSplitDate": 1730073600, "lastSplitFactor": "2:1",
    }
    out = yahoo_events("RELIANCE.NS", reliance, today)
    assert [(e["kind"], e["day"], e["tentative"]) for e in out] == [("results", "2027-01-15", True)]
    assert "not confirmed" in out[0]["title"] and out[0]["time"] is None and out[0]["impact"] == "medium"
    infy = {"longName": "Infosys Limited", "earningsTimestamp": 1799834400, "earningsTimestampStart": 1799834400, "earningsTimestampEnd": 1799834400,
            "isEarningsDateEstimate": False, "exDividendDate": _epoch(date(2026, 12, 20), 0), "lastDividendDate": _epoch(date(2026, 12, 20), 0), "lastDividendValue": 26.0}
    out = {e["kind"]: e for e in yahoo_events("INFY.NS", infy, today)}
    assert out["results"]["day"] == "2027-01-13" and not out["results"]["tentative"] and out["results"]["impact"] == "high"
    assert out["dividend"]["day"] == "2026-12-20" and "₹26.00 a share" in out["dividend"]["title"]
    assert yahoo_events("X.NS", {"earningsTimestampStart": "soon", "exDividendDate": None}, today) == []


class CalMarket:
    def __init__(self, infos: dict) -> None:
        self.infos = infos
        self.calls = []

    async def info(self, symbol: str) -> dict:
        self.calls.append(symbol)
        if symbol not in self.infos:
            raise MarketDataError(f"no facts for {symbol}")
        return self.infos[symbol]


class FakeOptions:
    def __init__(self, today: date) -> None:
        self.today = today

    async def expiries(self, name: str) -> dict:
        d = lambda n: (self.today + timedelta(days=n)).isoformat()  # noqa: E731
        if name == "NIFTY":
            return {"expiries": [{"date": d(2), "weekly": True}, {"date": d(9), "weekly": False}, {"date": d(400), "weekly": False}]}
        if name == "BANKNIFTY":
            raise MarketDataError("Upstox did not answer")
        return {"expiries": [{"date": d(9), "weekly": False}]}


def test_refresh_reads_yahoo_and_upstox_and_keeps_a_hand_set_window():
    today = datetime.now(IST).date()
    infos = {
        "INFY.NS": {"longName": "Infosys Limited", "earningsTimestampStart": _epoch(today + timedelta(days=20)), "earningsTimestampEnd": _epoch(today + timedelta(days=20)), "isEarningsDateEstimate": False},
        "TCS.NS": {"longName": "Tata Consultancy Services Limited", "earningsTimestampStart": _epoch(today + timedelta(days=25)), "isEarningsDateEstimate": True},
    }

    async def go():
        cal = EventsCalendar(CalMarket(infos), FakeOptions(today))
        r = await cal.refresh(["INFY.NS", "TCS.NS", "BAD.NS"])
        assert r["official"]["added"] == len(ev.OFFICIAL)
        assert r["yahoo"]["symbols"] == 2 and r["yahoo"]["added"] == 2
        assert r["expiries"]["added"] == 3 and "BANKNIFTY" not in r["expiries"]["groups"]
        assert any("BAD.NS" in e for e in r["errors"]) and any("BANKNIFTY" in e for e in r["errors"])
        got = await cal.list(today, today + timedelta(days=60), kinds=["results", "expiry"])
        by = {(e["symbol"], e["kind"], e["date"]): e for e in got}
        infy = by[("INFY.NS", "results", (today + timedelta(days=20)).isoformat())]
        assert infy["restriction"]["blocks"] and infy["created_by"] == "system" and infy["source"] == "yahoo"
        tcs = by[("TCS.NS", "results", (today + timedelta(days=25)).isoformat())]
        assert tcs["tentative"] and not tcs["restriction"]["blocks"]
        stock_expiry = by[(None, "expiry", (today + timedelta(days=9)).isoformat())]
        assert stock_expiry["title"] == "Stock F&O monthly expiry" and not stock_expiry["restriction"]["blocks"]
        assert ("^NSEI", "expiry", (today + timedelta(days=2)).isoformat()) in by

        # A hand-set window survives the next refresh; a moved estimate replaces the old date.
        await cal.update(infy["id"], {"restrict_before_minutes": 0, "restrict_after_minutes": 60, "_window_given": True})
        infos["TCS.NS"]["earningsTimestampStart"] = _epoch(today + timedelta(days=30))
        r2 = await cal.refresh(["INFY.NS", "TCS.NS"])
        assert r2["official"]["added"] == 0 and r2["yahoo"]["removed"] == 1 and r2["yahoo"]["added"] == 1
        got = await cal.list(today, today + timedelta(days=60), symbol="TCS", kinds=["results"])
        assert [e["date"] for e in got] == [(today + timedelta(days=30)).isoformat()]
        again = [e for e in await cal.list(today, today + timedelta(days=60), symbol="INFY.NS", kinds=["results"])]
        assert (again[0]["restrict_after_minutes"], again[0]["restrict_custom"]) == (60, True)

    run(go())


# --- the API -----------------------------------------------------------------------------------------------------------


def test_events_crud_api(client):
    # The verified macro dates are seeded at start, with their sources.
    r = client.get("/v1/events", params={"from": "2026-12-01", "to": "2027-03-31", "kinds": "rbi_policy,cpi,gdp"}, headers=KEY)
    assert r.status_code == 200
    seeded = r.json()["events"]
    assert len(seeded) == len(ev.OFFICIAL) and all(e["source"].startswith("https://") and e["created_by"] == "system" for e in seeded)
    rbi = next(e for e in seeded if e["date"] == "2027-02-05")
    assert rbi["restriction"]["blocks"] and rbi["restriction"]["applies_to"] == "all" and "09:45-10:45 IST" in rbi["restriction"]["text"]

    # A user event gets the kind's default window.
    r = client.post("/v1/events", json={"kind": "results", "symbol": "HDFCBANK", "date": "2027-01-17", "title": "HDFC Bank: Q3 results"}, headers=KEY)
    assert r.status_code == 201, r.text
    e = r.json()
    assert e["symbol"] == "HDFCBANK.NS" and e["created_by"] == "user" and e["editable"] == "all"
    assert (e["restrict_before_minutes"], e["restrict_after_minutes"]) == (0, 30) and e["restriction"]["blocks"]

    # Filters: by symbol (with market-wide events, or without) and by kind.
    r = client.get("/v1/events", params={"from": "2027-01-01", "to": "2027-03-31", "symbol": "HDFCBANK.NS", "market_wide": "false"}, headers=KEY)
    assert [x["id"] for x in r.json()["events"]] == [e["id"]]
    r = client.get("/v1/events", params={"from": "2027-01-01", "to": "2027-03-31", "symbol": "HDFCBANK"}, headers=KEY)
    assert len(r.json()["events"]) > 1
    assert client.get("/v1/events", params={"kinds": "earnings"}, headers=KEY).status_code == 422

    # A time after the close moves the default window; an explicit window is kept as set; reset goes back.
    r = client.put(f"/v1/events/{e['id']}", json={"time": "17:00"}, headers=KEY)
    assert (r.json()["restrict_before_minutes"], r.json()["restrict_after_minutes"]) == (375, 30)
    r = client.put(f"/v1/events/{e['id']}", json={"restrict_before_minutes": None, "restrict_after_minutes": None}, headers=KEY)
    assert r.json()["restrict_custom"] and not r.json()["restriction"]["blocks"]
    r = client.put(f"/v1/events/{e['id']}", json={"reset_restriction": True}, headers=KEY)
    assert r.json()["restriction"]["blocks"] and not r.json()["restrict_custom"]

    # The trading engine's answer, through the API.
    r = client.get("/v1/events/restriction", params={"symbol": "HDFCBANK", "instrument": "equity", "at": "2027-01-18T09:20:00+05:30"}, headers=KEY)
    assert r.json()["restricted"] and r.json()["restriction"]["event"]["id"] == e["id"]

    # System events: only the window can change, and they cannot be deleted.
    r = client.put(f"/v1/events/{rbi['id']}", json={"title": "Something else"}, headers=KEY)
    assert r.status_code == 403 and "only its restriction window" in r.json()["detail"]
    r = client.put(f"/v1/events/{rbi['id']}", json={"restrict_before_minutes": 30}, headers=KEY)
    assert r.status_code == 200 and (r.json()["restrict_before_minutes"], r.json()["restrict_after_minutes"]) == (30, 45)
    assert client.delete(f"/v1/events/{rbi['id']}", headers=KEY).status_code == 403

    # Bad input is refused with a reason.
    assert client.post("/v1/events", json={"kind": "results", "date": "2027-01-17", "title": "No stock"}, headers=KEY).status_code == 422
    assert client.post("/v1/events", json={"kind": "custom", "date": "2027-01-17", "time": "25:00", "title": "x"}, headers=KEY).status_code == 422
    r = client.post("/v1/events", json={"kind": "custom", "symbol": "AAPL.US", "date": "2027-01-17", "title": "x"}, headers=KEY)
    assert r.status_code == 422 and "not traded in India" in r.json()["detail"]
    assert client.put("/v1/events/nope", json={"title": "x"}, headers=KEY).status_code == 404

    # Delete a user event.
    assert client.delete(f"/v1/events/{e['id']}", headers=KEY).status_code == 204
    assert client.delete(f"/v1/events/{e['id']}", headers=KEY).status_code == 404


def test_refresh_api_without_upstox(client):
    r = client.post("/v1/events/refresh", json={"symbols": ["RELIANCE.NS"]}, headers=KEY)
    assert r.status_code == 200
    body = r.json()
    assert body["yahoo"]["symbols"] == 1 and "Upstox" in body["expiries"]["note"]
    assert client.get("/v1/events", headers=KEY).json()["last_refresh"]["at"] == body["at"]


@pytest.mark.parametrize("kind", ["split", "bonus"])
def test_split_and_bonus_block_the_ex_date(kind):
    async def go():
        cal = EventsCalendar()
        await cal.create({"kind": kind, "symbol": "ITC.NS", "date": THU, "title": f"ITC {kind}"})
        assert await cal.restriction("ITC", "equity", ist(2027, 1, 14, 15, 29))
        assert await cal.restriction("ITC", "equity", ist(2027, 1, 15, 9, 15)) is None

    run(go())
