"""The owner's real Upstox account: the daily sign-in, the Demo / Real switch, reading the account and orders by hand,
against a fake Upstox (nothing reaches the real one)."""

from __future__ import annotations

import json
import time
from datetime import date, datetime, timezone
from urllib.parse import parse_qs, urlparse

import httpx
import pytest

from app import config, sessions, trade_analysis, upstox_account
from app.market.data import LiveQuote
from app.market.upstox import Instrument
from app.routes import auth as auth_routes

ADMIN = ("boss", "admin-pass-123")


class FakeUpstox:
    """Answers like Upstox's API for the calls this backend makes."""

    def __init__(self) -> None:
        self.calls: list = []
        self.signed_out = False
        self.charges_fail = False
        self.seen: list = []  # (path, params, Api-Version header) of the report calls
        # the trade list (F&O only): a same-day NIFTY CE trade, a PE bought in FY 2025-26 and sold in 2026-27, a BANKNIFTY future sold
        # and never bought back, and a CE left to expire
        ce = {"symbol": "NIFTY", "segment": "FO", "exchange": "NSE", "option_type": "CE", "strike_price": "24000.0", "expiry": "14-08-2026"}
        pe = {"symbol": "NIFTY", "segment": "FO", "exchange": "NSE", "option_type": "PE", "strike_price": "23000", "expiry": "09-04-2026"}
        self.history = [
            {**ce, "trade_date": "2026-08-14", "transaction_type": "BUY", "quantity": 130, "price": 51.5, "trade_id": "100"},
            {**ce, "trade_date": "2026-08-14", "transaction_type": "BUY", "quantity": 65, "price": 51.5, "trade_id": "101"},
            {**ce, "trade_date": "2026-08-14", "transaction_type": "SELL", "quantity": 195, "price": 53.05, "trade_id": "102"},
            {**pe, "trade_date": "2026-03-20", "transaction_type": "BUY", "quantity": 75, "price": 100, "trade_id": "1"},
            {**pe, "trade_date": "2026-04-02", "transaction_type": "SELL", "quantity": 75, "price": 80, "trade_id": "2"},
            {"symbol": "BANKNIFTY", "segment": "FO", "exchange": "NSE", "option_type": "", "expiry": "30-09-2026", "trade_date": "2026-09-01",
             "transaction_type": "SELL", "quantity": 30, "price": 52000, "trade_id": "300"},
            {"symbol": "NIFTY", "segment": "FO", "exchange": "NSE", "option_type": "CE", "strike_price": "25000", "expiry": "30-07-2026",
             "trade_date": "2026-07-28", "transaction_type": "BUY", "quantity": 75, "price": 10, "trade_id": "200"},
        ]
        self.statement = {"2627": [{"scrip_name": "NIFTY 24000 CE", "trade_type": "OPT", "quantity": 195, "buy_date": "14-08-2026", "buy_average": 51.5,
                                    "sell_date": "14-08-2026", "sell_average": 53.05, "buy_amount": 10042.5, "sell_amount": 10344.75},
                                   {"scrip_name": "NIFTY 23000 PE", "trade_type": "OPT", "quantity": 75, "buy_date": "20-03-2026", "buy_average": 100,
                                    "sell_date": "02-04-2026", "sell_average": 80, "buy_amount": 7500, "sell_amount": 6000},
                                   {"scrip_name": "NIFTY 25000 CE", "trade_type": "OPT", "quantity": 75, "buy_date": "28-07-2026", "buy_average": 10,
                                    "sell_date": "30-07-2026", "sell_average": 0, "buy_amount": 750, "sell_amount": 0}]}
        self.positions = [{"trading_symbol": "SBIN", "exchange": "NSE", "instrument_token": "NSE_EQ|INE062A01020", "product": "I", "quantity": 25,
                           "average_price": 800.0, "last_price": 810.0, "pnl": 250.0, "realised": 0, "unrealised": 250.0, "day_buy_quantity": 25}]

    def handler(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        self.calls.append((method, path, request.url.params.get("order_id") or None, request.content.decode() if request.content else ""))
        if self.signed_out and path != "/v2/login/authorization/token":
            return httpx.Response(401, json={"status": "error", "errors": [{"errorCode": "UDAPI100050", "message": "Invalid token"}]})
        if path == "/v2/login/authorization/token":
            form = parse_qs(request.content.decode())
            if form.get("code") != ["good-code"]:
                return httpx.Response(400, json={"status": "error", "errors": [{"errorCode": "UDAPI100057", "message": "Invalid Auth code"}]})
            return httpx.Response(200, json={"access_token": "upx-secret-token", "user_id": "AB1234", "user_name": "Akash", "email": "a@example.com",
                                             "broker": "UPSTOX", "exchanges": ["NSE", "BSE"], "products": ["D", "I"]})
        if path == "/v2/user/get-funds-and-margin":
            return httpx.Response(200, json={"status": "success", "data": {"equity": {"available_margin": 50000.5, "used_margin": 1200, "payin_amount": 0},
                                                                         "commodity": {"available_margin": 0, "used_margin": 0}}})
        if path == "/v2/portfolio/long-term-holdings":
            return httpx.Response(200, json={"status": "success", "data": [
                {"trading_symbol": "INFY", "company_name": "Infosys", "isin": "INE009A01021", "exchange": "NSE", "instrument_token": "NSE_EQ|INE009A01021",
                 "quantity": 10, "average_price": 1500, "last_price": 1600, "close_price": 1590, "pnl": 1000, "day_change": 10, "day_change_percentage": 0.63}]})
        if path == "/v2/portfolio/short-term-positions":
            return httpx.Response(200, json={"status": "success", "data": self.positions})
        if path == "/v2/order/retrieve-all":
            return httpx.Response(200, json={"status": "success", "data": [
                {"order_id": "O1", "trading_symbol": "SBIN", "exchange": "NSE", "transaction_type": "BUY", "quantity": 25, "filled_quantity": 25,
                 "order_type": "MARKET", "product": "I", "status": "complete", "average_price": 800, "order_timestamp": "2026-12-25 10:00:00"}]})
        if path == "/v2/order/trades/get-trades-for-day":
            return httpx.Response(200, json={"status": "success", "data": [
                {"trade_id": "T1", "order_id": "O1", "trading_symbol": "SBIN", "exchange": "NSE", "transaction_type": "BUY", "quantity": 25,
                 "average_price": 800, "product": "I", "exchange_timestamp": "2026-12-25 10:00:01"}]})
        if path == "/v3/order/place":
            return httpx.Response(200, json={"status": "success", "data": {"order_ids": ["NEW1"]}})
        if path == "/v2/order/details":
            return httpx.Response(200, json={"status": "success", "data": {"status": "complete", "filled_quantity": json.loads(self._last_place())["quantity"],
                                                                         "average_price": 801.5}})
        if path == "/v3/order/cancel":
            return httpx.Response(200, json={"status": "success", "data": {"order_ids": [request.url.params.get("order_id")]}})
        if path == "/v2/logout":
            return httpx.Response(200, json={"status": "success"})
        q = dict(request.url.params)
        if path == "/v2/charges/historical-trades":
            a, b = date.fromisoformat(q["start_date"]), date.fromisoformat(q["end_date"])
            rows = [t for t in self.history if q.get("segment") == "FO" and a <= date.fromisoformat(t["trade_date"]) <= b]
            size, page = int(q["page_size"]), int(q["page_number"])
            pages = max(1, -(-len(rows) // size))
            return httpx.Response(200, json={"status": "success", "data": rows[(page - 1) * size: page * size],
                                             "meta_data": {"page": {"page_number": page, "page_size": size, "total_records": len(rows), "total_pages": pages}}})
        if path.startswith("/v2/trade/profit-loss/"):
            self.seen.append((path, q, request.headers.get("api-version")))
            rows = self.statement.get(q["financial_year"], []) if q.get("segment") == "FO" else []
            if path.endswith("/metadata"):
                return httpx.Response(200, json={"status": "success", "data": {"trades_count": len(rows), "page_size_limit": 2}})
            if path.endswith("/data"):
                size, page = int(q["page_size"]), int(q["page_number"])
                return httpx.Response(200, json={"status": "success", "data": rows[(page - 1) * size: page * size],
                                                 "metadata": {"page": {"page_number": page, "page_size": size}}})
            if path.endswith("/charges"):
                if self.charges_fail:
                    return httpx.Response(500, json={"status": "error", "errors": [{"message": "Something went wrong"}]})
                return httpx.Response(200, json={"status": "success", "data": {"charges_breakdown": {
                    "total": 120.5, "brokerage": 40, "taxes": {"gst": 10, "stt": 50, "stamp_duty": 5},
                    "charges": {"transaction": 10, "clearing": 0.5, "others": 0, "sebi_turnover": 5, "demat_transaction": 0}}}})
        return httpx.Response(404, json={"status": "error", "errors": [{"message": f"no route {path}"}]})

    def _last_place(self) -> str:
        return next(c[3] for c in reversed(self.calls) if c[1] == "/v3/order/place")

    def placed(self) -> list:
        return [json.loads(c[3]) for c in self.calls if c[1] == "/v3/order/place"]


class Market:
    """The app's market data, with Upstox's instrument lookup."""

    def __init__(self, inner) -> None:
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    async def instrument(self, symbol: str):
        return Instrument("NSE_EQ|INE062A01020", "NSE", "State Bank of India", "INR") if symbol == "SBIN.NS" else None

    async def live(self, wanted):
        now = datetime.now(timezone.utc)
        return {s: LiveQuote(s, 800.0, 795.0, now, "INR", True) for s in wanted if s == "SBIN.NS"}


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setenv("ADMIN_USERNAME", ADMIN[0])
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN[1])
    monkeypatch.setenv("UPSTOX_API_KEY", "my-api-key")
    monkeypatch.setenv("UPSTOX_API_SECRET", "my-api-secret")
    monkeypatch.setenv("UPSTOX_REDIRECT_URI", "https://backend.example/v1/account/upstox/callback")
    monkeypatch.setenv("FRONTEND_URL", "https://dash.example")
    monkeypatch.setattr(auth_routes, "FAIL_DELAY_SECONDS", 0)
    monkeypatch.setattr(sessions, "PBKDF2_ITERATIONS", 1000)
    fake = FakeUpstox()
    monkeypatch.setattr(upstox_account, "TRANSPORT", httpx.MockTransport(fake.handler))
    sessions.guard.reset()
    sessions.forget()
    upstox_account.forget_in_memory()
    trade_analysis.forget()
    yield fake
    upstox_account.forget_in_memory()
    trade_analysis.forget()
    sessions.forget()


def admin(client) -> dict:
    r = client.post("/auth/login", json={"username": ADMIN[0], "password": ADMIN[1]})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def connect(client, h) -> None:
    url = client.post("/v1/account/upstox/connect", headers=h).json()["url"]
    state = parse_qs(urlparse(url).query)["state"][0]
    r = client.get("/v1/account/upstox/callback", params={"code": "good-code", "state": state}, follow_redirects=False)
    assert r.status_code == 302 and r.headers["location"] == "https://dash.example/account?upstox=connected", r.headers.get("location")


def go_real(client, h, monkeypatch) -> None:
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", True)
    connect(client, h)
    r = client.post("/v1/account/mode", json={"mode": "real", "phrase": upstox_account.REAL_PHRASE}, headers=h)
    assert r.status_code == 200 and r.json()["mode"] == "real" and r.json()["real_on"], r.text


# --- pure parts -------------------------------------------------------------------------------------------------------


def test_the_token_is_sealed_and_only_this_key_opens_it(monkeypatch):
    monkeypatch.setenv("BACKEND_API_KEY", "key-one")
    sealed = upstox_account.seal("upx-secret-token")
    assert "upx-secret-token" not in sealed and upstox_account.unseal(sealed) == "upx-secret-token"
    assert upstox_account.seal("upx-secret-token") != sealed  # a fresh nonce each time
    assert upstox_account.unseal(sealed[:-2] + ("A" if sealed[-2] != "A" else "B") + sealed[-1]) is None  # changed
    monkeypatch.setenv("BACKEND_API_KEY", "key-two")
    assert upstox_account.unseal(sealed) is None  # another key


def test_a_token_ends_at_the_next_330_in_india():
    from zoneinfo import ZoneInfo

    ist = ZoneInfo("Asia/Kolkata")
    morning = datetime(2026, 12, 25, 10, 0, tzinfo=ist).timestamp()
    night = datetime(2026, 12, 25, 2, 0, tzinfo=ist).timestamp()
    assert datetime.fromtimestamp(upstox_account.expiry_after(morning), ist) == datetime(2026, 12, 26, 3, 30, tzinfo=ist)
    assert datetime.fromtimestamp(upstox_account.expiry_after(night), ist) == datetime(2026, 12, 25, 3, 30, tzinfo=ist)


def test_the_sign_in_state_is_signed_and_short_lived():
    s = upstox_account.make_state("user-1", now=1000)
    assert upstox_account.check_state(s, now=1500) == "user-1"
    assert upstox_account.check_state(s, now=1000 + upstox_account.STATE_SECONDS + 1) is None
    assert upstox_account.check_state(s.replace("u1.", "u1.x", 1), now=1500) is None
    assert upstox_account.check_state("rubbish", now=1500) is None


# --- the sign-in ----------------------------------------------------------------------------------------------------------


def test_connect_says_what_is_missing(client, monkeypatch):
    monkeypatch.delenv("UPSTOX_API_SECRET")
    r = client.post("/v1/account/upstox/connect", headers=admin(client))
    assert r.status_code == 503 and "UPSTOX_API_SECRET" in r.json()["detail"]


def test_the_owner_connects_upstox_and_the_token_never_leaves_the_server(client, _setup):
    h = admin(client)
    url = client.post("/v1/account/upstox/connect", headers=h).json()["url"]
    q = parse_qs(urlparse(url).query)
    assert url.startswith(config.UPSTOX_LOGIN_URL) and q["client_id"] == ["my-api-key"] and q["redirect_uri"] == ["https://backend.example/v1/account/upstox/callback"]
    # a state this server did not make, and Upstox refusing the code, both come back to the dashboard with the reason
    bad = client.get("/v1/account/upstox/callback", params={"code": "good-code", "state": "u1.forged"}, follow_redirects=False)
    assert bad.status_code == 302 and "upstox=error" in bad.headers["location"] and not upstox_account.connected()
    refused = client.get("/v1/account/upstox/callback", params={"code": "old-code", "state": q["state"][0]}, follow_redirects=False)
    assert "upstox=error" in refused.headers["location"] and "Invalid+Auth+code" in refused.headers["location"]
    connect(client, h)
    assert upstox_account.connected()
    st = client.get("/v1/account/state", headers=h)
    assert st.status_code == 200 and st.json()["session"]["user_id"] == "AB1234" and st.json()["connected"]
    assert "upx-secret-token" not in st.text
    # kept in the database sealed: a restart finds it again
    upstox_account.forget_in_memory()
    assert not upstox_account.connected()
    import asyncio

    asyncio.run(upstox_account.load())
    assert upstox_account.trading_token() == "upx-secret-token"
    from app.trading import store

    stored = asyncio.run(store.Cache().get(upstox_account.KEY))
    assert "upx-secret-token" not in json.dumps(stored)
    # signing out here signs out at Upstox too
    assert client.delete("/v1/account/upstox", headers=h).status_code == 204
    assert not upstox_account.connected() and any(c[1] == "/v2/logout" for c in _setup.calls)


def test_only_the_admin_sees_the_real_account(client):
    h = admin(client)
    r = client.post("/v1/admin/users", json={"username": "ravi", "name": "Ravi", "password": "ravi-pass-1"}, headers=h)
    assert r.status_code == 201
    u = client.post("/auth/login", json={"username": "ravi", "password": "ravi-pass-1"}).json()
    uh = {"Authorization": f"Bearer {u['access_token']}"}
    assert client.get("/v1/account/mode", headers=uh).json()["mode"] == "demo"  # the header badge: anyone signed in
    for method, path in (("GET", "/v1/account/state"), ("GET", "/v1/account/summary"), ("POST", "/v1/account/upstox/connect"),
                         ("POST", "/v1/account/mode"), ("POST", "/v1/account/orders")):
        r = client.request(method, path, headers=uh, json={"mode": "demo"} if path.endswith("mode") else None)
        assert r.status_code in (403, 422), (path, r.status_code)
        if r.status_code == 403:
            assert "Only the admin" in r.json()["detail"]
    assert client.get("/v1/account/mode").status_code == 401  # not signed in


# --- reading the account ------------------------------------------------------------------------------------------------


def test_the_account_shows_funds_holdings_positions_orders_and_trades(client, _setup):
    h = admin(client)
    assert client.get("/v1/account/summary", headers=h).status_code == 409  # not connected yet
    connect(client, h)
    s = client.get("/v1/account/summary", headers=h).json()
    assert s["funds"]["equity"]["available"] == 50000.5 and s["errors"] == {}
    assert s["holdings"][0]["symbol"] == "INFY" and s["holdings"][0]["invested"] == 15000 and s["holdings"][0]["value"] == 16000
    assert s["positions"][0]["qty"] == 25 and s["totals"]["holdings_pnl"] == 1000 and s["totals"]["open_positions"] == 1
    assert client.get("/v1/account/orders", headers=h).json()["orders"][0]["status"] == "complete"
    assert client.get("/v1/account/trades", headers=h).json()["trades"][0]["side"] == "buy"
    _setup.signed_out = True  # Upstox ended the token early
    r = client.get("/v1/account/orders", headers=h)
    assert r.status_code == 409 and "Connect Upstox" in r.json()["detail"]


# --- the Demo / Real switch -----------------------------------------------------------------------------------------------


def test_the_real_account_needs_the_server_switch_the_sign_in_and_the_phrase(client, monkeypatch):
    h = admin(client)
    r = client.post("/v1/account/mode", json={"mode": "real", "phrase": upstox_account.REAL_PHRASE}, headers=h)
    assert r.status_code == 400 and "LIVE_TRADING_ENABLED" in r.json()["detail"]  # a paper-only server
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", True)
    r = client.post("/v1/account/mode", json={"mode": "real", "phrase": upstox_account.REAL_PHRASE}, headers=h)
    assert r.status_code == 400 and "not connected" in r.json()["detail"]
    connect(client, h)
    r = client.post("/v1/account/mode", json={"mode": "real", "phrase": "real account please"}, headers=h)
    assert r.status_code == 400 and upstox_account.REAL_PHRASE in r.json()["detail"]
    go_real(client, h, monkeypatch)
    gov = client.app.state.trading.gov
    gates = {g["gate"]: g["open"] for g in gov.live_status("a1", "upstox")["gates"]}
    assert gates["the dashboard is on the Real account (Demo / Real switch)"] and gates["Upstox connected (Connect Upstox on the Real account page, once a day)"]
    assert not gates["live trading allowed for this trader (Safety page)"]  # each trader still needs its own permission
    assert client.get("/v1/account/mode", headers=h).json()["real_on"]
    r = client.post("/v1/account/mode", json={"mode": "demo"}, headers=h)  # back to demo: no phrase needed
    assert r.json()["mode"] == "demo" and not gov.live_status("a1", "upstox")["live"]
    actions = [x["action"] for x in client.get("/v1/trading/audit", headers=h).json()["entries"]]
    assert actions.count("account_mode") == 2 and "upstox_connected" in actions


# --- orders by hand ------------------------------------------------------------------------------------------------------------


def test_a_real_order_by_hand_needs_the_real_account_and_stays_under_the_limit(client, monkeypatch, _setup):
    client.app.state.runtime.s.market = Market(client.app.state.runtime.s.market)
    h = admin(client)
    body = {"symbol": "SBIN.NS", "side": "buy", "qty": 10, "order_type": "market", "product": "I"}
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", True)
    connect(client, h)
    r = client.post("/v1/account/orders", json=body, headers=h)
    assert r.status_code == 409 and "Demo account" in r.json()["detail"] and not _setup.placed()
    go_real(client, h, monkeypatch)
    big = client.post("/v1/account/orders", json={**body, "qty": 200}, headers=h)  # 200 x 800 = 1,60,000 > 1,00,000
    assert big.status_code == 400 and "more than the most allowed" in big.json()["detail"] and not _setup.placed()
    assert client.post("/v1/account/orders", json={**body, "symbol": "NIFTY"}, headers=h).status_code == 400
    assert client.post("/v1/account/orders", json={**body, "order_type": "stop"}, headers=h).status_code == 422  # no trigger
    r = client.post("/v1/account/orders", json=body, headers=h)
    assert r.status_code == 201 and r.json()["status"] == "filled" and r.json()["filled_qty"] == 10, r.text
    sent = _setup.placed()[-1]
    assert sent["instrument_token"] == "NSE_EQ|INE062A01020" and sent["transaction_type"] == "BUY" and sent["order_type"] == "MARKET" and sent["product"] == "I"
    # a stop-loss order goes as SL-M with its trigger
    r = client.post("/v1/account/orders", json={**body, "side": "sell", "order_type": "stop", "trigger": 780}, headers=h)
    assert r.status_code == 201 and _setup.placed()[-1]["order_type"] == "SL-M" and _setup.placed()[-1]["trigger_price"] == 780
    # the limit can be raised, then the big order goes
    assert client.put("/v1/account/limits", json={"manual_max_order_value": 200000}, headers=h).status_code == 200
    assert client.post("/v1/account/orders", json={**body, "qty": 200}, headers=h).status_code == 201
    audit = client.get("/v1/trading/audit", headers=h).json()["entries"]
    assert sum(1 for x in audit if x["action"] == "real_order") == 3 and all(x["actor"] == ADMIN[0] for x in audit if x["action"] == "real_order")
    # the global kill switch stops new orders
    client.app.state.trading.gov.s.kill_all = True
    assert client.post("/v1/account/orders", json=body, headers=h).status_code == 409


def test_closing_a_position_and_cancelling_work_on_demo_too(client, monkeypatch, _setup):
    h = admin(client)
    connect(client, h)
    assert client.post("/v1/account/positions/exit", json={"instrument_key": "NSE_EQ|INE062A01020", "product": "I"}, headers=h).status_code == 400  # paper-only server
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", True)
    r = client.post("/v1/account/positions/exit", json={"instrument_key": "NSE_EQ|INE062A01020", "product": "I"}, headers=h)
    assert r.status_code == 200 and r.json()["status"] == "filled", r.text
    sent = _setup.placed()[-1]
    assert sent["transaction_type"] == "SELL" and sent["quantity"] == 25 and sent["order_type"] == "MARKET"
    assert client.post("/v1/account/positions/exit", json={"instrument_key": "NSE_EQ|NOPE", "product": "I"}, headers=h).status_code == 404
    r = client.delete("/v1/account/orders/O9", headers=h)
    assert r.status_code == 200 and r.json()["status"] == "cancelled" and any(c[1] == "/v3/order/cancel" and c[2] == "O9" for c in _setup.calls)


def test_a_broker_made_yesterday_uses_this_mornings_sign_in(monkeypatch, _setup):
    from app.trading.broker import BrokerError, UpstoxBroker

    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", True)
    with pytest.raises(BrokerError):
        UpstoxBroker()  # not connected
    import asyncio

    asyncio.run(upstox_account.save({"access_token": "day-one"}, now=time.time()))
    b = UpstoxBroker(transport=httpx.MockTransport(_setup.handler))
    upstox_account.forget_in_memory()  # the sign-in ended overnight
    with pytest.raises(BrokerError) as ended:
        asyncio.run(b.positions())
    assert "Connect" in str(ended.value) or "connect" in str(ended.value)
    asyncio.run(upstox_account.save({"access_token": "day-two"}, now=time.time()))
    assert asyncio.run(b.positions())[0]["qty"] == 25


# --- earlier trades analysed ------------------------------------------------------------------------------------------------


def test_earlier_trades_are_matched_analysed_and_checked_against_upstoxs_statement(client, monkeypatch, _setup):
    monkeypatch.setattr(trade_analysis, "today_ist", lambda: date(2026, 12, 25))
    monkeypatch.setattr(upstox_account, "HIST_PAGE", 2)  # the trade list comes in pages of two
    h = admin(client)
    q = {"start": "2026-01-01", "end": "2026-12-25"}
    assert client.get("/v1/account/analysis", params=q, headers=h).status_code == 409  # not connected
    connect(client, h)
    r = client.get("/v1/account/analysis", params=q, headers=h)
    assert r.status_code == 200, r.text
    a = r.json()
    k = a["kpis"]
    assert a["errors"] == {} and a["truncated"] == [] and len(a["fills"]) == 7
    assert k["trades"] == 2 and k["realised_pnl"] == round(195 * 1.55 - 1500, 2) and k["wins"] == 1 and k["losses"] == 1 and k["win_rate"] == 50
    same, carried = sorted(a["trips"], key=lambda t: t["days_held"])
    assert same["contract"] == "NIFTY 24,000 CE 14 Aug 2026" and same["same_day"] and same["pnl"] == 302.25
    assert carried["entry_day"] == "2026-03-20" and carried["exit_day"] == "2026-04-02" and carried["pnl"] == -1500 and carried["days_held"] == 13
    ended = [o for o in a["open"] if o["ended"] and o["direction"] == "long"]
    assert len(a["open"]) == 2 and ended[0]["contract"] == "NIFTY 25,000 CE 30 Jul 2026" and k["ended_without_close_value"] == 750
    assert a["charges"]["total"] == 241.0 and a["charges"]["stt"] == 100 and a["net_pnl"] == round(k["realised_pnl"] - 241, 2)
    assert a["statement"]["count"] == 3 and a["statement"]["pnl"] == round(302.25 - 1500 - 750, 2)
    assert a["options"]["underlyings"] == ["NIFTY", "BANKNIFTY"] and a["options"]["kinds"] == ["CE", "PE", "FUT"]
    assert [m["name"] for m in a["monthly"]] == ["2026-03", "2026-04", "2026-07", "2026-08", "2026-09"]
    # Upstox's P&L statement was asked one financial year at a time, in its own date format, naming the API version
    fys = {(p[1]["financial_year"], p[1]["from_date"], p[1]["to_date"]) for p in _setup.seen if p[0].endswith("/charges")}
    assert fys == {("2526", "01-01-2026", "31-03-2026"), ("2627", "01-04-2026", "25-12-2026")}
    assert all(p[2] == "2.0" for p in _setup.seen)
    assert len([p for p in _setup.seen if p[0].endswith("/data")]) == 2  # three lines in pages of two, none asked for 2025-26

    # a filter answers from what was fetched (Upstox is not asked again) and leaves the charges out of the net
    calls = len(_setup.calls)
    ce = client.get("/v1/account/analysis", params={**q, "kind": "CE"}, headers=h).json()
    assert len(_setup.calls) == calls
    assert ce["filtered"] and ce["kpis"]["trades"] == 1 and ce["kpis"]["realised_pnl"] == 302.25 and ce["net_pnl"] is None
    assert ce["all_trades_pnl"] == a["kpis"]["realised_pnl"] and ce["options"] == a["options"]
    assert client.get("/v1/account/analysis", params={**q, "underlying": "BANKNIFTY"}, headers=h).json()["kpis"]["trades"] == 0

    # a part that fails is named and the rest still shows; Refresh asks Upstox again
    _setup.charges_fail = True
    b = client.get("/v1/account/analysis", params={**q, "fresh": "true"}, headers=h).json()
    assert len(_setup.calls) > calls and b["charges"] is None and b["net_pnl"] is None
    assert "F&O charges" in b["errors"] and "Something went wrong" in b["errors"]["F&O charges"] and b["kpis"]["trades"] == 2
    assert client.get("/v1/account/analysis", params={"start": "2026-12-25", "end": "2026-01-01"}, headers=h).status_code == 400
    assert client.get("/v1/account/analysis", params={"start": "2020-01-01", "end": "2026-12-25"}, headers=h).status_code == 400

    # signing out drops the fetched trades
    assert client.delete("/v1/account/upstox", headers=h).status_code == 204
    assert client.get("/v1/account/analysis", params=q, headers=h).status_code == 409
