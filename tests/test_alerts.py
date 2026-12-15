"""Alerts on live prices, the channels they are sent to (mocked: nothing leaves the machine), scheduled reports."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime, timedelta, timezone

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import alerts, db
from app.agent.runtime import Runtime
from app.main import create_app
from app.market.data import LiveQuote
from app.notify import Notifier, clip
from app.scheduler import run_schedule

from . import fakes
from .conftest import KEY, run, sql_only
from .test_runtime import make_agent

T0 = datetime(2026, 12, 14, 4, 0, tzinfo=timezone.utc)  # Monday 09:30 IST


def quote(symbol: str, price: float, prev: float = 25900.0, at: datetime = T0) -> LiveQuote:
    return LiveQuote(symbol=symbol, price=price, previous_close=prev, time=at, currency="" if symbol.startswith("^") else "INR", market_open=True)


class RecordingNotifier:
    def __init__(self, ready=("telegram",)) -> None:
        self.sent = []
        self._ready = set(ready)

    def ready(self, ch: str) -> bool:
        return ch in self._ready

    def describe(self) -> dict:
        return {"app": {"ready": True}, **{c: {"ready": c in self._ready, "missing": [] if c in self._ready else ["X"], "to": None} for c in ("telegram", "email", "whatsapp")}}

    async def send(self, title, body, channels, link=None):
        self.sent.append({"title": title, "body": body, "channels": list(channels), "link": link})
        return {c: "sent" if c in self._ready else "not set up" for c in channels}


async def add_rule(**kw) -> str:
    base = dict(symbol="^NSEI", metric="price", direction="above", level=26000.0, channels=["telegram"], repeat="once", cooldown_minutes=30, last_value=25950.0, last_value_day=date(2026, 12, 14))
    base.update(kw)
    async with db.sessions()() as s:
        r = db.AlertRule(**base)
        s.add(r)
        await s.commit()
        return r.id


async def get_rule(rid: str) -> db.AlertRule:
    async with db.sessions()() as s:
        return await s.get(db.AlertRule, rid)


async def all_events():
    async with db.sessions()() as s:
        return (await s.execute(select(db.AlertEvent).order_by(db.AlertEvent.created_at))).scalars().all()


def test_crossing_rules():
    assert alerts.crossed(25990, 26000, 26000, "above") and alerts.crossed(25990, 26010, 26000, "above")
    assert not alerts.crossed(26010, 26020, 26000, "above")  # already above: waits for the next crossing
    assert not alerts.crossed(None, 26020, 26000, "above")  # nothing seen before
    assert alerts.crossed(26010, 25990, 26000, "below") and not alerts.crossed(25990, 26010, 26000, "below")
    assert alerts.crossed(26010, 25990, 26000, "cross") and alerts.crossed(25990, 26010, 26000, "cross")


def test_a_once_rule_goes_off_once_on_the_crossing_and_switches_off():
    n = RecordingNotifier()

    async def go():
        rid = await add_rule()
        eng = alerts.AlertEngine(fakes.FakeMarket(), None, n)
        await eng.reload()
        a = await eng.check([quote("^NSEI", 25980)], T0)
        b = await eng.check([quote("^NSEI", 26012.35)], T0 + timedelta(seconds=5))
        await asyncio.gather(*list(eng._sends))
        c = await eng.check([quote("^NSEI", 25990)], T0 + timedelta(seconds=10))
        d = await eng.check([quote("^NSEI", 26020)], T0 + timedelta(seconds=15))
        return rid, a, b, c, d, await get_rule(rid), await all_events()

    rid, a, b, c, d, rule, events = run(go())
    assert a == [] and b == [rid] and c == [] and d == []
    assert rule.enabled is False and rule.fire_count == 1
    assert len(events) == 1 and events[0].kind == "price" and events[0].deliveries == {"app": "shown", "telegram": "sent"}
    assert events[0].title == "Nifty 50 crossed above 26,000.00"
    assert "26,012.35" in events[0].body and "+0.43% today" in events[0].body and "now off" in events[0].body
    assert n.sent[0]["channels"] == ["telegram"]


def test_an_every_rule_waits_for_its_cool_down_and_two_engines_never_send_twice():
    n = RecordingNotifier()

    async def go():
        rid = await add_rule(repeat="every", direction="cross", cooldown_minutes=30)
        e1, e2 = alerts.AlertEngine(fakes.FakeMarket(), None, n), alerts.AlertEngine(fakes.FakeMarket(), None, n)
        await e1.reload()
        await e2.reload()
        first = [await e.check([quote("^NSEI", 26010)], T0) for e in (e1, e2)]  # both see the same crossing
        soon = await e1.check([quote("^NSEI", 25990)], T0 + timedelta(minutes=5))  # crossed back, inside the cool-down
        later = await e1.check([quote("^NSEI", 26005)], T0 + timedelta(minutes=40))
        await asyncio.gather(*list(e1._sends), *list(e2._sends))
        return rid, first, soon, later, await get_rule(rid)

    rid, first, soon, later, rule = run(go())
    assert sorted(len(x) for x in first) == [0, 1]  # one engine claimed it
    assert soon == [] and later == [rid]
    assert rule.enabled is True and rule.fire_count == 2


def test_todays_change_starts_at_zero_each_day():
    n = RecordingNotifier()

    async def go():
        rid = await add_rule(metric="change_pct", direction="below", level=-1.0, last_value=-1.4, last_value_day=date(2026, 12, 11))
        eng = alerts.AlertEngine(fakes.FakeMarket(), None, n)
        await eng.reload()
        # Friday ended at -1.4%; on Monday -1.2% is a fall through -1% from the day's start (0%).
        fired = await eng.check([quote("RELIANCE.NS", 1240.0, prev=1255.0), quote("^NSEI", 25589.2, prev=25900.0)], T0)
        await asyncio.gather(*list(eng._sends))
        return rid, fired, await all_events()

    rid, fired, events = run(go())
    assert fired == [rid] and events[0].title == "Nifty 50 is down 1.20% today"


def test_the_engine_reads_the_feed_and_polls(monkeypatch):
    """With a feed, trades arrive through a listener; every poll the latest prices are read as well."""
    from app.market.feed import Listener

    class Feed:
        def __init__(self):
            self.listener = None

        async def watch(self, wanted):
            self.listener = Listener()
            self.listener.symbols.update(wanted)
            return self.listener

        def unwatch(self, listener):
            self.listener = None

    feed, n = Feed(), RecordingNotifier()
    market = fakes.FakeMarket(live_quotes={"^NSEI": quote("^NSEI", 25970)})

    async def go():
        rid = await add_rule()
        eng = alerts.AlertEngine(market, feed, n, poll_seconds=2, refresh_seconds=60)
        eng.start()
        await asyncio.sleep(0.2)
        feed.listener.push(quote("^NSEI", 26001, at=datetime.now(timezone.utc)))
        for _ in range(50):
            await asyncio.sleep(0.05)
            if n.sent:
                break
        await eng.stop()
        return rid, await get_rule(rid)

    rid, rule = run(go())
    assert n.sent and n.sent[0]["title"].startswith("Nifty 50 crossed above") and rule.enabled is False


# --- channels (mocked) ------------------------------------------------------------------------------------------------


def test_channels_send_with_their_own_apis(monkeypatch):
    for k, v in {
        "TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "987654",
        "TWILIO_ACCOUNT_SID": "AC1", "TWILIO_AUTH_TOKEN": "tok", "TWILIO_WHATSAPP_FROM": "+14155238886", "ALERT_WHATSAPP_TO": "+919800000000",
        "SMTP_HOST": "smtp.example.com", "SMTP_PORT": "587", "SMTP_USER": "me@example.com", "SMTP_PASSWORD": "pw", "ALERT_EMAIL_TO": "me@example.com",
    }.items():
        monkeypatch.setenv(k, v)
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if "telegram" in req.url.host:
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(201, json={"sid": "SM1"})

    mails = []

    class FakeSMTP:
        def __init__(self, host, port):
            self.host, self.port = host, port

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def login(self, user, pw):
            assert (user, pw) == ("me@example.com", "pw")

        def send_message(self, msg):
            mails.append(msg)

    n = Notifier(transport=httpx.MockTransport(handler), smtp_factory=FakeSMTP)
    out = asyncio.run(n.send("Nifty 50 crossed above 26,000", "Nifty 50 is at 26,012.35.", ["telegram", "whatsapp", "email", "sms"], "http://localhost:5400/alerts"))
    assert out == {"telegram": "sent", "whatsapp": "sent", "email": "sent"}
    tg = next(r for r in seen if "telegram" in r.url.host)
    assert tg.url.path == "/bot123:abc/sendMessage" and json.loads(tg.content)["chat_id"] == "987654"
    assert "http://localhost:5400/alerts" in json.loads(tg.content)["text"]
    wa = next(r for r in seen if "twilio" in r.url.host)
    form = dict(x.split("=", 1) for x in wa.content.decode().split("&"))
    assert form["From"] == "whatsapp%3A%2B14155238886" and form["To"] == "whatsapp%3A%2B919800000000"
    assert mails[0]["Subject"] == "Nifty 50 crossed above 26,000" and "26,012.35" in mails[0].get_content()
    d = n.describe()
    assert d["telegram"]["to"] == "chat ***654" and d["email"]["to"] == "m***@example.com" and d["whatsapp"]["to"].endswith("0000")
    assert "abc" not in json.dumps(d) and "pw" not in json.dumps(d)  # no secret in what the dashboard sees


def test_a_channel_not_set_up_or_failing_says_so(monkeypatch):
    for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "SMTP_HOST", "TWILIO_ACCOUNT_SID"):
        monkeypatch.delenv(k, raising=False)
    n = Notifier(transport=httpx.MockTransport(lambda r: httpx.Response(400, json={"ok": False, "description": "Bad Request: chat not found"})))
    assert asyncio.run(n.send("t", "b", ["telegram", "email"])) == {"telegram": "not set up", "email": "not set up"}
    assert n.describe()["telegram"]["missing"] == ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"]
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "5")
    out = asyncio.run(n.send("t", "b", ["telegram"]))
    assert out["telegram"].startswith("failed: Telegram 400: Bad Request: chat not found") and "/start" in out["telegram"]


def test_long_text_is_clipped_for_chat_apps():
    t = clip("x" * 5000, 100, "full text in the dashboard")
    assert len(t) <= 100 and t.endswith("full text in the dashboard")


# --- the API ------------------------------------------------------------------------------------------------------------


@pytest.fixture
def api():
    market = fakes.FakeMarket(live_quotes={"^NSEI": quote("^NSEI", 25864.25), "RELIANCE.NS": quote("RELIANCE.NS", 1282.0, prev=1270.0)})
    services = fakes.services(market=market)
    services.notifier = RecordingNotifier(ready=())
    app = create_app(services=services, run_scheduler=False)
    with TestClient(app) as c:
        yield c


def test_rules_through_the_api(api):
    r = api.post("/v1/alerts/rules", headers=KEY, json={"symbol": "nifty", "level": 25800, "direction": "above", "channels": ["telegram"]})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["symbol"] == "^NSEI" and body["text"] == "Nifty 50 crosses above 25,800.00"
    assert "already above" in body["warning"] and "Telegram not set up" in body["channel_warning"]
    assert body["now"]["price"] == 25864.25
    far = api.post("/v1/alerts/rules", headers=KEY, json={"symbol": "^NSEI", "level": 260})
    assert far.status_code == 400 and "far from today's price" in far.json()["detail"]
    nolive = api.post("/v1/alerts/rules", headers=KEY, json={"symbol": "TCS.NS", "level": 4000})
    assert nolive.status_code == 400 and "no live price" in nolive.json()["detail"]
    pct = api.post("/v1/alerts/rules", headers=KEY, json={"symbol": "RELIANCE.NS", "metric": "change_pct", "direction": "below", "level": -2, "repeat": "every"})
    assert pct.status_code == 201 and pct.json()["text"] == "RELIANCE today's change crosses below −2.00%"
    rules = api.get("/v1/alerts/rules", headers=KEY).json()
    assert len(rules["rules"]) == 2 and rules["engine"] == {"running": False}
    rid = body["id"]
    up = api.put(f"/v1/alerts/rules/{rid}", headers=KEY, json={"level": 26000, "channels": []})
    assert up.status_code == 200 and up.json()["level"] == 26000 and up.json()["warning"] is None
    assert api.delete(f"/v1/alerts/rules/{rid}", headers=KEY).status_code == 204
    assert api.delete(f"/v1/alerts/rules/{rid}", headers=KEY).status_code == 404


def test_events_channels_and_reports_through_the_api(api):
    ch = api.get("/v1/alerts/channels", headers=KEY).json()
    assert ch["channels"]["app"]["ready"] is True and ch["channels"]["telegram"]["ready"] is False
    t = api.post("/v1/alerts/channels/telegram/test", headers=KEY)
    assert t.status_code == 400 and "Backend/.env" in t.json()["detail"]

    async def add():
        n = RecordingNotifier()
        await alerts.record(n, "price", "Nifty 50 crossed above 26,000.00", "body", ["telegram"], symbol="^NSEI", value=26001)

    asyncio.run(add())
    ev = api.get("/v1/alerts/events", headers=KEY).json()
    assert ev["unread"] == 1 and ev["events"][0]["deliveries"] == {"app": "shown", "telegram": "sent"}
    assert api.post("/v1/alerts/events/read", headers=KEY, json={}).json() == {"marked": 1}
    assert api.get("/v1/alerts/events", headers=KEY).json()["unread"] == 0
    reps = api.get("/v1/alerts/reports", headers=KEY).json()["reports"]
    assert reps and reps[0]["agent_name"] and reps[0]["notify"] is None
    sid = reps[0]["id"]
    put = api.put(f"/v1/schedules/{sid}", headers=KEY, json={"notify": ["telegram", "email", "telegram"]})
    assert put.status_code == 200 and put.json()["notify"] == ["telegram", "email"]
    bad = api.put(f"/v1/schedules/{sid}", headers=KEY, json={"notify": ["sms"]})
    assert bad.status_code == 422


def test_a_schedule_with_notify_sends_its_answer():
    llm = fakes.ScriptLLM(["## Pre-market\n\n**Nifty** looks range-bound today."])
    n = RecordingNotifier()

    async def go():
        a = await make_agent()
        async with db.sessions()() as s:
            row = db.Schedule(agent_id=a.id, label="Daily pre-market report", cron="45 8 * * 1-5", task="Nifty outlook", notify=["telegram"])
            s.add(row)
            await s.commit()
            sid = row.id
        await run_schedule(Runtime(fakes.services(llm=llm)), sid, n)
        return await all_events()

    events = run(go())
    assert events[0].kind == "report" and events[0].title.startswith("Daily pre-market report, ")
    assert "**Nifty**" in events[0].body  # the dashboard keeps the markdown
    assert n.sent[0]["body"] == "Pre-market\n\nNifty looks range-bound today."  # chat apps get plain text


@sql_only
def test_new_columns_are_added_to_an_older_table():
    """A database made before `notify` existed gets the column at start (no migration step)."""
    from sqlalchemy import text

    async def go():
        async with db.engine().begin() as conn:
            await conn.run_sync(db.Base.metadata.drop_all)
            await conn.execute(text("CREATE TABLE schedules (id VARCHAR(36) PRIMARY KEY, agent_id VARCHAR(36), label VARCHAR(200), cron VARCHAR(100), timezone VARCHAR(64), task TEXT, enabled BOOLEAN, next_run_at TIMESTAMP, last_run_at TIMESTAMP, last_status VARCHAR(40), last_conversation_id VARCHAR(36), claimed_until TIMESTAMP)"))
        await db.init_db()
        async with db.engine().begin() as conn:
            cols = await conn.run_sync(lambda c: [x["name"] for x in __import__("sqlalchemy").inspect(c).get_columns("schedules")])
        return cols

    assert "notify" in run(go())
