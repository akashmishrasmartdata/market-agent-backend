"""
Alerts: "tell me when Nifty crosses 26,000" (or when a stock is down 2% today), checked on every live trade.

- The rules' instruments are watched on the Upstox feed (every trade); every ALERT_POLL_SECONDS the latest prices are
  also read (Yahoo-only instruments, and a safety net if the feed is down).
- A rule goes off when the value crosses its level between two checks: from below to at-or-above ("above"), from
  above to at-or-below ("below"), or either way ("cross"). A level that is already passed when the rule is made waits
  for the next crossing. Today's change starts at 0 each trading day.
- Going off is claimed in the database first (one update that also checks the cool-down), so a rule never goes off
  twice, even with two backends on one database. "once" switches the rule off; "every" keeps it for the next crossing,
  at most once per cool-down.
- Every alert is a notification in the dashboard; it is also sent to the rule's channels (app/notify.py).
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

from sqlalchemy import or_, select, update

from . import config, db
from .analysis.report import price_text
from .market import symbols
from .market.data import LiveQuote
from .notify import Notifier

logger = logging.getLogger("alerts")
IST = ZoneInfo("Asia/Kolkata")
METRICS = ("price", "change_pct")
DIRECTIONS = ("above", "below", "cross")


def crossed(prev: Optional[float], value: float, level: float, direction: str) -> bool:
    if prev is None:
        return False
    up = prev < level <= value
    down = prev > level >= value
    return up if direction == "above" else down if direction == "below" else (up or down)


def display_name(symbol: str) -> str:
    if symbol in symbols.INDICES:
        return symbols.INDICES[symbol][1]
    if symbol in symbols.FUTURES:
        return symbols.FUTURES[symbol][2]
    return symbols.NAMES_BY_SYMBOL.get(symbol) or re.sub(r"\.(NS|BO|MCX|CDS)$", "", symbol)


def money(symbol: str, x: float) -> str:
    return price_text(x, "" if symbols.is_points(symbol) else "INR")


def pct_text(x: float) -> str:
    return f"{'+' if x > 0 else '−' if x < 0 else ''}{abs(x):.2f}%"


def value_of(metric: str, q: LiveQuote) -> Optional[float]:
    if metric == "change_pct":
        return 100 * (q.price / q.previous_close - 1) if q.previous_close else None
    return q.price


def rule_text(r) -> str:
    """'Nifty 50 crosses above 26,000' / 'RELIANCE today's change crosses below −2.00%'."""
    name = display_name(r.symbol)
    way = {"above": "crosses above", "below": "crosses below", "cross": "crosses"}[r.direction]
    level = pct_text(r.level) if r.metric == "change_pct" else money(r.symbol, r.level)
    what = f"{name} today's change" if r.metric == "change_pct" else name
    return f"{what} {way} {level}"


def plain(md: str) -> str:
    """Markdown -> text for chat apps and email: no heading marks, bold marks or link syntax."""
    t = re.sub(r"^#{1,6}\s*", "", md, flags=re.M)
    t = re.sub(r"(\*\*|__)(.+?)\1", r"\2", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", t)
    return t.strip()


def link(path: str = "/alerts") -> Optional[str]:
    return f"{config.DASHBOARD_URL}{path}" if config.DASHBOARD_URL else None


def event_out(e: db.AlertEvent) -> dict:
    return {
        "id": e.id, "rule_id": e.rule_id, "kind": e.kind, "symbol": e.symbol, "title": e.title, "body": e.body, "value": e.value,
        "deliveries": e.deliveries or {}, "read": e.read, "created_at": db.aware(e.created_at).isoformat() if e.created_at else None,
    }


async def record(
    notifier: Notifier, kind: str, title: str, body: str, channels: List[str], rule_id: Optional[str] = None, symbol: Optional[str] = None,
    value: Optional[float] = None, path: str = "/alerts",
) -> dict:
    """Keeps the notification for the dashboard and sends it to the channels: the saved event, with how each went."""
    deliveries = {"app": "shown"}
    if channels:
        deliveries.update(await notifier.send(title, plain(body), channels, link(path)))
    async with db.sessions()() as s:
        e = db.AlertEvent(rule_id=rule_id, kind=kind, symbol=symbol, title=title[:300], body=body, value=value, deliveries=deliveries)
        s.add(e)
        await s.commit()
        return event_out(e)


@dataclass
class Rule:
    id: str
    symbol: str
    metric: str
    direction: str
    level: float
    channels: List[str]
    repeat: str
    cooldown_minutes: int
    note: str
    last_fired_at: Optional[datetime]

    @classmethod
    def of(cls, r: db.AlertRule) -> "Rule":
        return cls(r.id, r.symbol, r.metric, r.direction, r.level, list(r.channels or []), r.repeat, r.cooldown_minutes or 0, r.note or "", db.aware(r.last_fired_at))


class AlertEngine:
    def __init__(self, market, feed, notifier: Notifier, poll_seconds: Optional[int] = None, refresh_seconds: int = 60) -> None:
        self.market = market
        self.feed = feed
        self.notifier = notifier
        self.poll_seconds = max(2, poll_seconds or config.ALERT_POLL_SECONDS)
        self.refresh_seconds = refresh_seconds
        self.rules: Dict[str, Rule] = {}
        self.last: Dict[str, Tuple[float, date]] = {}  # rule id -> (value at the last check, its trading day)
        self._dirty: Set[str] = set()
        self._changed = asyncio.Event()
        self._listener = None
        self._watched: Set[str] = set()
        self._task: Optional[asyncio.Task] = None
        self._sends: Set[asyncio.Task] = set()
        self.checks = 0
        self.last_check: Optional[float] = None

    def describe(self) -> dict:
        return {
            "running": bool(self._task and not self._task.done()), "rules": len(self.rules), "instruments": len(self._watched),
            "live_feed": self._listener is not None, "checks": self.checks,
            "last_check": datetime.fromtimestamp(self.last_check).astimezone(IST).isoformat() if self.last_check else None,
        }

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="alerts")

    async def stop(self) -> None:
        tasks = [t for t in [self._task, *self._sends] if t is not None]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._task = None
        if self._listener is not None and self.feed is not None:
            self.feed.unwatch(self._listener)
            self._listener = None
        try:
            await self._flush()
        except Exception:  # noqa: BLE001 - only the last seen values; they are read again from live prices
            pass

    def changed(self) -> None:
        """A rule was added, changed or removed: read them again now."""
        self._changed.set()

    # --- the loop -----------------------------------------------------------------------------------------------

    async def _loop(self) -> None:
        while True:
            try:
                self._changed.clear()
                await self._flush()
                await self.reload()
                await self._watch()
                deadline = time.monotonic() + self.refresh_seconds
                while not self._changed.is_set() and time.monotonic() < deadline:
                    quotes = await self._next(min(self.poll_seconds, max(0.1, deadline - time.monotonic())))
                    if quotes:
                        await self.check(quotes)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a database or network blip must not end the alerts
                logger.exception("alerts cycle failed")
                await asyncio.sleep(10)

    async def reload(self) -> None:
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.AlertRule).where(db.AlertRule.enabled.is_(True)))).scalars().all()
        self.rules = {r.id: Rule.of(r) for r in rows}
        for r in rows:
            if r.id not in self.last and r.last_value is not None and r.last_value_day is not None:
                self.last[r.id] = (r.last_value, r.last_value_day)
        for gone in set(self.last) - set(self.rules):
            self.last.pop(gone, None)

    async def _watch(self) -> None:
        wanted = {r.symbol for r in self.rules.values()}
        if self.feed is None or wanted == self._watched:
            self._watched = wanted
            return
        if self._listener is not None:
            self.feed.unwatch(self._listener)
            self._listener = None
        if wanted:
            self._listener = await self.feed.watch(sorted(wanted))
        self._watched = wanted

    async def _next(self, timeout: float) -> List[LiveQuote]:
        """The trades the feed pushed, or (every poll_seconds) the latest prices of every rule's instrument."""
        events = [self._changed] + ([self._listener.event] if self._listener is not None else [])
        waits = [asyncio.create_task(e.wait()) for e in events]
        try:
            done, _ = await asyncio.wait(waits, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in waits:
                t.cancel()
        if self._listener is not None and self._listener.event.is_set():
            return self._listener.take()
        if self._changed.is_set() or not self._watched:
            return []
        live = await self.market.live(sorted(self._watched))
        return list(live.values())

    async def check(self, quotes: List[LiveQuote], now: Optional[datetime] = None) -> List[str]:
        """Checks every rule against these prices; returns the ids of the rules that went off."""
        now = now or db.now()
        self.checks += 1
        self.last_check = time.time()
        fired = []
        by_symbol: Dict[str, List[Rule]] = {}
        for r in self.rules.values():
            by_symbol.setdefault(r.symbol, []).append(r)
        for q in quotes:
            for r in by_symbol.get(q.symbol, []):
                value = value_of(r.metric, q)
                if value is None:
                    continue
                day = q.time.astimezone(IST).date()
                prev_value, prev_day = self.last.get(r.id, (None, None))
                if r.metric == "change_pct" and prev_day is not None and day != prev_day:
                    prev_value = 0.0  # a new trading day starts at no change
                self.last[r.id] = (value, day)
                self._dirty.add(r.id)
                if not crossed(prev_value, value, r.level, r.direction):
                    continue
                if r.last_fired_at and now - r.last_fired_at < timedelta(minutes=r.cooldown_minutes):
                    continue
                if await self._claim(r, value, day, now):
                    fired.append(r.id)
                    self._send(r, q, value)
        return fired

    async def _claim(self, r: Rule, value: float, day: date, now: datetime) -> bool:
        async with db.sessions()() as s:
            res = await s.execute(
                update(db.AlertRule)
                .where(
                    db.AlertRule.id == r.id,
                    db.AlertRule.enabled.is_(True),
                    or_(db.AlertRule.last_fired_at.is_(None), db.AlertRule.last_fired_at < now - timedelta(minutes=r.cooldown_minutes)),
                )
                .values(last_fired_at=now, fire_count=db.AlertRule.fire_count + 1, last_value=value, last_value_day=day, enabled=r.repeat == "every")
            )
            await s.commit()
        if res.rowcount != 1:
            return False
        r.last_fired_at = now
        if r.repeat != "every":
            self.rules.pop(r.id, None)
        return True

    def _send(self, r: Rule, q: LiveQuote, value: float) -> None:
        title, body = message(r, q, value)
        task = asyncio.create_task(record(self.notifier, "price", title, body, r.channels, rule_id=r.id, symbol=r.symbol, value=value))
        self._sends.add(task)
        task.add_done_callback(self._sends.discard)

    async def _flush(self) -> None:
        """Keeps the last seen values, so a restart still sees a crossing that happened while it was down."""
        ids, self._dirty = self._dirty, set()
        if not ids:
            return
        async with db.sessions()() as s:
            for rid in ids:
                if rid in self.last:
                    v, d = self.last[rid]
                    await s.execute(update(db.AlertRule).where(db.AlertRule.id == rid).values(last_value=v, last_value_day=d))
            await s.commit()


def message(r, q: LiveQuote, value: float) -> Tuple[str, str]:
    name = display_name(r.symbol)
    change = 100 * (q.price / q.previous_close - 1) if q.previous_close else 0.0
    at = q.time.astimezone(IST).strftime("%d %b %H:%M IST")
    if r.metric == "change_pct":
        title = f"{name} is {'up' if change >= 0 else 'down'} {abs(change):.2f}% today"
    else:
        way = "above" if value >= r.level else "below"
        title = f"{name} crossed {way} {money(r.symbol, r.level)}"
    body = f"{name} is at {money(r.symbol, q.price)} ({pct_text(change)} today), {at}.\nAlert: {rule_text(r)}."
    if r.repeat == "once":
        body += " This alert is now off."
    if r.note:
        body += f"\nYour note: {r.note}"
    return title, body
