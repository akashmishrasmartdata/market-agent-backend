"""
Upstox market data (https://upstox.com/developer/api-documentation): live prices and daily candles straight from NSE,
BSE, MCX and NSE currency futures, read with the owner's Analytics Token (UPSTOX_ACCESS_TOKEN: read-only, valid one year, made at
https://account.upstox.com/developer/apps#analytics; market data needs no static IP).

Symbols stay Yahoo-style everywhere else in the backend:
- RELIANCE.NS -> NSE_EQ|<ISIN>, RELIANCE.BO (or 500325.BO) -> BSE_EQ|<ISIN>, from Upstox's daily instrument files;
- ^NSEI, ^NSEBANK, ^BSESN... (symbols.INDICES) -> NSE_INDEX|... / BSE_INDEX|...;
- GOLD.MCX, SILVER.MCX, CRUDEOIL.MCX... and USDINR.CDS, EURINR.CDS... (symbols.FUTURES) -> the nearest monthly futures
  contract (MCX_FO from the MCX file, NCD_FO from the NSE file; it rolls to the next contract after its last trading
  day, like GOLD1! on charting sites). Its history is that contract's own: Upstox gives expired contracts only to
  Upstox Plus, and not for MCX.

Indian markets only: a symbol not listed in India (US shares, S&P 500, COMEX...) is refused. Company facts and the
name search come from Yahoo (data.YahooMarketData), search filtered to NSE/BSE, and so does an NSE/BSE price when
Upstox fails (token expired, rate limit, outage). Futures have no other source: an Upstox failure there is said
plainly. Exchange rates (=X) stay reachable for converting a company's reported figures.
"""

from __future__ import annotations

import asyncio
import bisect
import gzip
import json
import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote, unquote
from zoneinfo import ZoneInfo

import httpx
import numpy as np

from .. import config
from . import symbols
from .data import YAHOO_REFUSALS, Candles, LiveQuote, MarketDataError, YahooMarketData

logger = logging.getLogger("market.upstox")

IST = ZoneInfo("Asia/Kolkata")
API = "https://api.upstox.com"
BOD_URL = "https://assets.upstox.com/market-quote/instruments/exchange/{}.json.gz"  # public, refreshed ~06:00 IST
QUOTES_PER_CALL = 500  # Upstox's limit for a market quote request
AT_ONCE = 4  # requests in flight (Upstox allows 50 a second, 500 a minute)
# Upstox's limits for the account (about 50 a second, 500 a minute and 2,000 in 30 minutes; over them it refuses every
# request for a while). This server stays under them and keeps the last part for price quotes: one quote request
# prices up to 500 instruments (the dashboards, the trader's scan), so the trader's bar refreshes can never lock the
# prices out. A request over the budget is not sent: it fails at once and is asked again later.
LIMIT_MINUTE = 450
LIMIT_30_MIN = 1800
QUOTE_RESERVE_MINUTE = 60  # of LIMIT_MINUTE, for quotes only
QUOTE_RESERVE_30_MIN = 250  # of LIMIT_30_MIN, for quotes only
# Of what is left, the last part is kept for the few requests that must not wait behind a reload of every stock's bars:
# index bars (NSE_INDEX / BSE_INDEX) and whatever runs inside `with priority():` (the NIFTY options trial's futures bars,
# its legs' bars and its option chains).
PRIORITY_RESERVE_MINUTE = 15
PRIORITY_RESERVE_30_MIN = 200
PRIORITY: ContextVar[bool] = ContextVar("upstox_priority", default=False)


@contextmanager
def priority():
    """Upstox requests made inside it (and in tasks started inside it) may use the priority reserve."""
    token = PRIORITY.set(True)
    try:
        yield
    finally:
        PRIORITY.reset(token)

# A refusal (429) holds back only the kind of request Upstox refused (bars, option chains, the rest), so the bars'
# refusal never stops the prices; a refused quote holds back every kind (the account is locked out). While a kind waits,
# one request of it goes out every so often as a probe, and only its own answer ends its wait: a quote that is answered
# never releases a burst of bar requests into a refusal again.
COOL_SECONDS = 60  # a refused kind waits this long (longer if Upstox says Retry-After) ...
QUOTE_PROBE_SECONDS = 5  # ... except one quote request this often ...
PROBE_SECONDS = 10  # ... or one request of another kind this often (none while the quotes are refused too)
MAX_COOL_SECONDS = 900  # the most a Retry-After is waited for
PER_SECOND = 20  # requests sent in any one second, every kind together (Upstox allows about 50): a burst waits its turn
KIND_TEXT = {"quotes": "prices", "candles": "bars", "options": "option chains", "feed": "the live feed's sign-in", "margin": "margin figures", "other": "requests"}
# Upstox's margin calculator (the SDK's ChargeApi.post_margin): it computes what a basket of orders would block, SPAN +
# exposure with the hedge counted; it places nothing. The only request this client sends that is not a GET.
MARGIN_PATH = "/v2/charges/margin"
# Each process keeps its last 30 minutes of requests in the store under LOG_KEY + its own id (every LOG_SECONDS and at
# shutdown); the next one counts them at start, so a restart's reload (every bar again) stays inside Upstox's limits.
LOG_KEY = "upstox:requests:"
LOG_SECONDS = 20

INDEX_KEYS = {sym: key for sym, (key, _) in symbols.INDICES.items()}
# Index futures the trading agent reads (their volume and VWAP) and can paper-trade: name -> the dashboard's spot symbol.
INDEX_FUTURES = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "FINNIFTY": "^CNXFIN", "MIDCPNIFTY": None, "NIFTYNXT50": None, "SENSEX": "^BSESN",
                 "BANKEX": "^BSEBANKEX"}
INDEX_FUTURES_BOOK = {"SENSEX": "BSE", "BANKEX": "BSE"}  # in BSE's instrument file (BSE_FO); the rest in NSE's (NSE_FO)
# A futures line names its index by underlying_symbol, and by underlying_key (the index's own instrument key).
INDEX_FUTURE_KEYS = {"NSE_INDEX|Nifty 50": "NIFTY", "NSE_INDEX|Nifty Bank": "BANKNIFTY", "NSE_INDEX|Nifty Fin Service": "FINNIFTY",
                     "NSE_INDEX|NIFTY MID SELECT": "MIDCPNIFTY", "NSE_INDEX|Nifty Next 50": "NIFTYNXT50", "BSE_INDEX|SENSEX": "SENSEX",
                     "BSE_INDEX|BANKEX": "BANKEX"}

# Regular hours in IST, (open, close). MCX's evening close follows US daylight saving (23:30 or 23:55): the later one.
# CDS = NSE currency derivatives.
HOURS = {"NSE": ((9, 15), (15, 30)), "BSE": ((9, 15), (15, 30)), "MCX": ((9, 0), (23, 55)), "CDS": ((9, 0), (17, 0))}

# Chart intervals: name -> (Upstox unit, size, calendar days shown). Upstox gives at most a month of 1-15 minute
# candles a request and a quarter of longer ones (from 2022), so a longer span is asked in pieces; today's candles come
# from its intraday endpoint.
INTERVALS = {
    "1m": ("minutes", 1, 7), "3m": ("minutes", 3, 20), "5m": ("minutes", 5, 30), "10m": ("minutes", 10, 60),
    "15m": ("minutes", 15, 60), "30m": ("minutes", 30, 120), "1h": ("hours", 1, 365),
}
BARS_KEEP_SECONDS = 600  # earlier days' bars (they do not change during the day): kept while asked for, dropped 10 minutes after the last ask (memory: the shortlist changes all day)
TODAY_CACHE_SECONDS = 15  # today's bars
TODAY_KEEP_SECONDS = 3600  # today's bars not asked for in an hour are dropped (the trader's shortlist changes all day)
PRUNE_SECONDS = 600  # how often the bar caches are pruned

TOKEN_HELP = (
    "make a new Analytics Token at account.upstox.com/developer/apps#analytics and put it in Backend/.env as "
    "UPSTOX_ACCESS_TOKEN, then restart the backend"
)


def unreachable(exc: Exception) -> str:
    """Why Upstox could not be reached, in plain words. A connection cut while it is being set up (reset during the TLS
    handshake) while other sites work is what a network firewall that blocks upstox.com does."""
    text = str(exc).lower()
    if isinstance(exc, httpx.ConnectError) and any(w in text for w in ("reset by peer", "ssl", "eof", "handshake")):
        return ("Upstox could not be reached: this network cut the connection to upstox.com (usually a firewall that "
                "blocks the site). Check that upstox.com opens in a browser on this network, or use another network")
    return f"Upstox could not be reached ({type(exc).__name__})"


class UpstoxError(Exception):
    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class Instrument:
    key: str  # Upstox instrument key, e.g. NSE_EQ|INE002A01018
    exchange: str  # NSE, BSE, MCX or CDS (NSE currency futures): sets the trading hours
    name: str
    currency: str  # "INR", or "" for an index (points)
    unit: str = ""  # futures: what the price is per (e.g. "per 10 g", "per $1")
    contract: str = ""  # futures: the contract, e.g. "GOLD FUT 05 FEB 27"


# --- pure helpers (tested without the network) ----------------------------------------------------------------------


def session_open(exchange: str, now: datetime) -> bool:
    """Within the exchange's regular hours on a weekday (holidays are caught by the last trade's age)."""
    local = now.astimezone(IST)
    if local.weekday() >= 5:
        return False
    (oh, om), (ch, cm) = HOURS[exchange]
    return (oh, om) <= (local.hour, local.minute) < (ch, cm)


def session_over(exchange: str, day: date, now: datetime) -> bool:
    """Is `day`'s session finished (15 minutes after its close, so the closing figures are final)?"""
    local = now.astimezone(IST)
    if day != local.date():
        return day < local.date()
    ch, cm = HOURS[exchange][1]
    return local >= datetime(local.year, local.month, local.day, ch, cm, tzinfo=IST) + timedelta(minutes=15)


def book_day(now: datetime) -> date:
    """The instrument files are rebuilt around 06:00 IST: before 06:30 the day's file is yesterday's."""
    return (now.astimezone(IST) - timedelta(hours=6, minutes=30)).date()


def parse_book(rows: List[dict]) -> dict:
    """An exchange's instrument file -> what the symbols need: equities by trading symbol (BSE also by its numeric
    code), as (key, name); and the monthly futures of symbols.FUTURES by underlying (MCX commodities, NSE currencies),
    as [(last trading time ms, key, contract)] soonest first. Weekly contracts are left out (thinly traded). fo: the
    NSE stocks with futures (the F&O list of the day)."""
    eq: Dict[str, tuple] = {}
    fo: set = set()
    fut: Dict[str, list] = {}
    idx: Dict[str, list] = {}
    wanted = {(seg, u) for seg, u, _, _ in symbols.FUTURES.values()}
    for r in rows:
        seg, key = r.get("segment"), r.get("instrument_key")
        if not key:
            continue
        if seg in ("NSE_FO", "BSE_FO") and r.get("instrument_type") == "FUT":
            u = r.get("underlying_symbol") if r.get("underlying_symbol") in INDEX_FUTURES else INDEX_FUTURE_KEYS.get(str(r.get("underlying_key") or ""))
            if u and seg == ("BSE_FO" if INDEX_FUTURES_BOOK.get(u) == "BSE" else "NSE_FO"):
                last = int(r.get("last_trading_date") or r.get("expiry") or 0)
                idx.setdefault(u, []).append((last, key, str(r.get("trading_symbol") or key), int(r.get("lot_size") or 1)))
                continue
            if seg == "NSE_FO" and not u and r.get("underlying_type", "EQUITY") in ("EQUITY", "EQ") and r.get("underlying_symbol"):
                fo.add(str(r["underlying_symbol"]).upper())
        if seg in ("NSE_EQ", "BSE_EQ"):
            name = str(r.get("short_name") or r.get("name") or "")
            names = [str(r.get("trading_symbol") or "").upper()]
            if seg == "BSE_EQ" and r.get("exchange_token"):
                names.append(str(r["exchange_token"]))
            for n in filter(None, names):
                # The equity line wins over a bond or other listing with the same symbol.
                if n not in eq or r.get("instrument_type") in ("EQ", "A", "B"):
                    eq[n] = (key, name or n)
        elif r.get("instrument_type") == "FUT" and (seg, r.get("underlying_symbol")) in wanted and not r.get("weekly"):
            last = int(r.get("last_trading_date") or r.get("expiry") or 0)
            fut.setdefault(r["underlying_symbol"], []).append((last, key, str(r.get("trading_symbol") or key)))
    for v in list(fut.values()) + list(idx.values()):
        v.sort()
    return {"eq": eq, "fut": fut, "idx_fut": idx, "fo": sorted(fo)}


def front(contracts: List[tuple], now: datetime) -> Optional[tuple]:
    """The nearest futures contract still trading (its last trading time not yet passed)."""
    ms = now.timestamp() * 1000
    return next((c for c in contracts if c[0] > ms), None)


def candles_from(symbol: str, inst: Instrument, rows: List[list], now: datetime) -> Candles:
    """Upstox daily candles ([time, open, high, low, close, volume, oi], any order) -> Candles, one per day, oldest
    first, without a session that is still running."""
    by_day: Dict[date, tuple] = {}
    for r in rows:
        try:
            d = date.fromisoformat(str(r[0])[:10])  # e.g. 2026-12-11T00:00:00+05:30 (IST)
            o, h, lo, c = (float(x) for x in r[1:5])
            v = float(r[5] or 0) if len(r) > 5 else 0.0
        except (TypeError, ValueError, IndexError):
            continue
        if c > 0:
            by_day[d] = (o, h, lo, c, v)
    days = sorted(by_day)
    if inst.contract:
        # A futures contract is listed months before it trades: until its first trade Upstox repeats a placeholder
        # price with no volume. Those days are not prices.
        while days and by_day[days[0]][4] <= 0:
            days.pop(0)
    dropped = bool(days) and not session_over(inst.exchange, days[-1], now)
    if dropped:
        days = days[:-1]
    if len(days) < 2:
        raise MarketDataError(f"too little price history for {symbol} on Upstox ({len(days)} days)")
    a = np.array([by_day[d] for d in days], float)
    name = f"{inst.name} · {inst.contract}" if inst.contract else inst.name
    return Candles(
        symbol=symbol, dates=days, open=a[:, 0], high=a[:, 1], low=a[:, 2], close=a[:, 3], volume=a[:, 4],
        currency=inst.currency, name=name, dropped_in_progress=dropped, unit=inst.unit,
    )


def bars_from(rows: List[list]) -> Dict[int, list]:
    """Upstox candles ([time, open, high, low, close, volume, oi], any order) -> {epoch seconds: [t, o, h, l, c, v]}."""
    out: Dict[int, list] = {}
    for r in rows:
        try:
            t = int(datetime.fromisoformat(str(r[0])).timestamp())
            o, h, lo, c = (float(x) for x in r[1:5])
            v = float(r[5] or 0) if len(r) > 5 else 0.0
        except (TypeError, ValueError, IndexError):
            continue
        if c > 0:
            out[t] = [t, o, h, lo, c, v]
    return out


def pieces(frm: date, to: date, days: int) -> List[Tuple[date, date]]:
    """[frm, to] in spans of at most `days` days (each (from, to), both included), newest first."""
    out = []
    end = to
    while end >= frm:
        start = max(frm, end - timedelta(days=days - 1))
        out.append((start, end))
        end = start - timedelta(days=1)
    return out


def live_from(entry: dict, symbol: str, inst: Instrument, now: datetime) -> Optional[LiveQuote]:
    """One entry of Upstox's full market quote -> LiveQuote. The previous close is cp when given, else the last price
    less net_change (the change from yesterday's close)."""
    try:
        price = float(entry["last_price"])
        if entry.get("cp"):
            prev = float(entry["cp"])
        else:
            prev = price - float(entry["net_change"])
    except (KeyError, TypeError, ValueError):
        return None
    if price <= 0 or prev <= 0:
        return None
    try:
        traded = datetime.fromtimestamp(int(entry["last_trade_time"]) / 1000, timezone.utc)
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        traded = now
    if traded.year < 2000:  # "0" for an instrument that has not traded
        traded = now
    is_open = session_open(inst.exchange, now) and now - traded < timedelta(minutes=20)
    return LiveQuote(symbol=symbol, price=price, previous_close=prev, time=traded, currency=inst.currency, market_open=is_open, unit=inst.unit)


# --- the market data source ----------------------------------------------------------------------------------------


class UpstoxMarketData:
    """MarketData from Upstox for Indian exchanges, Yahoo for the rest (and for NSE/BSE when Upstox fails)."""

    def __init__(
        self,
        token: str = config.UPSTOX_ACCESS_TOKEN,
        fallback=None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        years: int = config.HISTORY_YEARS,
        cache_seconds: int = config.MARKET_CACHE_SECONDS,
    ) -> None:
        self.token = token
        self.yahoo = fallback if fallback is not None else YahooMarketData()
        self._transport = transport
        self.years = min(years, 10)  # Upstox gives up to a decade of daily candles in one request
        self.cache_seconds = cache_seconds
        self._books: Dict[str, Tuple[date, dict]] = {}
        self._candles: Dict[str, Tuple[str, Candles]] = {}  # symbol -> (instrument key, candles): a roll refetches
        self._live: Dict[str, Tuple[float, LiveQuote]] = {}
        self._bars: Dict[tuple, tuple] = {}  # (symbol, interval, days) -> ((key, day), fetched at, {t: bar}) for earlier days
        self._today: Dict[tuple, tuple] = {}  # (symbol, interval) -> (key, fetched at, {t: bar}) for today
        self._pruned_at = 0.0
        self._timings: Dict[date, tuple] = {}  # day -> (open, close) in UTC, or () when closed
        self._locks: Dict[str, asyncio.Lock] = {}
        self._sem: Optional[asyncio.Semaphore] = None
        self.last_ok: Optional[float] = None
        self.last_error: Optional[str] = None
        self._sent: List[Tuple[float, str]] = []  # (time, kind) of the requests sent in the last 30 minutes
        self._cool: Dict[str, float] = {}  # kind -> waiting until, after Upstox refused it; "all": a quote was refused
        self._probe: Dict[str, float] = {}  # kind -> when its last probe went out
        self.refused = 0  # refused by Upstox (429) since the start
        self.refused_by: Dict[str, int] = {}  # ... by kind
        self.last_refusal: Optional[dict] = None  # the last 429: when, which kind and path, Upstox's own words, Retry-After
        self.held = 0  # not sent: over this server's budget, or while waiting after a refusal

    def requests(self, now: Optional[float] = None) -> dict:
        """The requests sent to Upstox in the last minute and 30 minutes (by kind), against the budget."""
        now = time.time() if now is None else now
        self._trim(now)
        kinds: Dict[str, int] = {}
        for _, k in self._sent:
            kinds[k] = kinds.get(k, 0) + 1
        waits = {k: max(1, round(v - now)) for k, v in self._cool.items() if v > now}
        last = dict(self.last_refusal) if self.last_refusal else None
        if last:
            last["at"] = datetime.fromtimestamp(last["at"], timezone.utc).isoformat()
        return {"last_minute": self._last_minute(now), "last_30_min": len(self._sent), "budget_minute": LIMIT_MINUTE, "budget_30_min": LIMIT_30_MIN,
                "per_second": PER_SECOND, "by_kind_30_min": kinds, "refused": self.refused, "refused_by_kind": dict(self.refused_by), "held": self.held,
                "waiting_s": max(waits.values(), default=0), "waiting_by_kind": waits, "last_refusal": last}

    def describe(self) -> dict:
        return {
            "provider": "upstox",
            "covers": "NSE, BSE, MCX and NSE currency futures, live (Indian markets only); company facts and search from Yahoo Finance",
            "ok": self.last_error is None,
            "last_ok": datetime.fromtimestamp(self.last_ok, timezone.utc).isoformat() if self.last_ok else None,
            "error": self.last_error,
            "requests": self.requests(),
            "yahoo": YAHOO_REFUSALS.note(),
        }

    def _prune(self) -> None:
        """Drops cached bars that would be fetched again anyway: earlier days' bars of another day or not asked for in
        BARS_KEEP_SECONDS, and today's bars not asked for in TODAY_KEEP_SECONDS. Without this the caches keep every
        symbol the trader ever shortlisted (and every expired contract), and memory grows all day, day after day."""
        now = time.time()
        if now - self._pruned_at < PRUNE_SECONDS:
            return
        self._pruned_at = now
        today = datetime.now(IST).date()
        for k in [k for k, v in self._bars.items() if v[0][1] != today or now - v[1] > BARS_KEEP_SECONDS]:
            del self._bars[k]
        for k in [k for k, v in self._today.items() if now - v[1] > TODAY_KEEP_SECONDS]:
            del self._today[k]

    def _lock(self, key: str) -> asyncio.Lock:
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]

    # --- HTTP ------------------------------------------------------------------------------------------------------

    def _fail(self, message: str, status: Optional[int] = None) -> UpstoxError:
        self.last_error = message
        return UpstoxError(message, status)

    # --- the request budget (LIMIT_MINUTE, LIMIT_30_MIN) -----------------------------------------------------------

    @staticmethod
    def _kind(path: str) -> str:
        if path.startswith("/v2/market-quote/"):
            return "quotes"
        if path.startswith("/v3/historical-candle/") or path.startswith("/v2/historical-candle/"):
            return "candles"
        if path.startswith("/v2/option/"):
            return "options"
        if path.startswith("/v3/feed/"):
            return "feed"  # the live feed's sign-in: always let through, as quotes are
        if path.startswith("/v2/charges/"):
            return "margin"
        return "other"

    def _trim(self, now: float) -> None:
        i = bisect.bisect_left(self._sent, (now - 1800.0,))
        if i:
            del self._sent[:i]

    def _last_minute(self, now: float) -> int:
        return len(self._sent) - bisect.bisect_left(self._sent, (now - 60.0,))

    @staticmethod
    def _priority(kind: str, path: str) -> bool:
        if kind in ("quotes", "feed"):
            return False
        return PRIORITY.get() or any(k in unquote(path) for k in ("NSE_INDEX|", "BSE_INDEX|"))

    def _check(self, kind: str, path: str = "") -> None:
        """Refuses a request about to be sent (UpstoxError 429, nothing sent) when it would go over the budget, or while
        Upstox refuses its kind (all kinds after a refused quote), unless it goes out as that kind's probe."""
        now = time.time()
        self._trim(now)
        quotes = kind in ("quotes", "feed")
        if kind != "feed":
            all_until = self._cool.get("all", 0.0)
            until = max(all_until, self._cool.get(kind, 0.0))
            if now < until:
                every = QUOTE_PROBE_SECONDS if kind == "quotes" else PROBE_SECONDS
                if (kind != "quotes" and now < all_until) or now - self._probe.get(kind, 0.0) < every:
                    self.held += 1
                    what = "" if kind == "quotes" or now < all_until else f" for {KIND_TEXT.get(kind, kind)}"
                    raise UpstoxError(f"Upstox's rate limit was reached{what}; asking again in {max(1, round(until - now))} s", 429)
                self._probe[kind] = now
        if quotes:
            reserve_m, reserve_h = 0, 0
        elif self._priority(kind, path):
            reserve_m, reserve_h = QUOTE_RESERVE_MINUTE, QUOTE_RESERVE_30_MIN
        else:
            reserve_m, reserve_h = QUOTE_RESERVE_MINUTE + PRIORITY_RESERVE_MINUTE, QUOTE_RESERVE_30_MIN + PRIORITY_RESERVE_30_MIN
        if self._last_minute(now) >= LIMIT_MINUTE - reserve_m or len(self._sent) >= LIMIT_30_MIN - reserve_h:
            self.held += 1
            raise UpstoxError("this server's Upstox requests are at their limit for the moment (kept under Upstox's); asked again shortly", 429)

    async def _pace(self) -> None:
        """Waits until fewer than PER_SECOND requests went out in the last second: a burst (the trader's bar refreshes at
        the turn of a minute, a start-up) is spread out instead of going over Upstox's per-second limit."""
        while True:
            now = time.time()
            i = bisect.bisect_left(self._sent, (now - 1.0,))
            if len(self._sent) - i < PER_SECOND:
                return
            await asyncio.sleep(min(1.0, max(0.005, self._sent[i][0] + 1.0 - now)))

    async def _admit(self, kind: str, path: str = "") -> None:
        """Counts a request about to be sent (after _check and _pace)."""
        self._check(kind, path)
        await self._pace()
        self._sent.append((time.time(), kind))

    def _refused(self, kind: str, path: str, r: httpx.Response) -> str:
        """A 429: its kind waits (all kinds when a quote was refused), with what Upstox said kept for /health."""
        now = time.time()
        self.refused += 1
        self.refused_by[kind] = self.refused_by.get(kind, 0) + 1
        try:
            err = ((r.json() or {}).get("errors") or [{}])[0]
            detail = " ".join(str(x) for x in (err.get("errorCode") or err.get("error_code"), err.get("message")) if x) or r.text[:200]
        except Exception:  # noqa: BLE001 - not JSON
            detail = r.text[:200]
        retry: Optional[float] = None
        try:
            retry = float(r.headers.get("Retry-After")) if r.headers.get("Retry-After") else None
        except ValueError:
            retry = None
        wait = max(float(COOL_SECONDS), min(retry or 0.0, float(MAX_COOL_SECONDS)))
        scope = "all" if kind == "quotes" else kind
        self._cool[scope] = max(self._cool.get(scope, 0.0), now + wait)
        self._probe[kind] = now  # the refused request was this kind's probe: the next one goes after its interval
        self.last_refusal = {"at": now, "kind": kind, "path": path.split("?")[0][:120], "detail": detail[:200], "retry_after": retry,
                             "wait_s": round(wait), "last_minute": self._last_minute(now), "last_second": len(self._sent) - bisect.bisect_left(self._sent, (now - 1.0,))}
        logger.warning("Upstox refused a %s request (429, %s): %s; that kind waits %.0f s", kind, path.split("?")[0][:80], detail[:200], wait)
        if kind == "quotes":
            return "Upstox's rate limit was reached; prices come from Yahoo for a moment"
        return f"Upstox's rate limit was reached for {KIND_TEXT.get(kind, kind)}; asked again in about {round(wait)} s (prices still flow)"

    # --- the request log across a restart (LOG_KEY in the store; app/main.py saves and reads it) ------------------------

    def log_snapshot(self, now: Optional[float] = None) -> dict:
        """This process's requests of the last 30 minutes, counted by kind and second, and any wait Upstox imposed."""
        now = time.time() if now is None else now
        self._trim(now)
        per: Dict[str, Dict[int, int]] = {}
        for t, k in self._sent:
            row = per.setdefault(k, {})
            row[int(t)] = row.get(int(t), 0) + 1
        return {"at": now, "sent": {k: [[s, n] for s, n in sorted(v.items())] for k, v in per.items()},
                "cool": {k: v for k, v in self._cool.items() if v > now}}

    def seed_log(self, snapshots: List[dict], now: Optional[float] = None) -> int:
        """Counts the requests of the process before a restart (its last 30 minutes) in this one's budget, and keeps any
        wait Upstox imposed on it: a restart's reloads never start from zero and run over Upstox's 30-minute limit.
        Returns how many requests were counted."""
        now = time.time() if now is None else now
        added: List[Tuple[float, str]] = []
        for snap in snapshots:
            if not isinstance(snap, dict) or now - float(snap.get("at") or 0) > 1800:
                continue
            for kind, rows in (snap.get("sent") or {}).items():
                for s, n in rows or []:
                    if 0 <= now - float(s) < 1800:
                        added.extend([(float(s), str(kind))] * int(n))
            for kind, until in (snap.get("cool") or {}).items():
                if float(until) > now:
                    self._cool[str(kind)] = max(self._cool.get(str(kind), 0.0), min(float(until), now + MAX_COOL_SECONDS))
        if added:
            self._sent = sorted(self._sent + added)
        return len(added)

    async def _get(self, path: str, params: Optional[dict] = None, timeout: float = 20.0) -> dict:
        return await self._ask("GET", path, params=params, timeout=timeout)

    async def margin(self, legs: List[dict], product: str = "I") -> dict:
        """What Upstox would block for these legs together (its margin calculator; nothing is placed): {margins: one
        per leg (span_margin, exposure_margin, net_buy_premium, total_margin, ...), required_margin, final_margin}.
        legs: {key, qty (units), side "buy" | "sell", price}."""
        body = {"instruments": [{"instrument_key": l["key"], "quantity": int(l["qty"]), "product": product,
                                 "transaction_type": "BUY" if l["side"] == "buy" else "SELL",
                                 **({"price": round(float(l["price"]), 2)} if l.get("price") else {})} for l in legs]}
        return await self._ask("POST", MARGIN_PATH, body=body, timeout=10.0)

    async def _ask(self, method: str, path: str, params: Optional[dict] = None, body: Optional[dict] = None, timeout: float = 20.0) -> dict:
        if method != "GET" and (method, path) != ("POST", MARGIN_PATH):
            # this client reads market data and asks the margin calculator: an order, or any other write, is never sent from here
            raise UpstoxError(f"refused: the market data client sends no {method} to {path}")
        if self._sem is None:
            self._sem = asyncio.Semaphore(AT_ONCE)
        headers = {"Accept": "application/json", "Authorization": f"Bearer {self.token}"}
        kind = self._kind(path)
        fail = self._fail if kind != "margin" else (lambda message, status=None: UpstoxError(message, status))
        try:
            async with self._sem:
                await self._admit(kind, path)
                async with httpx.AsyncClient(base_url=API, timeout=timeout, transport=self._transport, headers=headers) as client:
                    r = await (client.get(path, params=params) if method == "GET" else client.post(path, json=body))
        except httpx.TimeoutException as exc:
            raise fail(f"Upstox did not answer within {int(timeout)} s") from exc
        except httpx.HTTPError as exc:
            raise fail(unreachable(exc)) from exc
        if r.status_code in (401, 403) and kind == "margin":
            # the token may read market data and still not the margin calculator: not a token problem for the rest
            raise fail(f"Upstox's margin calculator refused this token ({r.status_code})", r.status_code)
        if r.status_code == 401:
            raise fail(f"Upstox refused the token (expired or revoked): {TOKEN_HELP}", 401)
        if r.status_code == 429:
            raise fail(self._refused(kind, path, r), 429)
        try:
            answer = r.json()
        except ValueError:
            answer = {}
        if not isinstance(answer, dict):
            answer = {}
        if r.status_code >= 400 or answer.get("status") != "success":
            errors = answer.get("errors") or [{}]
            detail = (errors[0] or {}).get("message") or r.text[:200]
            raise fail(f"Upstox {r.status_code}: {detail}", r.status_code)
        if kind == "margin":  # the margin calculator's answer says nothing about the market data's own health
            self._cool.pop(kind, None)
            return answer.get("data") or {}
        self.last_ok, self.last_error = time.time(), None
        self._cool.pop(kind, None)  # Upstox answers this kind again (only its own answer ends its wait)
        if kind == "quotes":
            self._cool.pop("all", None)
        return answer.get("data") or {}

    async def _book(self, exchange: str) -> dict:
        """The exchange's instruments (NSE, BSE or MCX; NSE's file also holds its currency futures), downloaded once a day."""
        today = book_day(datetime.now(timezone.utc))
        hit = self._books.get(exchange)
        if hit and hit[0] == today:
            return hit[1]
        async with self._lock(f"book:{exchange}"):
            hit = self._books.get(exchange)
            if hit and hit[0] == today:
                return hit[1]
            try:
                async with httpx.AsyncClient(timeout=60.0, transport=self._transport) as client:
                    r = await client.get(BOD_URL.format(exchange))
                r.raise_for_status()
                book = await asyncio.to_thread(lambda: parse_book(json.loads(gzip.decompress(r.content))))
            except Exception as exc:  # noqa: BLE001 - yesterday's list still maps symbols
                if hit:
                    logger.warning("Upstox %s instruments not refreshed, using yesterday's: %s", exchange, exc)
                    return hit[1]
                raise self._fail(f"Upstox's {exchange} instrument list could not be read ({type(exc).__name__})") from exc
            self._books[exchange] = (today, book)
            return book

    # --- symbols ---------------------------------------------------------------------------------------------------

    async def instrument(self, symbol: str) -> Optional[Instrument]:
        """The Upstox instrument behind a symbol, or None when Upstox does not carry it."""
        if symbol in INDEX_KEYS:
            key = INDEX_KEYS[symbol]
            return Instrument(key, key.split("_")[0], symbols.INDICES[symbol][1], "")
        if symbol.endswith((".NS", ".BO")):
            exchange = "NSE" if symbol.endswith(".NS") else "BSE"
            hit = (await self._book(exchange))["eq"].get(symbol[:-3].upper())
            return Instrument(hit[0], exchange, hit[1], "INR") if hit else None
        if symbol in symbols.FUTURES:
            seg, underlying, name, unit = symbols.FUTURES[symbol]
            book, exchange = ("MCX", "MCX") if seg == "MCX_FO" else ("NSE", "CDS")
            contract = front((await self._book(book))["fut"].get(underlying, []), datetime.now(timezone.utc))
            if contract is None:
                raise MarketDataError(f"no {underlying} futures contract is trading on {book} today")
            return Instrument(contract[1], exchange, name, "INR", unit, contract[2])
        return None

    async def _resolve(self, symbol: str) -> Optional[Instrument]:
        """instrument(), with an Upstox failure turned into None for NSE/BSE (Yahoo answers) and an error for futures."""
        if not allowed(symbol):
            raise MarketDataError(symbols.not_indian(symbol))
        try:
            return await self.instrument(symbol)
        except UpstoxError as exc:
            if symbol in symbols.FUTURES:
                raise MarketDataError(f"{venue(symbol)} prices come from Upstox, which failed: {exc}") from exc
            logger.warning("Upstox cannot map %s, using Yahoo: %s", symbol, exc)
            return None

    # --- MarketData ------------------------------------------------------------------------------------------------

    async def candles(self, symbol: str) -> Candles:
        symbol = symbol.strip()
        inst = await self._resolve(symbol)
        if inst is None:
            return await self.yahoo.candles(symbol)
        async with self._lock(f"c:{symbol}"):
            hit = self._candles.get(symbol)
            if hit and hit[0] == inst.key and time.time() - hit[1].fetched_at < self.cache_seconds:
                return hit[1]
            now = datetime.now(timezone.utc)
            to = now.astimezone(IST).date()
            frm = to - timedelta(days=int(365.25 * self.years))
            try:
                data = await self._get(f"/v3/historical-candle/{quote(inst.key, safe='')}/days/1/{to.isoformat()}/{frm.isoformat()}")
            except UpstoxError as exc:
                if symbol in symbols.FUTURES:
                    raise MarketDataError(f"{venue(symbol)} prices come from Upstox, which failed: {exc}") from exc
                logger.warning("Upstox candles for %s failed, using Yahoo: %s", symbol, exc)
                return await self.yahoo.candles(symbol)
            c = candles_from(symbol, inst, data.get("candles") or [], now)
            self._candles[symbol] = (inst.key, c)
            return c

    async def live(self, wanted: List[str]) -> Dict[str, LiveQuote]:
        """Latest trades from Upstox (to the second); Yahoo only for NSE/BSE when Upstox fails. Nothing for a symbol not
        listed in India."""
        wanted = list(dict.fromkeys(wanted))
        insts: Dict[str, Instrument] = {}
        for s in wanted:
            try:
                inst = await self._resolve(s)
            except MarketDataError:
                continue  # not Indian, or futures with Upstox down: no price rather than a wrong one
            if inst is not None:
                insts[s] = inst
        now_s = time.time()
        out = {s: hit[1] for s in insts if (hit := self._live.get(s)) and now_s - hit[0] < config.LIVE_CACHE_SECONDS}
        missing = {s: i for s, i in insts.items() if s not in out}
        if missing:
            try:
                fresh = await self._fetch_live(missing)
            except UpstoxError as exc:
                logger.warning("Upstox live prices failed, using Yahoo: %s", exc)
                fresh = {}
            for s, q in fresh.items():
                self._live[s] = (now_s, q)
            out.update(fresh)
        rest = [s for s in wanted if s not in out and s not in symbols.FUTURES and allowed(s)]
        if rest:
            out.update(await self.yahoo.live(rest))
        return out

    async def _fetch_live(self, insts: Dict[str, Instrument]) -> Dict[str, LiveQuote]:
        by_key = {i.key: s for s, i in insts.items()}
        keys, out = list(by_key), {}
        now = datetime.now(timezone.utc)
        for n in range(0, len(keys), QUOTES_PER_CALL):
            data = await self._get("/v2/market-quote/quotes", {"instrument_key": ",".join(keys[n : n + QUOTES_PER_CALL])})
            for entry in data.values():  # keyed "NSE_EQ:RELIANCE"; instrument_token is the key we asked for
                s = by_key.get(str(entry.get("instrument_token") or ""))
                q = live_from(entry, s, insts[s], now) if s else None
                if q:
                    out[s] = q
        return out

    # --- chart bars -------------------------------------------------------------------------------------------------

    async def intraday_bars(self, symbol: str, interval: str, days: Optional[int] = None) -> Tuple[Instrument, List[list]]:
        """Bars of 1 minute to 1 hour (INTERVALS) for the chart: the last days plus today's so far (the newest one still
        forming while the market is open), oldest first, as [epoch seconds, open, high, low, close, volume]. `days`
        asks for a longer span than the chart's (intraday research)."""
        inst = await self._resolve(symbol.strip())
        if inst is None:
            raise MarketDataError(f"{symbol}: intraday charts come from Upstox, which does not carry it")
        return inst, await self.key_bars(inst.key, interval, days, name=symbol)

    async def key_bars(self, key: str, interval: str, days: Optional[int] = None, name: str = "", today_ttl: float = TODAY_CACHE_SECONDS) -> List[list]:
        """intraday_bars for an Upstox instrument key (also futures and options that have no symbol here)."""
        self._prune()
        unit, size, span = INTERVALS[interval]
        span = max(span, min(int(days or 0), 1000))
        qkey = quote(key, safe="")
        today = datetime.now(IST).date()
        slot = (name or key, interval, span)
        try:
            async with self._lock(f"b:{name or key}:{interval}"):
                hit = self._bars.get(slot)
                if hit and hit[0] == (key, today):
                    earlier = hit[2]  # earlier days' bars do not change during the day
                    self._bars[slot] = (hit[0], time.time(), earlier)  # asked for again: kept
                else:
                    step = 28 if unit == "minutes" and size <= 15 else 89
                    answers = await asyncio.gather(
                        *(self._get(f"/v3/historical-candle/{qkey}/{unit}/{size}/{b.isoformat()}/{a.isoformat()}") for a, b in pieces(today - timedelta(days=span), today, step))
                    )
                    earlier = {}
                    for d in answers:
                        earlier.update(bars_from(d.get("candles") or []))
                    self._bars[slot] = ((key, today), time.time(), earlier)
                hit = self._today.get(slot[:2])
                if hit and hit[0] == key and time.time() - hit[1] < today_ttl:
                    now_bars = hit[2]
                else:
                    now_bars = bars_from((await self._get(f"/v3/historical-candle/intraday/{qkey}/{unit}/{size}")).get("candles") or [])
                    self._today[slot[:2]] = (key, time.time(), now_bars)
        except UpstoxError as exc:
            raise MarketDataError(f"intraday prices come from Upstox, which failed: {exc}") from exc
        merged = {**earlier, **now_bars}
        return [merged[t] for t in sorted(merged)]

    async def full_quotes(self, keys: List[str]) -> Dict[str, dict]:
        """Upstox's full market quotes (last price, day OHLC, volume, VWAP as average_price, 5-level depth, circuit
        limits, last trade time) by instrument key, 500 keys a request."""
        out: Dict[str, dict] = {}
        keys = list(dict.fromkeys(keys))
        for n in range(0, len(keys), QUOTES_PER_CALL):
            data = await self._get("/v2/market-quote/quotes", {"instrument_key": ",".join(keys[n : n + QUOTES_PER_CALL])})
            for entry in data.values():
                k = str(entry.get("instrument_token") or "")
                if k:
                    out[k] = entry
        return out

    async def fo_stocks(self) -> set:
        """NSE trading symbols (RELIANCE) with stock futures today: the F&O list, from the day's instrument file."""
        return set((await self._book("NSE")).get("fo") or ())

    async def equity_key(self, symbol: str) -> Optional[str]:
        """NSE trading symbol (RELIANCE) -> Upstox key, from the day's instrument file."""
        hit = (await self._book("NSE"))["eq"].get(symbol.upper())
        return hit[0] if hit else None

    async def index_future(self, underlying: str, now: Optional[datetime] = None) -> Optional[dict]:
        """The front-month futures contract of an index (INDEX_FUTURES: NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, NIFTYNXT50
        on NSE; SENSEX, BANKEX on BSE): key, contract, lot size and last trading time."""
        u = underlying.upper()
        contracts = (await self._book(INDEX_FUTURES_BOOK.get(u, "NSE"))).get("idx_fut", {}).get(u, [])
        ms = (now or datetime.now(timezone.utc)).timestamp() * 1000
        c = next((x for x in contracts if x[0] > ms), None)
        if c is None:
            return None
        return {"key": c[1], "contract": c[2], "lot_size": c[3], "expires_ms": c[0], "underlying": underlying.upper(), "spot": INDEX_FUTURES.get(underlying.upper())}

    async def timings(self, day: date) -> Optional[Tuple[datetime, datetime]]:
        """NSE's session on `day` (None = closed: a weekend or holiday), from Upstox's market calendar; regular hours if
        the calendar cannot be read."""
        hit = self._timings.get(day)
        if hit is not None:
            return hit or None
        try:
            rows = await self._get(f"/v2/market/timings/{day.isoformat()}")
            nse = next((r for r in rows or [] if r.get("exchange") == "NSE"), None) if isinstance(rows, list) else None
            span = (datetime.fromtimestamp(nse["start_time"] / 1000, timezone.utc), datetime.fromtimestamp(nse["end_time"] / 1000, timezone.utc)) if nse else ()
        except (UpstoxError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Upstox market calendar unavailable for %s (%s): assuming regular hours", day, exc)
            if day.weekday() >= 5:
                return None
            span = (datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST), datetime(day.year, day.month, day.day, 15, 30, tzinfo=IST))
            return span
        self._timings[day] = span
        return span or None

    async def today_bar(self, symbol: str) -> Optional[list]:
        """Today's daily bar so far ([epoch seconds of midnight IST, o, h, l, c, v]), or None (no trade yet, or
        Upstox does not carry the symbol)."""
        inst = await self._resolve(symbol.strip())
        if inst is None:
            return None
        slot = (symbol, "1d")
        hit = self._today.get(slot)
        if hit and hit[0] == inst.key and time.time() - hit[1] < TODAY_CACHE_SECONDS:
            rows = hit[2]
        else:
            try:
                rows = bars_from((await self._get(f"/v3/historical-candle/intraday/{quote(inst.key, safe='')}/days/1")).get("candles") or [])
            except UpstoxError as exc:
                logger.warning("Upstox today's bar for %s failed: %s", symbol, exc)
                return None
            self._today[slot] = (inst.key, time.time(), rows)
        return rows[max(rows)] if rows else None

    async def info(self, symbol: str) -> dict:
        return await self.yahoo.info(symbol)

    async def search(self, query: str) -> List[dict]:
        """Indian indices and futures by name, then Yahoo's search kept to NSE and BSE listings."""
        local = symbols.local_matches(query)
        try:
            found = await self.yahoo.search(query)
        except MarketDataError:
            if local:
                return local
            raise
        seen = {m["symbol"] for m in local}
        return local + [m for m in found if str(m.get("symbol", "")).endswith((".NS", ".BO")) and m["symbol"] not in seen]


def allowed(symbol: str) -> bool:
    """Indian markets only; exchange rates (=X) stay reachable to convert a company's reported figures."""
    return symbols.is_indian(symbol) or symbol.endswith("=X")


def venue(symbol: str) -> str:
    return "MCX" if symbols.FUTURES[symbol][0] == "MCX_FO" else "NSE currency futures"
