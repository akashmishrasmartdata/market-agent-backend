"""
Market data from Yahoo Finance (yfinance): daily candles, company facts and symbol search.

- Candles are adjusted for splits and dividends (auto_adjust), oldest first, one per trading day.
- Today's candle is dropped while its market is still open: it is not a finished day (its close moves and its volume
  is often 0), and a model reading it as one is misled.
- Answers are cached for MARKET_CACHE_SECONDS per symbol. yfinance is blocking, so it runs in a thread.
- Every price is in rupees: one quoted abroad (gold, silver, crude, a foreign share) is converted at each day's
  exchange rate, gold per 10 g, silver per kg (in_rupees). Indices and yields are points, with no currency.

Free Yahoo data is fine for a proof of concept; its terms limit commercial use. A licensed provider (Upstox, Kite,
NSE) plugs in by implementing the same three methods.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Protocol
from zoneinfo import ZoneInfo

import numpy as np

from .. import config
from . import symbols

logger = logging.getLogger("market.data")


class YahooRefusals(logging.Filter):
    """yfinance logs every request Yahoo refuses at ERROR. Yahoo often refuses cloud servers' addresses (HTTP 401
    "Invalid Crumb" / "User is unable to access this feature"), which is dozens of lines a minute on such a server.
    Those lines are kept out of the log; when it happened is kept, and said once every 30 minutes in plain words.
    The callers already handle the failure itself (company facts, search and history from Yahoo come back missing)."""

    SAY_EVERY = 1800.0

    def __init__(self) -> None:
        super().__init__()
        self.count = 0
        self.last = 0.0
        self._said = 0.0

    def filter(self, record: logging.LogRecord) -> bool:
        text = record.getMessage()
        if not any(w in text for w in ("HTTP Error 401", "Unauthorized", "Invalid Crumb", "unable to access this feature")):
            return True
        self.count += 1
        self.last = time.time()
        if self.last - self._said >= self.SAY_EVERY:
            self._said = self.last
            logger.warning(
                "Yahoo Finance refuses requests from this server (HTTP 401; %d so far). Yahoo often refuses cloud "
                "servers' addresses: company facts, results dates, fundamentals and search may be missing here. "
                "Prices come from Upstox when UPSTOX_ACCESS_TOKEN is set.", self.count,
            )
        return False

    def note(self) -> Optional[dict]:
        """For /health: when Yahoo last refused this server, or None."""
        if not self.count:
            return None
        return {"refused": self.count, "last": datetime.fromtimestamp(self.last, timezone.utc).isoformat(),
                "why": "Yahoo Finance refuses this server's address (common on cloud servers)"}


YAHOO_REFUSALS = YahooRefusals()
logging.getLogger("yfinance").addFilter(YAHOO_REFUSALS)

RETRY_PAUSES = (0.0, 1.0, 3.0)  # seconds before each attempt at Yahoo


class MarketDataError(Exception):
    """The data could not be read (unknown symbol, provider down): said to the agent, never invented around."""


@dataclass
class Candles:
    symbol: str
    dates: List[date]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    currency: str = ""
    name: str = ""
    dropped_in_progress: bool = False
    fetched_at: float = field(default_factory=time.time)
    unit: str = ""  # e.g. "per 10 g" (gold) after conversion to rupees
    converted_from: str = ""  # the currency the provider quoted, when converted to rupees

    def __len__(self) -> int:
        return len(self.dates)

    def tail(self, n: int) -> "Candles":
        return replace(self, dates=self.dates[-n:], open=self.open[-n:], high=self.high[-n:], low=self.low[-n:], close=self.close[-n:], volume=self.volume[-n:])

    def upto(self, last: date) -> "Candles":
        """The candles up to and including `last` (a backtest's view of the past)."""
        n = sum(1 for d in self.dates if d <= last)
        return replace(
            self, dates=self.dates[:n], open=self.open[:n], high=self.high[:n], low=self.low[:n], close=self.close[:n], volume=self.volume[:n],
            dropped_in_progress=False,
        )

    def body(self, last_n: Optional[int] = None) -> dict:
        """The ML server's candles shape (columns)."""
        c = self.tail(last_n) if last_n else self
        return {
            "symbol": c.symbol,
            "dates": [d.isoformat() for d in c.dates],
            "open": [float(x) for x in c.open],
            "high": [float(x) for x in c.high],
            "low": [float(x) for x in c.low],
            "close": [float(x) for x in c.close],
            "volume": [float(x) for x in c.volume],
        }


class MarketData(Protocol):
    async def candles(self, symbol: str) -> Candles: ...

    async def live(self, wanted: List[str]) -> Dict[str, "LiveQuote"]: ...

    async def info(self, symbol: str) -> dict: ...

    async def search(self, query: str) -> List[dict]: ...


def _instant(value, tz) -> Optional[datetime]:
    """A session time from the provider: epoch seconds, or (yfinance 1.x) a pandas Timestamp / datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):  # pandas Timestamp is a datetime too
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).astimezone(tz)
    try:
        return datetime.fromtimestamp(int(value), tz)
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def in_progress(last_day: date, meta: dict, now: Optional[datetime] = None) -> bool:
    """Is `last_day` today's candle with its market still open (or within 15 minutes of the close)?"""
    now = now or datetime.now(timezone.utc)
    regular = ((meta or {}).get("currentTradingPeriod") or {}).get("regular") or {}
    tz_name = (meta or {}).get("exchangeTimezoneName") or config.MARKET_TIMEZONE
    try:
        tz = ZoneInfo(tz_name)
    except Exception:  # noqa: BLE001
        tz = ZoneInfo(config.MARKET_TIMEZONE)
    start, end = _instant(regular.get("start"), tz), _instant(regular.get("end"), tz)
    if start and end:
        return last_day == start.date() and now < end + timedelta(minutes=15)
    # No trading period from the provider: NSE hours (closes 15:30 IST).
    local = now.astimezone(tz)
    return last_day == local.date() and (local.hour, local.minute) < (15, 45)


def in_rupees(c: Candles, fx: Candles) -> Candles:
    """Candles quoted in another currency, in rupees: each day at that day's rupee rate (`fx`, rupees per unit of
    c.currency; the last rate on or before the day, the first one for days before the rate's history), in the units
    Indian markets quote (symbols.INR_UNITS). Volume is unchanged."""
    base, divide = symbols.SUBUNITS.get(c.currency, (c.currency, 1.0))
    fx_days = np.array([d.toordinal() for d in fx.dates])
    idx = np.searchsorted(fx_days, np.array([d.toordinal() for d in c.dates]), side="right") - 1
    rate = fx.close[np.clip(idx, 0, len(fx_days) - 1)]
    per_unit, unit = symbols.INR_UNITS.get(c.symbol, (1.0, ""))
    k = rate * per_unit / divide
    return replace(c, open=c.open * k, high=c.high * k, low=c.low * k, close=c.close * k, currency="INR", unit=unit, converted_from=base)


@dataclass
class LiveQuote:
    """The latest trade of an instrument: today's price while its market is open, else its last close."""

    symbol: str
    price: float
    previous_close: float  # the close before the current (or last) session
    time: datetime  # of the latest trade, UTC
    currency: str
    market_open: bool
    unit: str = ""
    converted_from: str = ""

    def out(self) -> dict:
        return {
            "price": round(self.price, 4), "previous_close": round(self.previous_close, 4), "change": round(self.price - self.previous_close, 4),
            "change_pct": round(100 * (self.price / self.previous_close - 1), 3), "price_time": self.time.isoformat(), "market_open": self.market_open,
        }


# Yahoo's spark answers many symbols in one request (with each one's latest trade), so a page of 50 stocks costs three.
SPARK_URL = "https://query1.finance.yahoo.com/v7/finance/spark"
SPARK_BATCH = 20


def parse_spark(item: dict, now: Optional[float] = None) -> Optional[LiveQuote]:
    """One symbol of a spark answer -> LiveQuote, or None when it has no usable price."""
    try:
        meta = item["response"][0]["meta"]
        price, t = float(meta["regularMarketPrice"]), int(meta["regularMarketTime"])
        prev = float(meta.get("chartPreviousClose") or meta["previousClose"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    symbol = item.get("symbol") or meta.get("symbol")
    if not symbol or price <= 0 or prev <= 0:
        return None
    regular = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    now = time.time() if now is None else now
    try:
        is_open = int(regular["start"]) <= now < int(regular["end"])
    except (KeyError, TypeError, ValueError):
        is_open = False
    return LiveQuote(
        symbol=symbol, price=price, previous_close=prev, time=datetime.fromtimestamp(t, timezone.utc),
        currency="" if symbols.is_points(symbol) else str(meta.get("currency") or ""), market_open=is_open,
    )


def abroad(q) -> str:
    """The currency a price must be converted from to be in rupees, or "" (already rupees, points, or a rate)."""
    if q.currency in ("", "INR") or symbols.is_points(q.symbol) or q.symbol.endswith("=X"):
        return ""
    return symbols.SUBUNITS.get(q.currency, (q.currency,))[0]


def live_in_rupees(q: LiveQuote, fx: LiveQuote) -> LiveQuote:
    """A live price quoted abroad, in rupees at the live rate (the previous close at the rate's previous close), in
    the units Indian markets quote, like in_rupees."""
    base, divide = symbols.SUBUNITS.get(q.currency, (q.currency, 1.0))
    per_unit, unit = symbols.INR_UNITS.get(q.symbol, (1.0, ""))
    return replace(
        q, price=q.price * fx.price * per_unit / divide, previous_close=q.previous_close * fx.previous_close * per_unit / divide,
        currency="INR", unit=unit, converted_from=base,
    )


class YahooMarketData:
    def __init__(self, years: int = config.HISTORY_YEARS, cache_seconds: int = config.MARKET_CACHE_SECONDS) -> None:
        self.years = years
        self.cache_seconds = cache_seconds
        self._candles: Dict[str, Candles] = {}
        self._live: Dict[str, tuple] = {}  # symbol -> (fetched at, LiveQuote in its own currency)
        self._info: Dict[str, tuple] = {}
        self._locks: Dict[str, asyncio.Lock] = {}

    def _lock(self, key: str) -> asyncio.Lock:
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]

    def describe(self) -> dict:
        return {
            "provider": "yahoo",
            "covers": "NSE live, BSE about 15 minutes late, prices abroad about 10 minutes late; no MCX (set UPSTOX_ACCESS_TOKEN)",
            "ok": YAHOO_REFUSALS.note() is None or time.time() - YAHOO_REFUSALS.last > 600,
            "yahoo": YAHOO_REFUSALS.note(),
        }

    async def candles(self, symbol: str) -> Candles:
        symbol = symbol.strip()
        if symbol in symbols.FUTURES:
            raise MarketDataError(f"{symbol}: MCX and NSE currency futures come from Upstox; set UPSTOX_ACCESS_TOKEN in Backend/.env")
        async with self._lock(f"c:{symbol}"):
            hit = self._candles.get(symbol)
            if hit and time.time() - hit.fetched_at < self.cache_seconds:
                return hit
            c = await asyncio.to_thread(self._fetch_candles, symbol)
            c = await self._rupees(c)
            self._candles[symbol] = c
            return c

    async def live(self, wanted: List[str]) -> Dict[str, LiveQuote]:
        """The latest trade of each symbol, in rupees like candles() (at the live exchange rate). NSE prices are seconds
        old; Yahoo delays some exchanges (BSE about 15 minutes, COMEX about 10): each quote carries its trade time. A
        symbol Yahoo does not answer is left out; without a live rate a price stays in its own currency."""
        raw = await self._live_raw(wanted)
        rates = await self._live_raw(sorted({symbols.fx_symbol(b) for b in map(abroad, raw.values()) if b}))
        out = {}
        for s, q in raw.items():
            fx = rates.get(symbols.fx_symbol(abroad(q))) if abroad(q) else None
            out[s] = live_in_rupees(q, fx) if fx else q
        return out

    async def _live_raw(self, wanted: List[str]) -> Dict[str, LiveQuote]:
        now = time.time()
        out = {s: hit[1] for s in wanted if (hit := self._live.get(s)) and now - hit[0] < config.LIVE_CACHE_SECONDS}
        missing = [s for s in dict.fromkeys(wanted) if s not in out]
        if missing:
            async with self._lock("live"):  # one fetch at a time: concurrent pages share it through the cache
                fresh = await asyncio.to_thread(self._fetch_live, missing)
            for s, q in fresh.items():
                self._live[s] = (now, q)
            out.update({s: q for s, q in fresh.items() if s in missing})
        return out

    def _fetch_live(self, wanted: List[str]) -> Dict[str, LiveQuote]:
        from curl_cffi import requests as cr  # comes with yfinance

        out: Dict[str, LiveQuote] = {}
        for i in range(0, len(wanted), SPARK_BATCH):
            chunk = wanted[i : i + SPARK_BATCH]
            try:
                r = cr.get(SPARK_URL, params={"symbols": ",".join(chunk), "range": "1d", "interval": "5m"}, impersonate="chrome", timeout=15)
                r.raise_for_status()
                items = (r.json().get("spark") or {}).get("result") or []
            except Exception as exc:  # noqa: BLE001 - live prices are extra: the daily closes still answer
                logger.warning("Live prices for %s failed: %s", ",".join(chunk), exc)
                continue
            for item in items:
                q = parse_spark(item)
                if q:
                    out[q.symbol] = q
        return out

    async def _rupees(self, c: Candles) -> Candles:
        """A price quoted abroad, in rupees (see in_rupees). Without the exchange rate it stays in its own currency, so
        no number is ever shown in the wrong one."""
        if c.currency in ("", "INR") or symbols.is_points(c.symbol) or c.symbol.endswith("=X"):
            return c
        base = symbols.SUBUNITS.get(c.currency, (c.currency,))[0]
        try:
            fx = await self.candles(symbols.fx_symbol(base))
        except MarketDataError as exc:
            logger.warning("No %s/INR rate for %s, left in %s: %s", base, c.symbol, c.currency, exc)
            return c
        return in_rupees(c, fx)

    def _download(self, symbol: str) -> tuple:
        """Yahoo sometimes answers a valid symbol with nothing (or an error) for a moment: try up to 3 times."""
        import yfinance as yf

        error: Optional[Exception] = None
        for attempt, pause in enumerate(RETRY_PAUSES):
            if pause:
                time.sleep(pause)
            try:
                t = yf.Ticker(symbol)
                df = t.history(period=f"{self.years}y", interval="1d", auto_adjust=True, actions=False)
                if df is not None and not df.empty:
                    return df, getattr(t, "history_metadata", None) or {}
                error = None
            except Exception as exc:  # noqa: BLE001
                error = exc
            logger.info("Yahoo gave no candles for %s (attempt %d)", symbol, attempt + 1)
        if error is not None:
            raise MarketDataError(f"could not read {symbol} from Yahoo Finance: {type(error).__name__}") from error
        raise MarketDataError(f"no price history for {symbol} (unknown symbol? NSE shares end in .NS)")

    def _fetch_candles(self, symbol: str) -> Candles:
        df, meta = self._download(symbol)
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        df = df[df["Close"] > 0]
        days = [ts.date() for ts in df.index]
        # One candle per day (a provider sometimes repeats the latest one).
        keep = [i for i in range(len(days)) if i == len(days) - 1 or days[i] != days[i + 1]]
        df = df.iloc[keep]
        days = [days[i] for i in keep]
        dropped = False
        if days and in_progress(days[-1], meta):
            df, days, dropped = df.iloc[:-1], days[:-1], True
        if len(days) < 2:
            raise MarketDataError(f"too little price history for {symbol}")
        return Candles(
            symbol=symbol,
            dates=days,
            open=df["Open"].to_numpy(float),
            high=df["High"].to_numpy(float),
            low=df["Low"].to_numpy(float),
            close=df["Close"].to_numpy(float),
            volume=np.nan_to_num(df["Volume"].to_numpy(float)) if "Volume" in df else np.zeros(len(days)),
            currency="" if symbols.is_points(symbol) else str(meta.get("currency") or ""),
            name=symbols.NAMES_BY_SYMBOL.get(symbol) or str(meta.get("longName") or meta.get("shortName") or symbol),
            dropped_in_progress=dropped,
        )

    async def info(self, symbol: str) -> dict:
        hit = self._info.get(symbol)
        if hit and time.time() - hit[0] < 6 * 3600:
            return hit[1]
        async with self._lock(f"i:{symbol}"):
            data = await asyncio.to_thread(self._fetch_info, symbol)
            self._info[symbol] = (time.time(), data)
            return data

    def _fetch_info(self, symbol: str) -> dict:
        import yfinance as yf

        try:
            return dict(yf.Ticker(symbol).info or {})
        except Exception as exc:  # noqa: BLE001
            raise MarketDataError(f"could not read company facts for {symbol}: {type(exc).__name__}") from exc

    async def search(self, query: str) -> List[dict]:
        return await asyncio.to_thread(self._search, query)

    def _search(self, query: str) -> List[dict]:
        import yfinance as yf

        try:
            quotes = yf.Search(query, max_results=10, news_count=0).quotes or []
        except Exception as exc:  # noqa: BLE001
            raise MarketDataError(f"symbol search failed: {type(exc).__name__}") from exc
        return symbols.rank_quotes(quotes)


async def resolve(market: MarketData, text: str) -> dict:
    """A name or symbol -> {symbol, name, kind}. Aliases first, then a ticker as given (bare NSE names get .NS),
    then Yahoo's search. Raises MarketDataError when nothing matches, and with Upstox for anything not listed in India."""
    text = (text or "").strip()
    if not text:
        raise MarketDataError("no symbol or name given")
    hit = symbols.alias(text)
    if hit:
        return hit
    abroad_hit = symbols.alias(text, indian_only=False)
    if abroad_hit:  # with Upstox: a known name of something abroad
        raise MarketDataError(symbols.not_indian(f"{abroad_hit['name']} ({abroad_hit['symbol']})"))
    if symbols.is_symbol(text) and (text.startswith("^") or "." in text or "=" in text):
        if config.UPSTOX_ACCESS_TOKEN and not symbols.is_indian(text):
            raise MarketDataError(symbols.not_indian(text))
        return {"symbol": text, "name": symbols.NAMES_BY_SYMBOL.get(text, text), "kind": symbols.kind_of(text)}
    found = await market.search(text)
    if found:
        top = found[0]
        return {"symbol": top["symbol"], "name": top["name"], "kind": symbols.kind_of(top["symbol"]) if top["kind"] in ("", None) else top["kind"]}
    if symbols.is_symbol(text.upper()):
        sym = f"{text.upper()}.NS"
        return {"symbol": sym, "name": sym, "kind": "stock"}
    raise MarketDataError(f'no listed instrument found for "{text}"')


def next_trading_days(last: date, n: int) -> List[date]:
    """The next n weekdays after `last`. Exchange holidays are not known here: a forecast for a holiday is for the next
    session; the track record checks each prediction against the first close on or after its date."""
    out, d = [], last
    while len(out) < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            out.append(d)
    return out
