"""
What the trading engine sees of the market, live or in a replay; the engine runs the same code on both.

Live (LiveView): Upstox. One batch of full quotes (price, day OHLC, VWAP, volume, 5-level order book, circuit limits)
for all of the universe each scan; 1-minute bars of the shortlist (the last three weeks, today's refreshed every 15 s),
turned into each strategy's bar size here; the index futures; the option chain for index trades.

Replay (ReplayView): a past session, minute by minute. The 1-minute bars of that day and the weeks before are loaded
once; at each minute the engine is shown only the bars finished by then, and quotes made from them (the last close,
the day's range, volume and VWAP so far). There is no order book in a replay, so fills use the last price plus half a
typical spread and the slippage. Options of a past day cannot be priced (expired contracts are not served), so index
signals in a replay trade the futures contract.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote as urlquote
from zoneinfo import ZoneInfo

import numpy as np

from ..market.upstox import INDEX_FUTURES, bars_from
from .scanner import Quote, quote_from_upstox
from .universe import Member, Universe

logger = logging.getLogger("trading.views")
IST = ZoneInfo("Asia/Kolkata")
IST_OFFSET = 19800
OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30
HISTORY_DAYS = 21  # calendar days of 1-minute bars before the session (indicator warm-up, the models' history)


def ist_minute(ts: float) -> int:
    return int((ts + IST_OFFSET) % 86400 // 60)


def ist_date(ts: float) -> date:
    return datetime.fromtimestamp(ts, IST).date()


def in_session(bars: List[list]) -> List[list]:
    return [b for b in bars if OPEN_MIN <= ist_minute(b[0]) < CLOSE_MIN]


def resample(bars, minutes: int, now: float, keep: int = 0, lag: float = 0.0) -> np.ndarray:
    """1-minute bars -> `minutes` bars aligned to 09:15 (rows [t, o, h, l, c, v]), only the finished ones: a bar is
    finished once its span (or the session) is over, plus `lag` seconds live for its last minute to arrive."""
    a = np.asarray(bars, dtype=float).reshape(-1, 6) if len(bars) else np.zeros((0, 6))
    if not len(a):
        return a
    t = a[:, 0].astype(np.int64)
    local = t + IST_OFFSET
    day, m = local // 86400, local % 86400 // 60
    idx = (m - OPEN_MIN) // minutes
    key = day * 10000 + idx
    starts = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    ends = np.r_[starts[1:], len(a)] - 1
    st = day[starts] * 86400 + (OPEN_MIN + idx[starts] * minutes) * 60 - IST_OFFSET
    close = day[starts] * 86400 + CLOSE_MIN * 60 - IST_OFFSET
    out = np.column_stack([
        st.astype(float), a[starts, 1], np.maximum.reduceat(a[:, 2], starts), np.minimum.reduceat(a[:, 3], starts), a[ends, 4], np.add.reduceat(a[:, 5], starts),
    ])
    out = out[now >= np.minimum(st + minutes * 60, close) + lag]
    return out[-keep:] if keep else out


def day_stats(bars: List[list], before: date) -> dict:
    """adv, turnover (₹ crore), last close and daily ATR % from 1-minute bars of the days before `before`."""
    days: Dict[date, List[float]] = {}
    for b in bars:
        d = ist_date(b[0])
        if d >= before:
            continue
        x = days.get(d)
        if x is None:
            days[d] = [b[1], b[2], b[3], b[4], b[5]]
        else:
            x[1], x[2], x[3], x[4] = max(x[1], b[2]), min(x[2], b[3]), b[4], x[4] + b[5]
    rows = [days[d] for d in sorted(days)][-20:]
    if len(rows) < 2:
        return {"error": "too few earlier days"}
    vols = [r[4] for r in rows]
    trs = [max(b[1] - b[2], abs(b[1] - a[3]), abs(b[2] - a[3])) for a, b in zip(rows[:-1], rows[1:])]
    adv = sum(vols) / len(vols)
    close = rows[-1][3]
    return {"adv": round(adv), "turnover_cr": round(adv * close / 1e7, 2), "last_close": close, "atr_pct": round(sum(trs[-14:]) / len(trs[-14:]) / close * 100, 3), "days": len(rows)}


# --- live ------------------------------------------------------------------------------------------------------------------


class LiveView:
    mode = "live"
    replay = False

    def __init__(self, market, options, cache) -> None:
        self.market = market
        self.options = options
        self.universe = Universe(market, cache)

    def now(self) -> float:
        return time.time()

    async def members(self) -> List[Member]:
        return await self.universe.members()

    async def stats(self, day: date) -> Dict[str, dict]:
        return await self.universe.daily_stats(day)

    async def quotes(self, keys: List[str]) -> Dict[str, Quote]:
        raw = await self.market.full_quotes(keys)
        out = {}
        for k, e in raw.items():
            q = quote_from_upstox(k, e)
            if q is not None:
                out[k] = q
        return out

    def ranges(self, keys: List[str]) -> Dict[str, Tuple[float, float, Optional[float]]]:
        return {}  # live monitoring sees each tick's last price

    async def bars(self, key: str, name: str = "") -> List[list]:
        return in_session(await self.market.key_bars(key, "1m", HISTORY_DAYS, name=name or key))

    async def timings(self, day: date) -> Optional[Tuple[float, float]]:
        span = await self.market.timings(day)
        return None if not span else (span[0].timestamp(), span[1].timestamp())

    async def index_future(self, underlying: str) -> Optional[dict]:
        return await self.market.index_future(underlying)

    async def option_for(self, underlying: str, side: str) -> Optional[dict]:
        """The at-the-money call (long) or put (short) of the nearest expiry more than a day away (expiry-day options
        swing too fast for these stops)."""
        if self.options is None:
            return None
        info = await self.options.expiries(underlying)
        now = datetime.now(IST)
        exps = [e for e in info["expiries"] if datetime.fromisoformat(e["date"]).date() > now.date()] or info["expiries"]
        ch = await self.options.chain(underlying, exps[0]["date"])
        atm = ch["summary"]["atm_strike"]
        row = next((r for r in ch["rows"] if r["strike"] == atm), None)
        if row is None:
            return None
        leg = row["ce" if side == "long" else "pe"]
        if not leg.get("key") or not leg.get("ltp"):
            return None
        kind = "CE" if side == "long" else "PE"
        return {"key": leg["key"], "symbol": f"{underlying} {exps[0]['date']} {atm:g} {kind}", "lot": int(ch["lot_size"]), "premium": leg["ltp"],
                "delta": abs(leg.get("delta") or 0.5) or 0.5, "iv": leg.get("iv"), "expiry": exps[0]["date"], "strike": atm}


# --- replay ------------------------------------------------------------------------------------------------------------------


class ReplayView:
    replay = True

    def __init__(self, market, cache, day: date, symbols: List[str], index: List[str], run_id: str) -> None:
        self.market = market
        self.universe = Universe(market, cache)
        self.day = day
        self.symbols = [s.upper().replace(".NS", "") for s in symbols]
        self.index = [u.upper() for u in index]
        self.mode = f"replay:{run_id}"
        self.t = 0.0
        self._bars: Dict[str, List[list]] = {}
        self._arr: Dict[str, np.ndarray] = {}
        self._members: List[Member] = []
        self._futures: Dict[str, dict] = {}
        self._stats: Dict[str, dict] = {}
        self.errors: Dict[str, str] = {}

    def now(self) -> float:
        return self.t

    def advance(self, t: float) -> None:
        self.t = t

    async def _fetch(self, key: str) -> List[list]:
        frm, to = self.day - timedelta(days=HISTORY_DAYS), self.day
        d = await self.market._get(f"/v3/historical-candle/{urlquote(key, safe='')}/minutes/1/{to.isoformat()}/{frm.isoformat()}")
        got = bars_from(d.get("candles") or [])
        return in_session([got[t] for t in sorted(got)])

    async def load(self, progress=None) -> dict:
        everyone = {m.symbol: m for m in await self.universe.members()}
        wanted = [everyone[s] for s in self.symbols if s in everyone]
        missing = [s for s in self.symbols if s not in everyone]
        at = datetime(self.day.year, self.day.month, self.day.day, 9, 15, tzinfo=IST)
        for u in self.index:
            fut = await self.market.index_future(u, at)
            if fut:
                self._futures[u] = fut
            else:
                self.errors[u] = "no futures contract that was trading then"
        keys = [(m.key, m.symbol) for m in wanted] + [(f["key"], f["contract"]) for f in self._futures.values()]
        sem = asyncio.Semaphore(4)
        done = 0

        async def one(key: str, name: str) -> None:
            nonlocal done
            async with sem:
                try:
                    self._bars[key] = await self._fetch(key)
                except Exception as exc:  # noqa: BLE001 - one instrument missing does not stop the replay
                    self.errors[name] = str(exc)[:160]
                    self._bars[key] = []
            done += 1
            if progress:
                progress(done, len(keys))

        await asyncio.gather(*(one(k, n) for k, n in keys))
        for k, b in self._bars.items():
            self._arr[k] = np.asarray([x[0] for x in b], dtype=np.int64)
        self._members = [m for m in wanted if any(ist_date(b[0]) == self.day for b in self._bars.get(m.key, [])[-400:])]
        for m in wanted:
            if m not in self._members and m.symbol not in self.errors:
                self.errors[m.symbol] = f"no bars on {self.day.isoformat()}"
        self._stats = {m.key: day_stats(self._bars[m.key], self.day) for m in self._members}
        return {"members": len(self._members), "futures": list(self._futures), "missing": missing, "errors": self.errors}

    async def members(self) -> List[Member]:
        return self._members

    async def stats(self, day: date) -> Dict[str, dict]:
        return self._stats

    def _upto(self, key: str) -> List[list]:
        """1-minute bars finished by now."""
        arr = self._arr.get(key)
        if arr is None or not len(arr):
            return []
        n = int(np.searchsorted(arr, self.t - 60, side="right"))
        return self._bars[key][:n]

    async def quotes(self, keys: List[str]) -> Dict[str, Quote]:
        out = {}
        for k in keys:
            bars = self._upto(k)
            if not bars:
                continue
            today = [b for b in bars[-400:] if ist_date(b[0]) == self.day]
            if not today:
                continue
            before = [b for b in bars[-800:] if ist_date(b[0]) < self.day]
            prev = before[-1][4] if before else today[0][1]
            vol = sum(b[5] for b in today)
            vwap = sum((b[2] + b[3] + b[4]) / 3 * b[5] for b in today) / vol if vol > 0 else None
            last = today[-1]
            out[k] = Quote(key=k, ltp=last[4], prev_close=prev, open=today[0][1], high=max(b[2] for b in today), low=min(b[3] for b in today),
                           volume=vol, vwap=vwap, bid=None, ask=None, bids=[], asks=[], time=last[0] + 59)
        return out

    def ranges(self, keys: List[str]) -> Dict[str, Tuple[float, float, Optional[float]]]:
        """The last finished minute's high, low and open (the stop and target are checked inside it, like the backtest;
        an open beyond the stop is a gap, filled there)."""
        out = {}
        for k in keys:
            bars = self._upto(k)
            if bars and bars[-1][0] + 60 > self.t - 61:
                out[k] = (bars[-1][2], bars[-1][3], bars[-1][1])
        return out

    async def bars(self, key: str, name: str = "") -> List[list]:
        return self._upto(key)

    async def timings(self, day: date) -> Optional[Tuple[float, float]]:
        if day.weekday() >= 5:
            return None
        o = datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST).timestamp()
        return o, o + 375 * 60

    async def index_future(self, underlying: str) -> Optional[dict]:
        return self._futures.get(underlying.upper())

    async def option_for(self, underlying: str, side: str) -> Optional[dict]:
        return None  # past options cannot be priced: the replay trades the futures

    def session(self) -> Tuple[float, float]:
        o = datetime(self.day.year, self.day.month, self.day.day, 9, 15, tzinfo=IST).timestamp()
        return o, o + 375 * 60


def spot_of(underlying: str) -> str:
    return INDEX_FUTURES.get(underlying.upper(), underlying)


def utc(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, timezone.utc)
