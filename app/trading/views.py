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
import calendar
import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote as urlquote
from zoneinfo import ZoneInfo

import numpy as np

from ..market.upstox import INDEX_FUTURES, INTERVALS, bars_from, pieces
from .scanner import Quote, quote_from_tick, quote_from_upstox
from .universe import Member, Universe, daily_candle_stats

logger = logging.getLogger("trading.views")
IST = ZoneInfo("Asia/Kolkata")
IST_OFFSET = 19800
OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30
VIX_KEY = "NSE_INDEX|India VIX"  # as engine.VIX_KEY: up 8% on its previous close makes the market volatile
HISTORY_DAYS = 21  # calendar days of 1-minute bars before the session (indicator warm-up, the models' history)
EARLIER_DAYS_MAX = 365  # most calendar days of a strategy's own bars fetched for indicators that need more than that
TF_OF = {1: "1m", 3: "3m", 5: "5m", 10: "10m", 15: "15m", 30: "30m", 60: "1h"}
FEED_FRESH = 10.0  # a feed quote with no message for this long is asked for over REST instead
FEED_VERIFY_SECONDS = 600  # an instrument the feed covers: its REST candles are fetched again this often, to check the feed's minutes


def history_bars(minutes: int) -> int:
    """About how many `minutes` bars HISTORY_DAYS of 1-minute bars give (some 14 sessions): an hourly strategy gets
    about 100, a 5-minute one about 1,000."""
    return (HISTORY_DAYS * 5 // 7 - 1) * -(-375 // minutes)


def days_for(minutes: int, bars: int) -> int:
    """Calendar days of history that hold `bars` bars of `minutes` (weekends and a few holidays allowed for)."""
    sessions = -(-bars // -(-375 // minutes)) + 2
    return min(EARLIER_DAYS_MAX, sessions * 7 // 5 + 7)


def before_day(bars: List[list], day: date) -> np.ndarray:
    """The session bars that started before `day` (IST), as an array [t, o, h, l, c, v]."""
    start = datetime(day.year, day.month, day.day, tzinfo=IST).timestamp()
    return np.asarray([b[:6] for b in in_session(bars) if b[0] < start], dtype=float).reshape(-1, 6)


def ist_minute(ts: float) -> int:
    return int((ts + IST_OFFSET) % 86400 // 60)


def ist_date(ts: float) -> date:
    return datetime.fromtimestamp(ts, IST).date()


def in_session(bars: List[list]) -> List[list]:
    return [b for b in bars if OPEN_MIN <= ist_minute(b[0]) < CLOSE_MIN]


def resample(bars, minutes: int, now: float, keep: int = 0, lag: float = 0.0, done: Optional[float] = None) -> np.ndarray:
    """1-minute bars -> `minutes` bars aligned to 09:15 (rows [t, o, h, l, c, v]), only the finished ones: a bar is
    finished once its span (or the session) is over and its last minute is in the data (done: the newest minute the
    data holds, live), or at the latest `lag` seconds after its end (a last minute without trades never comes)."""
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
    end = np.minimum(st + minutes * 60, close)
    fin = now >= end + lag
    if done is not None:
        fin |= (now >= end) & (end - 60 <= done)
    out = out[fin]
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
    order = sorted(days)[-20:]
    rows = [days[d] for d in order]
    if len(rows) < 2:
        return {"error": "too few earlier days"}
    vols = [r[4] for r in rows]
    trs = [max(b[1] - b[2], abs(b[1] - a[3]), abs(b[2] - a[3])) for a, b in zip(rows[:-1], rows[1:])]
    adv = sum(vols) / len(vols)
    close = rows[-1][3]
    return {"adv": round(adv), "turnover_cr": round(adv * close / 1e7, 2), "last_close": close, "last_day": order[-1].isoformat(),
            "atr_pct": round(sum(trs[-14:]) / len(trs[-14:]) / close * 100, 3), "days": len(rows)}


# --- live ------------------------------------------------------------------------------------------------------------------


class LiveView:
    """Live: the market as Upstox gives it. With the WebSocket feed (app/market/feed.py) the trader's own instruments
    (open positions, resting orders, the shortlist, the index futures) come pushed in full mode: their quotes are read
    from the feed, everything else and anything the feed has not refreshed in FEED_FRESH seconds over REST. A trade on
    an open position or a resting order wakes the trader (wait), and the highest and lowest trade since its last look
    reach the stop and target checks (ranges). Their newest 1-minute bars come from the feed the moment each minute ends
    (bars); REST gives the older part, fetched again only every FEED_VERIFY_SECONDS to check the feed's minutes."""

    mode = "live"
    replay = False

    def __init__(self, market, options, cache, feed=None) -> None:
        self.market = market
        self.options = options
        self.universe = Universe(market, cache)
        self.feed = feed
        self._watch = feed.trade_watch() if feed is not None else None
        self._rest: Dict[str, Quote] = {}  # each key's last REST quote: what the feed does not carry (circuit limits)
        self.served = {"feed": 0, "rest": 0}
        self._rest_bars: Dict[str, Tuple[date, float, List[list]]] = {}  # key -> (IST day, fetched at, REST 1-minute bars)
        self._checked: Dict[str, int] = {}  # key -> the newest feed minute already checked against REST
        self.bar_stats = {"from_feed": 0, "over_rest": 0, "minutes_checked": 0, "minutes_differed": 0, "feed_missed": 0}

    def now(self) -> float:
        return time.time()

    async def members(self) -> List[Member]:
        return await self.universe.members()

    async def stats(self, day: date) -> Dict[str, dict]:
        return await self.universe.daily_stats(day)

    async def quotes(self, keys: List[str]) -> Dict[str, Quote]:
        out: Dict[str, Quote] = {}
        rest = list(keys)
        if self._watch is not None:
            now, rest = time.time(), []
            for k in keys:
                hit = self.feed.trade_quote(k)
                q = quote_from_tick(k, hit[1], self._rest.get(k)) if hit is not None and now - hit[0] <= FEED_FRESH else None
                if q is None:
                    rest.append(k)
                else:
                    q.received = hit[0]
                    out[k] = q
            self.served["feed"] += len(out)
        if rest:
            raw = await self.market.full_quotes(rest)
            got = time.time()
            self.served["rest"] += len(rest)
            for k, e in raw.items():
                q = quote_from_upstox(k, e)
                if q is not None:
                    q.received = got
                    out[k] = q
                    self._rest[k] = q
        return out

    def ranges(self, keys: List[str]) -> Dict[str, Tuple[float, float, Optional[float]]]:
        """The highest and lowest trade since the last look, of the positions' and resting orders' instruments the feed
        pushes (none without it: then each look sees the last price only)."""
        return self._watch.take_ranges(keys) if self._watch is not None else {}

    async def watch(self, keys: set, hot: set) -> None:
        """The instruments the feed should push to this trader; hot = its open positions' and resting orders'."""
        if self._watch is not None:
            await self.feed.trade_keys(self._watch, keys, hot)

    def feed_live(self) -> bool:
        return self._watch is not None and bool(self.feed.connected)

    def minutes_ready(self, keys: List[str], minute: int) -> bool:
        """Live with the feed: every one of these instruments the feed pushes has sent its bar of `minute` (or a later
        one). Instruments the feed does not push yet are not waited for."""
        if not self.feed_live():
            return False
        for k in keys:
            fm = self.feed.trade_minutes(k)
            if fm is not None and (not fm[1] or max(fm[1]) < minute):
                return False
        return True

    async def wait(self, timeout: float) -> bool:
        """Sleeps until a trade on a hot instrument or `timeout` seconds; True when a trade woke it."""
        w = self._watch
        if w is None or not w.hot or not self.feed.connected:
            await asyncio.sleep(timeout)
            return False
        try:
            await asyncio.wait_for(w.event.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False
        finally:
            w.event.clear()

    async def close(self) -> None:
        if self._watch is not None:
            await self.feed.trade_unwatch(self._watch)

    def feed_state(self) -> Optional[dict]:
        if self.feed is None:
            return None
        w = self._watch
        return {"live": bool(self.feed.connected), "error": self.feed.error, "instruments": len(w.keys) if w else 0, "hot": len(w.hot) if w else 0,
                "quotes_from_feed": self.served["feed"], "quotes_over_rest": self.served["rest"], "bars": dict(self.bar_stats)}

    async def bars(self, key: str, name: str = "") -> List[list]:
        """1-minute bars of the session days: REST's, then the feed's finished minutes after them. REST is asked again
        only when the feed does not cover the gap after REST's newest minute, or every FEED_VERIFY_SECONDS."""
        fm = self.feed.trade_minutes(key) if self._watch is not None else None
        now = time.time()
        day = datetime.fromtimestamp(now, IST).date()
        hit = self._rest_bars.get(key)
        rest = None
        if fm is not None and hit is not None and hit[0] == day and now - hit[1] < FEED_VERIFY_SECONDS and hit[2] and hit[2][-1][0] >= fm[0] - 60:
            rest = hit[2]
            self.bar_stats["from_feed"] += 1
        if rest is None:
            rest = in_session(await self.market.key_bars(key, "1m", HISTORY_DAYS, name=name or key))
            self._rest_bars[key] = (day, now, rest)
            self.bar_stats["over_rest"] += 1
            for k in [k for k, v in self._rest_bars.items() if now - v[1] > 2 * FEED_VERIFY_SECONDS]:
                del self._rest_bars[k]
            if fm is not None:
                self._check(key, rest, fm)
        if fm is None or not fm[1]:
            return rest
        newest = rest[-1][0] if rest else 0
        extra = in_session([fm[1][t] for t in sorted(fm[1]) if t > newest])
        return rest + extra if extra else rest

    def _check(self, key: str, rest: List[list], fm: Tuple[int, Dict[int, list]]) -> None:
        """The feed's minutes against REST's for the same minutes (counted in bar_stats): a minute that differs, and one
        REST has that the feed never sent after its first (it should send every finished minute that had trades)."""
        first, mins = fm
        if not rest or not mins:
            return
        newest, last = rest[-1][0], self._checked.get(key, first - 1)
        by_t = {int(b[0]): b for b in rest if b[0] >= first}
        for t in sorted(mins):
            if t <= last or t > newest:
                continue
            r, m = by_t.get(t), mins[t]
            self.bar_stats["minutes_checked"] += 1
            if r is None or any(abs(a - b) > 1e-6 * max(1.0, abs(b)) for a, b in zip(m[1:5], r[1:5])) or (m[5] and r[5] and abs(m[5] - r[5]) > 0.5):
                self.bar_stats["minutes_differed"] += 1
        top = min(newest, max(mins))
        self.bar_stats["feed_missed"] += sum(1 for t in by_t if last < t <= top and t not in mins)
        self._checked[key] = max(last, top)

    async def earlier_bars(self, key: str, name: str, minutes: int, days: int) -> np.ndarray:
        """Earlier days' `minutes` bars straight from Upstox, for indicators that need more history than the 1-minute
        bars give."""
        return before_day(await self.market.key_bars(key, TF_OF[minutes], days, name=name or key), datetime.now(IST).date())

    async def timings(self, day: date) -> Optional[Tuple[float, float]]:
        span = await self.market.timings(day)
        return None if not span else (span[0].timestamp(), span[1].timestamp())

    async def index_future(self, underlying: str) -> Optional[dict]:
        return await self.market.index_future(underlying)

    async def option_legs(self, underlying: str, side: str) -> List[dict]:
        """NIFTY Options 5-Layer's Layer 4 candidates: at the money and one strike in the money, nearest expiry after
        today (nifty_options.legs)."""
        from . import nifty_options

        return await nifty_options.legs(self.options, underlying, side)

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
        strikes = sorted(r["strike"] for r in ch["rows"])
        steps = [b - a for a, b in zip(strikes, strikes[1:]) if b > a]
        return {"key": leg["key"], "symbol": f"{underlying} {exps[0]['date']} {atm:g} {kind}", "lot": int(ch["lot_size"]), "premium": leg["ltp"],
                "delta": abs(leg.get("delta") or 0.5) or 0.5, "iv": leg.get("iv"), "expiry": exps[0]["date"], "strike": atm,
                "oi": leg.get("oi"), "chain_volume": leg.get("volume"), "theta": leg.get("theta"), "kind": kind,
                "spot": ch["summary"].get("spot"), "step": min(steps) if steps else None, "chain_as_of": ch.get("as_of")}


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
        self._prev: Dict[str, float] = {}  # official previous close by key (daily candles)
        self.has_vix = False
        self.errors: Dict[str, str] = {}
        self.notes: List[str] = []
        self.accuracy: dict = {}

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
        # NIFTY always: as live, its futures give the market's regime and the market-halt breaker, index trades or not.
        for u in sorted(set(self.index) | {"NIFTY"}):
            fut = await self.market.index_future(u, at)
            if not fut:
                self.errors[u] = "no futures contract that was trading then"
                continue
            if not front_month_then(fut["expires_ms"], self.day):
                # Upstox lists only contracts still trading (expired ones need Upstox Plus): the nearest listed one is a
                # later month's. Its price moves with the index, so it still gives the regime; it is not traded.
                fut = {**fut, "regime_only": True}
                if u in self.index:
                    self.notes.append(f"{u}: that day's own futures contract has expired and Upstox no longer lists it (Upstox Plus only), "
                                      f"so the market is read from {fut['contract']} and no {u} futures are traded in this replay")
            self._futures[u] = fut
        keys = [(m.key, m.symbol) for m in wanted] + [(f["key"], f["contract"]) for f in self._futures.values()] + [(VIX_KEY, "India VIX")]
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
        for u, fut in list(self._futures.items()):
            if not any(ist_date(b[0]) == self.day for b in self._bars.get(fut["key"], [])[-400:]):
                self._futures.pop(u)
                self.errors.setdefault(u, f"no bars of {fut['contract']} on {self.day.isoformat()}: no futures contract that was trading then")
        for k, b in self._bars.items():
            self._arr[k] = np.asarray([x[0] for x in b], dtype=np.int64)
        self._members = [m for m in wanted if any(ist_date(b[0]) == self.day for b in self._bars.get(m.key, [])[-400:])]
        for m in wanted:
            if m not in self._members and m.symbol not in self.errors:
                self.errors[m.symbol] = f"no bars on {self.day.isoformat()}"
        self.has_vix = any(ist_date(b[0]) == self.day for b in self._bars.get(VIX_KEY, [])[-400:])
        if not self.has_vix:
            self.errors.pop("India VIX", None)
            self.notes.append("India VIX's bars of that day could not be loaded, so a VIX jump does not make the market volatile in this replay")
        # As live: the stocks' volume, turnover, ATR and previous close from that morning's daily candles; the previous
        # close is the official one (the last 1-minute bar ends at 15:29, before the close is set).
        fkeys = [f["key"] for f in self._futures.values()] + ([VIX_KEY] if self.has_vix else [])
        daily = await daily_candle_stats(self.market, [m.key for m in self._members] + fkeys, self.day)
        official = fallback = 0
        for m in self._members:
            d, own = daily.get(m.key) or {}, day_stats(self._bars[m.key], self.day)
            self._stats[m.key] = d if "error" not in d else own
            if "error" not in d and d.get("last_day") == own.get("last_day"):
                self._prev[m.key] = d["last_close"]
                official += 1
            else:
                fallback += 1
        for k in fkeys:
            d, own = daily.get(k) or {}, day_stats(self._bars.get(k, []), self.day)
            if "error" not in d and d.get("last_day") == own.get("last_day"):
                self._prev[k] = d["last_close"]
        self.accuracy = {"official_prev_close": official, "prev_close_from_bars": fallback, "vix": self.has_vix,
                         "stats": "daily candles" if official else "1-minute bars"}
        if fallback:
            self.notes.append(f"{fallback} stocks' previous close comes from their last 1-minute bar (no daily candle of that day): their day change may be a little off")
        return {"members": len(self._members), "futures": [u for u, f in self._futures.items() if u in self.index and not f.get("regime_only")],
                "market_from": {u: f["contract"] for u, f in self._futures.items()}, "missing": missing, "errors": self.errors, "notes": self.notes,
                "accuracy": self.accuracy}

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
            prev = self._prev.get(k)
            if prev is None:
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

    def last_bar(self, key: str) -> Optional[list]:
        """The last finished minute [t, open, high, low, close, volume], if it is the one that just ended."""
        bars = self._upto(key)
        return bars[-1] if bars and bars[-1][0] + 60 > self.t - 61 else None

    async def bars(self, key: str, name: str = "") -> List[list]:
        return self._upto(key)

    async def earlier_bars(self, key: str, name: str, minutes: int, days: int) -> np.ndarray:
        """As live: the days before the replayed day, in `minutes` bars straight from Upstox."""
        unit, size, _ = INTERVALS[TF_OF[minutes]]
        step = 28 if unit == "minutes" and size <= 15 else 89
        got: Dict[int, list] = {}
        for a, b in pieces(self.day - timedelta(days=days), self.day - timedelta(days=1), step):
            d = await self.market._get(f"/v3/historical-candle/{urlquote(key, safe='')}/{unit}/{size}/{b.isoformat()}/{a.isoformat()}")
            got.update(bars_from(d.get("candles") or []))
        return before_day([got[t] for t in sorted(got)], self.day)

    async def timings(self, day: date) -> Optional[Tuple[float, float]]:
        if day.weekday() >= 5:
            return None
        o = datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST).timestamp()
        return o, o + 375 * 60

    async def index_future(self, underlying: str) -> Optional[dict]:
        return self._futures.get(underlying.upper())

    async def option_for(self, underlying: str, side: str) -> Optional[dict]:
        return None  # past options cannot be priced: the replay trades the futures

    async def option_legs(self, underlying: str, side: str) -> List[dict]:
        return []

    def session(self) -> Tuple[float, float]:
        o = datetime(self.day.year, self.day.month, self.day.day, 9, 15, tzinfo=IST).timestamp()
        return o, o + 375 * 60


def front_month_then(expires_ms: float, day: date) -> bool:
    """Whether a monthly index future expiring at expires_ms was the nearest contract on `day`: it expires in that
    month, or in the next one when that month's expiry (the last same weekday of the month) was already past."""
    e = datetime.fromtimestamp(expires_ms / 1000, IST).date()
    if (e.year, e.month) == (day.year, day.month):
        return True
    nxt = (day.year + 1, 1) if day.month == 12 else (day.year, day.month + 1)
    if (e.year, e.month) != nxt:
        return False
    last = date(day.year, day.month, calendar.monthrange(day.year, day.month)[1])
    last -= timedelta(days=(last.weekday() - e.weekday()) % 7)
    return day > last


def spot_of(underlying: str) -> str:
    return INDEX_FUTURES.get(underlying.upper()) or underlying


def utc(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, timezone.utc)
