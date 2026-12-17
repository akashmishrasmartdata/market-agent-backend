"""
The stock universe: the official Nifty 500 list (niftyindices.com, refreshed weekly; a snapshot ships with the code for
when the site cannot be reached), each member mapped to its Upstox key (NSE_EQ|<ISIN>), with the daily figures the
scanner's liquidity filter needs (average volume and turnover of the last 20 sessions, daily ATR %).
"""

from __future__ import annotations

import asyncio
import csv
import io
import logging
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote

import httpx

from .indicators import IST_OFFSET

logger = logging.getLogger("trading.universe")

SOURCES = (
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
)
SNAPSHOT = Path(__file__).parent / "data" / "nifty500.csv"
REFRESH_DAYS = 7
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


@dataclass
class Member:
    symbol: str  # NSE trading symbol, e.g. RELIANCE
    name: str
    industry: str
    isin: str

    @property
    def key(self) -> str:
        return f"NSE_EQ|{self.isin}"

    @property
    def yahoo(self) -> str:
        return f"{self.symbol}.NS"


def parse(text: str) -> List[Member]:
    rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
    out = []
    for r in rows:
        sym, isin = (r.get("Symbol") or "").strip(), (r.get("ISIN Code") or "").strip()
        if sym and len(isin) == 12 and (r.get("Series") or "EQ").strip() == "EQ":
            out.append(Member(sym, (r.get("Company Name") or sym).strip(), (r.get("Industry") or "Other").strip(), isin))
    return out


class Universe:
    """The members (cached in the database between restarts) and their daily liquidity figures."""

    def __init__(self, market, cache, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self.market = market
        self.cache = cache  # app.trading.store.Cache
        self._transport = transport
        self._members: Optional[List[Member]] = None
        self._loaded_at = 0.0
        self.source = "snapshot"
        self._stats: Dict[str, dict] = {}
        self._stats_day: Optional[date] = None
        self._lock = asyncio.Lock()

    async def members(self) -> List[Member]:
        if self._members is not None and time.time() - self._loaded_at < 3600:
            return self._members
        async with self._lock:
            stored = await self.cache.get("universe:nifty500")
            fresh = stored and (time.time() - stored.get("at", 0)) < REFRESH_DAYS * 86400
            if not fresh:
                got = await self._download()
                if got:
                    stored = {"at": time.time(), "csv": got, "source": "niftyindices.com"}
                    await self.cache.put("universe:nifty500", stored)
            if stored and stored.get("csv"):
                self._members, self.source = parse(stored["csv"]), f"{stored.get('source', 'niftyindices.com')}, {datetime.fromtimestamp(stored['at']).date().isoformat()}"
            else:
                self._members, self.source = parse(SNAPSHOT.read_text()), "the list shipped with the code (niftyindices.com could not be reached)"
            self._loaded_at = time.time()
            return self._members

    async def _download(self) -> Optional[str]:
        for url in SOURCES:
            try:
                async with httpx.AsyncClient(timeout=30, transport=self._transport, headers={"User-Agent": UA}) as c:
                    r = await c.get(url)
                if r.status_code == 200 and len(parse(r.text)) >= 400:
                    return r.text
            except httpx.HTTPError as exc:
                logger.warning("Nifty 500 list from %s failed: %s", url, exc)
        return None

    async def daily_stats(self, today: date) -> Dict[str, dict]:
        """Per member key: average daily volume and turnover (₹ crore) of the last 20 sessions before today, the last
        close and the daily ATR %, from Upstox daily candles. Computed once a day (about a minute) and kept."""
        if self._stats_day == today and self._stats:
            return self._stats
        stored = await self.cache.get(f"universe:stats:{today.isoformat()}")
        if stored:
            self._stats, self._stats_day = stored, today
            return stored
        members = await self.members()
        stats = await daily_candle_stats(self.market, [m.key for m in members], today)
        ok = sum(1 for v in stats.values() if "error" not in v)
        if ok >= len(members) * 0.8:
            await self.cache.put(f"universe:stats:{today.isoformat()}", stats)
        self._stats, self._stats_day = stats, today
        logger.info("daily stats: %d of %d members", ok, len(members))
        return stats

    def describe(self) -> dict:
        return {"name": "Nifty 500", "members": len(self._members or []), "source": self.source}


def stats_from_daily(rows: list) -> dict:
    """Average daily volume and turnover (₹ crore) of the last 20 sessions, the last official close (and its day) and the
    daily ATR %, from Upstox daily candles [time, open, high, low, close, volume, oi] of the days before a session."""
    rows = sorted(rows, key=lambda r: r[0])[-20:]
    if len(rows) < 5:
        return {"error": "fewer than 5 daily candles"}
    vols = [float(r[5]) for r in rows]
    closes = [float(r[4]) for r in rows]
    trs = []
    for a, b in zip(rows[:-1], rows[1:]):
        trs.append(max(float(b[2]) - float(b[3]), abs(float(b[2]) - float(a[4])), abs(float(b[3]) - float(a[4]))))
    adv = sum(vols) / len(vols)
    return {
        "adv": round(adv), "turnover_cr": round(adv * closes[-1] / 1e7, 2), "last_close": closes[-1], "last_day": str(rows[-1][0])[:10],
        "atr_pct": round(sum(trs[-14:]) / max(1, len(trs[-14:])) / closes[-1] * 100, 3) if trs else None, "days": len(rows),
    }


async def daily_candle_stats(market, keys: List[str], before: date) -> Dict[str, dict]:
    """stats_from_daily for each instrument key, from the daily candles of the 45 calendar days before `before`: what the
    live trader reads each morning (Universe.daily_stats) and a replay of `before` reads the same way."""
    frm, to = before - timedelta(days=45), before - timedelta(days=1)
    sem = asyncio.Semaphore(4)

    async def one(key: str):
        async with sem:
            try:
                d = await market._get(f"/v3/historical-candle/{quote(key, safe='')}/days/1/{to.isoformat()}/{frm.isoformat()}")
            except Exception as exc:  # noqa: BLE001 - one stock missing is not a reason to stop
                return key, {"error": str(exc)[:120]}
        return key, stats_from_daily(d.get("candles") or [])

    return dict(await asyncio.gather(*(one(k) for k in keys)))


def member_dict(m: Member) -> dict:
    return {**asdict(m), "key": m.key}


def ist_day(ts: float) -> date:
    return datetime.utcfromtimestamp(ts + IST_OFFSET).date()
