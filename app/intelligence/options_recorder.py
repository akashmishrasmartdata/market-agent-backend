"""
The option chain recorder (the owner's review of 22 Dec 2026, P1): past option chains cannot be downloaded later, so
during market hours the near-the-money chain of each index (NIFTY, BANKNIFTY) is recorded every few minutes, with
what the options engine needs to be studied on real data one day:

- each snapshot: per strike near the money, both legs' premium, bid, ask (and their quantities when the chain gives
  them), the spread, open interest and its change, volume, IV and the greeks, with the spot and the chain's own time;
- the at-the-money IV through the day (intraday IV history) and once a day (daily IV history, for the percentile);
- the futures' open interest and price at the end of each day (the previous day's futures OI: the futures build-up);
- India VIX through the day and its daily close (a feature).

Bounded: KEEP_DAYS days of snapshots (older ones dropped), so it fits a small database. Nothing is inferred for a
time that was not recorded: no historical options accuracy is claimed before enough days are recorded (status()).
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timedelta
from typing import Dict, Iterable, List, Optional

from .base import IST

logger = logging.getLogger("intelligence.options_recorder")

UNDERLYINGS = ("NIFTY", "BANKNIFTY")
INTERVAL_S = 300  # a snapshot every 5 minutes in market hours
STRIKES_EACH_SIDE = 7
KEEP_DAYS = 60  # days of snapshots kept (about 0.2 MB a day an index)
IV_KEEP_DAYS = 400  # days of daily IV, futures OI and VIX kept (one number each)
OPEN_MIN, CLOSE_MIN = 555, 930
VIX_KEY = "NSE_INDEX|India VIX"

SNAP_KEY = "options:chain:"  # + underlying:YYYY-MM-DD:HHMM -> one snapshot
IV_INTRADAY_KEY = "options:iv:intraday:"  # + underlying:YYYY-MM-DD -> [[epoch, atm_iv, spot, pcr_oi, vix]]
IV_DAILY_KEY = "intel:iv:"  # + underlying -> {date: ATM IV} (routes/intelligence.IV_KEY: the percentile's history)
FUT_OI_KEY = "options:futoi:"  # + underlying -> {date: {oi, ltp, close, contract, at}}
VIX_DAILY_KEY = "options:vix:daily"  # -> {date: last}
INDEX_KEY = "options:recorded:"  # + underlying -> {date: snapshots that day}: what prune() and status() read


def _f(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def near_money(chain: dict, each_side: int = STRIKES_EACH_SIDE) -> List[dict]:
    """The strikes within `each_side` strikes of the at-the-money one, both legs, compact."""
    rows = chain.get("rows") or []
    atm = (chain.get("summary") or {}).get("atm_strike")
    ks = [r["strike"] for r in rows]
    if atm not in ks:
        return []
    i = ks.index(atm)
    out = []
    for r in rows[max(0, i - each_side): i + each_side + 1]:
        leg = {}
        for side in ("ce", "pe"):
            o = r.get(side) or {}
            bid, ask = _f(o.get("bid")), _f(o.get("ask"))
            mid = (bid + ask) / 2 if bid and ask and ask >= bid > 0 else None
            leg[side] = {k: _f(o.get(k)) for k in ("ltp", "bid", "ask", "bid_qty", "ask_qty", "oi", "chg_oi", "volume", "iv", "delta", "gamma", "theta", "vega")}
            leg[side]["spread_pct"] = round(100 * (ask - bid) / mid, 3) if mid else None
            leg[side]["key"] = o.get("key")
        out.append({"strike": r["strike"], **leg})
    return out


def snapshot_of(chain: dict, now: float, vix: Optional[float] = None) -> dict:
    s = chain.get("summary") or {}
    return {"at": int(now), "as_of": chain.get("as_of"), "underlying": chain.get("underlying"), "expiry": chain.get("expiry"),
            "lot_size": chain.get("lot_size"), "spot": s.get("spot"), "atm_strike": s.get("atm_strike"), "atm_iv": s.get("atm_iv"),
            "pcr_oi": s.get("pcr_oi"), "pcr_volume": s.get("pcr_volume"), "max_pain": s.get("max_pain"),
            "days_to_expiry": s.get("days_to_expiry"), "vix": vix, "strikes": near_money(chain)}


def market_open(now: float) -> bool:
    d = datetime.fromtimestamp(now, IST)
    m = d.hour * 60 + d.minute
    return d.weekday() < 5 and OPEN_MIN <= m < CLOSE_MIN


class Recorder:
    """Records while the market is open (weekdays 09:15-15:30 IST; a holiday's chain does not move, and its repeated
    snapshot is skipped by its unchanged as_of)."""

    def __init__(self, options, market, cache, underlyings: Iterable[str] = UNDERLYINGS, interval_s: float = INTERVAL_S) -> None:
        self.options, self.market, self.cache = options, market, cache
        self.underlyings = tuple(underlyings)
        self.interval_s = interval_s
        self._task: Optional[asyncio.Task] = None
        self._last_as_of: Dict[str, str] = {}
        self.last: dict = {"runs": 0, "snapshots": 0, "errors": 0, "last_error": None, "last_at": None}

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                if market_open(time.time()):
                    await self.record_once(time.time())
                elif self.last.get("pruned") != date.today().isoformat():
                    await self.prune(time.time())
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a recorder never stops on one failure
                self.last["errors"] += 1
                self.last["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("options recorder: %s", exc)
            await asyncio.sleep(self.interval_s)

    async def _vix(self) -> Optional[float]:
        if not hasattr(self.market, "full_quotes"):
            return None
        try:
            q = (await self.market.full_quotes([VIX_KEY])) or {}
        except Exception:  # noqa: BLE001 - VIX is a feature; a failure leaves it unknown
            return None
        e = next(iter(q.values()), None) or {}
        return _f(e.get("last_price"))

    async def _future(self, u: str, day: str, now: float) -> Optional[dict]:
        if not hasattr(self.market, "index_future") or not hasattr(self.market, "full_quotes"):
            return None
        fut = await self.market.index_future(u)
        if not fut:
            return None
        e = next(iter(((await self.market.full_quotes([fut["key"]])) or {}).values()), None) or {}
        ohlc = e.get("ohlc") or {}
        row = {"oi": _f(e.get("oi")), "ltp": _f(e.get("last_price")), "close": _f(ohlc.get("close")), "contract": fut.get("contract"), "at": int(now)}
        hist = await self.cache.get(FUT_OI_KEY + u) or {}
        cut = (datetime.fromtimestamp(now, IST).date() - timedelta(days=IV_KEEP_DAYS)).isoformat()
        hist = {k: v for k, v in hist.items() if k >= cut}
        hist[day] = row  # the last reading of the day stands as its end-of-day value
        await self.cache.put(FUT_OI_KEY + u, hist)
        return row

    async def record_once(self, now: float) -> dict:
        """One snapshot of each index's chain (and VIX, the futures' OI): what was recorded."""
        d = datetime.fromtimestamp(now, IST)
        day, hhmm = d.date().isoformat(), d.strftime("%H%M")
        vix = await self._vix()
        if vix is not None:
            hist = await self.cache.get(VIX_DAILY_KEY) or {}
            hist[day] = vix
            await self.cache.put(VIX_DAILY_KEY, {k: v for k, v in hist.items() if k >= (d.date() - timedelta(days=IV_KEEP_DAYS)).isoformat()})
        done = {}
        for u in self.underlyings:
            try:
                chain = await self.options.chain(u)
            except Exception as exc:  # noqa: BLE001 - one index's failure does not stop the other
                self.last["errors"] += 1
                self.last["last_error"] = f"{u}: {type(exc).__name__}: {exc}"[:300]
                done[u] = {"ok": False, "why": str(exc)[:200]}
                continue
            if chain.get("as_of") and self._last_as_of.get(u) == chain.get("as_of"):
                done[u] = {"ok": False, "why": "the chain has not changed since the last snapshot"}
                continue
            self._last_as_of[u] = chain.get("as_of")
            snap = snapshot_of(chain, now, vix)
            await self.cache.put(f"{SNAP_KEY}{u}:{day}:{hhmm}", snap)
            idx = await self.cache.get(INDEX_KEY + u) or {}
            idx[day] = int(idx.get(day, 0)) + 1
            await self.cache.put(INDEX_KEY + u, idx)
            iv = snap.get("atm_iv")
            series = await self.cache.get(f"{IV_INTRADAY_KEY}{u}:{day}") or []
            series.append([int(now), iv, snap.get("spot"), snap.get("pcr_oi"), vix])
            await self.cache.put(f"{IV_INTRADAY_KEY}{u}:{day}", series)
            if iv:
                daily = await self.cache.get(IV_DAILY_KEY + u) or {}
                cut = (d.date() - timedelta(days=IV_KEEP_DAYS)).isoformat()
                daily = {k: v for k, v in daily.items() if k >= cut}
                daily[day] = iv
                await self.cache.put(IV_DAILY_KEY + u, daily)
            try:
                fut = await self._future(u, day, now)
            except Exception as exc:  # noqa: BLE001
                fut = None
                self.last["last_error"] = f"{u} futures: {exc}"[:300]
            done[u] = {"ok": True, "strikes": len(snap["strikes"]), "atm_iv": iv, "futures_oi": (fut or {}).get("oi")}
            self.last["snapshots"] += 1
        self.last.update({"runs": self.last["runs"] + 1, "last_at": int(now), "last": done})
        return done

    async def prune(self, now: float) -> int:
        """Drops snapshots (and intraday IV) older than KEEP_DAYS days."""
        cut = (datetime.fromtimestamp(now, IST).date() - timedelta(days=KEEP_DAYS)).isoformat()
        dropped = 0
        for u in self.underlyings:
            idx = await self.cache.get(INDEX_KEY + u) or {}
            old = [k for k in idx if k < cut]
            for day in old:
                dropped += await self.cache.drop_prefix(f"{SNAP_KEY}{u}:{day}:")
                dropped += await self.cache.drop_prefix(f"{IV_INTRADAY_KEY}{u}:{day}")
                idx.pop(day, None)
            if old:
                await self.cache.put(INDEX_KEY + u, idx)
        self.last["pruned"] = date.today().isoformat()
        return dropped


async def futures_buildup(cache, underlying: str, today: str, ltp: Optional[float], oi: Optional[float]) -> dict:
    """Today's futures build-up against the previous recorded day's end-of-day futures price and OI (unknown until a
    day has been recorded)."""
    from .options_intelligence import buildup

    hist = await cache.get(FUT_OI_KEY + underlying) or {}
    prev = [k for k in sorted(hist) if k < today]
    if not prev or ltp is None or oi is None:
        return {"buildup": None, "why": "needs the futures' previous-day open interest: recorded from the first market day the recorder runs"}
    p = hist[prev[-1]]
    if p.get("oi") is None or p.get("ltp") is None:
        return {"buildup": None, "why": f"the record of {prev[-1]} has no open interest"}
    return {"buildup": buildup(ltp - p["ltp"], oi - p["oi"]), "previous_day": prev[-1], "price_change": round(ltp - p["ltp"], 2),
            "oi_change": oi - p["oi"]}


async def status(cache, underlyings: Iterable[str] = UNDERLYINGS) -> dict:
    """What has been recorded: days of snapshots, of daily IV, of futures OI and of VIX per index."""
    out = {}
    vix = await cache.get(VIX_DAILY_KEY) or {}
    for u in underlyings:
        idx = await cache.get(INDEX_KEY + u) or {}
        days = sorted(idx)
        iv = await cache.get(IV_DAILY_KEY + u) or {}
        fo = await cache.get(FUT_OI_KEY + u) or {}
        out[u] = {"snapshot_days": len(days), "snapshots": int(sum(idx.values())), "first_day": days[0] if days else None,
                  "last_day": days[-1] if days else None, "iv_days": len(iv), "futures_oi_days": len(fo)}
    from .options_intelligence import IV_MIN_DAYS

    return {"underlyings": out, "vix_days": len(vix), "keep_days": KEEP_DAYS, "interval_s": INTERVAL_S, "iv_percentile_after_days": IV_MIN_DAYS,
            "historical_accuracy": "not claimed: past option chains are not available; studies need recorded days (snapshot_days)"}
