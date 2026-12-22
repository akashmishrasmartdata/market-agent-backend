"""
Option chains (Upstox): Nifty, Bank Nifty, Fin Nifty, Midcap Select, Next 50, Sensex, Bankex and F&O stocks.

Every number is computed here from the exchange's open interest (OI), never guessed:

  PCR        total put OI / total call OI (also by volume). Above 1: more puts open than calls.
  max pain   the expiry price at which option buyers together would get the least (writers pay the least):
             for each strike K, sum over every strike s of call OI(s) x max(0, K - s) + put OI(s) x max(0, s - K).
  support /  the strike with the most put OI at or below the spot / the most call OI at or above it (where writers
  resistance have the most at stake).
  expected   spot x ATM implied volatility x sqrt(days to expiry / 365): the move the option prices imply by expiry
  move       (about a 68% range), next to the ATM straddle's price.

These are what the market holds and prices, not forecasts: none of them has been validated as a predictor here.
"""

from __future__ import annotations

import asyncio
import math
import time
from datetime import date, datetime, time as dtime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from .data import MarketDataError

IST = ZoneInfo("Asia/Kolkata")
EXPIRY_CACHE_SECONDS = 1800
CHAIN_CACHE_SECONDS = 5

# name -> (Upstox key, the dashboard's symbol for its price, display name)
UNDERLYINGS: Dict[str, Tuple[str, Optional[str], str]] = {
    "NIFTY": ("NSE_INDEX|Nifty 50", "^NSEI", "Nifty 50"),
    "BANKNIFTY": ("NSE_INDEX|Nifty Bank", "^NSEBANK", "Nifty Bank"),
    "FINNIFTY": ("NSE_INDEX|Nifty Fin Service", "^CNXFIN", "Nifty Financial Services"),
    "MIDCPNIFTY": ("NSE_INDEX|NIFTY MID SELECT", None, "Nifty Midcap Select"),
    "NIFTYNXT50": ("NSE_INDEX|Nifty Next 50", None, "Nifty Next 50"),
    "SENSEX": ("BSE_INDEX|SENSEX", "^BSESN", "Sensex"),
    "BANKEX": ("BSE_INDEX|BANKEX", "^BSEBANKEX", "Bankex"),
}
ALIASES = {"^NSEI": "NIFTY", "NIFTY50": "NIFTY", "NIFTY 50": "NIFTY", "^NSEBANK": "BANKNIFTY", "BANK NIFTY": "BANKNIFTY", "^CNXFIN": "FINNIFTY", "^BSESN": "SENSEX", "^BSEBANKEX": "BANKEX"}


class OptionsError(MarketDataError):
    pass


def _num(x) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _side(o: dict) -> dict:
    md, g = (o or {}).get("market_data") or {}, (o or {}).get("option_greeks") or {}
    oi, prev = _num(md.get("oi")), _num(md.get("prev_oi"))
    return {
        "key": (o or {}).get("instrument_key"), "ltp": _num(md.get("ltp")), "close": _num(md.get("close_price")),
        "change": round(_num(md.get("ltp")) - _num(md.get("close_price")), 2) if md.get("close_price") else None,
        "oi": oi, "chg_oi": oi - prev, "volume": _num(md.get("volume")), "bid": _num(md.get("bid_price")), "ask": _num(md.get("ask_price")),
        "bid_qty": _num(md.get("bid_qty")), "ask_qty": _num(md.get("ask_qty")),
        "iv": _num(g.get("iv")), "delta": _num(g.get("delta")), "gamma": _num(g.get("gamma")), "theta": _num(g.get("theta")), "vega": _num(g.get("vega")),
    }


def max_pain(strikes: List[float], ce_oi: List[float], pe_oi: List[float]) -> Optional[float]:
    if not strikes:
        return None
    best, best_pain = None, None
    for k in strikes:
        pain = sum(c * max(0.0, k - s) + p * max(0.0, s - k) for s, c, p in zip(strikes, ce_oi, pe_oi))
        if best_pain is None or pain < best_pain:
            best, best_pain = k, pain
    return best


def days_to(expiry: date, now: datetime) -> float:
    """Calendar days until 15:30 IST on the expiry day (0 after it)."""
    end = datetime.combine(expiry, dtime(15, 30), IST)
    return max(0.0, (end - now.astimezone(IST)).total_seconds() / 86400)


def analyse(rows: List[dict], expiry: date, now: datetime) -> dict:
    """Upstox's chain rows -> the table (strike order) and its summary."""
    table = []
    spot = 0.0
    for r in sorted(rows, key=lambda r: _num(r.get("strike_price"))):
        k = _num(r.get("strike_price"))
        if k <= 0:
            continue
        spot = _num(r.get("underlying_spot_price")) or spot
        ce, pe = _side(r.get("call_options")), _side(r.get("put_options"))
        table.append({"strike": k, "ce": ce, "pe": pe, "pcr": round(pe["oi"] / ce["oi"], 3) if ce["oi"] else None})
    if not table:
        raise OptionsError("the exchange gave no strikes for this expiry")
    strikes = [r["strike"] for r in table]
    ce_oi, pe_oi = [r["ce"]["oi"] for r in table], [r["pe"]["oi"] for r in table]
    tot_ce, tot_pe = sum(ce_oi), sum(pe_oi)
    vol_ce, vol_pe = sum(r["ce"]["volume"] for r in table), sum(r["pe"]["volume"] for r in table)
    atm = min(strikes, key=lambda k: abs(k - spot)) if spot else strikes[len(strikes) // 2]
    a = next(r for r in table if r["strike"] == atm)
    ivs = [x for x in (a["ce"]["iv"], a["pe"]["iv"]) if x > 0]
    atm_iv = sum(ivs) / len(ivs) if ivs else None
    dte = days_to(expiry, now)
    move = spot * atm_iv / 100 * math.sqrt(max(dte, 0.05) / 365) if atm_iv and spot else None
    straddle = a["ce"]["ltp"] + a["pe"]["ltp"] if a["ce"]["ltp"] and a["pe"]["ltp"] else None
    below = [r for r in table if r["strike"] <= spot] or table
    above = [r for r in table if r["strike"] >= spot] or table
    support = max(below, key=lambda r: r["pe"]["oi"])["strike"]
    resistance = max(above, key=lambda r: r["ce"]["oi"])["strike"]
    pcr = tot_pe / tot_ce if tot_ce else None
    mp = max_pain(strikes, ce_oi, pe_oi)
    top = lambda side, key: [{"strike": r["strike"], key: r[side][key]} for r in sorted(table, key=lambda r: -r[side][key])[:3] if r[side][key] > 0]  # noqa: E731
    summary = {
        "spot": round(spot, 2), "atm_strike": atm, "pcr_oi": round(pcr, 3) if pcr is not None else None,
        "pcr_volume": round(vol_pe / vol_ce, 3) if vol_ce else None, "total_ce_oi": tot_ce, "total_pe_oi": tot_pe,
        "ce_chg_oi": sum(r["ce"]["chg_oi"] for r in table), "pe_chg_oi": sum(r["pe"]["chg_oi"] for r in table),
        "max_pain": mp, "support": support, "resistance": resistance, "atm_iv": round(atm_iv, 2) if atm_iv else None,
        "days_to_expiry": round(dte, 2), "expected_move": round(move, 2) if move else None,
        "expected_move_pct": round(100 * move / spot, 2) if move and spot else None, "atm_straddle": round(straddle, 2) if straddle else None,
        "most_ce_oi": top("ce", "oi"), "most_pe_oi": top("pe", "oi"), "most_ce_added": top("ce", "chg_oi"), "most_pe_added": top("pe", "chg_oi"),
    }
    return {"summary": summary, "rows": table, "notes": notes(summary)}


def _pts(x: Optional[float]) -> str:
    return "—" if x is None else f"{x:,.0f}"


def notes(s: dict) -> List[str]:
    out = []
    pcr = s.get("pcr_oi")
    if pcr is not None:
        if pcr >= 1.3:
            out.append(f"PCR {pcr:.2f}: far more puts open than calls. Put writers expect support below; some read a very high PCR as a crowded market.")
        elif pcr <= 0.7:
            out.append(f"PCR {pcr:.2f}: more calls open than puts. Call writers expect a ceiling above.")
        else:
            out.append(f"PCR {pcr:.2f}: puts and calls are fairly balanced.")
    if s.get("support") and s.get("resistance"):
        out.append(f"Most put OI at {_pts(s['support'])} (support) and most call OI at {_pts(s['resistance'])} (resistance): where option writers have the most at stake.")
    if s.get("max_pain") and s.get("spot"):
        gap = 100 * (s["max_pain"] / s["spot"] - 1)
        out.append(f"Max pain {_pts(s['max_pain'])} ({gap:+.1f}% from the spot): option buyers together get the least there. Prices sometimes drift toward it near expiry; not reliably.")
    if s.get("expected_move"):
        out.append(
            f"Options price a move of about ±{_pts(s['expected_move'])} points (±{s['expected_move_pct']:.1f}%) by expiry, from the ATM IV {s['atm_iv']:.1f}%"
            + (f"; the ATM straddle costs {s['atm_straddle']:,.0f}" if s.get("atm_straddle") else "")
            + "."
        )
    out.append("These show what is held and priced, not a forecast: none of them has been validated here as a predictor.")
    return out


class OptionChains:
    def __init__(self, market) -> None:
        self.market = market  # UpstoxMarketData (its _get and _resolve)
        self._expiries: Dict[str, Tuple[float, dict]] = {}
        self._chains: Dict[Tuple[str, str], Tuple[float, dict]] = {}
        self._locks: Dict[str, asyncio.Lock] = {}

    def _lock(self, key: str) -> asyncio.Lock:
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]

    async def underlying(self, name: str) -> Tuple[str, str, Optional[str], str]:
        """'NIFTY' / '^NSEI' / 'RELIANCE.NS' -> (id, Upstox key, dashboard symbol, display name)."""
        raw = (name or "").strip()
        n = ALIASES.get(raw.upper(), ALIASES.get(raw, raw.upper()))
        if n in UNDERLYINGS:
            key, sym, label = UNDERLYINGS[n]
            return n, key, sym, label
        sym = raw.upper() if "." in raw else f"{raw.upper()}.NS"
        if not sym.endswith((".NS", ".BO")):
            raise OptionsError(f"{raw} has no options here: choose an index (Nifty, Bank Nifty, Fin Nifty, Midcap Select, Next 50, Sensex, Bankex) or an F&O stock such as RELIANCE.NS")
        inst = await self.market._resolve(sym)
        if inst is None:
            raise OptionsError(f"{sym} is not listed on NSE/BSE (check the symbol)")
        return sym, inst.key, sym, inst.name

    async def expiries(self, name: str) -> dict:
        uid, key, sym, label = await self.underlying(name)
        hit = self._expiries.get(key)
        if hit and time.time() - hit[0] < EXPIRY_CACHE_SECONDS:
            return hit[1]
        async with self._lock(f"exp:{key}"):
            hit = self._expiries.get(key)
            if hit and time.time() - hit[0] < EXPIRY_CACHE_SECONDS:
                return hit[1]
            data = await self.market._get("/v2/option/contract", {"instrument_key": key})
            rows = data if isinstance(data, list) else []
            lots: Dict[str, int] = {}
            weekly: Dict[str, bool] = {}
            for r in rows:
                e = r.get("expiry")
                if e:
                    lots.setdefault(e, int(_num(r.get("lot_size")) or 0))
                    weekly[e] = bool(r.get("weekly"))
            today = datetime.now(IST).date().isoformat()
            exps = sorted(e for e in lots if e >= today)
            if not exps:
                raise OptionsError(f"{label} has no options trading now (not in F&O?)")
            out = {"underlying": uid, "key": key, "symbol": sym, "name": label, "expiries": [{"date": e, "lot_size": lots[e], "weekly": weekly.get(e, False)} for e in exps]}
            self._expiries[key] = (time.time(), out)
            return out

    async def chain(self, name: str, expiry: Optional[str] = None, now: Optional[datetime] = None) -> dict:
        info = await self.expiries(name)
        dates = [e["date"] for e in info["expiries"]]
        exp = expiry or dates[0]
        if exp not in dates:
            raise OptionsError(f"{info['name']} has no expiry on {exp}; the next ones are {', '.join(dates[:4])}")
        ck = (info["key"], exp)
        hit = self._chains.get(ck)
        if not hit or time.time() - hit[0] >= CHAIN_CACHE_SECONDS:
            async with self._lock(f"chain:{info['key']}:{exp}"):
                hit = self._chains.get(ck)
                if not hit or time.time() - hit[0] >= CHAIN_CACHE_SECONDS:
                    data = await self.market._get("/v2/option/chain", {"instrument_key": info["key"], "expiry_date": exp})
                    rows = data if isinstance(data, list) else []
                    hit = (time.time(), {"rows": rows})
                    self._chains[ck] = hit
        now = now or datetime.now(IST)
        result = analyse(hit[1]["rows"], date.fromisoformat(exp), now)
        lot = next(e["lot_size"] for e in info["expiries"] if e["date"] == exp)
        return {
            **{k: info[k] for k in ("underlying", "key", "symbol", "name")}, "expiry": exp, "expiries": info["expiries"], "lot_size": lot,
            "as_of": datetime.fromtimestamp(hit[0], IST).isoformat(), **result,
        }
