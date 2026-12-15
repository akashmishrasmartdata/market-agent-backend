"""
Fundamental health: a 0-100 score for an NSE/BSE company from Yahoo Finance's latest reported figures, in five parts,
each with the numbers behind it and one plain sentence. Rules in code, never the LLM.

  part             weight  numbers (each mapped linearly to 0-100 between a poor and a good level, then averaged)
  profitability    25      return on equity 0%..20%, operating margin 0%..25%, net margin 0%..20% (banks and other
                           financials: return on assets 0.5%..2% instead of the operating margin)
  growth           20      revenue growth (year on year, latest quarter) -10%..+20%, earnings growth -20%..+25%
  balance sheet    20      debt/equity 2.0x..0x, current ratio 0.7..1.5; not applicable to banks and other financials
                           (borrowing is their business; Yahoo gives nothing on asset quality)
  valuation        20      P/E 34..10 (loss-making = 0), price/book 6..1, EV/EBITDA 22..6: about 50 where the Indian
                           market as a whole trades (Nifty P/E ~22); cheap or dear against the market, not the sector
  cash & dividends 15      free cash flow yield 0%..4%, operating cash flow / revenue 0%..20% (not for financials),
                           dividend yield 0%..3%

The score is the weighted mean of the parts that could be scored, from the numbers that are present; with fewer than
two parts it is "not enough data". Indices, futures, currencies, commodities and ETFs are "not applicable".
Grades: A 75+, B 60+, C 45+, D 30+, E below. Answers are cached for 12 hours (a failure for 10 minutes).
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from datetime import date, datetime, timezone
from typing import Dict, List, Optional, Tuple

from ..market import symbols
from ..market.data import resolve
from ..market.events import canonical

CACHE_SECONDS = 12 * 3600
FAIL_CACHE_SECONDS = 600
MIN_PARTS = 2

PARTS = [("profitability", "Profitability", 25), ("growth", "Growth", 20), ("balance_sheet", "Balance sheet", 20), ("valuation", "Valuation", 20), ("cash", "Cash & dividends", 15)]
GRADES = [(75, "A", "strong"), (60, "B", "good"), (45, "C", "fair"), (30, "D", "weak"), (0, "E", "poor")]
# Words for a part's score: (at least, word), best first.
VERDICTS = {
    "profitability": [(75, "highly profitable"), (55, "solidly profitable"), (35, "modestly profitable"), (15, "thin profits"), (0, "weak or no profits")],
    "growth": [(75, "growing fast"), (55, "growing steadily"), (35, "growing slowly"), (15, "flat"), (0, "shrinking")],
    "balance_sheet": [(75, "a strong balance sheet"), (55, "a sound balance sheet"), (35, "a stretched balance sheet"), (0, "a weak balance sheet")],
    "valuation": [(75, "cheaper than the market overall"), (55, "a little cheaper than the market overall"), (40, "priced about like the market overall"), (20, "dearer than the market overall"), (0, "expensive")],
    "cash": [(75, "strong cash generation and payouts"), (55, "decent cash generation"), (30, "modest cash generation"), (0, "little cash left over for shareholders")],
}
NOT_APPLICABLE_KINDS = {"index": "an index", "commodity": "a commodity", "currency": "a currency", "etf": "an ETF", "future": "a futures contract", "fund": "a fund"}


def lin(x: float, poor: float, good: float) -> float:
    """x on 0..100: `poor` -> 0, `good` -> 100 (either order), clamped."""
    if good == poor:
        return 50.0
    return float(max(0.0, min(100.0, 100.0 * (x - poor) / (good - poor))))


def _num(info: dict, key: str) -> Optional[float]:
    v = info.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def _x(x: float, d: int = 1) -> str:
    return f"{x:.{d}f}x"


def grade_of(score: float) -> Tuple[str, str]:
    for lo, g, word in GRADES:
        if score >= lo:
            return g, word
    return "E", "poor"


def _verdict(part: str, score: float) -> str:
    for lo, word in VERDICTS[part]:
        if score >= lo:
            return word
    return VERDICTS[part][-1][1]


def is_financial(info: dict) -> bool:
    return str(info.get("sector") or "").lower() == "financial services"


def _part(key: str, label: str, weight: int, metrics: List[Tuple[str, str, Optional[float], str, Optional[float]]], missing_note: str = "") -> dict:
    """metrics: (key, label, value, display, score or None). Scored from the metrics that have a score."""
    numbers = [{"key": k, "label": lbl, "value": None if v is None else round(v, 6), "display": disp} for k, lbl, v, disp, _ in metrics if v is not None]
    scores = [s for *_, s in metrics if s is not None]
    if not scores:
        return {
            "key": key, "label": label, "weight": weight, "status": "not_enough_data", "score": None, "numbers": numbers,
            "sentence": missing_note or f"Yahoo Finance has none of the figures this part needs ({', '.join(m[1].lower() for m in metrics)}).",
        }
    score = sum(scores) / len(scores)
    shown = [f"{m[1]} {m[3]}" for m in metrics if m[2] is not None]
    lead = ", ".join(shown)
    verdict = _verdict(key, score)
    sentence = f"{lead[0].upper() + lead[1:]}: {verdict}." if lead else f"{verdict[0].upper() + verdict[1:]}."
    return {"key": key, "label": label, "weight": weight, "status": "ok", "score": round(score, 1), "numbers": numbers, "sentence": sentence}


def assess(info: dict, today: Optional[date] = None) -> dict:
    """Yahoo's company facts -> the score, its parts and why (pure: tested without the network)."""
    fin = is_financial(info)
    g = lambda k: _num(info, k)  # noqa: E731
    parts: List[dict] = []

    # Profitability
    roe, opm, npm, roa = g("returnOnEquity"), g("operatingMargins"), g("profitMargins"), g("returnOnAssets")
    m = [("return_on_equity", "Return on equity", roe, _pct(roe) if roe is not None else "", lin(roe, 0.0, 0.20) if roe is not None else None)]
    if fin:
        m.append(("return_on_assets", "return on assets", roa, _pct(roa, 2) if roa is not None else "", lin(roa, 0.005, 0.02) if roa is not None else None))
    else:
        m.append(("operating_margin", "operating margin", opm, _pct(opm) if opm is not None else "", lin(opm, 0.0, 0.25) if opm is not None else None))
    m.append(("profit_margin", "net margin", npm, _pct(npm) if npm is not None else "", lin(npm, 0.0, 0.20) if npm is not None else None))
    parts.append(_part("profitability", "Profitability", 25, m))

    # Growth
    rg, eg = g("revenueGrowth"), g("earningsGrowth")
    if eg is None:
        eg = g("earningsQuarterlyGrowth")
    parts.append(_part("growth", "Growth", 20, [
        ("revenue_growth", "Revenue growth (year on year)", rg, f"{rg * 100:+.1f}%" if rg is not None else "", lin(rg, -0.10, 0.20) if rg is not None else None),
        ("earnings_growth", "earnings growth", eg, f"{eg * 100:+.1f}%" if eg is not None else "", lin(eg, -0.20, 0.25) if eg is not None else None),
    ]))

    # Balance sheet
    if fin:
        parts.append({
            "key": "balance_sheet", "label": "Balance sheet", "weight": 20, "status": "not_applicable", "score": None, "numbers": [],
            "sentence": "Not scored for banks and other financial companies: borrowing is their business, so debt/equity says little, and Yahoo Finance gives nothing on loan quality.",
        })
    else:
        de, cr = g("debtToEquity"), g("currentRatio")
        de_x = de / 100 if de is not None else None  # Yahoo gives debt/equity in percent
        parts.append(_part("balance_sheet", "Balance sheet", 20, [
            ("debt_to_equity", "Debt/equity", de_x, _x(de_x, 2) if de_x is not None else "", lin(de_x, 2.0, 0.0) if de_x is not None else None),
            ("current_ratio", "current ratio", cr, f"{cr:.2f}" if cr is not None else "", lin(cr, 0.7, 1.5) if cr is not None else None),
        ]))

    # Valuation
    pe, pb, eve, eps = g("trailingPE"), g("priceToBook"), g("enterpriseToEbitda"), g("trailingEps")
    m = []
    if eps is not None and eps < 0:
        m.append(("pe_trailing", "P/E", None, "", 0.0))
        loss = True
    else:
        loss = False
        if pe is not None and pe > 0:
            m.append(("pe_trailing", "P/E", pe, _x(pe), lin(pe, 34.0, 10.0)))
    if pb is not None and pb > 0:
        m.append(("price_to_book", "price/book", pb, _x(pb), lin(pb, 6.0, 1.0)))
    if not fin and eve is not None and eve > 0:
        m.append(("ev_to_ebitda", "EV/EBITDA", eve, _x(eve), lin(eve, 22.0, 6.0)))
    if not m:
        m = [("pe_trailing", "P/E", None, "", None), ("price_to_book", "price/book", None, "", None)]
    part = _part("valuation", "Valuation", 20, m)
    if loss and part["status"] == "ok":
        part["numbers"].insert(0, {"key": "eps_trailing", "label": "Earnings per share (last 12 months)", "value": round(eps, 4), "display": f"₹{eps:,.2f}"})
        part["sentence"] = "Loss-making over the last 12 months (no P/E), " + part["sentence"][0].lower() + part["sentence"][1:]
    parts.append(part)

    # Cash & dividends
    fcf, ocf, rev, mcap, dy = g("freeCashflow"), g("operatingCashflow"), g("totalRevenue"), g("marketCap"), g("dividendYield")
    same_currency = (info.get("financialCurrency") or info.get("currency")) == info.get("currency")
    m = []
    if not fin and fcf is not None and mcap and mcap > 0 and same_currency:
        y = fcf / mcap
        m.append(("fcf_yield", "Free cash flow yield", y, _pct(y), lin(y, 0.0, 0.04)))
    if not fin and ocf is not None and rev and rev > 0:
        r = ocf / rev
        m.append(("ocf_to_revenue", "operating cash flow / revenue", r, _pct(r), lin(r, 0.0, 0.20)))
    if dy is not None and dy >= 0:
        # yfinance gives the dividend yield in percent (0.47 = 0.47%).
        m.append(("dividend_yield", "dividend yield", dy / 100, f"{dy:.2f}%", lin(dy / 100, 0.0, 0.03)))
    if not m:
        m = [("fcf_yield", "Free cash flow yield", None, "", None), ("dividend_yield", "dividend yield", None, "", None)]
    part = _part("cash", "Cash & dividends", 15, m)
    payout = g("payoutRatio")
    if part["status"] == "ok" and payout is not None and payout > 0.9:
        part["sentence"] = part["sentence"][:-1] + f"; it pays out {_pct(payout, 0)} of its profit, which may not last."
    parts.append(part)

    scored = [p for p in parts if p["status"] == "ok"]
    applicable = [p for p in parts if p["status"] != "not_applicable"]
    out: dict = {"parts": parts, "parts_scored": len(scored), "parts_applicable": len(applicable), "parts_total": len(parts), "financial": fin}
    q = _num(info, "mostRecentQuarter")
    if q:
        qd = datetime.fromtimestamp(q, timezone.utc).date()
        out["latest_quarter"] = qd.isoformat()
        out["data_age_days"] = ((today or datetime.now(timezone.utc).date()) - qd).days
    else:
        out["latest_quarter"], out["data_age_days"] = None, None
    if len(scored) < MIN_PARTS:
        missing = ", ".join(p["label"].lower() for p in applicable if p["status"] != "ok")
        out.update({
            "status": "not_enough_data", "score": None, "grade": None, "grade_label": None,
            "summary": f"Not enough data for a score: only {len(scored)} of {len(applicable)} parts could be scored (missing: {missing}).",
        })
        return out
    wsum = sum(p["weight"] for p in scored)
    score = sum(p["score"] * p["weight"] for p in scored) / wsum
    grade, word = grade_of(score)
    best = max(scored, key=lambda p: p["score"])
    worst = min(scored, key=lambda p: p["score"])
    skipped = [p["label"].lower() for p in applicable if p["status"] != "ok"]
    summary = f"{word.capitalize()} fundamentals: {score:.0f}/100 from {len(scored)} of {len(applicable)} parts"
    summary += f" ({', '.join(skipped)}: not enough data)." if skipped else "."
    if best is not worst:
        summary += f" Best: {best['label'].lower()} ({best['score']:.0f}); weakest: {worst['label'].lower()} ({worst['score']:.0f})."
    out.update({"status": "ok", "score": round(score, 1), "grade": grade, "grade_label": word, "summary": summary})
    return out


def not_applicable_reason(inst: dict, info: Optional[dict] = None) -> Optional[str]:
    kind = str(inst.get("kind") or "")
    sym = str(inst.get("symbol") or "")
    if sym in symbols.FUTURES or sym.endswith((".MCX", ".CDS", "=F")):
        kind = "future" if sym.endswith((".MCX", ".CDS")) else "commodity"
    if sym.startswith("^"):
        kind = "index"
    qt = str((info or {}).get("quoteType") or "").upper()
    name = str((info or {}).get("longName") or inst.get("name") or "")
    if qt in ("ETF", "MUTUALFUND") or symbols.KIND_BY_SYMBOL.get(sym) == "etf" or " ETF" in name.upper() or "BEES" in sym.upper():
        kind = "etf"
    if kind in NOT_APPLICABLE_KINDS:
        return f"{inst.get('name') or sym} is {NOT_APPLICABLE_KINDS[kind]}: company fundamentals do not apply."
    return None


async def resolve_symbol(market, text: str) -> dict:
    """resolve(), with a bare NSE trading symbol (RELIANCE, as the trading engine writes them) taken as RELIANCE.NS
    without a search."""
    t = (text or "").strip()
    if t and not symbols.alias(t) and re.fullmatch(r"[A-Z0-9&\-]{1,20}", t):
        t = canonical(t) or t
    return await resolve(market, t)


class FundamentalHealth:
    def __init__(self, market) -> None:
        self.market = market
        self._cache: Dict[str, Tuple[float, float, dict]] = {}  # symbol -> (fetched at, ttl, report)
        self._locks: Dict[str, asyncio.Lock] = {}

    def _lock(self, key: str) -> asyncio.Lock:
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]

    async def health(self, symbol: str) -> dict:
        """The full report for GET /v1/fundamentals/{symbol}. Raises MarketDataError only for an unknown symbol."""
        inst = await resolve_symbol(self.market, symbol)
        sym = inst["symbol"]
        hit = self._cache.get(sym)
        if hit and time.time() - hit[0] < hit[1]:
            return hit[2]
        async with self._lock(sym):
            hit = self._cache.get(sym)
            if hit and time.time() - hit[0] < hit[1]:
                return hit[2]
            report, ttl = await self._build(inst)
            self._cache[sym] = (time.time(), ttl, report)
            return report

    async def _build(self, inst: dict) -> Tuple[dict, float]:
        sym = inst["symbol"]
        base = {"symbol": sym, "name": inst.get("name") or sym, "fetched_at": datetime.now(timezone.utc).isoformat(), "source": "Yahoo Finance (latest reported figures; ratios as Yahoo computes them)"}
        reason = not_applicable_reason(inst)
        if reason:
            return {**base, "status": "not_applicable", "applicable": False, "reason": reason, "score": None, "grade": None, "parts": []}, CACHE_SECONDS
        try:
            info = await self.market.info(sym)
        except Exception as exc:  # noqa: BLE001 - Yahoo down: said, tried again in 10 minutes
            return {
                **base, "status": "unavailable", "applicable": True, "score": None, "grade": None, "parts": [],
                "reason": f"Yahoo Finance did not give the company's figures ({type(exc).__name__}). Try again in a few minutes.",
            }, FAIL_CACHE_SECONDS
        info = info if isinstance(info, dict) else {}
        reason = not_applicable_reason(inst, info)
        if reason:
            return {**base, "status": "not_applicable", "applicable": False, "reason": reason, "score": None, "grade": None, "parts": []}, CACHE_SECONDS
        out = {**base, "name": info.get("longName") or base["name"], "sector": info.get("sector"), "industry": info.get("industry"), "applicable": True, **assess(info)}
        if out["status"] == "not_enough_data":
            out["reason"] = out["summary"]
        return out, CACHE_SECONDS

    async def score(self, symbol: str) -> Optional[float]:
        """0-100 for the trading engine (RELIANCE or RELIANCE.NS); None when not applicable, not enough data or
        unavailable. Cached 12 hours per symbol."""
        try:
            r = await self.health(symbol)
        except Exception:  # noqa: BLE001 - unknown = None
            return None
        return r.get("score") if r.get("status") == "ok" else None
