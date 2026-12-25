"""
The market at a moment, point in time: only what was known at `at` (the owner's rule: no look-ahead). Live quotes are
the day so far by nature; bars count only once finished; daily indicators read the days before today; an opening
range is given only once its period has ended; global quotes carry their own trade time; FII / DII figures and GIFT
NIFTY have no source this server can reach, so they are said to be unavailable, never filled in.

Every part is built from what the recorder read (recorder.py gathers it with as few Upstox requests as it can): one
quotes read covers NIFTY futures, spot, India VIX, the sector indices and the NIFTY 50's members. A part that could
not be read is None and named in `missing`. Estimates are labelled as estimates; definitions of every score are in
DEFINITIONS (sent with the API's answers), so a reader knows what a number means.
"""

from __future__ import annotations

import json
import math
import statistics
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

IST = ZoneInfo("Asia/Kolkata")
VERSION = 1
TOP_N = 5
MOVER_PCT = 1.0
OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30
NEAR_STRIKES = 5  # each side of the ATM: the per-minute near-ATM chain
GAP_PCT = 0.3

# The sector indices (Upstox's NSE_INDEX keys, app/market/symbols.INDICES; two more the spec names are tried and said
# missing when Upstox does not answer them).
SECTORS: Dict[str, str] = {
    "NIFTY Bank": "NSE_INDEX|Nifty Bank", "NIFTY Financial Services": "NSE_INDEX|Nifty Fin Service", "NIFTY IT": "NSE_INDEX|Nifty IT",
    "NIFTY Auto": "NSE_INDEX|Nifty Auto", "NIFTY Pharma": "NSE_INDEX|Nifty Pharma", "NIFTY FMCG": "NSE_INDEX|Nifty FMCG",
    "NIFTY Metal": "NSE_INDEX|Nifty Metal", "NIFTY Realty": "NSE_INDEX|Nifty Realty", "NIFTY Energy": "NSE_INDEX|Nifty Energy",
    "NIFTY PSU Bank": "NSE_INDEX|Nifty PSU Bank", "NIFTY Healthcare": "NSE_INDEX|NIFTY HEALTHCARE",
    "NIFTY Consumer Durables": "NSE_INDEX|NIFTY CONSR DURBL", "NIFTY Midcap 100": "NSE_INDEX|NIFTY MIDCAP 100",
    "NIFTY Smallcap 100": "NSE_INDEX|NIFTY SMLCAP 100", "NIFTY Private Bank": "NSE_INDEX|Nifty Pvt Bank", "NIFTY Next 50": "NSE_INDEX|Nifty Next 50",
}
UNVERIFIED_SECTORS = ("NIFTY Healthcare", "NIFTY Consumer Durables")  # keys not in symbols.INDICES: asked apart, said missing if refused
# Global markets (Yahoo Finance; each quote's own trade time is kept: a market that is closed gives its last close).
GLOBAL: Dict[str, str] = {
    "Dow Jones": "^DJI", "S&P 500": "^GSPC", "Nasdaq": "^IXIC", "Nikkei 225": "^N225", "Hang Seng": "^HSI", "FTSE 100": "^FTSE",
    "DAX": "^GDAXI", "Euro Stoxx 50": "^STOXX50E", "USD/INR": "INR=X", "Dollar index": "DX-Y.NYB", "Brent crude": "BZ=F",
    "WTI crude": "CL=F", "Gold": "GC=F", "US 10-year yield": "^TNX",
}
GLOBAL_EQUITY = ("Dow Jones", "S&P 500", "Nasdaq", "Nikkei 225", "Hang Seng", "FTSE 100", "DAX", "Euro Stoxx 50")
UNAVAILABLE_SOURCES = {
    "GIFT NIFTY": "no source this server can reach (NSE IX is not on Yahoo or Upstox)",
    "India 10-year yield": "no source this server can reach",
    "FII / DII activity": "published by NSE after the close; NSE's site is not reachable from here (SOURCE PENDING)",
}

DEFINITIONS = {
    "strength": "a member's intraday strength, -1..1: the mean of its change on the previous close / 2% (clipped), its price against VWAP / 1% "
                "(clipped) and where it is in the day's range (-1 low, +1 high)",
    "weighted_breadth": "the share of the published index weight (the 10 members with a published weight) whose price is up",
    "contribution_pts": "weight x change x NIFTY's previous close: the points a member added (published weights only)",
    "concentration": "the share of NIFTY's move the 10 members with a published weight explain",
    "rvol_tod": "today's volume so far against the same minutes' average of the previous days (an estimate from daily volume: "
                "average daily volume x the share of the session that has passed)",
    "trend_strength": "ADX(14) of the futures' 5-minute bars; direction: EMA20 against EMA50 and the price against VWAP on those bars",
    "technical_sentiment": "-1..1: the mean of the signs of price vs EMA20, EMA20 vs EMA50, the MACD histogram, RSI - 50 and Supertrend's direction (5 min)",
    "options_sentiment": "-1..1 from the put/call OI ratio: (PCR - 1) / 0.3, clipped (a defined rule, not a validated signal)",
    "breadth_sentiment": "2 x the NIFTY 50's share up - 1",
    "global_sentiment": "the average change of the global equity indices / 1%, clipped to -1..1 (latest available trade of each)",
    "sector_sentiment": "the average change of the sector indices / 1%, clipped",
    "overall_sentiment": "the mean of the components that could be read (equal weights); its confidence is not calibrated",
    "oi_buildup": "futures: price up + OI up = long buildup, price down + OI up = short buildup, price up + OI down = short covering, "
                  "price down + OI down = long unwinding (an inference from the day's first recorded OI)",
    "iv_rank": "today's ATM IV in its last year's range (0-100), from the trial's recorded IV history; None with under 20 days",
    "iv_percentile": "the share of the recorded days whose ATM IV was below today's (0-100); None with under 20 days",
    "skew": "the IV of the put 2 strikes below the ATM minus the call's 2 strikes above (points of IV)",
    "term_structure": "the next expiry's ATM IV minus the nearest one's",
    "regime_labels": "several at once: strong / weak bullish or bearish trend (ADX >= 25 strong, 18-25 weak, direction as above), sideways "
                     "(ADX < 18), choppy (Choppiness >= 61.8), high / low volatility (India VIX up / down 5%+ or NATR against its "
                     "median), breakout / reversal (the regime engine), gap up / down (opening gap +-0.3%), expiry, event-driven "
                     "(a calendar event today or a news shock), liquidity sweep (a sweep in the last 3 five-minute bars)",
}


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool) or x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def pct(a: Any, b: Any) -> Optional[float]:
    a, b = _num(a), _num(b)
    return round(100.0 * (a / b - 1.0), 3) if a and b else None


def _r(x: Any, n: int = 2) -> Optional[float]:
    x = _num(x)
    return None if x is None else round(x, n)


def clip(x: Optional[float], lo: float = -1.0, hi: float = 1.0) -> Optional[float]:
    return None if x is None else max(lo, min(hi, x))


def ist(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, IST)


def minute_of(ts: float) -> int:
    d = ist(ts)
    return d.hour * 60 + d.minute


def day_of(ts: float) -> str:
    return ist(ts).date().isoformat()


# --- the NIFTY 50 ---------------------------------------------------------------------------------------------------------

_MEMBERS: Optional[list] = None
_WEIGHTS: Optional[dict] = None


def members() -> list:
    """The NIFTY 50's members (symbols.NIFTY50) with industry and instrument key (universe.SNAPSHOT)."""
    global _MEMBERS
    if _MEMBERS is None:
        from ..market import symbols
        from ..trading import universe

        by = {m.symbol: m for m in universe.parse(Path(universe.SNAPSHOT).read_text())}
        _MEMBERS = [by[s.replace(".NS", "")] for s in symbols.NIFTY50 if s.replace(".NS", "") in by]
    return _MEMBERS


def weights() -> dict:
    """The published NIFTY 50 weights (data/nifty50_weights.json: the factsheet's 10 largest, with source and date)."""
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = json.loads((Path(__file__).parent / "data" / "nifty50_weights.json").read_text())
    return _WEIGHTS


# --- quotes ----------------------------------------------------------------------------------------------------------------


def quote_part(q) -> Optional[dict]:
    """A live quote's day so far (point in time by nature): last trade, previous close, open / high / low so far, VWAP,
    volume, OI, the change, the gap, the range and where the price is in it."""
    if q is None or not _num(getattr(q, "ltp", None)):
        return None
    ltp, prev, op, hi, lo = float(q.ltp), _num(q.prev_close), _num(q.open), _num(q.high), _num(q.low)
    if hi and ltp > hi:
        hi = ltp
    if lo and ltp < lo:
        lo = ltp
    rng = (hi - lo) if hi and lo and hi >= lo else None
    vwap = _num(getattr(q, "vwap", None))
    return {
        "ltp": _r(ltp), "prev_close": _r(prev), "open": _r(op), "high": _r(hi), "low": _r(lo), "vwap": _r(vwap), "volume": _r(getattr(q, "volume", None), 0),
        "oi": _r(getattr(q, "oi", None), 0), "change": _r(ltp - prev) if prev else None, "change_pct": pct(ltp, prev), "gap_pct": pct(op, prev),
        "from_open_pct": pct(ltp, op), "range": _r(rng), "range_pct": round(100.0 * rng / prev, 3) if rng is not None and prev else None,
        "range_pos": round((ltp - lo) / rng, 3) if rng else None, "vs_vwap_pct": pct(ltp, vwap), "trade_time": _r(getattr(q, "time", None), 0),
    }


# --- NIFTY's levels from its bars (finished bars only) -------------------------------------------------------------------


def _session_rows(rows: List[list], day: str) -> List[list]:
    return [r for r in rows if day_of(r[0]) == day and OPEN_MIN <= minute_of(r[0]) < CLOSE_MIN]


def levels(rows: List[list], daily: List[list], now: float) -> dict:
    """PDH / PDL / PDC and the previous week's high and low (daily bars before today), the opening ranges (5, 15, 30
    minutes: only once they have ended) and the day's high / low from the finished 1-minute bars."""
    d = day_of(now)
    prev = [r for r in daily if day_of(r[0]) < d]
    out: Dict[str, Any] = {}
    if prev:
        out.update({"pdh": _r(prev[-1][2]), "pdl": _r(prev[-1][3]), "pdc": _r(prev[-1][4]), "pdo": _r(prev[-1][1])})
        week = date.fromisoformat(d).isocalendar()[:2]
        last_week = [r for r in prev if ist(r[0]).date().isocalendar()[:2] < week]
        if last_week:
            wk = ist(last_week[-1][0]).date().isocalendar()[:2]
            w = [r for r in last_week if ist(r[0]).date().isocalendar()[:2] == wk]
            out.update({"pwh": _r(max(r[2] for r in w)), "pwl": _r(min(r[3] for r in w))})
    today = [r for r in _session_rows(rows, d) if r[0] + 60 <= now + 0.5]
    if today:
        out["bars_high"], out["bars_low"] = _r(max(r[2] for r in today)), _r(min(r[3] for r in today))
        mins = minute_of(now) - OPEN_MIN
        for n in (5, 15, 30):
            if mins >= n:
                part = [r for r in today if minute_of(r[0]) < OPEN_MIN + n]
                if part:
                    out[f"or{n}_high"], out[f"or{n}_low"] = _r(max(r[2] for r in part)), _r(min(r[3] for r in part))
            else:
                out[f"or{n}_high"] = out[f"or{n}_low"] = None
    return out


def volume_part(rows: List[list], now: float) -> dict:
    """The futures' volume today (finished 1-minute bars) and its relative volume against the same minutes of the
    previous sessions in the bars."""
    d = day_of(now)
    m = minute_of(now)
    today = [r for r in _session_rows(rows, d) if r[0] + 60 <= now + 0.5]
    vol = float(sum(r[5] for r in today)) if today else None
    past: Dict[str, float] = {}
    for r in rows:
        dd = day_of(r[0])
        if dd < d and OPEN_MIN <= minute_of(r[0]) < m:
            past[dd] = past.get(dd, 0.0) + float(r[5])
    avg = statistics.mean(past.values()) if past else None
    return {"fut_volume": _r(vol, 0), "fut_rvol_tod": round(vol / avg, 3) if vol is not None and avg else None, "rvol_days": len(past)}


def realized(rows: List[list], daily: List[list], now: float) -> dict:
    """Realized volatility: today's 1-minute returns (annualized %), and 20 daily closes before today (annualized %)."""
    d = day_of(now)
    c = [float(r[4]) for r in _session_rows(rows, d) if r[0] + 60 <= now + 0.5]
    out: Dict[str, Any] = {"rv_today_pct": None, "hv20_pct": None}
    if len(c) >= 10:
        lr = np.diff(np.log(c))
        out["rv_today_pct"] = round(float(np.std(lr, ddof=1) * math.sqrt(375 * 252) * 100), 2)
    dc = [float(r[4]) for r in daily if day_of(r[0]) < d][-21:]
    if len(dc) >= 21:
        lr = np.diff(np.log(dc))
        out["hv20_pct"] = round(float(np.std(lr, ddof=1) * math.sqrt(252) * 100), 2)
    return out


# --- the NIFTY 50's members --------------------------------------------------------------------------------------------


def constituents(quotes: Dict[str, Any], daily: Dict[str, List[list]], samples: Dict[str, List[float]], now: float,
                 nifty_prev: Optional[float]) -> List[dict]:
    """Every member at this moment: price, previous close, change, volume and its relative volume (estimated), VWAP and
    the price against it, the daily EMA trend (EMAs of the closes before today), the intraday trend (EMAs of the
    recorder's own minute samples), the strength score, the published weight and its index contribution."""
    w = weights()["weights_pct"]
    elapsed = max(1, min(375, minute_of(now) - OPEN_MIN)) / 375.0
    out = []
    for m in members():
        q = quotes.get(m.key)
        part = quote_part(q)
        if part is None:
            out.append({"symbol": m.symbol, "sector": m.industry, "priced": False})
            continue
        bars = [r for r in daily.get(m.key) or [] if day_of(r[0]) < day_of(now)]
        closes = [float(r[4]) for r in bars]
        ema = lambda xs, n: float(np.mean(xs[-n:])) if len(xs) < n else _ema(xs, n)  # noqa: E731
        e20 = ema(closes, 20) if len(closes) >= 20 else None
        e50 = ema(closes, 50) if len(closes) >= 50 else None
        avg_vol = float(np.mean([r[5] for r in bars[-20:]])) if len(bars) >= 5 else None
        sm = samples.get(m.key) or []
        e9 = _ema(sm, 9) if len(sm) >= 9 else None
        e21 = _ema(sm, 21) if len(sm) >= 21 else None
        ch = part["change_pct"]
        strength = None
        if ch is not None:
            comp = [clip(ch / 2.0)]
            if part["vs_vwap_pct"] is not None:
                comp.append(clip(part["vs_vwap_pct"] / 1.0))
            if part["range_pos"] is not None:
                comp.append(2 * part["range_pos"] - 1)
            strength = round(sum(comp) / len(comp), 3)
        wt = w.get(m.symbol)
        contrib = round(wt / 100.0 * ch / 100.0 * nifty_prev, 2) if wt is not None and ch is not None and nifty_prev else None
        out.append({
            "symbol": m.symbol, "sector": m.industry, "priced": True, "ltp": part["ltp"], "prev_close": part["prev_close"], "change_pct": ch,
            "from_open_pct": part["from_open_pct"], "high": part["high"], "low": part["low"], "range_pos": part["range_pos"],
            "volume": part["volume"], "rvol_tod": round(part["volume"] / (avg_vol * elapsed), 3) if part["volume"] and avg_vol else None,
            "vwap": part["vwap"], "above_vwap": None if part["vs_vwap_pct"] is None else part["vs_vwap_pct"] > 0, "vs_vwap_pct": part["vs_vwap_pct"],
            "ema20_d": _r(e20), "ema50_d": _r(e50), "above_ema20_d": None if e20 is None else part["ltp"] > e20,
            "above_ema50_d": None if e50 is None else part["ltp"] > e50,
            "ema_trend_d": None if e20 is None or e50 is None else ("bullish" if e20 > e50 else "bearish"),
            "ema_trend_intraday": None if e9 is None or e21 is None else ("bullish" if e9 > e21 else "bearish"), "intraday_samples": len(sm),
            "at_day_high": part["high"] is not None and part["ltp"] >= part["high"] * (1 - 1e-4),
            "at_day_low": part["low"] is not None and part["ltp"] <= part["low"] * (1 + 1e-4),
            "strength": strength, "weight_pct": wt, "contribution_pts": contrib,
        })
    return out


def columns(rows: List[dict]) -> dict:
    """Member rows as columns (one list a field, in the rows' order): about half the stored size of a list of rows,
    every field's name kept once. rows_of() gives the rows back."""
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    return {"format": "columns", "n": len(rows), "columns": {f: [r.get(f) for r in rows] for f in fields}}


def rows_of(doc: Optional[dict]) -> List[dict]:
    if not doc:
        return []
    if doc.get("format") != "columns":
        return list(doc.get("members") or [])
    cols = doc.get("columns") or {}
    return [{f: v[i] for f, v in cols.items()} for i in range(int(doc.get("n") or 0))]


def _ema(xs: Sequence[float], n: int) -> float:
    a = 2.0 / (n + 1)
    e = float(xs[0])
    for x in xs[1:]:
        e = a * float(x) + (1 - a) * e
    return e


def _movers(rows: List[dict], key: str, n: int = TOP_N, reverse: bool = True) -> List[dict]:
    rs = [r for r in rows if r.get(key) is not None]
    rs.sort(key=lambda r: r[key], reverse=reverse)
    return [{"symbol": r["symbol"], "sector": r["sector"], key: r[key], **({"change_pct": r["change_pct"]} if key != "change_pct" else {})} for r in rs[:n]]


def breadth(rows: List[dict], nifty_change_pts: Optional[float]) -> Optional[dict]:
    """The NIFTY 50's breadth from its members' rows: advances / declines, their ratio, members above VWAP and the daily
    EMAs, new intraday highs / lows, the top and bottom five by change and by strength, the published-weight
    contributors, the weighted breadth, the concentration and each sector's average change."""
    px = [r for r in rows if r.get("priced") and r.get("change_pct") is not None]
    if not px:
        return None
    up = sum(1 for r in px if r["change_pct"] > 0)
    down = sum(1 for r in px if r["change_pct"] < 0)
    unch = len(px) - up - down
    share = lambda k: (lambda xs: None if not xs else round(sum(1 for x in xs if x) / len(xs), 3))([r[k] for r in px if r.get(k) is not None])  # noqa: E731
    wrows = [r for r in px if r.get("weight_pct") is not None]
    wsum = sum(r["weight_pct"] for r in wrows)
    contrib = [r for r in px if r.get("contribution_pts") is not None]
    known_pts = sum(r["contribution_pts"] for r in contrib) if contrib else None
    sectors: Dict[str, List[float]] = {}
    for r in px:
        sectors.setdefault(r["sector"], []).append(r["change_pct"])
    sec = sorted(({"sector": k, "change_pct": round(sum(v) / len(v), 3), "members": len(v), "up": sum(1 for x in v if x > 0)} for k, v in sectors.items()),
                 key=lambda s: -s["change_pct"])
    ch = [r["change_pct"] for r in px]
    return {
        "priced": len(px), "members": len(rows), "advancing": up, "declining": down, "unchanged": unch,
        "ad_ratio": round(up / down, 3) if down else None, "pct_up": round(up / len(px), 3),
        "avg_change_pct": round(sum(ch) / len(ch), 3), "median_change_pct": round(statistics.median(ch), 3),
        "above_vwap_pct": share("above_vwap"), "above_ema20_d_pct": share("above_ema20_d"), "above_ema50_d_pct": share("above_ema50_d"),
        "new_highs": sum(1 for r in px if r.get("at_day_high")), "new_lows": sum(1 for r in px if r.get("at_day_low")),
        "strong": sum(1 for x in ch if x >= MOVER_PCT), "weak": sum(1 for x in ch if x <= -MOVER_PCT),
        "top_gainers": _movers(px, "change_pct"), "top_losers": _movers(px, "change_pct", reverse=False),
        "top_strong": _movers(px, "strength"), "top_weak": _movers(px, "strength", reverse=False),
        "top_contributors": _movers(contrib, "contribution_pts"), "top_negative_contributors": [r for r in _movers(contrib, "contribution_pts", reverse=False) if r["contribution_pts"] < 0],
        "weighted_breadth": round(sum(r["weight_pct"] for r in wrows if r["change_pct"] > 0) / wsum, 3) if wsum else None,
        "weights_known_pct": round(wsum, 2), "known_contribution_pts": _r(known_pts),
        "concentration": round(known_pts / nifty_change_pts, 3) if known_pts is not None and nifty_change_pts and abs(nifty_change_pts) >= 5 else None,
        "sectors": sec,
    }


BREADTH_CORE = ("priced", "advancing", "declining", "unchanged", "ad_ratio", "pct_up", "avg_change_pct", "median_change_pct", "above_vwap_pct",
                "above_ema20_d_pct", "above_ema50_d_pct", "new_highs", "new_lows", "strong", "weak", "weighted_breadth", "concentration",
                "known_contribution_pts")  # what every minute's core snapshot keeps of the breadth


def sectors_part(quotes: Dict[str, Any], nifty_change_pct: Optional[float], prev_ranks: Optional[Dict[str, int]]) -> Tuple[Optional[dict], List[str]]:
    """The sector indices: price, change, the day's trend, strength against NIFTY, the strongest and weakest, and the
    rotation (rank changes since the last snapshot)."""
    rows, missing = [], []
    for name, key in SECTORS.items():
        p = quote_part(quotes.get(key))
        if p is None:
            missing.append(name)
            continue
        trend = None
        if p["from_open_pct"] is not None and p["change_pct"] is not None:
            trend = "up" if p["from_open_pct"] > 0.1 and p["change_pct"] > 0 else "down" if p["from_open_pct"] < -0.1 and p["change_pct"] < 0 else "flat"
        rows.append({"sector": name, "ltp": p["ltp"], "change_pct": p["change_pct"], "from_open_pct": p["from_open_pct"], "range_pos": p["range_pos"],
                     "trend": trend, "vs_nifty_pct": _r(p["change_pct"] - nifty_change_pct, 3) if p["change_pct"] is not None and nifty_change_pct is not None else None})
    if not rows:
        return None, missing
    ranked = sorted([r for r in rows if r["change_pct"] is not None], key=lambda r: -r["change_pct"])
    ranks = {r["sector"]: i + 1 for i, r in enumerate(ranked)}
    for r in rows:
        r["rank"] = ranks.get(r["sector"])
        r["rank_change"] = (prev_ranks[r["sector"]] - r["rank"]) if prev_ranks and r["sector"] in prev_ranks and r["rank"] else None
    rot = sorted([r for r in rows if r.get("rank_change")], key=lambda r: -abs(r["rank_change"]))[:3]
    return {"rows": rows, "strongest": ranked[0]["sector"] if ranked else None, "weakest": ranked[-1]["sector"] if ranked else None,
            "rotation": [{"sector": r["sector"], "rank_change": r["rank_change"]} for r in rot], "ranks": ranks}, missing


# --- the futures' indicators on every timeframe ------------------------------------------------------------------------

IND: List[Tuple[str, dict, Tuple[str, ...], str]] = (
    [(f"ema{p}", {"period": p}, ("value",), "ema") for p in (5, 9, 13, 20, 21, 26, 50, 100, 200)]
    + [(f"sma{p}", {"period": p}, ("value",), "sma") for p in (20, 50, 100, 200)]
    + [("rsi14", {"period": 14}, ("value",), "rsi"), ("macd", {}, ("macd", "signal", "hist"), "macd"), ("roc10", {"period": 10}, ("value",), "roc"),
       ("mom10", {"period": 10}, ("value",), "momentum"), ("adx14", {"period": 14}, ("adx", "plus_di", "minus_di"), "adx"),
       ("supertrend", {}, ("value", "direction"), "supertrend"), ("psar", {}, ("value", "direction"), "psar"), ("atr14", {"period": 14}, ("value",), "atr"),
       ("natr14", {"period": 14}, ("value",), "natr"), ("bb", {}, ("upper", "middle", "lower", "percent_b", "bandwidth"), "bbands"),
       ("kc", {}, ("upper", "middle", "lower"), "keltner"), ("vwap", {}, ("vwap",), "vwap"), ("obv", {}, ("value", "signal"), "obv"),
       ("mfi14", {"period": 14}, ("value",), "mfi"), ("rvol20", {"period": 20}, ("value",), "rvol"), ("stoch", {}, ("k", "d"), "stoch"),
       ("willr14", {"period": 14}, ("value",), "willr"), ("cci20", {"period": 20}, ("value",), "cci"),
       ("pivot", {"kind": "classic"}, ("p", "r1", "r2", "r3", "s1", "s2", "s3"), "pivots"), ("swing", {}, ("high", "low"), "swing"),
       ("ichimoku", {}, ("tenkan", "kijun", "span_a", "span_b", "cloud_top", "cloud_bottom"), "ichimoku"),
       ("fib", {}, ("r382", "r500", "r618", "r786", "ext1272", "ext1618", "direction"), "fib"),
       ("vp", {"mode": "session"}, ("poc", "vah", "val", "hvn", "lvn"), "vp"), ("hv20", {"period": 20}, ("annualized", "today", "rank"), "hv"),
       ("chop14", {"period": 14}, ("value",), "chop"), ("regime", {}, ("regime", "bias", "volatility"), "regime_state"),
       ("liq", {}, ("since_ssl_sweep", "since_bsl_sweep", "eqh", "eql"), "liquidity")]
)
NO_VOLUME = {"vwap", "obv", "mfi14", "rvol20", "vp"}
TF_LIST = ("1m", "3m", "5m", "10m", "15m", "30m", "1h", "1d")


def indicators(rows: List[list], spot_daily: List[list], now: float) -> Tuple[Dict[str, dict], Dict[str, Any]]:
    """Every indicator's value at each timeframe's last finished bar: the futures' 1-minute bars (finished, in session)
    grouped to 3 / 5 / 10 / 15 / 30 / 60 minutes, and NIFTY spot's daily bars before today for the day (no volume).
    Returns ({tf: {name_output: value, "_at": bar start, "_bars": n}}, the frames by timeframe for the regime)."""
    from ..intelligence.snapshot import TFS, frames as tf_frames
    from ..trading.indicators import DAY_MINUTES, Frame

    base_rows = [r for r in rows if r[0] + 60 <= now + 0.5 and OPEN_MIN <= minute_of(r[0]) < CLOSE_MIN]
    out: Dict[str, dict] = {}
    fr: Dict[str, Any] = {}
    if base_rows:
        base = Frame(base_rows, 1, "NIFTY FUT")
        daily = [r for r in spot_daily if day_of(r[0]) < day_of(now)]
        charts = {"1d": Frame(daily, DAY_MINUTES, "NIFTY")} if daily else {}
        fr = tf_frames(base, [t for t in TF_LIST if t in TFS], charts)
    for tf, (g, i) in fr.items():
        if i < 0:
            continue
        vals: Dict[str, Any] = {"_at": int(g.t[i]), "_bars": i + 1}
        for name, params, outs, ind in IND:
            if tf == "1d" and name in NO_VOLUME:
                continue
            for o in outs:
                try:
                    arr = g.get(ind, params, o if len(outs) > 1 or o != "value" else None)
                    v = _num(arr[i]) if arr is not None and len(arr) > i else None
                except Exception:  # noqa: BLE001 - an indicator that cannot read these bars is unknown, never 0
                    v = None
                vals[f"{name}" if o == "value" else f"{name}_{o}"] = None if v is None else round(v, 4)
        c = g.close
        vals["close"] = round(float(c[i]), 2)
        vals["chikou_vs_26"] = round(float(c[i] - c[i - 26]), 2) if i >= 26 else None  # the lagging line: today's close against 26 bars back
        out[tf] = vals
    return out, fr


def intelligence(rows: List[list], now: float) -> Optional[dict]:
    """The 13 intelligence engines (app/intelligence) on the futures' finished 1-minute bars, compact: each engine's
    status, version and quality, the regime and structure by timeframe, each section and every feature's value."""
    from ..intelligence import snapshot as isnap
    from ..trading.indicators import Frame

    base_rows = [r for r in rows if r[0] + 60 <= now + 0.5 and OPEN_MIN <= minute_of(r[0]) < CLOSE_MIN]
    if len(base_rows) < 30:
        return None
    s = isnap.build(Frame(base_rows, 1, "NIFTY FUT"), "NIFTY FUT", tf="5m", now=now)
    if not s.get("available"):
        return {"available": False, "status": s.get("status"), "why": s.get("why")}
    feats = {f["feature"]: (None if f["value"] is None else round(float(f["value"]), 5)) for f in s.get("features") or [] if isinstance(f.get("value"), (int, float, type(None)))}
    keep = ("market_regime", "market_regime_by_timeframe", "market_structure", "smc", "fvg", "liquidity", "volume_profile", "price_action",
            "candlestick", "chart_pattern", "support_resistance", "supply_demand", "order_flow", "engine_status", "engine_version", "timestamp", "timeframe")
    out = {k: s.get(k) for k in keep}
    for k in ("smc", "fvg", "liquidity", "volume_profile", "price_action", "candlestick", "chart_pattern", "support_resistance", "supply_demand", "order_flow"):
        if isinstance(out.get(k), dict):
            out[k] = {kk: vv for kk, vv in out[k].items() if kk != "_meta"} | {"status": (out[k].get("_meta") or {}).get("status")}
    out["features"] = feats
    out["data_quality"] = {k: (s.get("data_quality") or {}).get(k) for k in ("candles", "volume", "volume_profile", "order_flow", "order_flow_exact", "history_short")}
    out["labels"] = {"order_flow": "approximate (from candle volume and close location), not exchange order flow",
                     "volume_profile": "approximate (from candle volume), not tick data"}
    out["available"] = True
    return out


# --- options ------------------------------------------------------------------------------------------------------------

SIDE_FIELDS = ("ltp", "bid", "ask", "bid_qty", "ask_qty", "volume", "oi", "chg_oi", "iv", "delta", "gamma", "theta", "vega")


def chain_doc(chain: dict, near: Optional[int] = None, keys: bool = False) -> Optional[dict]:
    """A chain as compact columns (strikes and, for CE and PE, each field's values in strike order). near: only this
    many strikes each side of the ATM. keys: each contract's Upstox instrument key too (the recorder's in-memory ring,
    to match a traded leg to its own contract). Greeks and IV are Upstox's own (provider values); rho is not given."""
    rows = list(chain.get("rows") or [])
    s = chain.get("summary") or {}
    if not rows:
        return None
    if near is not None and s.get("atm_strike") is not None:
        strikes = [r["strike"] for r in rows]
        i = min(range(len(strikes)), key=lambda j: abs(strikes[j] - s["atm_strike"]))
        rows = rows[max(0, i - near): i + near + 1]
    doc = {"strikes": [r["strike"] for r in rows]}
    for side in ("ce", "pe"):
        doc[side] = {f: [_r((r.get(side) or {}).get(f), 4) for r in rows] for f in SIDE_FIELDS}
    if keys:
        doc["keys"] = {side: [(r.get(side) or {}).get("key") for r in rows] for side in ("ce", "pe")}
    doc["source"] = "Upstox option chain (IV and Greeks as Upstox gives them; rho not given)"
    return doc


def iv_stats(atm_iv: Optional[float], hist: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    h = [float(x) for x in list(hist)[-252:] if _num(x)]
    if atm_iv is None or len(h) < 20:
        return None, None
    rank = None if max(h) <= min(h) else round(100.0 * (atm_iv - min(h)) / (max(h) - min(h)), 1)
    return rank, round(100.0 * sum(1 for x in h if x < atm_iv) / len(h), 1)


def options_part(chain: Optional[dict], chain_at: Optional[float], nxt: Optional[dict], iv_hist: Sequence[float], now: float,
                 fut: Optional[dict], fut_open_oi: Optional[float]) -> Optional[dict]:
    """The option chain's state: the summary (PCR, max pain, OI support / resistance, ATM IV, straddle, expected move),
    IV rank and percentile, the skew, the term structure, the highest call and put OI, and the futures' OI buildup."""
    out: Dict[str, Any] = {}
    if chain:
        s = chain.get("summary") or {}
        rows = chain.get("rows") or []
        atm = s.get("atm_strike")
        rank, pctile = iv_stats(_num(s.get("atm_iv")), iv_hist)
        skew = None
        if atm is not None and rows:
            ks = [r["strike"] for r in rows]
            i = ks.index(atm) if atm in ks else None
            if i is not None and i - 2 >= 0 and i + 2 < len(rows):
                p_iv, c_iv = _num((rows[i - 2].get("pe") or {}).get("iv")), _num((rows[i + 2].get("ce") or {}).get("iv"))
                skew = _r(p_iv - c_iv) if p_iv and c_iv else None
        # the highest OI among the strikes whose OI Upstox gave (a missing OI is unknown, never 0), and how many gave it
        ce_oi = [r for r in rows if _num((r.get("ce") or {}).get("oi")) is not None]
        pe_oi = [r for r in rows if _num((r.get("pe") or {}).get("oi")) is not None]
        hc = max(ce_oi, key=lambda r: _num(r["ce"]["oi"])) if ce_oi else None
        hp = max(pe_oi, key=lambda r: _num(r["pe"]["oi"])) if pe_oi else None
        exp = chain.get("expiry")
        dte_days = (date.fromisoformat(exp) - ist(now).date()).days if exp else None
        out.update({
            "expiry": exp, "read_s_ago": round(max(0.0, now - chain_at)) if chain_at else None,
            "oi_coverage": {"strikes": len(rows), "ce_with_oi": len(ce_oi), "pe_with_oi": len(pe_oi),
                            "note": "Upstox's own summary (PCR, totals, max pain) counts a missing OI as 0"}, "days_to_expiry": s.get("days_to_expiry"), "calendar_days_to_expiry": dte_days,
            "expiry_day": dte_days == 0 if dte_days is not None else None, "lot_size": chain.get("lot_size"),
            **{k: s.get(k) for k in ("spot", "atm_strike", "pcr_oi", "pcr_volume", "total_ce_oi", "total_pe_oi", "ce_chg_oi", "pe_chg_oi", "max_pain",
                                     "support", "resistance", "atm_iv", "expected_move", "expected_move_pct", "atm_straddle")},
            "max_pain_dist_pct": pct(s.get("spot"), s.get("max_pain")), "iv_rank": rank, "iv_percentile": pctile, "iv_days": len(list(iv_hist)),
            "skew_iv_pts": skew, "highest_call_oi": {"strike": hc["strike"], "oi": (hc.get("ce") or {}).get("oi")} if hc else None,
            "highest_put_oi": {"strike": hp["strike"], "oi": (hp.get("pe") or {}).get("oi")} if hp else None,
        })
    if nxt and chain:
        a, b = _num((chain.get("summary") or {}).get("atm_iv")), _num((nxt.get("summary") or {}).get("atm_iv"))
        out["next_expiry"] = nxt.get("expiry")
        out["next_atm_iv"] = b
        out["term_structure_iv_pts"] = _r(b - a) if a and b else None
    if fut and fut.get("oi") and fut_open_oi:
        d_oi = fut["oi"] - fut_open_oi
        chg = _num(fut.get("change"))
        out["fut_oi"] = fut["oi"]
        out["fut_oi_change"] = _r(d_oi, 0)
        out["fut_oi_change_pct"] = pct(fut["oi"], fut_open_oi)
        if chg is None:  # the price change unknown: the buildup is unknown, never guessed from a missing value
            out["fut_oi_buildup"] = None
        else:
            up = chg > 0
            out["fut_oi_buildup"] = ("long buildup" if up else "short buildup") if d_oi > 0 else ("short covering" if up else "long unwinding") if d_oi < 0 else "flat"
    return out or None


# --- regime, sentiment, global ------------------------------------------------------------------------------------------


def regime_labels(ind: Dict[str, dict], fut: Optional[dict], vix: Optional[dict], options: Optional[dict], event: Optional[str],
                  news_shock: Optional[str]) -> dict:
    """Several regime labels at once, each with its evidence (DEFINITIONS["regime_labels"])."""
    f5 = ind.get("5m") or {}
    labels: List[str] = []
    ev: Dict[str, Any] = {}
    adx, e20, e50, close, vwap = (f5.get(k) for k in ("adx14_adx", "ema20", "ema50", "close", "vwap_vwap"))
    direction = None
    if e20 is not None and e50 is not None:
        direction = "bullish" if e20 > e50 and (vwap is None or close is None or close >= vwap) else "bearish" if e20 < e50 and (vwap is None or close is None or close <= vwap) else "neutral"
    if adx is not None:
        ev["adx"] = adx
        if adx >= 25 and direction in ("bullish", "bearish"):
            labels.append(f"strong {direction} trend")
        elif adx >= 18 and direction in ("bullish", "bearish"):
            labels.append(f"weak {direction} trend")
        elif adx < 18:
            labels.append("sideways")
    if (f5.get("chop14") or 0) >= 61.8:
        labels.append("choppy")
        ev["chop"] = f5.get("chop14")
    vc = (vix or {}).get("change_pct")
    if vc is not None and vc >= 5:
        labels.append("high volatility")
    elif vc is not None and vc <= -5:
        labels.append("low volatility")
    elif f5.get("regime_volatility") in (1, -1):
        labels.append("high volatility" if f5["regime_volatility"] == 1 else "low volatility")
    ev["vix_change_pct"] = vc
    code = f5.get("regime_regime")
    if code == 5:
        labels.append("breakout")
    elif code == 6:
        labels.append("reversal")
    gap = (fut or {}).get("gap_pct")
    if gap is not None and gap >= GAP_PCT:
        labels.append("gap up")
    elif gap is not None and gap <= -GAP_PCT:
        labels.append("gap down")
    ev["gap_pct"] = gap
    if (options or {}).get("expiry_day"):
        labels.append("expiry market")
    if event or news_shock:
        labels.append("event-driven")
        ev["event"] = event
        ev["news_shock"] = news_shock
    s1, s2 = f5.get("liq_since_ssl_sweep"), f5.get("liq_since_bsl_sweep")
    if (s1 is not None and s1 <= 3) or (s2 is not None and s2 <= 3):
        labels.append("liquidity sweep")
    return {"labels": labels, "direction": direction, "trend_strength": adx, "primary": labels[0] if labels else None, "evidence": ev,
            "by_timeframe": {tf: (v.get("regime_regime"), v.get("regime_bias")) for tf, v in ind.items()}}


def sentiment_part(news: Optional[dict], ind: Dict[str, dict], options: Optional[dict], br: Optional[dict], glob: Optional[dict],
                   sec: Optional[dict]) -> dict:
    """News, technical, options, breadth, global and sector sentiment, and their overall mean (DEFINITIONS)."""
    f5 = ind.get("5m") or {}
    tech = None
    signs = []
    for a, b in (("close", "ema20"), ("ema20", "ema50")):
        if f5.get(a) is not None and f5.get(b) is not None:
            signs.append(1 if f5[a] > f5[b] else -1 if f5[a] < f5[b] else 0)
    for k, mid in (("macd_hist", 0.0), ("rsi14", 50.0)):
        if f5.get(k) is not None:
            signs.append(1 if f5[k] > mid else -1 if f5[k] < mid else 0)
    if f5.get("supertrend_direction") is not None:
        signs.append(1 if f5["supertrend_direction"] > 0 else -1)
    if signs:
        tech = round(sum(signs) / len(signs), 3)
    opt = clip((options["pcr_oi"] - 1.0) / 0.3) if options and options.get("pcr_oi") is not None else None
    brd = round(2 * br["pct_up"] - 1, 3) if br else None
    gl = None
    if glob:
        ch = [glob[n]["change_pct"] for n in GLOBAL_EQUITY if n in glob and glob[n].get("change_pct") is not None]
        gl = round(clip(sum(ch) / len(ch) / 1.0), 3) if ch else None
    sc = None
    if sec:
        ch = [r["change_pct"] for r in sec["rows"] if r.get("change_pct") is not None]
        sc = round(clip(sum(ch) / len(ch) / 1.0), 3) if ch else None
    nw = (news or {}).get("score")
    parts = {"news": nw, "technical": tech, "options": None if opt is None else round(opt, 3), "breadth": brd, "global": gl, "sector": sc}
    have = [v for v in parts.values() if v is not None]
    overall = round(sum(have) / len(have), 3) if have else None
    label = None if overall is None else "bullish" if overall >= 0.2 else "bearish" if overall <= -0.2 else "neutral"
    return {**parts, "overall": overall, "nifty_sentiment": label, "components": len(have), "confidence": "not calibrated",
            "news_detail": news}


def news_part(r: Optional[dict]) -> Optional[dict]:
    if not r:
        return None
    cnt = r.get("counts") or {}
    shock = r.get("shock") if isinstance(r.get("shock"), dict) else {}
    return {"label": r.get("label"), "score": _r(r.get("score"), 3), "news_1h": cnt.get("last_1h"), "news_24h": cnt.get("last_24h"),
            "labels_24h": cnt.get("labels_24h"), "shock": shock.get("direction") if shock.get("active") else None,
            "shock_why": shock.get("reason") if shock.get("active") else None, "model_ok": r.get("model_ok"), "scored_by": r.get("scored_by")}


def headlines(r: Optional[dict], now: float) -> List[dict]:
    """The news items behind the sentiment, as kept in news_sentiment_history (one each, by title)."""
    out = []
    for it in (r or {}).get("headlines") or []:
        t = str(it.get("title") or "").strip()
        if not t:
            continue
        out.append({"title": t[:400], "source": it.get("source") or it.get("publisher"), "published": it.get("published") or it.get("time"),
                    "received_at": now, "link": it.get("link") or it.get("url"), "label": it.get("label"), "score": it.get("score"),
                    "model": (r or {}).get("scored_by") or "FinBERT (ML server)", "relevance": None, "impact": None,
                    "category": None, "related": None})
    return out


def global_part(quotes: Dict[str, Any], now: float) -> Tuple[Optional[dict], List[str]]:
    """Global markets as last traded (Yahoo): price, change on its previous close, its own trade time and age."""
    out, missing = {}, []
    for name, sym in GLOBAL.items():
        q = quotes.get(sym)
        if q is None:
            missing.append(name)
            continue
        t = q.time.timestamp() if hasattr(q.time, "timestamp") else _num(q.time)
        if t is not None and t > now + 60:  # never a price from after the moment
            missing.append(name)
            continue
        out[name] = {"symbol": sym, "price": _r(q.price, 4), "prev_close": _r(q.previous_close, 4), "change_pct": pct(q.price, q.previous_close),
                     "trade_time": _r(t, 0), "age_min": round((now - t) / 60) if t else None, "market_open": bool(getattr(q, "market_open", False))}
    return (out or None), missing
