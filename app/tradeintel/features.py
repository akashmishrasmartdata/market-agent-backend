"""
Point-in-time features and the market regime (the owner's review of 24 Dec 2026, sections 5 and 7).

Every value here is computed from what was known at its moment: finished 1-minute bars, daily bars before the day, the
live quotes and chain of that minute, and the recorder's own minute history of the day (earlier snapshots). Nothing
from later in the day, no trade outcome and no retrospective label enters these; the day's retrospective regime is
computed after the close (retro_day) and kept apart (it is never a feature).

A value that cannot be computed (too little history, a part not read) is None, never 0. The class thresholds below
are fixed research definitions (REGIME_RULES), not fitted or validated.
"""

from __future__ import annotations

import math
import statistics
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence

from .snapshot import CLOSE_MIN, IST, OPEN_MIN, _num, _r, day_of, ist, minute_of, pct

VERSION = 1
HIST_MIN = 40  # minutes of the day's history kept for the changes (30 minutes back and a margin)

REGIME_RULES = {
    "trend_direction": "EMA20 vs EMA50 of the futures' finished 5-minute bars, in % of the price: >= +0.05 bullish, <= -0.05 bearish, else "
                       "neutral; the price on the wrong side of VWAP makes it neutral",
    "trend_strength": "ADX(14), 5-minute bars: >= 25 strong, 18-25 moderate, < 18 weak",
    "volatility": "India VIX: < 11 very low, 11-13 low, 13-17 normal, 17-22 high, >= 22 extreme",
    "market_structure": "the last 60 finished 1-minute bars: a move from the open of >= 0.4% retraced by >= 60% from the day's extreme is a "
                        "reversal; else an efficiency ratio (net move / path) >= 0.35 is trending, below it ranging",
    "opening": "the futures' open against the previous close: >= +0.3% gap up, <= -0.3% gap down, else flat",
    "breadth": "the NIFTY 50's share of members up: >= 65% broad bullish, <= 35% broad bearish, else mixed",
    "concentration": "the share of NIFTY's points move explained by the members with a published weight (the 10 largest): >= 0.7 "
                     "heavyweight driven, else broad; None while NIFTY has moved under 5 points",
    "iv_level": "the ATM IV rank (needs 20+ days of IV history): >= 70 high IV, <= 30 low IV, else normal",
    "iv_change": "the ATM IV against the day's first recorded: >= +1.0 point IV expansion, <= -1.0 IV crush, else stable",
    "liquidity": "the ATM call and put's bid-ask spread in % of their mid: < 0.25% high, < 1% normal, else low",
    "sentiment": "the news sentiment score: >= 0.15 positive, <= -0.15 negative, else neutral",
    "session": "minutes after 09:15: < 60 opening, < 285 (14:00) midday, else closing",
    "expiry": "the nearest expiry's calendar days away: 0 expiry, 1 pre-expiry, else non-expiry",
    "event": "a calendar event today (Budget, RBI policy...) is an economic event; else an active news shock is news driven; else normal",
}

FEATURE_DEFS: Dict[str, Dict[str, str]] = {
    "ret_1m": {"category": "momentum", "unit": "%", "def": "NIFTY futures: the last finished 1-minute close against the close 1 bar earlier"},
    "ret_5m": {"category": "momentum", "unit": "%", "def": "the same, 5 bars earlier"},
    "ret_15m": {"category": "momentum", "unit": "%", "def": "the same, 15 bars earlier"},
    "ret_30m": {"category": "momentum", "unit": "%", "def": "the same, 30 bars earlier"},
    "dist_vwap_pct": {"category": "levels", "unit": "%", "def": "the futures' price against its session VWAP (Upstox's average price)"},
    "dist_ema20_5m_pct": {"category": "levels", "unit": "%", "def": "the futures' price against EMA20 of the finished 5-minute bars"},
    "dist_ema50_5m_pct": {"category": "levels", "unit": "%", "def": "the futures' price against EMA50 of the finished 5-minute bars"},
    "dist_pdh_pct": {"category": "levels", "unit": "%", "def": "NIFTY spot against the previous day's high"},
    "dist_pdl_pct": {"category": "levels", "unit": "%", "def": "NIFTY spot against the previous day's low"},
    "dist_day_high_pct": {"category": "levels", "unit": "%", "def": "the futures' price against the day's high so far"},
    "dist_day_low_pct": {"category": "levels", "unit": "%", "def": "the futures' price against the day's low so far"},
    "natr14_5m": {"category": "volatility", "unit": "%", "def": "ATR(14) of the finished 5-minute bars in % of the price"},
    "atr14_d_pctile": {"category": "volatility", "unit": "0-100", "def": "NIFTY's daily ATR(14) percentile among its values on the days before today "
                                                                         "that the server reads (200 calendar days, about 135 sessions; at most 252)"},
    "vix": {"category": "volatility", "unit": "points", "def": "India VIX"},
    "vix_pctile": {"category": "volatility", "unit": "0-100", "def": "India VIX against its daily closes before today (about 135 sessions; at most 252)"},
    "breadth_pct_up": {"category": "breadth", "unit": "share", "def": "the NIFTY 50's share of members up"},
    "breadth_chg_5m": {"category": "breadth", "unit": "share points", "def": "the share up against 5 minutes earlier (the recorder's snapshots)"},
    "breadth_chg_15m": {"category": "breadth", "unit": "share points", "def": "the same, 15 minutes earlier"},
    "heavyweight_align": {"category": "breadth", "unit": "share", "def": "the share of the published weight (10 largest members) moving with NIFTY's direction today"},
    "heavyweight_chg_pct": {"category": "breadth", "unit": "%", "def": "the weight-averaged change of the 10 members with a published weight"},
    "sector_align": {"category": "sectors", "unit": "share", "def": "the share of the sector indices moving with NIFTY's direction today"},
    "pcr": {"category": "options", "unit": "ratio", "def": "the nearest expiry's put-call OI ratio"},
    "pcr_chg_5m": {"category": "options", "unit": "ratio", "def": "the PCR against 5 minutes earlier"},
    "pcr_chg_15m": {"category": "options", "unit": "ratio", "def": "the PCR against 15 minutes earlier"},
    "oi_chg_5m_pct": {"category": "options", "unit": "%", "def": "the chain's total OI (calls + puts) against 5 minutes earlier"},
    "oi_chg_15m_pct": {"category": "options", "unit": "%", "def": "the same, 15 minutes earlier"},
    "atm_iv": {"category": "options", "unit": "IV points", "def": "the ATM IV (Upstox's)"},
    "iv_chg_5m": {"category": "options", "unit": "IV points", "def": "the ATM IV against 5 minutes earlier"},
    "iv_chg_15m": {"category": "options", "unit": "IV points", "def": "the same, 15 minutes earlier"},
    "iv_chg_open": {"category": "options", "unit": "IV points", "def": "the ATM IV against the day's first recorded"},
    "straddle_chg_5m_pct": {"category": "options", "unit": "%", "def": "the ATM straddle's premium against 5 minutes earlier"},
    "atm_spread_pct": {"category": "liquidity", "unit": "%", "def": "the ATM call and put's mean bid-ask spread in % of their mid"},
    "atm_spread_chg_5m": {"category": "liquidity", "unit": "% points", "def": "that spread against 5 minutes earlier"},
    "minutes_open": {"category": "time", "unit": "minutes", "def": "minutes since 09:15"},
    "minutes_to_expiry": {"category": "time", "unit": "minutes", "def": "minutes to the nearest expiry's close (15:30 IST on its day)"},
}
CATEGORIES = sorted({v["category"] for v in FEATURE_DEFS.values()})
# each dimension's classes, as regime() names them (the dataset's regime filter and the page's list)
REGIME_CLASSES = {
    "trend_direction": ["bullish", "neutral", "bearish"], "trend_strength": ["weak", "moderate", "strong"],
    "volatility": ["very low", "low", "normal", "high", "extreme"], "market_structure": ["trending", "ranging", "reversal"],
    "opening": ["gap up", "flat", "gap down"], "breadth": ["broad bullish", "mixed", "broad bearish"], "concentration": ["heavyweight driven", "broad"],
    "iv_level": ["low IV", "normal", "high IV"], "iv_change": ["IV crush", "stable", "IV expansion"], "liquidity": ["high", "normal", "low"],
    "sentiment": ["positive", "neutral", "negative"], "session": ["opening", "midday", "closing"], "expiry": ["expiry", "pre-expiry", "non-expiry"],
    "event": ["normal", "news driven", "economic event"],
}


def _ret(closes: Sequence[float], n: int) -> Optional[float]:
    if len(closes) <= n or not closes[-1 - n]:
        return None
    return round(100.0 * (closes[-1] / closes[-1 - n] - 1), 4)


def _pctile(x: Optional[float], hist: Sequence[float]) -> Optional[float]:
    h = [float(v) for v in hist if v is not None]
    if x is None or len(h) < 20:
        return None
    return round(100.0 * sum(1 for v in h if v < x) / len(h), 1)


def daily_atr(daily: Sequence[list], n: int = 14) -> List[float]:
    """ATR(n) of daily bars (simple mean of the true ranges), one value per bar from the n-th."""
    out: List[float] = []
    trs: List[float] = []
    for i, r in enumerate(daily):
        hi, lo = float(r[2]), float(r[3])
        tr = hi - lo if i == 0 else max(hi - lo, abs(hi - float(daily[i - 1][4])), abs(lo - float(daily[i - 1][4])))
        trs.append(tr)
        if len(trs) >= n:
            out.append(sum(trs[-n:]) / n)
    return out


def _back(hist: List[dict], now: float, minutes: int) -> Optional[dict]:
    """The history entry at about `minutes` before now (the latest at or before now - minutes + 30 s)."""
    target = now - minutes * 60 + 30
    best = None
    for h in hist:
        if h["at"] <= target:
            best = h
    if best is None or now - best["at"] > minutes * 60 + 150:
        return None
    return best


def _diff(a: Optional[float], b: Optional[float], n: int = 4) -> Optional[float]:
    return None if a is None or b is None else round(a - b, n)


def chain_atm(chain: Optional[dict]) -> Dict[str, Optional[float]]:
    """The ATM call and put's mid, spread (% of mid), the straddle and the chain's total OI."""
    out: Dict[str, Optional[float]] = {"straddle": None, "spread_pct": None, "oi": None}
    if not chain:
        return out
    s = chain.get("summary") or {}
    rows = chain.get("rows") or []
    atm = s.get("atm_strike")
    tot = [((r.get("ce") or {}).get("oi") or 0) + ((r.get("pe") or {}).get("oi") or 0) for r in rows]
    out["oi"] = float(sum(tot)) if rows and any(tot) else None
    row = next((r for r in rows if r.get("strike") == atm), None)
    if row is None:
        return out
    mids, spreads = [], []
    for side in ("ce", "pe"):
        q = row.get(side) or {}
        bid, ask = _num(q.get("bid")), _num(q.get("ask"))
        if bid and ask and ask >= bid:
            mid = (bid + ask) / 2
            mids.append(mid)
            spreads.append(100.0 * (ask - bid) / mid)
    if len(mids) == 2:
        out["straddle"] = round(sum(mids), 2)
    if spreads:
        out["spread_pct"] = round(sum(spreads) / len(spreads), 4)
    return out


def history_entry(core: dict, chain: Optional[dict]) -> dict:
    """What a minute keeps for the later minutes' changes."""
    n = core.get("nifty") or {}
    op = core.get("options") or {}
    atm = chain_atm(chain)
    return {"at": core["at"], "fut": ((n.get("future") or {}).get("ltp")), "pct_up": (core.get("breadth") or {}).get("pct_up"), "pcr": op.get("pcr_oi"),
            "atm_iv": _num(op.get("atm_iv")), "oi": atm["oi"], "straddle": atm["straddle"], "spread_pct": atm["spread_pct"],
            "vix": ((n.get("vix") or {}).get("ltp"))}


def market_features(core: dict, rows: Sequence[list], ind: Dict[str, dict], cons: Sequence[dict], hist: List[dict], chain: Optional[dict],
                    spot_daily: Sequence[list], vix_daily: Sequence[list], now: float) -> Dict[str, Any]:
    """The features of this minute (FEATURE_DEFS), from what was known at `now` only."""
    n = core.get("nifty") or {}
    fut, spot, vix = n.get("future") or {}, n.get("spot") or {}, n.get("vix") or {}
    op = core.get("options") or {}
    d = day_of(now)
    closes = [float(r[4]) for r in rows if day_of(r[0]) == d and OPEN_MIN <= minute_of(r[0]) < CLOSE_MIN and r[0] + 60 <= now + 0.5]
    f5 = ind.get("5m") or {}
    ltp = _num(fut.get("ltp"))
    sl = n.get("spot_levels") or {}
    out: Dict[str, Any] = {k: None for k in FEATURE_DEFS}
    out.update({"ret_1m": _ret(closes, 1), "ret_5m": _ret(closes, 5), "ret_15m": _ret(closes, 15), "ret_30m": _ret(closes, 30),
                "dist_vwap_pct": fut.get("vs_vwap_pct"), "dist_ema20_5m_pct": pct(ltp, f5.get("ema20")), "dist_ema50_5m_pct": pct(ltp, f5.get("ema50")),
                "dist_pdh_pct": pct(spot.get("ltp"), sl.get("pdh")), "dist_pdl_pct": pct(spot.get("ltp"), sl.get("pdl")),
                "dist_day_high_pct": pct(ltp, fut.get("high")), "dist_day_low_pct": pct(ltp, fut.get("low")),
                "natr14_5m": f5.get("natr14"), "vix": vix.get("ltp"), "breadth_pct_up": (core.get("breadth") or {}).get("pct_up"),
                "pcr": op.get("pcr_oi"), "atm_iv": _num(op.get("atm_iv")), "minutes_open": minute_of(now) - OPEN_MIN})
    before = [r for r in spot_daily if day_of(r[0]) < d]
    atrs = daily_atr(before[-280:])
    if len(atrs) >= 21:
        out["atr14_d_pctile"] = _pctile(atrs[-1], atrs[-253:-1])
    vh = [float(r[4]) for r in vix_daily if day_of(r[0]) < d][-252:]
    out["vix_pctile"] = _pctile(_num(vix.get("ltp")), vh)
    # alignment with NIFTY's direction today
    nchg = _num(spot.get("change_pct")) if spot else None
    if nchg is None:
        nchg = _num(fut.get("change_pct"))
    sign = 0 if nchg is None or abs(nchg) < 1e-9 else (1 if nchg > 0 else -1)
    w = [(r["weight_pct"], r["change_pct"]) for r in cons if r.get("weight_pct") is not None and r.get("change_pct") is not None]
    if w:
        tw = sum(x for x, _ in w)
        out["heavyweight_chg_pct"] = round(sum(x * c for x, c in w) / tw, 4) if tw else None
        if sign and tw:
            out["heavyweight_align"] = round(sum(x for x, c in w if c * sign > 0) / tw, 3)
    sec = list(((core.get("sectors") or {}).get("change_pct") or {}).values())
    sec = [x for x in sec if x is not None]
    if sec and sign:
        out["sector_align"] = round(sum(1 for x in sec if x * sign > 0) / len(sec), 3)
    # changes against the day's earlier minutes
    cur = history_entry(core, chain)
    for m in (5, 15):
        b = _back(hist, now, m)
        if b is None:
            continue
        out[f"breadth_chg_{m}m"] = _diff(cur["pct_up"], b.get("pct_up"), 3)
        out[f"pcr_chg_{m}m"] = _diff(cur["pcr"], b.get("pcr"), 4)
        out[f"oi_chg_{m}m_pct"] = pct(cur["oi"], b.get("oi"))
        out[f"iv_chg_{m}m"] = _diff(cur["atm_iv"], b.get("atm_iv"), 3)
        if m == 5:
            out["straddle_chg_5m_pct"] = pct(cur["straddle"], b.get("straddle"))
            out["atm_spread_chg_5m"] = _diff(cur["spread_pct"], b.get("spread_pct"), 4)
    first = next((h for h in hist if h.get("atm_iv") is not None), None)
    if first is not None and first["at"] < now:
        out["iv_chg_open"] = _diff(cur["atm_iv"], first["atm_iv"], 3)
    out["atm_spread_pct"] = cur["spread_pct"]
    exp = op.get("expiry")
    if exp:
        try:
            close = datetime.combine(date.fromisoformat(exp), datetime.min.time(), tzinfo=IST).timestamp() + CLOSE_MIN * 60
            out["minutes_to_expiry"] = max(0, int((close - now) // 60))
        except ValueError:
            pass
    return out


def _cls(x: Optional[float], edges: Sequence[tuple], top: str) -> Optional[str]:
    if x is None:
        return None
    for edge, label in edges:
        if x < edge:
            return label
    return top


def regime(core: dict, feats: Dict[str, Any], rows: Sequence[list], ind: Dict[str, dict], now: float, event: Optional[str]) -> Dict[str, dict]:
    """The market at this minute along each dimension of REGIME_RULES: its number and its class."""
    n = core.get("nifty") or {}
    fut = n.get("future") or {}
    op = core.get("options") or {}
    f5 = ind.get("5m") or {}
    e20, e50, adx, close, vwap = (_num(f5.get(k)) for k in ("ema20", "ema50", "adx14_adx", "close", "vwap_vwap"))
    out: Dict[str, dict] = {}
    spread = round(100.0 * (e20 - e50) / close, 4) if e20 is not None and e50 is not None and close else None
    td = None
    if spread is not None:
        td = "bullish" if spread >= 0.05 else "bearish" if spread <= -0.05 else "neutral"
        if vwap is not None and close is not None and ((td == "bullish" and close < vwap) or (td == "bearish" and close > vwap)):
            td = "neutral"
    out["trend_direction"] = {"value": spread, "class": td}
    out["trend_strength"] = {"value": adx, "class": _cls(adx, ((18, "weak"), (25, "moderate")), "strong")}
    vix = _num((n.get("vix") or {}).get("ltp"))
    out["volatility"] = {"value": vix, "class": _cls(vix, ((11, "very low"), (13, "low"), (17, "normal"), (22, "high")), "extreme"),
                         "vix_pctile": feats.get("vix_pctile")}
    out["market_structure"] = structure(rows, now)
    gap = _num(fut.get("gap_pct"))
    out["opening"] = {"value": gap, "class": _cls(gap, ((-0.3 + 1e-9, "gap down"), (0.3, "flat")), "gap up")}
    pu = _num((core.get("breadth") or {}).get("pct_up"))
    out["breadth"] = {"value": pu, "class": _cls(pu, ((0.35 + 1e-9, "broad bearish"), (0.65, "mixed")), "broad bullish")}
    conc = _num((core.get("breadth") or {}).get("concentration"))
    out["concentration"] = {"value": conc, "class": None if conc is None else ("heavyweight driven" if conc >= 0.7 else "broad")}
    rank = _num(op.get("iv_rank"))
    out["iv_level"] = {"value": rank, "class": _cls(rank, ((30 + 1e-9, "low IV"), (70, "normal")), "high IV")}
    ivo = feats.get("iv_chg_open")
    out["iv_change"] = {"value": ivo, "class": _cls(ivo, ((-1.0 + 1e-9, "IV crush"), (1.0, "stable")), "IV expansion")}
    sp = feats.get("atm_spread_pct")
    out["liquidity"] = {"value": sp, "class": None if sp is None else ("high" if sp < 0.25 else "normal" if sp < 1.0 else "low")}
    sc = _num((core.get("news") or {}).get("score"))
    out["sentiment"] = {"value": sc, "class": _cls(sc, ((-0.15 + 1e-9, "negative"), (0.15, "neutral")), "positive")}
    mo = minute_of(now) - OPEN_MIN
    out["session"] = {"value": mo, "class": "opening" if mo < 60 else "midday" if mo < 285 else "closing"}
    cd = op.get("calendar_days_to_expiry")
    out["expiry"] = {"value": cd, "class": None if cd is None else ("expiry" if cd == 0 else "pre-expiry" if cd == 1 else "non-expiry")}
    news = core.get("news") or {}
    active = bool(news.get("shock"))  # the news part keeps a shock's direction only while it is active
    out["event"] = {"value": event or (news.get("shock_why") if active else None), "class": "economic event" if event else "news driven" if active else "normal"}
    return out


def structure(rows: Sequence[list], now: float, window: int = 60) -> dict:
    """MARKET_STRUCTURE from the finished 1-minute bars of the day so far."""
    d = day_of(now)
    bars = [r for r in rows if day_of(r[0]) == d and OPEN_MIN <= minute_of(r[0]) < CLOSE_MIN and r[0] + 60 <= now + 0.5]
    if len(bars) < 15:
        return {"value": None, "class": None, "why": "under 15 finished bars today"}
    closes = [float(r[4]) for r in bars]
    last = closes[-window:]
    path = sum(abs(b - a) for a, b in zip(last, last[1:]))
    er = round(abs(last[-1] - last[0]) / path, 3) if path else 0.0
    op = float(bars[0][1])
    hi, lo = max(float(r[2]) for r in bars), min(float(r[3]) for r in bars)
    up, dn = hi - op, op - lo
    ext_move, retr = (up, (hi - closes[-1]) / up if up else 0.0) if up >= dn else (dn, (closes[-1] - lo) / dn if dn else 0.0)
    if op and ext_move / op >= 0.004 and retr >= 0.6:
        cls = "reversal"
    else:
        cls = "trending" if er >= 0.35 else "ranging"
    return {"value": er, "class": cls, "retrace": round(retr, 3), "move_pct": round(100.0 * ext_move / op, 3) if op else None}


def retro_day(rows: Sequence[list], day: str, breadth_close: Optional[float] = None) -> Optional[dict]:
    """The day as it turned out (after the close: RETROSPECTIVE, never a feature): open to close, the range, the
    structure of the whole day and the realized volatility."""
    bars = [r for r in rows if day_of(r[0]) == day and OPEN_MIN <= minute_of(r[0]) < CLOSE_MIN]
    if len(bars) < 30:
        return None
    op, cl = float(bars[0][1]), float(bars[-1][4])
    hi, lo = max(float(r[2]) for r in bars), min(float(r[3]) for r in bars)
    chg = round(100.0 * (cl / op - 1), 3)
    closes = [float(r[4]) for r in bars]
    path = sum(abs(b - a) for a, b in zip(closes, closes[1:]))
    er = round(abs(closes[-1] - closes[0]) / path, 3) if path else 0.0
    lr = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a and b]
    rv = round(statistics.pstdev(lr) * math.sqrt(375 * 252) * 100, 2) if len(lr) > 10 else None
    st = structure(bars, bars[-1][0] + 61, window=len(bars))
    return {"retrospective": True, "note": "the whole day as it turned out: known only after the close, never a feature", "open_to_close_pct": chg,
            "direction": "bullish" if chg >= 0.3 else "bearish" if chg <= -0.3 else "neutral", "range_pct": round(100.0 * (hi - lo) / op, 3),
            "efficiency": er, "structure": st["class"], "realized_vol_pct": rv, "breadth_close": breadth_close}


def contract_features(chains: List[dict], legs: Sequence[dict], at: float, expiry: Optional[str] = None) -> List[dict]:
    """Each leg's own contract before the entry, from the near-the-money chains recorded at or before `at`: its premium
    5 and 15 minutes earlier and its bid-ask spread then and at the entry's minute (point in time). With `expiry` (the
    trade's) a chain of another expiry is never used, and a leg with an instrument key is matched by that key (the same
    strike and type of another expiry is another contract); a chain without its expiry is then not used at all."""
    def look(c: dict, leg: dict, strike, side: str) -> Optional[dict]:
        if expiry is not None and c.get("expiry") != expiry:
            return None
        ks = c.get("strikes") or []
        keys = (c.get("keys") or {}).get(side) or []
        k = leg.get("key")
        if k and keys:
            if k not in keys:
                return None
            i = keys.index(k)
        elif strike in ks:
            i = ks.index(strike)
        else:
            return None
        s = c.get(side) or {}
        g = lambda f: (s.get(f) or [None] * len(ks))[i]  # noqa: E731
        bid, ask, ltp = _num(g("bid")), _num(g("ask")), _num(g("ltp"))
        mid = (bid + ask) / 2 if bid and ask and ask >= bid else None
        return {"ltp": ltp, "mid": _r(mid), "spread_pct": round(100.0 * (ask - bid) / mid, 4) if mid else None}

    known = sorted((c for c in chains if c.get("at") is not None and c["at"] <= at), key=lambda c: c["at"])
    out = []
    for l in legs:
        strike, side = l.get("strike"), str(l.get("type") or "").lower()
        row: Dict[str, Any] = {"symbol": l.get("symbol"), "strike": strike, "type": side.upper() or None, "expiry": expiry, "key": l.get("key")}
        mine = [c for c in known if expiry is None or c.get("expiry") == expiry]
        now_c = next((c for c in reversed(mine) if at - c["at"] <= 120), None)
        cur = look(now_c, l, strike, side) if now_c else None
        row["chain_at"] = now_c["at"] if now_c else None
        row["matched_by"] = None if cur is None else ("instrument key" if l.get("key") and (now_c.get("keys") or {}).get(side) else "expiry, strike and type" if expiry else "strike and type")
        if cur is None:
            row["missing_reason"] = ("no chain of this expiry was recorded before the entry (the recorder keeps the nearest expiry's chain every minute)"
                                     if not mine else "this contract is not in the recorded near-the-money chain")
        for m in (5, 15):
            b = next((c for c in reversed(mine) if c["at"] <= at - m * 60 + 30), None)
            prev = look(b, l, strike, side) if b is not None and at - b["at"] <= m * 60 + 150 else None
            p0, p1 = (cur or {}).get("mid") or (cur or {}).get("ltp"), (prev or {}).get("mid") or (prev or {}).get("ltp")
            row[f"premium_chg_{m}m_pct"] = pct(p0, p1)
            if m == 5:
                row["spread_pct"] = (cur or {}).get("spread_pct")
                row["spread_chg_5m"] = _diff((cur or {}).get("spread_pct"), (prev or {}).get("spread_pct"), 4)
        out.append(row)
    return out


def iso(ts: float) -> str:
    return ist(ts).isoformat()
