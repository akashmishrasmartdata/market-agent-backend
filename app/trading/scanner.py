"""
Stage one of the two-stage scan: every member of the universe scored each minute from one batch of live quotes (no
bars, no models), so all 500 stocks are watched at almost no cost. The best few go to stage two (strategies on bars,
then the models) in engine.py.

The score (0–100) is for ranking only: it says where something is moving with volume, not how likely a trade is to
win. Its parts: the day's move in daily ATRs (30), volume against what is normal by this time of day (30), the move
holding on the VWAP's side near the day's extreme (15), liquidity (10), a tight spread (10), the market agreeing (5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

# Share of a day's volume usually traded by N minutes after the open (NSE's U-shaped intraday volume, roughly).
VOLUME_CURVE = [(0, 0.0), (15, 0.12), (30, 0.18), (60, 0.27), (120, 0.40), (180, 0.50), (240, 0.60), (300, 0.72), (345, 0.85), (375, 1.0)]


def volume_fraction(minutes: float) -> float:
    m = max(1.0, min(375.0, minutes))
    for (a, fa), (b, fb) in zip(VOLUME_CURVE[:-1], VOLUME_CURVE[1:]):
        if a <= m <= b:
            return fa + (fb - fa) * (m - a) / (b - a)
    return 1.0


@dataclass
class Quote:
    """One instrument's live quote, normalised from Upstox's full quote (or built from bars in a replay)."""

    key: str
    ltp: float
    prev_close: float
    open: float
    high: float
    low: float
    volume: float
    vwap: Optional[float]
    bid: Optional[float]
    ask: Optional[float]
    bids: List[tuple]  # [(price, quantity)] best first
    asks: List[tuple]
    time: float  # last trade, epoch seconds
    lower_circuit: Optional[float] = None
    upper_circuit: Optional[float] = None
    oi: Optional[float] = None
    received: Optional[float] = None  # when the bid and ask were read (epoch seconds; the feed's message or the REST answer)

    @property
    def spread_bps(self) -> Optional[float]:
        if self.bid and self.ask and self.ask >= self.bid > 0:
            return (self.ask - self.bid) / ((self.ask + self.bid) / 2) * 10000
        return None

    @property
    def change_pct(self) -> float:
        return (self.ltp / self.prev_close - 1) * 100 if self.prev_close else 0.0


def quote_from_upstox(key: str, e: dict) -> Optional[Quote]:
    try:
        ltp = float(e["last_price"])
    except (KeyError, TypeError, ValueError):
        return None
    if ltp <= 0:
        return None
    ohlc = e.get("ohlc") or {}
    prev = e.get("cp") or (ltp - float(e.get("net_change") or 0))
    depth = e.get("depth") or {}
    bids = [(float(x["price"]), float(x["quantity"])) for x in depth.get("buy") or [] if x.get("price") and x.get("quantity")]
    asks = [(float(x["price"]), float(x["quantity"])) for x in depth.get("sell") or [] if x.get("price") and x.get("quantity")]
    try:
        t = int(e.get("last_trade_time") or 0) / 1000
    except (TypeError, ValueError):
        t = 0.0
    return Quote(
        key=key, ltp=ltp, prev_close=float(prev), open=float(ohlc.get("open") or ltp), high=float(ohlc.get("high") or ltp),
        low=float(ohlc.get("low") or ltp), volume=float(e.get("volume") or 0), vwap=float(e["average_price"]) if e.get("average_price") else None,
        bid=bids[0][0] if bids else None, ask=asks[0][0] if asks else None, bids=bids, asks=asks, time=t,
        lower_circuit=float(e["lower_circuit_limit"]) if e.get("lower_circuit_limit") else None,
        upper_circuit=float(e["upper_circuit_limit"]) if e.get("upper_circuit_limit") else None,
        oi=float(e["oi"]) if e.get("oi") else None,
    )


def quote_from_tick(key: str, t: dict, prev: Optional[Quote] = None) -> Optional[Quote]:
    """A full-mode message of Upstox's WebSocket feed (app/market/feed.py) -> Quote: the last trade, the 5-level order
    book, the day's open / high / low, volume and average price. prev: the instrument's last REST quote, for what the
    feed does not carry (circuit limits) or a message left out."""
    try:
        ltp = float(t.get("ltp") or 0)
    except (TypeError, ValueError):
        return None
    if ltp <= 0 or not t.get("full"):
        return None
    day = t.get("day") or {}

    def pick(v, old, default):
        return float(v) if v else (old if old is not None else default)

    bids = [(float(p_), float(q_)) for p_, q_ in t.get("bids") or [] if p_ and q_]
    asks = [(float(p_), float(q_)) for p_, q_ in t.get("asks") or [] if p_ and q_]
    return Quote(
        key=key, ltp=ltp, prev_close=pick(t.get("cp"), prev.prev_close if prev else None, ltp),
        open=pick(day.get("open"), prev.open if prev else None, ltp),
        high=max(pick(day.get("high"), prev.high if prev else None, ltp), ltp), low=min(pick(day.get("low"), prev.low if prev else None, ltp), ltp),
        volume=pick(t.get("vtt"), prev.volume if prev else None, 0.0), vwap=pick(t.get("atp"), prev.vwap if prev else None, None),
        bid=bids[0][0] if bids else None, ask=asks[0][0] if asks else None, bids=bids, asks=asks, time=float(t.get("ltt") or 0) / 1000,
        lower_circuit=prev.lower_circuit if prev else None, upper_circuit=prev.upper_circuit if prev else None,
        oi=pick(t.get("oi"), prev.oi if prev else None, None),
    )


def score(member, q: Optional[Quote], stats: dict, minutes_open: float, now_ts: float, cfg, nifty_change: Optional[float]) -> dict:
    """One member's row: its numbers, a direction bias, the score and, when filtered out, why."""
    row = {"symbol": member.symbol, "name": member.name, "industry": member.industry, "key": member.key, "score": 0, "bias": None, "reject": None}
    if q is None:
        row["reject"] = "no live quote"
        return row
    st = stats or {}
    rng = q.high - q.low
    vw = q.vwap or q.ltp
    adv = st.get("adv")
    rvol = q.volume / (adv * volume_fraction(minutes_open)) if adv else None
    atr_pct = st.get("atr_pct")
    move_atr = abs(q.change_pct) / atr_pct if atr_pct else None
    row.update({
        "ltp": q.ltp, "change_pct": round(q.change_pct, 3), "vwap_dist_pct": round((q.ltp / vw - 1) * 100, 3) if vw else None,
        "range_position": round((q.ltp - q.low) / rng, 3) if rng > 0 else 0.5, "rvol_day": None if rvol is None else round(rvol, 2),
        "move_atr": None if move_atr is None else round(move_atr, 2), "spread_bps": None if q.spread_bps is None else round(q.spread_bps, 1),
        "turnover_cr": st.get("turnover_cr"), "age_s": round(now_ts - q.time) if q.time else None, "volume": q.volume,
    })
    # Filters: what cannot be traded well, whatever its score.
    if q.ltp < cfg.min_price:
        row["reject"] = f"price under ₹{cfg.min_price:g}"
    elif st.get("turnover_cr") is not None and st["turnover_cr"] < cfg.min_turnover_cr:
        row["reject"] = f"average turnover ₹{st['turnover_cr']:g} Cr a day, under ₹{cfg.min_turnover_cr:g} Cr"
    elif q.spread_bps is not None and q.spread_bps > cfg.max_spread_bps:
        row["reject"] = f"spread {q.spread_bps:.0f} bps, over {cfg.max_spread_bps:g}"
    elif (q.upper_circuit and q.ltp >= q.upper_circuit * 0.99) or (q.lower_circuit and q.ltp <= q.lower_circuit * 1.01):
        row["reject"] = "within 1% of its circuit limit"
    elif q.time and now_ts - q.time > 300:
        row["reject"] = f"no trade for {int((now_ts - q.time) // 60)} minutes"
    up = q.change_pct > 0 and q.ltp >= vw and row["range_position"] >= 0.6
    down = q.change_pct < 0 and q.ltp <= vw and row["range_position"] <= 0.4
    row["bias"] = "long" if up else "short" if down else None
    pts = {
        "move": min((move_atr or 0) / 2, 1) * 30,
        "volume": min(max((rvol or 0) - 1, 0) / 2, 1) * 30,
        "trend": 15 if (up or down) else 0,
        "liquidity": min((st.get("turnover_cr") or 0) / 100, 1) * 10,
        "spread": max(0.0, 1 - (q.spread_bps if q.spread_bps is not None else cfg.max_spread_bps) / cfg.max_spread_bps) * 10,
        "market": 5 if nifty_change is not None and ((up and nifty_change > 0) or (down and nifty_change < 0)) else 0,
    }
    row["score"] = int(round(sum(pts.values())))
    row["parts"] = {k: round(v, 1) for k, v in pts.items()}
    return row


def scan(members, quotes: Dict[str, Quote], stats: Dict[str, dict], minutes_open: float, now_ts: float, cfg, nifty_change: Optional[float]) -> dict:
    rows = [score(m, quotes.get(m.key), stats.get(m.key, {}), minutes_open, now_ts, cfg, nifty_change) for m in members]
    rows.sort(key=lambda r: (r["reject"] is None, r["score"]), reverse=True)
    priced = [r for r in rows if r.get("change_pct") is not None]
    breadth = sum(1 for r in priced if r["change_pct"] > 0) / len(priced) if priced else None
    sectors: Dict[str, List[float]] = {}
    for r in priced:
        sectors.setdefault(r["industry"], []).append(r["change_pct"])
    sector_change = {k: round(sum(v) / len(v), 3) for k, v in sectors.items()}
    for r in rows:
        r["sector_change_pct"] = sector_change.get(r["industry"])
    ok = [r for r in rows if r["reject"] is None and r["bias"] is not None]
    # The best `shortlist`, then (dynamic) any further member scoring strong_score or more, up to `shortlist_max`.
    most, strong = max(cfg.shortlist, getattr(cfg, "shortlist_max", cfg.shortlist)), getattr(cfg, "strong_score", 101)
    shortlist = ok[: cfg.shortlist] + [r for r in ok[cfg.shortlist : most] if r["score"] >= strong]
    return {
        "rows": rows, "shortlist": [r["symbol"] for r in shortlist], "breadth": None if breadth is None else round(breadth, 3),
        "sectors": dict(sorted(sector_change.items(), key=lambda kv: -kv[1])), "priced": len(priced), "members": len(members),
        "rejected": sum(1 for r in rows if r["reject"]),
    }
