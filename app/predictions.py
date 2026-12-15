"""
Every prediction is kept and, once its date has passed, checked against the real close: the platform's own track
record (direction hit rate, error, how often the real close fell inside the range). This is how model decay shows up.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from sqlalchemy import select

from . import config, db
from .market.data import MarketData, MarketDataError


async def save(agent_id: Optional[str], p: dict) -> None:
    async with db.sessions()() as s:
        s.add(db.Prediction(agent_id=agent_id, **p))
        await s.commit()


def outcome(row: db.Prediction, actual: float, actual_date: date) -> dict:
    up = actual > row.last_close
    move = actual / row.last_close - 1
    if row.direction == "bullish":
        hit: Optional[bool] = up
    elif row.direction == "bearish":
        hit = not up
    else:
        hit = abs(move) < 0.005
    return {
        "actual_date": actual_date.isoformat(),
        "actual_move_pct": round(100 * move, 3),
        "error_pct": round(100 * abs(row.likely - actual) / actual, 3),
        "inside_range": bool(row.low <= actual <= row.high),
        "direction_hit": hit,
        "brier": round((row.prob_up - (1.0 if up else 0.0)) ** 2, 4),
    }


async def evaluate(market: MarketData, today: Optional[date] = None) -> dict:
    """Checks every prediction whose date has passed and that has a close for it."""
    today = today or datetime.now(ZoneInfo(config.MARKET_TIMEZONE)).date()
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.Prediction).where(db.Prediction.actual_close.is_(None), db.Prediction.target_date < today))).scalars().all()
        done = skipped = 0
        by_symbol: Dict[str, List[db.Prediction]] = {}
        for r in rows:
            by_symbol.setdefault(r.symbol, []).append(r)
        for sym, items in by_symbol.items():
            try:
                c = await market.candles(sym)
            except MarketDataError:
                skipped += len(items)
                continue
            for r in items:
                # The first finished session on or after the target day (a holiday moves it to the next session).
                idx = next((i for i, d in enumerate(c.dates) if d >= r.target_date), None)
                if idx is None:
                    skipped += 1
                    continue
                r.actual_close = float(c.close[idx])
                r.outcome = outcome(r, r.actual_close, c.dates[idx])
                r.evaluated_at = db.now()
                done += 1
        await s.commit()
    return {"evaluated": done, "waiting_for_data": skipped}


async def track_record(symbol: Optional[str], days: int) -> dict:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    async with db.sessions()() as s:
        q = select(db.Prediction).where(db.Prediction.made_at >= since)
        if symbol:
            q = q.where(db.Prediction.symbol == symbol)
        rows = (await s.execute(q)).scalars().all()
    checked = [r for r in rows if r.outcome]
    calls = [r for r in checked if r.direction in ("bullish", "bearish")]
    out: dict = {
        "symbol": symbol or "all",
        "days": days,
        "predictions": len(rows),
        "checked": len(checked),
        "waiting": len(rows) - len(checked),
    }
    if checked:
        out["mean_error_pct"] = round(sum(r.outcome["error_pct"] for r in checked) / len(checked), 3)
        out["inside_range_rate"] = round(sum(1 for r in checked if r.outcome["inside_range"]) / len(checked), 3)
        out["brier"] = round(sum(r.outcome["brier"] for r in checked) / len(checked), 4)
    if calls:
        out["direction_calls"] = len(calls)
        out["direction_hit_rate"] = round(sum(1 for r in calls if r.outcome["direction_hit"]) / len(calls), 3)
    by_conf: Dict[str, list] = {}
    for r in calls:
        by_conf.setdefault(r.confidence, []).append(r.outcome["direction_hit"])
    if by_conf:
        out["hit_rate_by_confidence"] = {k: {"calls": len(v), "hit_rate": round(sum(v) / len(v), 3)} for k, v in by_conf.items()}
    out["recent"] = [
        {
            "symbol": r.symbol, "made": r.made_at.isoformat() if r.made_at else None, "target_date": r.target_date.isoformat(),
            "direction": r.direction, "confidence": r.confidence, "likely": r.likely, "actual": r.actual_close,
            "hit": (r.outcome or {}).get("direction_hit"),
        }
        for r in sorted(rows, key=lambda r: r.made_at or datetime.min, reverse=True)[:10]
    ]
    if not checked:
        out["note"] = "No prediction has reached its date yet: the track record fills as days pass."
    return out
