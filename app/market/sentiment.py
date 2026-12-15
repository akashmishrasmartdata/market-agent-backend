"""
News sentiment for a stock or index (or the Indian market as a whole): the last week's headlines (Google News RSS,
app/market/news.py) scored by FinBERT on the ML server, rules in code.

  score     the headlines' FinBERT scores (-1..1), weighted by age (half-life 24 hours); label positive above +0.15,
            negative below -0.15, neutral between; "no_news" without headlines, "unknown" when the model is down
  counts    headlines in the last hour, 24 hours and 7 days (and the 24 hours' labels)
  shock     in the last 60 minutes, either
              a burst: at least 4 headlines and at least 3x the normal hourly rate (measured over the earlier part of
                       the week, or the span the feed covers when it is capped), or
              a cluster: at least 2 scored headlines averaging -0.5 or below (negative) / +0.5 or above (positive)
            with the reason in plain words.

Cached 10 minutes per instrument (2 minutes while the model is down); a headline's score is kept, so only new ones go
to the model. The ML server down never fails the answer: the headlines come back unscored with sentiment "unknown".
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from . import symbols
from .events import canonical, symbol_key

logger = logging.getLogger("market.sentiment")

CACHE_SECONDS = 600
DOWN_CACHE_SECONDS = 120
DAYS = 7
LIMIT = 80
HALF_LIFE_HOURS = 24.0
SHOCK_MINUTES = 60
BURST_MIN = 4
BURST_TIMES = 3.0
CLUSTER_MIN = 2
CLUSTER_LEVEL = 0.5
LABEL_LEVEL = 0.15
MARKET_QUERY = "Sensex OR Nifty stock market"
MODEL_NAME = "FinBERT (ML server; non-commercial licence)"


def _when(text: Optional[str]) -> Optional[datetime]:
    if not text:
        return None
    try:
        t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def label_of(score: Optional[float]) -> str:
    if score is None:
        return "unknown"
    return "positive" if score > LABEL_LEVEL else "negative" if score < -LABEL_LEVEL else "neutral"


def _rate_text(r: float) -> str:
    if r < 0.05:
        return "almost none an hour"
    return f"about {r:.1f} an hour" if r < 10 else f"about {r:.0f} an hour"


def analyse(items: List[dict], now: datetime, capped: bool, model_ok: bool) -> dict:
    """Headlines (each with published ISO, and label/score when scored) -> score, label, counts and shock (pure)."""
    rows = []
    for it in items:
        t = _when(it.get("published"))
        age_h = (now - t).total_seconds() / 3600 if t else None
        rows.append((it, t, age_h))
    timed = [(it, t, a) for it, t, a in rows if t is not None and a is not None and a >= -0.25]
    last_1h = [r for r in timed if r[2] <= SHOCK_MINUTES / 60]
    last_24h = [r for r in timed if r[2] <= 24]
    week = [r for r in timed if r[2] <= DAYS * 24]

    # The weighted score.
    num = den = 0.0
    for it, t, a in rows:
        s = it.get("score")
        if s is None:
            continue
        w = 0.5 ** (max(0.0, a) / HALF_LIFE_HOURS) if a is not None else 0.25
        num += w * float(s)
        den += w
    score = round(num / den, 4) if den > 0 else None
    label = label_of(score) if score is not None else ("no_news" if not items else "unknown")

    # The normal rate: headlines before the last hour, over the span they cover.
    prior = [r for r in week if r[2] > SHOCK_MINUTES / 60]
    full_span = DAYS * 24 - SHOCK_MINUTES / 60
    if capped and prior:
        span = min(full_span, max(6.0, max(r[2] for r in prior) - SHOCK_MINUTES / 60))
    else:
        span = full_span
    normal = len(prior) / span if span > 0 else 0.0

    n1 = len(last_1h)
    burst = n1 >= BURST_MIN and n1 >= BURST_TIMES * max(normal, 0.5)
    scored_1h = [float(r[0]["score"]) for r in last_1h if r[0].get("score") is not None]
    avg_1h = round(sum(scored_1h) / len(scored_1h), 4) if scored_1h else None
    neg = len(scored_1h) >= CLUSTER_MIN and avg_1h is not None and avg_1h <= -CLUSTER_LEVEL
    pos = len(scored_1h) >= CLUSTER_MIN and avg_1h is not None and avg_1h >= CLUSTER_LEVEL
    reasons = []
    if burst:
        reasons.append(f"{n1} headlines in the last hour against {_rate_text(normal)} normally")
    if neg or pos:
        reasons.append(f"{len(scored_1h)} {'strongly negative' if neg else 'strongly positive'} headlines in the last hour (average {avg_1h:+.2f})")
    direction = "negative" if neg else "positive" if pos else ("unknown" if not model_ok or avg_1h is None else label_of(avg_1h))
    shock = {
        "active": bool(reasons), "burst": burst, "cluster": "negative" if neg else "positive" if pos else None, "direction": direction,
        "window_minutes": SHOCK_MINUTES, "headlines_1h": n1, "normal_per_hour": round(normal, 3), "average_1h": avg_1h,
        "since": min(r[1] for r in last_1h).isoformat() if last_1h else None,
    }
    if reasons:
        shock["reason"] = "Unusual news: " + "; ".join(reasons) + "."
        if burst and not (neg or pos) and not model_ok:
            shock["reason"] += " The sentiment model is down, so whether it is good or bad news is not known."
    else:
        shock["reason"] = f"No unusual news: {n1} headline{'' if n1 == 1 else 's'} in the last hour, {_rate_text(normal)} is normal."
    labels = {k: sum(1 for r in last_24h if r[0].get("label") == k) for k in ("positive", "neutral", "negative")}
    return {
        "score": score, "label": label,
        "counts": {"last_1h": n1, "last_24h": len(last_24h), "last_7d": len(week), "labels_24h": labels},
        "normal_per_hour": round(normal, 3), "shock": shock,
    }


class NewsSentiment:
    def __init__(self, market, news, ml) -> None:
        self.market = market
        self.news = news
        self.ml = ml
        self._cache: Dict[str, Tuple[float, float, dict]] = {}  # key -> (made at, ttl, result)
        self._scores: Dict[str, Tuple[str, float]] = {}  # headline -> (label, score)
        self._locks: Dict[str, asyncio.Lock] = {}

    def _lock(self, key: str) -> asyncio.Lock:
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]

    async def _target(self, symbol: Optional[str]) -> dict:
        """symbol -> {symbol, name, query, must_contain}; None = the whole market."""
        if not symbol or not symbol.strip():
            return {"symbol": None, "name": "Indian stock market", "query": MARKET_QUERY, "must": None, "scope": "market"}
        sym = canonical(symbol) or symbol.strip()
        if sym in symbols.INDICES:
            name = symbols.INDICES[sym][1]
            return {"symbol": sym, "name": name, "query": name, "must": [name, name.replace(" ", "")], "scope": "symbol"}
        name = symbols.NAMES_BY_SYMBOL.get(sym)
        if not name:
            try:
                info = await asyncio.wait_for(self.market.info(sym), timeout=20)
                name = (info or {}).get("longName") or (info or {}).get("shortName")
            except Exception:  # noqa: BLE001 - the ticker alone still finds news
                name = None
        name = str(name or symbol_key(sym) or sym)
        short = name.split(" Limited")[0].split(" Ltd")[0].strip()
        base = symbol_key(sym) or sym
        return {"symbol": sym, "name": name, "query": f"{short} share" if sym.endswith((".NS", ".BO")) else short, "must": [short, base], "scope": "symbol"}

    async def sentiment(self, symbol: Optional[str] = None, now: Optional[datetime] = None) -> dict:
        """The full answer for GET /v1/news/sentiment (never raises for a provider being down)."""
        target = await self._target(symbol)
        key = target["symbol"] or "__market__"
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < hit[1] and now is None:
            return hit[2]
        async with self._lock(key):
            hit = self._cache.get(key)
            if hit and time.time() - hit[0] < hit[1] and now is None:
                return hit[2]
            result, ttl = await self._build(target, now or datetime.now(timezone.utc))
            self._cache[key] = (time.time(), ttl, result)
            return result

    async def _build(self, target: dict, now: datetime) -> Tuple[dict, float]:
        base = {
            "symbol": target["symbol"], "name": target["name"], "scope": target["scope"], "query": target["query"],
            "fetched_at": datetime.now(timezone.utc).isoformat(), "cache_seconds": CACHE_SECONDS,
        }
        try:
            items = await self.news.headlines(target["query"], DAYS, LIMIT, must_contain=target["must"])
        except Exception as exc:  # noqa: BLE001 - no news source = unknown, said plainly
            logger.warning("news for %s failed: %s", target["query"], exc)
            out = analyse([], now, False, False)
            out.update({"label": "unknown", "score": None})
            return {**base, **out, "model_ok": None, "scored_by": None, "headlines": [], "top": [],
                    "note": f"The news could not be read ({type(exc).__name__}). It is tried again in a few minutes."}, DOWN_CACHE_SECONDS
        items = [dict(it) for it in items if it.get("title")]
        model_ok, note = True, None
        todo = list(dict.fromkeys(it["title"] for it in items if it["title"] not in self._scores))
        if todo:
            try:
                res = await self.ml.sentiment(todo)
                for t, r in zip(todo, res.get("results") or []):
                    s = r.get("score")
                    if isinstance(s, (int, float)) and math.isfinite(float(s)):
                        self._scores[t] = (str(r.get("label") or label_of(float(s))), max(-1.0, min(1.0, float(s))))
                if len(self._scores) > 5000:
                    self._scores = dict(list(self._scores.items())[-2500:])
            except Exception as exc:  # noqa: BLE001 - ML server down / FinBERT off: unscored, "unknown"
                model_ok = False
                note = (
                    f"The sentiment model (FinBERT on the ML server) did not answer: {str(exc).rstrip('.')}. The headlines are shown without scores, "
                    "so the sentiment is unknown; it is tried again in 2 minutes."
                )
        for it in items:
            hit = self._scores.get(it["title"])
            it["label"], it["score"] = (hit[0], round(hit[1], 3)) if hit else (None, None)
        out = analyse(items, now, len(items) >= LIMIT, model_ok)
        if not model_ok and out["score"] is None:
            out["label"] = "unknown"
        rows = []
        for it in items:
            t = _when(it.get("published"))
            rows.append({
                "title": it["title"], "source": it.get("source") or "", "published": it.get("published"), "link": it.get("link") or "",
                "label": it["label"], "score": it["score"], "age_minutes": int((now - t).total_seconds() // 60) if t else None,
            })
        rows.sort(key=lambda r: r["published"] or "", reverse=True)
        recent = [r for r in rows if r["score"] is not None and r["age_minutes"] is not None and r["age_minutes"] <= 24 * 60] or [r for r in rows if r["score"] is not None]
        top = sorted(recent, key=lambda r: -abs(r["score"]))[:5]
        if not items:
            note = note or f"No headlines about {target['name']} in the last {DAYS} days."
        return {
            **base, **out, "model_ok": model_ok, "scored_by": MODEL_NAME if model_ok and items else None, "headlines": rows[:25], "top": top, "note": note,
        }, (CACHE_SECONDS if model_ok else DOWN_CACHE_SECONDS)

    async def shock(self, symbol: Optional[str]) -> Optional[dict]:
        """For the trading engine: the news shock on this stock (RELIANCE / RELIANCE.NS / NIFTY; None = the whole
        market) in the last 60 minutes, or None when there is none (or the news cannot be read).
        Returns {"active": True, "burst": bool, "cluster": "negative" | "positive" | None, "direction": "negative" |
        "positive" | "neutral" | "unknown", "reason": plain words, "headlines_1h": n, "normal_per_hour": rate,
        "average_1h": FinBERT average or None, "since": ISO time of the first headline in the window, "window_minutes": 60}."""
        try:
            r = await self.sentiment(symbol)
        except Exception:  # noqa: BLE001
            return None
        s = r.get("shock") or {}
        return dict(s) if s.get("active") else None

    async def score(self, symbol: Optional[str]) -> Optional[float]:
        """For the trading engine: the news sentiment -1..1, or None (no news, the model down, or the news unreadable).
        Cached 10 minutes per symbol."""
        try:
            r = await self.sentiment(symbol)
        except Exception:  # noqa: BLE001
            return None
        return r.get("score")
