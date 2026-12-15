"""
The market regime: bullish, bearish, sideways, volatile or uncertain, read from the Nifty 50 (its front futures
contract's bars, which carry volume) by fixed rules, so the same rules label the past (backtests) and today (the
agent). Live, market breadth (share of the Nifty 500 above its previous close) and India VIX can overrule the trend.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .indicators import REGISTRY, Frame

RULES = (
    "volatile: ATR% of the last 14 bars above 1.6 × its median of the last 5 sessions (or India VIX up 8%+ today); "
    "bullish: EMA 20 above EMA 50, the close above EMA 20 (and VWAP) and ADX ≥ 20; bearish: the mirror; "
    "sideways: ADX under 18 or choppiness above 61.8; otherwise uncertain. Live, breadth under 35% turns bullish into "
    "uncertain and over 65% turns bearish into uncertain."
)
TAG_RULES = (
    "strong: ADX ≥ 30 and EMA 20 at least 1 ATR from EMA 50; momentum: the last 6 bars moved at least 2 ATR with "
    "relative volume ≥ 1.3; quiet: ATR% under 0.7 × its 5-session median or a Bollinger-inside-Keltner squeeze. Live "
    "only: turbulent (the hidden Markov model's turbulent state above 60%), anomaly (Isolation Forest flags the last "
    "bars) and event (a market-moving event: results, RBI policy, budget... from the events calendar)."
)
COMPUTED_TAGS = ("strong", "momentum", "quiet")
LIVE_TAGS = ("turbulent", "anomaly", "event")


def series(f: Frame) -> List[str]:
    """The regime at each bar's close."""
    if not f.n:
        return []
    e20, e50 = f.get("ema", {"period": 20}), f.get("ema", {"period": 50})
    adx = f.get("adx", {"period": 14}, "adx")
    natr = f.get("natr", {"period": 14})
    chop = f.get("chop", {"period": 14})
    per_day = max(1, int(375 / max(1, f.interval)))
    med = pd.Series(natr).rolling(5 * per_day, min_periods=per_day).median().values
    vw = f.get("vwap", {}, "vwap") if f.has_volume else np.full(f.n, np.nan)
    c = f.close
    out = []
    for i in range(f.n):
        if not (np.isfinite(e50[i]) and np.isfinite(adx[i])):
            out.append("uncertain")
            continue
        if np.isfinite(med[i]) and np.isfinite(natr[i]) and natr[i] > 1.6 * med[i]:
            out.append("volatile")
            continue
        above_vw = (not np.isfinite(vw[i])) or c[i] > vw[i]
        below_vw = (not np.isfinite(vw[i])) or c[i] < vw[i]
        if e20[i] > e50[i] and c[i] > e20[i] and adx[i] >= 20 and above_vw:
            out.append("bullish")
        elif e20[i] < e50[i] and c[i] < e20[i] and adx[i] >= 20 and below_vw:
            out.append("bearish")
        elif adx[i] < 18 or (np.isfinite(chop[i]) and chop[i] > 61.8):
            out.append("sideways")
        else:
            out.append("uncertain")
    return out


def tag_series(f: Frame) -> List[List[str]]:
    """The computable regime tags at each bar's close (strong, momentum, quiet)."""
    if not f.n:
        return []
    e20, e50 = f.get("ema", {"period": 20}), f.get("ema", {"period": 50})
    adx = f.get("adx", {"period": 14}, "adx")
    atr = f.get("atr", {"period": 14})
    natr = f.get("natr", {"period": 14})
    per_day = max(1, int(375 / max(1, f.interval)))
    med = pd.Series(natr).rolling(5 * per_day, min_periods=per_day).median().values
    sq = f.get("squeeze", {}, "on") if "squeeze" in REGISTRY else np.zeros(f.n)
    rv = f.get("rvol", {"period": 20}) if f.has_volume else np.full(f.n, np.nan)
    c = f.close
    move = np.full(f.n, np.nan)
    move[6:] = np.abs(c[6:] - c[:-6])
    with np.errstate(invalid="ignore", divide="ignore"):
        strong = (adx >= 30) & (np.abs(e20 - e50) >= atr)
        momentum = (move >= 2 * atr) & ((rv >= 1.3) | ~np.isfinite(rv))
        quiet = (natr < 0.7 * med) | (sq > 0.5)
    out: List[List[str]] = []
    for i in range(f.n):
        t = []
        if strong[i]:
            t.append("strong")
        if momentum[i]:
            t.append("momentum")
        if quiet[i]:
            t.append("quiet")
        out.append(t)
    return out


def tags_by_time(f: Frame) -> Dict[int, List[str]]:
    return dict(zip((int(t) for t in f.t), tag_series(f)))


def by_time(f: Frame) -> Dict[int, str]:
    """Bar time -> regime, to label another instrument's bars of the same interval."""
    return dict(zip((int(t) for t in f.t), series(f)))


def now(f: Optional[Frame], breadth: Optional[float] = None, vix_change_pct: Optional[float] = None) -> dict:
    """Today's regime with the numbers behind it (for the dashboard and every decision's record)."""
    if f is None or not f.n:
        return {"regime": "uncertain", "why": "no Nifty bars yet", "metrics": {}}
    base = series(f)[-1]
    m = {
        "ema20": f.last("ema", {"period": 20}), "ema50": f.last("ema", {"period": 50}), "adx": f.last("adx", {"period": 14}, "adx"),
        "natr": f.last("natr", {"period": 14}), "chop": f.last("chop", {"period": 14}), "close": float(f.close[-1]),
        "vwap": f.last("vwap", {}, "vwap") if f.has_volume else None, "breadth": breadth, "vix_change_pct": vix_change_pct,
    }
    regime, why = base, f"from the Nifty 50 bars: {base}"
    if vix_change_pct is not None and vix_change_pct >= 8:
        regime, why = "volatile", f"India VIX is up {vix_change_pct:.1f}% today"
    elif breadth is not None and base == "bullish" and breadth < 0.35:
        regime, why = "uncertain", f"the Nifty trend is up but only {breadth:.0%} of the Nifty 500 is up"
    elif breadth is not None and base == "bearish" and breadth > 0.65:
        regime, why = "uncertain", f"the Nifty trend is down but {breadth:.0%} of the Nifty 500 is up"
    tags = tag_series(f)[-1]
    return {"regime": regime, "why": why, "tags": tags, "metrics": {k: (None if v is None else round(float(v), 4)) for k, v in m.items()}}


def allows(regime: str, side: str, allowed: List[str], counter_trend: bool) -> Optional[str]:
    """None when a strategy may trade `side` in this regime, else why not."""
    if allowed and regime not in allowed:
        return f"not used in {'an' if regime[:1] in 'aeiou' else 'a'} {regime} market (only {', '.join(allowed)})"
    if not counter_trend:
        if side == "long" and regime == "bearish":
            return "no buying against a bearish market"
        if side == "short" and regime == "bullish":
            return "no short selling against a bullish market"
    return None
