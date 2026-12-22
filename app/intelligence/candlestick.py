"""
Candlestick pattern engine: every finished bar checked against the registry's candle patterns (21 of them, plus the
pin bars, spinning top and dragonfly / gravestone doji added here), from

    body = |close - open|, upper wick = high - max(open, close), lower wick = min(open, close) - low, range = high - low

A pattern is a description of a bar, not a trade: a hammer does not mean BUY. How often each one was followed by a
move is measured separately (the pattern performance study, app/intelligence/research.py).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from ..trading.indicators import REGISTRY, Frame, P, _pattern, reg
from .base import EXACT, C, I, Module, masked, val

BULLISH = ("hammer", "inverted_hammer", "bullish_engulfing", "bullish_harami", "piercing", "morning_star", "three_white_soldiers", "marubozu_bull",
           "tweezer_bottom", "pin_bar_bull", "dragonfly_doji")
BEARISH = ("shooting_star", "hanging_man", "bearish_engulfing", "bearish_harami", "dark_cloud", "evening_star", "three_black_crows", "marubozu_bear",
           "tweezer_top", "pin_bar_bear", "gravestone_doji")
NEUTRAL = ("doji", "spinning_top", "inside_bar", "outside_bar")
BARS = 2


@_pattern("pin_bar_bull", "Bullish pin bar", "A long lower wick (60% of the range or more) under a small body (30% at most): the lows were rejected.")
def _pin_bull(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (lower >= 0.6 * rng) & (body <= 0.3 * rng)


@_pattern("pin_bar_bear", "Bearish pin bar", "A long upper wick (60% of the range or more) over a small body (30% at most): the highs were rejected.")
def _pin_bear(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (upper >= 0.6 * rng) & (body <= 0.3 * rng)


@_pattern("spinning_top", "Spinning top", "A small body (10-30% of the range) with a wick of a quarter of the range or more on each side: indecision.")
def _spinning(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (body > 0.1 * rng) & (body <= 0.3 * rng) & (upper >= 0.25 * rng) & (lower >= 0.25 * rng)


@_pattern("dragonfly_doji", "Dragonfly doji", "Open and close near the high (body 10% of the range at most, lower wick 70% or more).")
def _dragonfly(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (body <= 0.1 * rng) & (lower >= 0.7 * rng)


@_pattern("gravestone_doji", "Gravestone doji", "Open and close near the low (body 10% of the range at most, upper wick 70% or more).")
def _gravestone(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (body <= 0.1 * rng) & (upper >= 0.7 * rng)


NEW_PATTERNS = ("pin_bar_bull", "pin_bar_bear", "spinning_top", "dragonfly_doji", "gravestone_doji")


def _bars_with(f: Frame, names):
    """Bars with at least one of these patterns (overlapping patterns on one bar count once: a hammer that is also a
    pin bar and a dragonfly doji is one bullish bar, not three confirmations), and where all of them are known."""
    hit, known = np.zeros(f.n, bool), np.ones(f.n, bool)
    for k in names:
        x = f.get(k, {}, "signal")
        known &= np.isfinite(x)
        hit |= np.nan_to_num(x) > 0
    return hit.astype(float), known


@reg("candle_bias", "Candle patterns: bullish vs bearish", "patterns", [P("bars", BARS, 1, 10, "Over the last, bars")],
     outputs=(("bias", "Bullish bars only (+1), bearish only (-1), else 0"), ("bull", "Bars with a bullish pattern, last N"), ("bear", "Bars with a bearish pattern, last N")),
     description="How many of the last N bars printed a bullish and a bearish candle pattern (a bar counts once however many patterns "
                 "it fits), and which side they agree on (a bar with both is no side).")
def _candle_bias(f: Frame, bars):
    k = int(bars)
    bull, kb = _bars_with(f, BULLISH)
    bear, ks = _bars_with(f, BEARISH)
    if not f.n:
        return {"bias": bull, "bull": bull, "bear": bear}
    b = np.convolve(bull, np.ones(k))[: f.n]
    s = np.convolve(bear, np.ones(k))[: f.n]
    known = np.convolve((kb & ks).astype(float), np.ones(k))[: f.n] >= k
    bias = np.where((b > 0) & (s == 0), 1.0, np.where((s > 0) & (b == 0), -1.0, 0.0))
    return masked({"bias": bias, "bull": b, "bear": s}, known)


def _on(f: Frame, i: int, names) -> List[str]:
    return [k for k in names if (val(f, k, {}, "signal", i) or 0) > 0]


def read(f: Frame, i: int) -> dict:
    now = [{"pattern": k.upper(), "direction": "BULLISH" if k in BULLISH else "BEARISH" if k in BEARISH else "NEUTRAL"}
           for k in _on(f, i, BULLISH + BEARISH + NEUTRAL)]
    recent = []
    for back in range(1, 3):
        if i - back >= 0:
            recent += [{"pattern": k.upper(), "bars_ago": back} for k in _on(f, i - back, BULLISH + BEARISH)]
    bias = val(f, "candle_bias", {"bars": BARS}, "bias", i)
    return {"pattern": now[0]["pattern"] if now else None, "patterns": now, "recent": recent,
            "bias": None if bias is None else ("BULLISH" if bias > 0 else "BEARISH" if bias < 0 else "NEUTRAL"),
            "note": "a pattern describes a bar; it is not a buy or sell signal by itself"}


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    p = {"bars": BARS}
    return {"cs_bias": val(f, "candle_bias", p, "bias", i), "cs_bull": val(f, "candle_bias", p, "bull", i), "cs_bear": val(f, "candle_bias", p, "bear", i),
            "cs_doji": val(f, "doji", {}, "signal", i), "cs_inside": val(f, "inside_bar", {}, "signal", i)}


def rule(side: str) -> dict:
    return C(I("candle_bias", "bias", bars=BARS), "gt" if side == "long" else "lt", 0)


MODULE = Module(
    id="candlestick_patterns", label="Candlestick patterns", version="1.0", quality=EXACT,
    description="26 candle patterns on every finished bar (hammer, engulfing, stars, pin bars, doji types, marubozu, tweezers, inside / "
                "outside bars...), and which side the last two bars' patterns agree on. Detection only: a pattern is not a trade.",
    read=read, features=features, rule=rule,
    rule_text={"long": "the last two bars printed bullish candle patterns and no bearish one", "short": "the last two bars printed bearish candle patterns and no bullish one"},
    indicators=("candle_bias",) + BULLISH + BEARISH + NEUTRAL, warmup=20,
)

assert all(k in REGISTRY for k in BULLISH + BEARISH + NEUTRAL)
