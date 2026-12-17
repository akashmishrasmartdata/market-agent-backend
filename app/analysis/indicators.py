"""Technical analysis of daily candles, all computed here (never by the LLM): trend, momentum, volatility, levels."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from app.trading.indicators import ema as _ema, rma as _rma


def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n).mean()


def _on(x: pd.Series, values: np.ndarray) -> pd.Series:
    return pd.Series(values, index=x.index)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI, started as TA-Lib and TradingView start it (and as the trading engine computes it): the first
    value N changes in, from their simple averages."""
    delta = close.astype(float).diff()
    gain = _on(close, _rma(delta.clip(lower=0).to_numpy(), n))
    loss = _on(close, _rma((-delta.clip(upper=0)).to_numpy(), n))
    rs = gain / loss.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(loss != 0, 100.0)


def macd(close: pd.Series) -> pd.DataFrame:
    """12/26 EMAs, a 9 EMA signal, each started from its simple average (unknown before)."""
    c = close.astype(float).to_numpy()
    line = _on(close, _ema(c, 12) - _ema(c, 26))
    signal = _on(close, _ema(line.to_numpy(), 9))
    return pd.DataFrame({"macd": line, "signal": signal, "hist": line - signal})


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return _on(close, _rma(tr.to_numpy(dtype=float), n))


def swing_levels(high: np.ndarray, low: np.ndarray, close_now: float, window: int = 5, lookback: int = 120) -> dict:
    """Support = the nearest swing low below today's close, resistance = the nearest swing high above it (a swing low /
    high is the lowest / highest of the `window` days on each side), from the last `lookback` days. Falls back to the
    period's low / high."""
    h, l = high[-lookback:], low[-lookback:]
    lows: List[float] = []
    highs: List[float] = []
    for i in range(window, len(h) - window):
        if l[i] == l[i - window : i + window + 1].min():
            lows.append(float(l[i]))
        if h[i] == h[i - window : i + window + 1].max():
            highs.append(float(h[i]))
    below = [x for x in lows if x < close_now]
    above = [x for x in highs if x > close_now]
    support = max(below) if below else float(l.min())
    resistance = min(above) if above else float(h.max())
    return {"support": support, "resistance": resistance}


def _r(x: float, d: int = 2) -> float:
    return float(round(float(x), d))


def analyze(close: np.ndarray, high: np.ndarray, low: np.ndarray, volume: np.ndarray) -> dict:
    """The technical picture of the latest day, with a score from -1 (bearish) to +1 (bullish) and its reasons."""
    c = pd.Series(close, dtype=float)
    hi, lo, vol = pd.Series(high, dtype=float), pd.Series(low, dtype=float), pd.Series(volume, dtype=float)
    last = float(c.iloc[-1])
    out: dict = {"close": _r(last)}
    s20, s50, s200 = sma(c, 20).iloc[-1], sma(c, 50).iloc[-1], sma(c, 200).iloc[-1]
    out["sma_20"], out["sma_50"] = _r(s20) if pd.notna(s20) else None, _r(s50) if pd.notna(s50) else None
    out["sma_200"] = _r(s200) if pd.notna(s200) else None
    r = rsi(c).iloc[-1]
    out["rsi_14"] = _r(r, 1) if pd.notna(r) else None
    m = macd(c).iloc[-1]
    has_macd = bool(pd.notna(m["hist"]))  # 34 days or more
    out["macd"] = {"line": _r(m["macd"]), "signal": _r(m["signal"]), "histogram": _r(m["hist"])} if has_macd else None
    a = atr(hi, lo, c).iloc[-1]
    out["atr_14"] = _r(a) if pd.notna(a) else None
    out["atr_pct"] = _r(100 * a / last, 2) if pd.notna(a) else None
    mid, sd = sma(c, 20).iloc[-1], c.rolling(20).std(ddof=0).iloc[-1]  # Bollinger's own (population), as the trading engine, TA-Lib, TradingView
    if pd.notna(mid) and pd.notna(sd):
        out["bollinger"] = {"upper": _r(mid + 2 * sd), "middle": _r(mid), "lower": _r(mid - 2 * sd), "percent_b": _r((last - (mid - 2 * sd)) / (4 * sd + 1e-12), 2)}
    if vol.sum() > 0 and len(vol) >= 20:
        v20 = vol.rolling(20).mean().iloc[-1]
        out["volume_vs_20d"] = _r(vol.iloc[-1] / v20, 2) if v20 else None
    out["change_1d_pct"] = _r(100 * (last / c.iloc[-2] - 1), 2) if len(c) > 1 else None
    out["change_20d_pct"] = _r(100 * (last / c.iloc[-21] - 1), 2) if len(c) > 21 else None
    out["high_52w"] = _r(hi.iloc[-252:].max())
    out["low_52w"] = _r(lo.iloc[-252:].min())
    levels = swing_levels(np.asarray(high, float), np.asarray(low, float), last)
    out["support"], out["resistance"] = _r(levels["support"]), _r(levels["resistance"])

    # Score: each rule adds +1 (bullish) or -1 (bearish); the score is their average.
    reasons, votes = [], []

    def vote(v: int, why: str) -> None:
        votes.append(v)
        reasons.append(why)

    if pd.notna(s50):
        vote(1 if last > s50 else -1, f"close {'above' if last > s50 else 'below'} the 50-day average")
    if pd.notna(s200):
        vote(1 if last > s200 else -1, f"close {'above' if last > s200 else 'below'} the 200-day average")
    if pd.notna(s20) and pd.notna(s50):
        vote(1 if s20 > s50 else -1, f"20-day average {'above' if s20 > s50 else 'below'} the 50-day")
    if has_macd:
        vote(1 if m["hist"] > 0 else -1, f"MACD histogram {'positive' if m['hist'] > 0 else 'negative'}")
    if pd.notna(r):
        if r >= 70:
            vote(-1, "RSI 70 or more (overbought)")
        elif r <= 30:
            vote(1, "RSI 30 or less (oversold)")
        else:
            vote(1 if r > 50 else -1, f"RSI {'above' if r > 50 else 'below'} 50")
    score = float(np.mean(votes)) if votes else 0.0
    out["score"] = _r(score, 2)
    out["sentiment"] = "bullish" if score >= 0.4 else "moderately bullish" if score > 0 else "bearish" if score <= -0.4 else "moderately bearish" if score < 0 else "neutral"
    out["trend"] = (
        "uptrend" if pd.notna(s50) and pd.notna(s200) and last > s50 > s200 else "downtrend" if pd.notna(s50) and pd.notna(s200) and last < s50 < s200 else "range / mixed"
    )
    out["reasons"] = reasons
    return out
