"""Risk of holding an instrument for a few days, from its own history (computed here, never by the LLM)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

TRADING_DAYS = 252


def _r(x: float, d: int = 4) -> float:
    return float(round(float(x), d))


def max_drawdown(close: np.ndarray) -> float:
    peak = np.maximum.accumulate(close)
    return float((close / peak - 1).min())


def beta(close: np.ndarray, benchmark: np.ndarray) -> Optional[float]:
    """Beta of the daily returns against a benchmark's over the same days (same length, same dates)."""
    a = np.diff(np.log(np.asarray(close, dtype=float)))
    b = np.diff(np.log(np.asarray(benchmark, dtype=float)))
    n = min(len(a), len(b), TRADING_DAYS)
    if n <= 30 or np.var(b[-n:], ddof=1) == 0:
        return None
    return _r(np.cov(a[-n:], b[-n:])[0, 1] / np.var(b[-n:], ddof=1), 3)


def assess(close: np.ndarray, horizon_days: int) -> dict:
    """Volatility, Value at Risk over the horizon, drawdown, and a risk level.

    VaR 95% (historical): the loss over `horizon_days` that was exceeded on only 5% of past windows of that length,
    from the last 3 years. Risk level from annualised volatility: low < 15%, medium 15-30%, high > 30%.
    """
    close = np.asarray(close, dtype=float)
    rets = np.diff(np.log(close))
    if len(rets) < 30:
        raise ValueError("at least 30 days of history are needed for the risk figures")
    vol_20 = float(np.std(rets[-20:], ddof=1) * math.sqrt(TRADING_DAYS))
    vol_60 = float(np.std(rets[-60:], ddof=1) * math.sqrt(TRADING_DAYS)) if len(rets) >= 60 else vol_20
    vol_1y = float(np.std(rets[-TRADING_DAYS:], ddof=1) * math.sqrt(TRADING_DAYS))
    window = close[-3 * TRADING_DAYS :]
    h = max(1, horizon_days)
    if len(window) > h + 20:
        horizon_rets = window[h:] / window[:-h] - 1
        var95 = float(-np.percentile(horizon_rets, 5))
        worst = float(-horizon_rets.min())
    else:
        var95 = float(1.645 * vol_60 / math.sqrt(TRADING_DAYS) * math.sqrt(h))
        worst = None
    out = {
        "horizon_days": h,
        "volatility_20d_annual": _r(vol_20),
        "volatility_60d_annual": _r(vol_60),
        "volatility_1y_annual": _r(vol_1y),
        "var_95_horizon": _r(var95),
        "worst_horizon_loss_3y": _r(worst) if worst is not None else None,
        "max_drawdown_1y": _r(max_drawdown(close[-TRADING_DAYS:])),
        "volatility_regime": "rising" if vol_20 > 1.25 * vol_60 else "falling" if vol_20 < 0.8 * vol_60 else "stable",
    }
    level_vol = max(vol_20, vol_60)
    out["risk_level"] = "low" if level_vol < 0.15 else "medium" if level_vol <= 0.30 else "high"
    return out
