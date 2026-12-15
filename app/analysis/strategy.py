"""
Paper backtests of simple rules on daily closes (no real orders, ever). A signal decided at a day's close is held from
the next day; every change of position pays `cost_bps` (brokerage + slippage). Compared with buy-and-hold.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .indicators import rsi, sma

STRATEGIES = {
    "sma_cross": "Long while the 20-day average is above the 50-day, else in cash",
    "rsi_reversion": "Buy when RSI(14) falls below 30, sell when it rises above 55",
    "trend_200": "Long while the close is above the 200-day average, else in cash",
    "buy_hold": "Always long",
}


def _positions(close: pd.Series, strategy: str) -> pd.Series:
    if strategy == "sma_cross":
        return (sma(close, 20) > sma(close, 50)).astype(float)
    if strategy == "trend_200":
        return (close > sma(close, 200)).astype(float)
    if strategy == "buy_hold":
        return pd.Series(1.0, index=close.index)
    if strategy == "rsi_reversion":
        r = rsi(close)
        pos, holding = [], 0.0
        for v in r:
            if not np.isnan(v):
                if holding == 0 and v < 30:
                    holding = 1.0
                elif holding == 1 and v > 55:
                    holding = 0.0
            pos.append(holding)
        return pd.Series(pos, index=close.index)
    raise ValueError(f"unknown strategy {strategy}; one of {', '.join(STRATEGIES)}")


def _stats(daily: pd.Series) -> dict:
    equity = (1 + daily).cumprod()
    years = len(daily) / 252
    total = float(equity.iloc[-1] - 1)
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else None
    sd = float(daily.std())
    sharpe = float(daily.mean() / sd * math.sqrt(252)) if sd > 0 else None
    dd = float((equity / equity.cummax() - 1).min())
    return {
        "total_return": round(total, 4),
        "cagr": round(cagr, 4) if cagr is not None else None,
        "sharpe": round(sharpe, 2) if sharpe is not None else None,
        "max_drawdown": round(dd, 4),
    }


def backtest(close: np.ndarray, strategy: str, years: float = 3.0, cost_bps: float = 10.0) -> dict:
    c = pd.Series(np.asarray(close, dtype=float))
    pos = _positions(c, strategy).shift(1).fillna(0.0)  # decided at the close, held from the next day
    start = max(0, len(c) - int(years * 252))
    c, pos = c.iloc[start:].reset_index(drop=True), pos.iloc[start:].reset_index(drop=True)
    if len(c) < 60:
        raise ValueError("at least 60 days of history are needed for a backtest")
    rets = c.pct_change().fillna(0.0)
    trades = pos.diff().abs().fillna(pos.iloc[0])
    strat = pos * rets - trades * cost_bps / 10_000
    hold = rets.copy()
    hold.iloc[0] -= cost_bps / 10_000
    in_market = pos > 0
    # Each round trip: from an entry to the next exit.
    entries = list(np.where(pos.diff().fillna(pos.iloc[0]) > 0)[0])
    exits = list(np.where(pos.diff().fillna(0) < 0)[0])
    wins = n_trades = 0
    for e in entries:
        x = next((x for x in exits if x > e), len(c) - 1)
        n_trades += 1
        if c.iloc[x] > c.iloc[e - 1 if e > 0 else 0]:
            wins += 1
    return {
        "strategy": strategy,
        "rule": STRATEGIES[strategy],
        "days": len(c),
        "cost_bps": cost_bps,
        "result": _stats(strat),
        "buy_and_hold": _stats(hold),
        "time_in_market": round(float(in_market.mean()), 3),
        "round_trips": n_trades,
        "win_rate": round(wins / n_trades, 3) if n_trades else None,
        "paper_only": True,
    }
