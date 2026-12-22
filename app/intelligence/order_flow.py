"""
Order flow engine. True order flow (delta, cumulative volume delta, footprint, absorption at the tape) needs every
trade with its aggressor side (bought at the ask or sold at the bid). Upstox's feed gives prices and volumes, not that,
so those are UNAVAILABLE here and never faked. What there is:

- APPROXIMATE delta from the bars: a bar's volume times where it closed in its range (close location value), its
  per-session running sum (approximate CVD), and its divergence from the price;
- APPROXIMATE absorption: a bar with unusually high volume (volume z-score of 2 or more) but a small range (under 0.6
  ATR): a lot traded without the price moving;
- LIVE_ONLY order book imbalance (bids vs asks over the 5 best levels), a live fact (ctx "book_imbalance") a strategy
  can read live but no backtest can.

None of this can be MANDATORY: estimates and live-only facts do not decide a trade by themselves.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..trading.indicators import Frame, P, reg
from .base import APPROXIMATE, LIVE_ONLY, UNAVAILABLE, C, I, Module, val

LOOKBACK = 10
UNAVAILABLE_FEATURES = [
    {"name": "Delta / cumulative volume delta (exact)", "quality": UNAVAILABLE, "why": "needs each trade's aggressor side; the feed gives prices and volumes only"},
    {"name": "Footprint / bid-ask imbalance per price", "quality": UNAVAILABLE, "why": "needs trade-by-trade data at each price"},
    {"name": "Absorption at the tape (exact)", "quality": UNAVAILABLE, "why": "needs trades against resting orders"},
    {"name": "Order book imbalance", "quality": LIVE_ONLY, "why": "read live from the 5 best bids and asks (strategy fact book_imbalance); not in past bars"},
]


@reg("flow_approx", "Approximate order flow (from bars)", "volume", [P("lookback", LOOKBACK, 3, 100, "Divergence over, bars")],
     outputs=(("delta", "Approximate delta: volume × close location (-volume to +volume)"), ("cvd", "Approximate cumulative delta, this session"),
              ("cvd_slope", "Its change over N bars, in average bar volumes"), ("absorption", "Heavy volume, small range (1 = yes)"),
              ("divergence", "Price and approximate delta disagree (+1 bullish, -1 bearish)")), needs_volume=True,
     description="An estimate of buying vs selling from the bars alone (where each bar closed in its range, times its volume). Not true "
                 "order flow, which needs every trade's side.")
def _flow(f: Frame, lookback):
    n = f.n
    if not n or not f.has_volume:
        return {k: np.full(n, np.nan) for k in ("delta", "cvd", "cvd_slope", "absorption", "divergence")}
    k = int(lookback)
    rng = f.high - f.low
    with np.errstate(invalid="ignore", divide="ignore"):
        clv = np.where(rng > 0, ((f.close - f.low) - (f.high - f.close)) / rng, 0.0)
        delta = np.nan_to_num(f.volume) * clv
        cvd = pd.Series(delta).groupby(f.day).cumsum().to_numpy()
        avg_v = pd.Series(np.nan_to_num(f.volume)).rolling(20, min_periods=5).mean().to_numpy()
        dcvd = cvd - np.r_[np.full(k, np.nan), cvd[:-k]] if n > k else np.full(n, np.nan)
        same_day = np.r_[np.zeros(k, bool), f.day[k:] == f.day[:-k]] if n > k else np.zeros(n, bool)
        slope = np.where(same_day & (avg_v > 0), dcvd / avg_v, np.nan)
        dpx = f.close - np.r_[np.full(k, np.nan), f.close[:-k]] if n > k else np.full(n, np.nan)
        div = np.where(same_day & (dpx < 0) & (slope > 0), 1.0, np.where(same_day & (dpx > 0) & (slope < 0), -1.0, 0.0))
        vz = f.get("volume_z", {"period": 20})
        a = f.get("atr", {"period": 14})
        absorption = np.where(np.isfinite(vz) & np.isfinite(a), ((vz >= 2) & (rng < 0.6 * a)).astype(float), np.nan)
        div = np.where(np.isfinite(slope), div, np.nan)
    return {"delta": delta, "cvd": cvd, "cvd_slope": slope, "absorption": absorption, "divergence": div}


def _b(x: Optional[float]) -> Optional[bool]:
    return None if x is None else bool(x)


def read(f: Frame, i: int) -> dict:
    p = {"lookback": LOOKBACK}
    if not f.has_volume:
        return {"quality": UNAVAILABLE, "why": "no volume in these bars", "unavailable": UNAVAILABLE_FEATURES}
    div = val(f, "flow_approx", p, "divergence", i)
    return {"delta_approx": val(f, "flow_approx", p, "delta", i, 0), "cvd_approx": val(f, "flow_approx", p, "cvd", i, 0),
            "cvd_slope": val(f, "flow_approx", p, "cvd_slope", i, 2), "absorption_approx": _b(val(f, "flow_approx", p, "absorption", i)),
            "divergence_approx": None if not div else ("BULLISH" if div > 0 else "BEARISH"),
            "quality": APPROXIMATE, "unavailable": UNAVAILABLE_FEATURES}


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    p = {"lookback": LOOKBACK}
    if not f.has_volume:
        return {"of_cvd_slope": None, "of_absorption": None, "of_divergence": None}
    return {"of_cvd_slope": val(f, "flow_approx", p, "cvd_slope", i), "of_absorption": val(f, "flow_approx", p, "absorption", i),
            "of_divergence": val(f, "flow_approx", p, "divergence", i)}


def study_rule(side: str) -> dict:
    """For the research only (the contribution study and its ablation), never enforced: the approximate delta leans the
    trade's way."""
    return C(I("flow_approx", "cvd_slope", lookback=LOOKBACK), "gt" if side == "long" else "lt", 0)


MODULE = Module(
    id="order_flow", label="Order flow", version="1.0", quality=APPROXIMATE,
    description="Approximate delta, cumulative delta, absorption and delta divergence estimated from OHLCV bars; exact delta, CVD and "
                "footprint need tick data with the trade side and are marked unavailable; the order book imbalance is live only.",
    read=read, features=features, rule=study_rule, mandatory_allowed=False,
    rule_text={"long": "(studied only) the approximate cumulative delta is rising", "short": "(studied only) the approximate cumulative delta is falling"},
    not_mandatory="its numbers are estimates from bars (exact order flow needs tick data), so they cannot decide a trade by themselves "
                  "(its condition is studied, never enforced)",
    indicators=("flow_approx",), warmup=30, needs_volume=True,
)
