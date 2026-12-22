"""
Market regime engine (one instrument's own regime, by fixed rules; the market-wide regime of the Nifty that the trader
uses is app/trading/regime.py):

- REVERSAL: a change of character or market structure shift in the last 5 bars (both ways in that time: CHOPPY);
- BREAKOUT: a breakout (breakdown) bar that was itself a range-expansion bar, in the last 3 bars (both ways: CHOPPY);
- CHOPPY: choppiness over 61.8, or the kept structure flipping 3 times or more in 30 bars;
- BULLISH_TRENDING / BEARISH_TRENDING: the swing structure that way, the 20 EMA sloping that way and ADX 20 or more;
- SIDEWAYS: ADX under 20;
- UNCERTAIN otherwise.

The order above is the precedence (PRECEDENCE): the first that holds is the regime. Choppy comes before trending, so
a market whipping back and forth is never called a trend. Unknown inputs (warming up) give no regime at all.

Volatility apart: HIGH when the normalised ATR is over 1.5 times its median of the last five sessions, LOW under 0.7.
A validated model may replace these rules later; until then they are what "regime" means here.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from ..trading.indicators import Frame, reg
from .base import EXACT, C, I, Module, val

CODES = {0: "UNCERTAIN", 1: "BULLISH_TRENDING", 2: "BEARISH_TRENDING", 3: "SIDEWAYS", 4: "CHOPPY", 5: "BREAKOUT", 6: "REVERSAL"}
VOL = {1: "HIGH", -1: "LOW", 0: "NORMAL"}
PRECEDENCE = ("REVERSAL", "BREAKOUT", "CHOPPY", "BULLISH_TRENDING", "BEARISH_TRENDING", "SIDEWAYS")


def _recent(x: np.ndarray, k: int) -> np.ndarray:
    """1 where x was non-zero in the last k bars (this one included)."""
    return pd.Series(np.nan_to_num(x)).rolling(k, min_periods=1).max().to_numpy() > 0


@reg("regime_state", "Regime of this instrument", "trend", [],
     outputs=(("regime", "Regime (1 bull trend, 2 bear trend, 3 sideways, 4 choppy, 5 breakout, 6 reversal, 0 uncertain)"),
              ("bias", "Its side (+1 bullish, -1 bearish, 0 neither)"), ("volatility", "Volatility (+1 high, -1 low, 0 normal)")),
     description="This chart's own regime by fixed rules: reversal, breakout, bullish or bearish trend, choppy, sideways, with high / "
                 "low volatility apart.", warmup_bars=200)
def _regime_state(f: Frame):
    n = f.n
    st = f.get("swing_state", {"strength": 3}, "state")
    trend = f.get("structure", {"strength": 3}, "trend")
    slope = f.get("ema_slope", {"period": 20, "bars": 5}, "atr")
    adx = f.get("adx", {"period": 14}, "adx")
    chop = f.get("chop", {"period": 14})
    natr = f.get("natr", {"period": 14})
    smc = {"strength": 3, "displacement": 1.5}
    ch_u = np.maximum(f.get("structure", {"strength": 3}, "choch_up"), f.get("smc", smc, "mss_up"))
    ch_d = np.maximum(f.get("structure", {"strength": 3}, "choch_down"), f.get("smc", smc, "mss_down"))
    pa = {"lookback": 20, "retest_bars": 10, "tolerance": 0.25}
    bo, bd, ex = f.get("price_action", pa, "breakout"), f.get("price_action", pa, "breakdown"), f.get("price_action", pa, "expansion")
    flips = pd.Series(np.r_[0.0, np.abs(np.diff(trend))] > 0 if n else np.zeros(0)).rolling(30, min_periods=1).sum().to_numpy()
    per_day = max(1, int(375 / max(1, f.interval)))
    med = pd.Series(natr).rolling(5 * per_day, min_periods=per_day).median().to_numpy()
    with np.errstate(invalid="ignore"):
        rev_u, rev_d = _recent(ch_u, 5), _recent(ch_d, 5)
        # A breakout counts only when the breaking bar itself expanded the range: direction and expansion from one event.
        brk_u, brk_d = _recent((bo > 0) & (ex > 0), 3), _recent((bd > 0) & (ex > 0), 3)
        bull = (st > 0) & (slope > 0) & (adx >= 20)
        bear = (st < 0) & (slope < 0) & (adx >= 20)
        choppy = (chop > 61.8) | (flips >= 3) | (rev_u & rev_d) | (brk_u & brk_d)
        side_ = adx < 20
        conds = {"REVERSAL": (rev_u | rev_d) & ~(rev_u & rev_d), "BREAKOUT": (brk_u | brk_d) & ~(brk_u & brk_d), "CHOPPY": choppy,
                 "BULLISH_TRENDING": bull, "BEARISH_TRENDING": bear, "SIDEWAYS": side_}
        code = {v: k for k, v in CODES.items()}
        reg_ = np.select([conds[k] for k in PRECEDENCE], [code[k] for k in PRECEDENCE], default=0).astype(float)
        bias = np.select([reg_ == 1, reg_ == 2, (reg_ == 6) & rev_u, (reg_ == 6) & rev_d, (reg_ == 5) & brk_u, (reg_ == 5) & brk_d],
                         [1, -1, 1, -1, 1, -1], default=0).astype(float)
        vol = np.where(natr > 1.5 * med, 1.0, np.where(natr < 0.7 * med, -1.0, 0.0))
        vol[~(np.isfinite(med) & np.isfinite(natr))] = np.nan
    known = np.isfinite(adx) & np.isfinite(chop) & np.isfinite(slope) & np.isfinite(st)
    reg_[~known] = np.nan
    bias[~known] = np.nan
    return {"regime": reg_, "bias": bias, "volatility": vol}


def read(f: Frame, i: int) -> dict:
    r, b, v = (val(f, "regime_state", {}, k, i) for k in ("regime", "bias", "volatility"))
    return {"regime": None if r is None else CODES.get(int(r)), "direction": None if b is None else ("BULLISH" if b > 0 else "BEARISH" if b < 0 else "NEUTRAL"),
            "volatility": None if v is None else VOL.get(int(v)), "adx": val(f, "adx", {"period": 14}, "adx", i, 1),
            "choppiness": val(f, "chop", {"period": 14}, "value", i, 1), "natr_pct": val(f, "natr", {"period": 14}, "value", i, 3),
            "precedence": list(PRECEDENCE), "method": "deterministic rules v1.0 (no model yet)"}


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    r = val(f, "regime_state", {}, "regime", i)
    out = {f"rg_{CODES[k].lower()}": (None if r is None else float(int(r) == k)) for k in CODES if k}
    out.update({"rg_bias": val(f, "regime_state", {}, "bias", i), "rg_volatility": val(f, "regime_state", {}, "volatility", i)})
    return out


def rule(side: str) -> dict:
    # Not against the trade: this chart's own regime is not trending, breaking out or reversing the other way.
    return C(I("regime_state", "bias"), "gte" if side == "long" else "lte", 0)


MODULE = Module(
    id="market_regime", label="Market regime", version="1.0", quality=EXACT,
    description="This chart's regime by fixed rules (bullish / bearish trending, sideways, choppy, breakout, reversal) and its volatility "
                "(high, normal, low). The market-wide regime of the Nifty stays the trader's own (app/trading/regime.py).",
    read=read, features=features, rule=rule,
    rule_text={"long": "this chart's regime is not bearish (no bearish trend, breakdown or reversal down)",
               "short": "this chart's regime is not bullish (no bullish trend, breakout or reversal up)"},
    indicators=("regime_state", "adx", "chop", "natr"), warmup=200,
)
