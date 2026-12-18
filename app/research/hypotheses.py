"""
The pre-registered hypothesis library (P3.4): every rule tested, written down before any result is seen, and every
one of them (x every barrier) counted in the multiple-testing corrections, whether it looks good or not.

58 rules over the 14 research areas of the P3 plan, long and short mirrors, x 3 barriers (labels.BARRIERS) = 174
tests. A rule is a trigger: the bar where its condition becomes true (not every bar it stays true), read at the bar's
close; the trade enters at the next bar's open. Rules that need volume, sectors or liquidity do not run on an index
(no volume, no sector).

LIBRARY_HASH (sha256 of the rules' ids, sides and source text) goes into every report, so a rule changed after
results were seen shows.
"""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from .features import Features, lag


@dataclass(frozen=True)
class Hypothesis:
    id: str
    area: str
    side: int  # +1 long, -1 short
    text: str
    rule: Callable[["Ctx"], np.ndarray]
    stocks_only: bool = False  # needs volume, sectors or liquidity


class Ctx:
    """What a rule reads: features by name (NaN compares false), the session and the bar of the session."""

    def __init__(self, f: Features, cross: Dict[str, np.ndarray]) -> None:
        self.f = f
        self.x = {**f.x, **cross}
        self.sid = f.sid
        self.slot = f.slot
        self.minute = f.x["minute"]

    def __getattr__(self, k: str) -> np.ndarray:
        x = self.__dict__.get("x", {})
        if k in x:
            return x[k]
        raise AttributeError(k)

    def get(self, k: str) -> np.ndarray:
        return self.x.get(k, np.full(self.f.n, np.nan))

    def rise(self, m: np.ndarray) -> np.ndarray:
        """True on the bar a condition becomes true (or on the session's first bar if true there)."""
        m = np.asarray(m, bool)
        prev = np.r_[False, m[:-1]] & np.r_[False, self.sid[1:] == self.sid[:-1]]
        return m & ~prev

    def first(self, m: np.ndarray) -> np.ndarray:
        """True only the first time in the session."""
        m = np.asarray(m, bool)
        out = np.zeros(len(m), bool)
        hits = np.flatnonzero(m)
        if len(hits):
            _, first = np.unique(self.sid[hits], return_index=True)
            out[hits[first]] = True
        return out

    def at_minute(self, start_min: int) -> np.ndarray:
        """The bar that starts `start_min` minutes after 09:15."""
        return self.minute == start_min


def _ge(a, v):
    a = np.asarray(a, float)
    return np.nan_to_num(a, nan=-np.inf) >= v


def _le(a, v):
    a = np.asarray(a, float)
    return np.nan_to_num(a, nan=np.inf) <= v


def _gt(a, v):
    a = np.asarray(a, float)
    return np.nan_to_num(a, nan=-np.inf) > v


def _lt(a, v):
    a = np.asarray(a, float)
    return np.nan_to_num(a, nan=np.inf) < v


def _eq(a, v):
    a = np.asarray(a, float)
    return np.nan_to_num(a, nan=-999.0) == v


def _between(a, lo, hi):
    return _ge(a, lo) & _le(a, hi)


H: List[Hypothesis] = []


def rule(id_: str, area: str, side: int, text: str, stocks_only: bool = False):
    def wrap(fn):
        H.append(Hypothesis(id_, area, side, text, fn, stocks_only))
        return fn
    return wrap


# 1. EMA + volume (the ATPS core and its volume filter: the ablation of requirement 17)
def _pull_long(c: Ctx) -> np.ndarray:
    return _eq(c.ema_stack, 1) & _gt(c.ema21_slope, 0) & _le(c.pullback_ema21, 0.25) & _gt(c.ema9_dist, 0) & _gt(c.ret_1, 0)


def _pull_short(c: Ctx) -> np.ndarray:
    return _eq(c.ema_stack, -1) & _lt(c.ema21_slope, 0) & _ge(c.rally_ema21, -0.25) & _lt(c.ema9_dist, 0) & _lt(c.ret_1, 0)


rule("ema_pullback_L", "ema_volume", 1, "EMAs stacked up and rising, a pullback to EMA 21, the bar closes back above EMA 9")(lambda c: c.rise(_pull_long(c)))
rule("ema_pullback_S", "ema_volume", -1, "EMAs stacked down and falling, a rally to EMA 21, the bar closes back below EMA 9")(lambda c: c.rise(_pull_short(c)))
rule("ema_pullback_vol15_L", "ema_volume", 1, "the EMA pullback (long) on 1.5x the usual volume for the time of day", True)(
    lambda c: c.rise(_pull_long(c) & _ge(c.rvol_tod, 1.5)))
rule("ema_pullback_vol15_S", "ema_volume", -1, "the EMA rally (short) on 1.5x the usual volume", True)(lambda c: c.rise(_pull_short(c) & _ge(c.rvol_tod, 1.5)))
rule("ema_pullback_vol20_L", "ema_volume", 1, "the EMA pullback (long) on 2x the usual volume", True)(lambda c: c.rise(_pull_long(c) & _ge(c.rvol_tod, 2.0)))
rule("ema_pullback_vol20_S", "ema_volume", -1, "the EMA rally (short) on 2x the usual volume", True)(lambda c: c.rise(_pull_short(c) & _ge(c.rvol_tod, 2.0)))

# 2. relative volume
rule("rvol_surge_L", "rvol", 1, "3x the usual volume, a bar up half an ATR or more, above VWAP: continuation", True)(
    lambda c: c.rise(_ge(c.rvol_tod, 3) & _ge(c.ret_1, 0.5) & _gt(c.vwap_dist, 0)))
rule("rvol_surge_S", "rvol", -1, "3x the usual volume, a bar down half an ATR or more, below VWAP: continuation", True)(
    lambda c: c.rise(_ge(c.rvol_tod, 3) & _le(c.ret_1, -0.5) & _lt(c.vwap_dist, 0)))
rule("rvol_exhaust_S", "rvol", -1, "3x the usual volume on a bar up 1.5 ATR with RSI 75+: fade the exhaustion", True)(
    lambda c: c.rise(_ge(c.rvol_tod, 3) & _ge(c.ret_1, 1.5) & _ge(c.rsi14, 75)))
rule("rvol_exhaust_L", "rvol", 1, "3x the usual volume on a bar down 1.5 ATR with RSI 25 or less: fade the capitulation", True)(
    lambda c: c.rise(_ge(c.rvol_tod, 3) & _le(c.ret_1, -1.5) & _le(c.rsi14, 25)))

# 3. opening range
rule("orb_L", "opening_range", 1, "the first close above the first 15 minutes' high, by 11:15")(
    lambda c: c.first(_gt(c.or_pos, 1) & _eq(c.or_ready, 1)) & _le(c.minute, 120))
rule("orb_S", "opening_range", -1, "the first close below the first 15 minutes' low, by 11:15")(
    lambda c: c.first(_lt(c.or_pos, 0) & _eq(c.or_ready, 1)) & _le(c.minute, 120))
rule("orb_vol_L", "opening_range", 1, "the opening range breakout up with the session's volume 1.5x usual so far", True)(
    lambda c: c.first(_gt(c.or_pos, 1) & _eq(c.or_ready, 1)) & _le(c.minute, 120) & _ge(c.cum_rvol, 1.5))
rule("orb_vol_S", "opening_range", -1, "the opening range breakdown with the session's volume 1.5x usual so far", True)(
    lambda c: c.first(_lt(c.or_pos, 0) & _eq(c.or_ready, 1)) & _le(c.minute, 120) & _ge(c.cum_rvol, 1.5))

# 4. VWAP
rule("vwap_reclaim_L", "vwap", 1, "back above VWAP after 6+ bars below, with Nifty up on the day", True)(
    lambda c: _gt(c.vwap_dist, 0) & _ge(c.bars_below_vwap, 6) & _gt(c.mkt_ret_open, 0))
rule("vwap_reject_S", "vwap", -1, "back below VWAP after 6+ bars above, with Nifty down on the day", True)(
    lambda c: _lt(c.vwap_dist, 0) & _ge(c.bars_above_vwap, 6) & _lt(c.mkt_ret_open, 0))
rule("vwap_revert_L", "vwap", 1, "2.5 ATR or more below VWAP with RSI 30 or less: back toward VWAP", True)(
    lambda c: c.rise(_le(c.vwap_dist, -2.5) & _le(c.rsi14, 30)))
rule("vwap_revert_S", "vwap", -1, "2.5 ATR or more above VWAP with RSI 70+: back toward VWAP", True)(
    lambda c: c.rise(_ge(c.vwap_dist, 2.5) & _ge(c.rsi14, 70)))

# 5. price action
rule("pin_low_L", "price_action", 1, "a long lower-wick bar that made the session's low")(lambda c: _eq(c.pin_low, 1) & _eq(c.made_sess_low, 1))
rule("pin_high_S", "price_action", -1, "a long upper-wick bar that made the session's high")(lambda c: _eq(c.pin_high, 1) & _eq(c.made_sess_high, 1))
rule("inside_break_L", "price_action", 1, "a break above an inside bar, EMAs not stacked down")(lambda c: _eq(c.inside_break_up, 1) & _ge(c.ema_stack, 0))
rule("inside_break_S", "price_action", -1, "a break below an inside bar, EMAs not stacked up")(lambda c: _eq(c.inside_break_down, 1) & _le(c.ema_stack, 0))

# 6. volatility
rule("squeeze_break_L", "volatility", 1, "a 20-bar breakout out of a squeeze (narrow Bollinger width, quiet ATR)")(
    lambda c: c.rise(_eq(c.breakout_20, 1) & _le(lag(c.bbw_rank), 0.2) & _lt(lag(c.compression), 0.75)))
rule("squeeze_break_S", "volatility", -1, "a 20-bar breakdown out of a squeeze")(
    lambda c: c.rise(_eq(c.breakdown_20, 1) & _le(lag(c.bbw_rank), 0.2) & _lt(lag(c.compression), 0.75)))
rule("expansion_L", "volatility", 1, "volatility expanding (5-bar ATR 1.5x the 20-bar) on a bar up 1 ATR")(
    lambda c: c.rise(_ge(c.compression, 1.5) & _ge(c.ret_1, 1.0)))
rule("expansion_S", "volatility", -1, "volatility expanding on a bar down 1 ATR")(lambda c: c.rise(_ge(c.compression, 1.5) & _le(c.ret_1, -1.0)))

# 7. momentum
rule("mom_open_L", "momentum", 1, "up 0.75 daily ATR from the open and rising over 12 bars, 10:15-13:15")(
    lambda c: c.rise(_ge(c.ret_open_datr, 0.75) & _gt(c.ret_12, 0) & _between(c.minute, 60, 240)))
rule("mom_open_S", "momentum", -1, "down 0.75 daily ATR from the open and falling over 12 bars, 10:15-13:15")(
    lambda c: c.rise(_le(c.ret_open_datr, -0.75) & _lt(c.ret_12, 0) & _between(c.minute, 60, 240)))
rule("rsi_revert_L", "momentum", 1, "RSI 20 or less and the bar closes up")(lambda c: c.rise(_le(c.rsi14, 20) & _gt(c.ret_1, 0)))
rule("rsi_revert_S", "momentum", -1, "RSI 80+ and the bar closes down")(lambda c: c.rise(_ge(c.rsi14, 80) & _lt(c.ret_1, 0)))

# 8. sector strength
rule("sector_lead_L", "sector", 1, "the sector up 0.75%+ and the stock in its top quarter, from 09:45", True)(
    lambda c: c.rise(_ge(c.get("sector_ret_open"), 0.75) & _ge(c.get("sector_rank"), 0.75) & _ge(c.minute, 30)))
rule("sector_lead_S", "sector", -1, "the sector down 0.75%+ and the stock in its bottom quarter, from 09:45", True)(
    lambda c: c.rise(_le(c.get("sector_ret_open"), -0.75) & _le(c.get("sector_rank"), 0.25) & _ge(c.minute, 30)))
rule("sector_catchup_L", "sector", 1, "the sector up 1%+, the stock up but in its bottom quarter: catching up", True)(
    lambda c: c.rise(_ge(c.get("sector_ret_open"), 1.0) & _le(c.get("sector_rank"), 0.25) & _gt(c.ret_open, 0) & _ge(c.minute, 30)))
rule("sector_catchdown_S", "sector", -1, "the sector down 1%+, the stock down but in its top quarter: catching down", True)(
    lambda c: c.rise(_le(c.get("sector_ret_open"), -1.0) & _ge(c.get("sector_rank"), 0.75) & _lt(c.ret_open, 0) & _ge(c.minute, 30)))

# 9. relative strength
rule("rs_L", "relative_strength", 1, "1%+ ahead of Nifty 50 since the open, Nifty up, from 09:45", True)(
    lambda c: c.rise(_ge(c.rs_open, 1.0) & _gt(c.mkt_ret_open, 0) & _ge(c.minute, 30)))
rule("rs_S", "relative_strength", -1, "1%+ behind Nifty 50 since the open, Nifty down, from 09:45", True)(
    lambda c: c.rise(_le(c.rs_open, -1.0) & _lt(c.mkt_ret_open, 0) & _ge(c.minute, 30)))
rule("rs_rank_L", "relative_strength", 1, "in the strongest 5% of all stocks against Nifty, half the market above VWAP", True)(
    lambda c: c.rise(_ge(c.get("rs_rank"), 0.95) & _ge(c.get("breadth_vwap"), 0.5) & _ge(c.minute, 30)))
rule("rs_rank_S", "relative_strength", -1, "in the weakest 5% of all stocks, half the market below VWAP", True)(
    lambda c: c.rise(_le(c.get("rs_rank"), 0.05) & _le(c.get("breadth_vwap"), 0.5) & _ge(c.minute, 30)))

# 10. gaps
rule("gap_go_L", "gaps", 1, "a gap up of 2%+ holding above the open at 09:30")(lambda c: c.at_minute(10) & _ge(c.gap_pct, 2) & _gt(c.ret_open, 0))
rule("gap_go_S", "gaps", -1, "a gap down of 2%+ staying below the open at 09:30")(lambda c: c.at_minute(10) & _le(c.gap_pct, -2) & _lt(c.ret_open, 0))
rule("gap_fade_S", "gaps", -1, "a gap up of 2%+ falling 0.5% below the open by 10:45, not yet filled")(
    lambda c: c.rise(_ge(c.gap_pct, 2) & _le(c.ret_open, -0.5) & _eq(c.gap_filled, 0) & _le(c.minute, 90)))
rule("gap_fade_L", "gaps", 1, "a gap down of 2%+ rising 0.5% above the open by 10:45, not yet filled")(
    lambda c: c.rise(_le(c.gap_pct, -2) & _ge(c.ret_open, 0.5) & _eq(c.gap_filled, 0) & _le(c.minute, 90)))

# 11. liquidity
rule("illiquid_revert_L", "liquidity", 1, "a less traded stock (under ₹10 crore a day) down 2.5%+ from the open after 10:15", True)(
    lambda c: c.rise(_le(c.value_cr, 10) & _le(c.ret_open, -2.5) & _ge(c.minute, 60)))
rule("illiquid_revert_S", "liquidity", -1, "a less traded stock up 2.5%+ from the open after 10:15", True)(
    lambda c: c.rise(_le(c.value_cr, 10) & _ge(c.ret_open, 2.5) & _ge(c.minute, 60)))
rule("liquid_surge_L", "liquidity", 1, "a heavily traded stock (₹200 crore+ a day) on 2x volume, a bar up 0.75 ATR", True)(
    lambda c: c.rise(_ge(c.value_cr, 200) & _ge(c.rvol_tod, 2) & _ge(c.ret_1, 0.75)))
rule("liquid_surge_S", "liquidity", -1, "a heavily traded stock on 2x volume, a bar down 0.75 ATR", True)(
    lambda c: c.rise(_ge(c.value_cr, 200) & _ge(c.rvol_tod, 2) & _le(c.ret_1, -0.75)))

# 12. timing
rule("late_mom_L", "timing", 1, "up 0.5%+ from the open at 14:45 with Nifty up: hold into the close")(
    lambda c: c.at_minute(325) & _ge(c.ret_open, 0.5) & _gt(c.mkt_ret_open, 0))
rule("late_mom_S", "timing", -1, "down 0.5%+ from the open at 14:45 with Nifty down: hold into the close")(
    lambda c: c.at_minute(325) & _le(c.ret_open, -0.5) & _lt(c.mkt_ret_open, 0))
rule("first_hour_L", "timing", 1, "a flat open (gap within 0.5%) at 09:30 when Nifty is above its 50-day EMA")(
    lambda c: c.at_minute(10) & _between(c.gap_pct, -0.5, 0.5) & _eq(c.mkt_trend, 1))
rule("first_hour_S", "timing", -1, "a flat open at 09:30 when Nifty is below its 50-day EMA")(
    lambda c: c.at_minute(10) & _between(c.gap_pct, -0.5, 0.5) & _eq(c.mkt_trend, -1))

# 13. regime
rule("highvix_revert_L", "regime", 1, "India VIX in its top 20% of the year, 2 ATR+ below VWAP: buy the stretch", True)(
    lambda c: c.rise(_ge(c.vix_rank, 0.8) & _le(c.vwap_dist, -2)))
rule("highvix_revert_S", "regime", -1, "India VIX in its top 20%, 2 ATR+ above VWAP: sell the stretch", True)(
    lambda c: c.rise(_ge(c.vix_rank, 0.8) & _ge(c.vwap_dist, 2)))
rule("calm_trend_L", "regime", 1, "India VIX in its bottom 30%, Nifty above its 50-day EMA, EMAs stacked up, a 20-bar breakout")(
    lambda c: c.rise(_le(c.vix_rank, 0.3) & _eq(c.mkt_trend, 1) & _eq(c.ema_stack, 1) & _eq(c.breakout_20, 1)))
rule("calm_trend_S", "regime", -1, "India VIX in its bottom 30%, Nifty below its 50-day EMA, EMAs stacked down, a 20-bar breakdown")(
    lambda c: c.rise(_le(c.vix_rank, 0.3) & _eq(c.mkt_trend, -1) & _eq(c.ema_stack, -1) & _eq(c.breakdown_20, 1)))

# 14. failed breakouts
rule("failed_bo_S", "failed_breakouts", -1, "a 20-bar breakout that fell back below its level within 6 bars")(lambda c: c.rise(_eq(c.failed_bo, 1)))
rule("failed_bd_L", "failed_breakouts", 1, "a 20-bar breakdown that came back above its level within 6 bars")(lambda c: c.rise(_eq(c.failed_bd, 1)))
rule("failed_or_S", "failed_breakouts", -1, "a close above the opening range high earlier, now back below it, by 12:15")(
    lambda c: c.first(_eq(c.failed_or_up, 1)) & _le(c.minute, 180))
rule("failed_or_L", "failed_breakouts", 1, "a close below the opening range low earlier, now back above it, by 12:15")(
    lambda c: c.first(_eq(c.failed_or_down, 1)) & _le(c.minute, 180))

LIBRARY: Dict[str, Hypothesis] = {h.id: h for h in H}
ABLATION_17 = ("ema_pullback_L", "ema_pullback_vol15_L", "ema_pullback_vol20_L", "ema_pullback_S", "ema_pullback_vol15_S", "ema_pullback_vol20_S")


def library_hash() -> str:
    src = inspect.getsource(inspect.getmodule(library_hash))
    return hashlib.sha256(src.encode()).hexdigest()


LIBRARY_HASH = library_hash()


def masks(f: Features, cross: Dict[str, np.ndarray], kind: str = "stocks") -> Dict[str, np.ndarray]:
    """Every rule's trigger bars (booleans) on one instrument."""
    c = Ctx(f, cross)
    out = {}
    for h in H:
        if kind != "stocks" and h.stocks_only:
            continue
        with np.errstate(invalid="ignore"):
            out[h.id] = np.asarray(h.rule(c), bool)
    return out
