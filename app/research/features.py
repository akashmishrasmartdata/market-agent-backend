"""
Feature Engineering Engine (P3.2).

Every feature is causal: its value at bar i uses bars up to and including bar i only (bar i's close is known when bar
i ends; a trade on it enters at the next bar's open), and daily values come from sessions before the bar's own.
tests/test_p3_research.py checks this for every feature by cutting the bars short (the values on the bars both runs
have must be identical).

Distances are in ATR (the entry chart's 14-bar Wilder ATR) or in daily ATR so stocks of any price compare.
Cross-sectional features (sector strength, ranks, breadth) need every stock at once: cross_section() adds them from
a panel of a few per-stock columns, at the same timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .store import IST_OFFSET, OPEN_MIN, Bars, day_of

# name: (research area, what it is)
FEATURES: Dict[str, tuple] = {
    "ema9_dist": ("ema", "close minus EMA 9, in ATR"),
    "ema21_dist": ("ema", "close minus EMA 21, in ATR"),
    "ema50_dist": ("ema", "close minus EMA 50, in ATR"),
    "ema200_dist": ("ema", "close minus EMA 200, in ATR"),
    "ema_stack": ("ema", "+1 when EMA 9 > 21 > 50 > 200, -1 when the reverse, else 0"),
    "ema21_slope": ("ema", "EMA 21's change over 3 bars, in ATR per bar"),
    "ema_cross": ("ema", "+1 the bar EMA 9 crosses above EMA 21, -1 below, else 0"),
    "pullback_ema21": ("ema", "lowest low of the last 3 bars minus EMA 21, in ATR (a long pullback near the EMA is small)"),
    "rally_ema21": ("ema", "highest high of the last 3 bars minus EMA 21, in ATR"),
    "rvol_tod": ("volume", "this bar's volume over the average at the same time of day in the previous 20 sessions"),
    "cum_rvol": ("volume", "the session's volume so far over the average so far at this time in the previous 20 sessions"),
    "vol_z20": ("volume", "this bar's volume, z-score against the previous 20 bars"),
    "vwap_dist": ("vwap", "close minus the session VWAP, in ATR"),
    "vwap_slope": ("vwap", "VWAP's change over 6 bars, in ATR"),
    "above_vwap_share": ("vwap", "share of the session's bars so far that closed above VWAP"),
    "bars_below_vwap": ("vwap", "bars in a row (before this one) that closed below VWAP"),
    "bars_above_vwap": ("vwap", "bars in a row (before this one) that closed above VWAP"),
    "ret_1": ("momentum", "the last bar's move, in ATR"),
    "ret_3": ("momentum", "the move over 3 bars, in ATR"),
    "ret_12": ("momentum", "the move over 12 bars, in ATR"),
    "rsi14": ("momentum", "RSI 14 (Wilder)"),
    "ret_open": ("momentum", "the move since the session's open, %"),
    "ret_open_datr": ("momentum", "the move since the session's open, in daily ATR"),
    "atr_pct": ("volatility", "ATR as % of the price"),
    "compression": ("volatility", "5-bar ATR over 20-bar ATR (below 1: quieter than usual)"),
    "bbw_rank": ("volatility", "Bollinger width's rank among the last 500 bars (0 narrowest)"),
    "day_range_adr": ("volatility", "the session's range so far over the average daily range of the previous 20 sessions"),
    "rv20_daily": ("volatility", "realised volatility of the previous 20 daily returns, annualised %"),
    "hh_hl": ("structure", "higher highs and higher lows minus lower ones over the last 5 bars (-10..10)"),
    "dist_pdh": ("structure", "close minus the previous session's high, in ATR"),
    "dist_pdl": ("structure", "close minus the previous session's low, in ATR"),
    "dist_sess_high": ("structure", "the session's high so far minus the close, in ATR"),
    "dist_sess_low": ("structure", "close minus the session's low so far, in ATR"),
    "breakout_20": ("structure", "1 when the close is above the highest high of the previous 20 bars"),
    "breakdown_20": ("structure", "1 when the close is below the lowest low of the previous 20 bars"),
    "or_pos": ("opening_range", "where the close is in the first 15 minutes' range (0 low, 1 high; outside beyond)"),
    "or_width_datr": ("opening_range", "the first 15 minutes' range in daily ATR"),
    "or_ready": ("opening_range", "1 once the first 15 minutes are over"),
    "gap_pct": ("gaps", "the open over the previous close, %"),
    "gap_datr": ("gaps", "the gap in daily ATR"),
    "gap_filled": ("gaps", "1 once the price has been back to the previous close this session"),
    "rs_open": ("relative_strength", "the move since the open minus Nifty 50's, %"),
    "rs_12": ("relative_strength", "the move over 12 bars minus Nifty 50's, %"),
    "beta60": ("relative_strength", "beta to Nifty 50 over the previous 60 daily returns"),
    "value_cr": ("liquidity", "median daily traded value of the previous 20 sessions, crore rupees"),
    "amihud": ("liquidity", "Amihud illiquidity of the previous 20 sessions (|return| per crore traded, x1000)"),
    "spread_bps": ("liquidity", "estimated bid-ask spread from the previous 20 daily bars (Abdi-Ranaldo), basis points"),
    "zero_vol_share": ("liquidity", "share of the previous 75 bars with no volume"),
    "minute": ("timing", "minutes since 09:15"),
    "dow": ("timing", "day of the week (0 Monday)"),
    "days_to_expiry": ("timing", "sessions to the monthly index F&O expiry"),
    "mkt_ret_open": ("regime", "Nifty 50's move since the open, %"),
    "mkt_trend": ("regime", "+1 when Nifty 50 closed above its 50-day EMA the session before, else -1"),
    "mkt_rv_rank": ("regime", "Nifty 50's 20-day realised volatility, rank in the previous 250 sessions"),
    "vix": ("regime", "India VIX at the previous close"),
    "vix_rank": ("regime", "India VIX's rank in the previous 250 sessions"),
    "failed_bo": ("failed_breakouts", "1 when a close above the 20-bar high in the last 6 bars is now back below that level"),
    "failed_bd": ("failed_breakouts", "1 when a close below the 20-bar low in the last 6 bars is now back above that level"),
    "failed_or_up": ("failed_breakouts", "1 when the session closed above the opening range high earlier and is now back below it"),
    "failed_or_down": ("failed_breakouts", "1 when the session closed below the opening range low earlier and is now back above it"),
    "pin_low": ("price_action", "1 for a long lower wick bar (wick 60%+ of a range of 1+ ATR, close in the top 30%)"),
    "pin_high": ("price_action", "1 for a long upper wick bar"),
    "made_sess_low": ("price_action", "1 when this bar's low is the session's lowest so far"),
    "made_sess_high": ("price_action", "1 when this bar's high is the session's highest so far"),
    "inside_break_up": ("price_action", "1 when the bar breaks above an inside bar's high"),
    "inside_break_down": ("price_action", "1 when the bar breaks below an inside bar's low"),
}
CROSS = {
    "sector_ret_open": ("sector", "the stock's sector (without the stock) since the open, %"),
    "sector_rank": ("sector", "the stock's rank in its sector since the open (0 weakest, 1 strongest)"),
    "rs_rank": ("relative_strength", "the stock's rank among all stocks by its move since the open relative to Nifty 50"),
    "breadth_vwap": ("regime", "share of all stocks above their session VWAP"),
}
AREAS = ("ema_volume", "rvol", "opening_range", "vwap", "price_action", "volatility", "momentum", "sector", "relative_strength", "gaps",
         "liquidity", "timing", "regime", "failed_breakouts")


@dataclass
class Features:
    symbol: str
    bars: Bars
    atr: np.ndarray
    datr: np.ndarray  # daily ATR (previous sessions) at each bar
    slot: np.ndarray  # bar of the session from 09:15 (0, 1, ...)
    sid: np.ndarray  # session number of each bar (0, 1, ... within these bars)
    x: Dict[str, np.ndarray] = field(default_factory=dict)

    def __getitem__(self, k: str) -> np.ndarray:
        return self.x[k]

    @property
    def n(self) -> int:
        return self.bars.n


def _s(x) -> pd.Series:
    return pd.Series(np.asarray(x, dtype=float))


def ema(x, n: int) -> np.ndarray:
    return _s(x).ewm(span=n, adjust=False, min_periods=n).mean().to_numpy()


def wilder(x, n: int) -> np.ndarray:
    return _s(x).ewm(alpha=1 / n, adjust=False, min_periods=n).mean().to_numpy()


def roll(x, n: int, how: str = "mean", minp: Optional[int] = None) -> np.ndarray:
    r = _s(x).rolling(n, min_periods=minp or n)
    return getattr(r, how)().to_numpy()


def roll_rank(x, n: int) -> np.ndarray:
    """The last value's percentile rank within the window ending at it (0..1)."""
    return _s(x).rolling(n, min_periods=max(n // 2, 2)).rank(pct=True).to_numpy()


def lag(x, k: int = 1) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.full_like(x, np.nan)
    if k < len(x):
        out[k:] = x[:-k] if k else x
    return out


def _true_range(h, l, c) -> np.ndarray:  # noqa: E741
    pc = lag(c)
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    tr[0] = h[0] - l[0]
    return tr


def _daily_at(d: Bars, days: np.ndarray, values: np.ndarray) -> np.ndarray:
    """A daily series' value from the last session before each day (NaN when none)."""
    k = np.searchsorted(d.day, days, side="left") - 1
    out = np.full(len(days), np.nan)
    ok = k >= 0
    out[ok] = values[k[ok]]
    return out


def _streak(flag: np.ndarray, sid: np.ndarray) -> np.ndarray:
    """Bars in a row before this one (same session) where flag was true."""
    f = flag.astype(np.int64)
    out = np.zeros(len(f))
    run = 0
    for i in range(len(f)):
        if i and sid[i] != sid[i - 1]:
            run = 0
        out[i] = run
        run = run + 1 if f[i] else 0
    return out


def expiries(calendar: Sequence[int]) -> np.ndarray:
    """Monthly index F&O expiry sessions: the last Thursday of the month until Aug 2025, the last Tuesday from Sep 2025
    (moved to the session before when it is a holiday)."""
    cal = np.asarray(sorted(calendar), dtype=np.int64)
    if not len(cal):
        return cal
    out = []
    first = pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(cal[0]))
    last = pd.Timestamp("1970-01-01") + pd.Timedelta(days=int(cal[-1]))
    for m in pd.period_range(first, last + pd.offsets.MonthEnd(1), freq="M"):
        wd = 1 if (m.year, m.month) >= (2025, 9) else 3  # Tuesday / Thursday
        end = m.end_time.normalize()
        d = end - pd.Timedelta(days=(end.weekday() - wd) % 7)
        dn = int((d - pd.Timestamp("1970-01-01")).days)
        k = int(np.searchsorted(cal, dn, side="right")) - 1
        if k >= 0 and cal[k] >= dn - 6:
            out.append(int(cal[k]))
    return np.unique(np.asarray(out, dtype=np.int64))


def compute(b: Bars, daily: Bars, market: Optional[Bars] = None, market_daily: Optional[Bars] = None, vix_daily: Optional[Bars] = None,
            calendar: Optional[Sequence[int]] = None) -> Features:
    """Every per-stock feature of FEATURES on bars `b` (one entry chart, e.g. 5-minute)."""
    n = b.n
    o, h, l, c, v = b.o, b.h, b.l, b.c, b.v  # noqa: E741
    day = b.day
    mins = b.minutes
    slot = (b.minute - OPEN_MIN) // mins
    starts = np.r_[0, np.flatnonzero(np.diff(day)) + 1] if n else np.zeros(0, int)
    sid = np.cumsum(np.r_[0, (np.diff(day) != 0).astype(int)]) if n else np.zeros(0, int)
    first = starts[sid] if n else np.zeros(0, int)
    x: Dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        tr = _true_range(h, l, c)
        atr = wilder(tr, 14)
        # daily context (sessions before the bar's own)
        dtr = _true_range(daily.h, daily.l, daily.c) if daily.n else np.zeros(0)
        datr_d = wilder(dtr, 14) if daily.n else np.zeros(0)
        datr = _daily_at(daily, day, datr_d) if daily.n else np.full(n, np.nan)
        prev_close = _daily_at(daily, day, daily.c) if daily.n else np.full(n, np.nan)
        prev_high = _daily_at(daily, day, daily.h) if daily.n else np.full(n, np.nan)
        prev_low = _daily_at(daily, day, daily.l) if daily.n else np.full(n, np.nan)
        # EMA
        e9, e21, e50, e200 = ema(c, 9), ema(c, 21), ema(c, 50), ema(c, 200)
        x["ema9_dist"], x["ema21_dist"] = (c - e9) / atr, (c - e21) / atr
        x["ema50_dist"], x["ema200_dist"] = (c - e50) / atr, (c - e200) / atr
        up = (e9 > e21) & (e21 > e50) & (e50 > e200)
        dn = (e9 < e21) & (e21 < e50) & (e50 < e200)
        x["ema_stack"] = np.where(up, 1.0, np.where(dn, -1.0, 0.0))
        x["ema_stack"][np.isnan(e200)] = np.nan
        x["ema21_slope"] = (e21 - lag(e21, 3)) / atr / 3
        above = (e9 > e21).astype(float)
        pa = lag(above)
        x["ema_cross"] = np.where((above == 1) & (pa == 0), 1.0, np.where((above == 0) & (pa == 1), -1.0, 0.0))
        x["ema_cross"][np.isnan(e21) | np.isnan(lag(e21))] = np.nan
        x["pullback_ema21"] = (roll(l, 3, "min") - e21) / atr
        x["rally_ema21"] = (roll(h, 3, "max") - e21) / atr
        # volume by time of day
        slots = int(375 // mins)
        ns = int(sid[-1]) + 1 if n else 0
        M = np.full((ns, slots), np.nan)
        ok = (slot >= 0) & (slot < slots)
        M[sid[ok], slot[ok]] = v[ok]
        avg = pd.DataFrame(M).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        C = np.cumsum(np.nan_to_num(M), axis=1)
        C[np.isnan(M)] = np.nan
        avg_c = pd.DataFrame(C).rolling(20, min_periods=10).mean().shift(1).to_numpy()
        x["rvol_tod"] = np.full(n, np.nan)
        x["cum_rvol"] = np.full(n, np.nan)
        cumv = pd.Series(v).groupby(sid).cumsum().to_numpy()
        x["rvol_tod"][ok] = v[ok] / avg[sid[ok], slot[ok]]
        x["cum_rvol"][ok] = np.asarray(cumv)[ok] / avg_c[sid[ok], slot[ok]]
        if not b.v.any():
            x["rvol_tod"][:] = np.nan
            x["cum_rvol"][:] = np.nan
        x["vol_z20"] = (v - lag(roll(v, 20), 1)) / lag(roll(v, 20, "std"), 1)
        # VWAP (none for an index: no volume)
        tp = (h + l + c) / 3
        cpv = pd.Series(tp * v).groupby(sid).cumsum().to_numpy()
        cv = np.asarray(cumv, dtype=float)
        vwap = np.where(cv > 0, cpv / np.where(cv > 0, cv, 1), np.nan)
        x["vwap_dist"] = (c - vwap) / atr
        x["vwap_slope"] = np.where(sid == lag(sid, 6), (vwap - lag(vwap, 6)) / atr, np.nan)
        av = (c > vwap).astype(float)
        av[np.isnan(vwap)] = np.nan
        x["above_vwap_share"] = pd.Series(av).groupby(sid).cumsum().to_numpy() / (np.arange(n) - first + 1)
        x["bars_below_vwap"] = _streak(c < vwap, sid)
        x["bars_above_vwap"] = _streak(c > vwap, sid)
        if np.isnan(vwap).all():
            for k in ("bars_below_vwap", "bars_above_vwap", "above_vwap_share"):
                x[k][:] = np.nan
        # momentum
        x["ret_1"] = (c - lag(c, 1)) / atr
        x["ret_3"] = (c - lag(c, 3)) / atr
        x["ret_12"] = (c - lag(c, 12)) / atr
        d1 = np.diff(c, prepend=np.nan)
        gain, loss = wilder(np.where(d1 > 0, d1, 0.0)[1:], 14), wilder(np.where(d1 < 0, -d1, 0.0)[1:], 14)
        rsi = np.r_[np.nan, 100 - 100 / (1 + gain / loss)]
        rsi[np.r_[False, (loss == 0) & (gain > 0)]] = 100.0
        x["rsi14"] = rsi
        sess_open = o[first]
        x["ret_open"] = (c / sess_open - 1) * 100
        x["ret_open_datr"] = (c - sess_open) / datr
        # volatility
        x["atr_pct"] = atr / c * 100
        x["compression"] = roll(tr, 5) / roll(tr, 20)
        sd20 = roll(c, 20, "std")
        x["bbw_rank"] = roll_rank(4 * sd20 / roll(c, 20), 500)
        shi = pd.Series(h).groupby(sid).cummax().to_numpy()
        slo = pd.Series(l).groupby(sid).cummin().to_numpy()
        adr = _daily_at(daily, day, roll(daily.h - daily.l, 20)) if daily.n else np.full(n, np.nan)
        x["day_range_adr"] = (shi - slo) / adr
        dret = np.diff(np.log(daily.c), prepend=np.nan) if daily.n else np.zeros(0)
        x["rv20_daily"] = _daily_at(daily, day, roll(dret, 20, "std") * np.sqrt(252) * 100) if daily.n else np.full(n, np.nan)
        # structure
        hu = np.sign(np.diff(h, prepend=np.nan))
        lu = np.sign(np.diff(l, prepend=np.nan))
        x["hh_hl"] = roll(np.nan_to_num(hu) + np.nan_to_num(lu), 5, "sum")
        x["dist_pdh"] = (c - prev_high) / atr
        x["dist_pdl"] = (c - prev_low) / atr
        x["dist_sess_high"] = (shi - c) / atr
        x["dist_sess_low"] = (c - slo) / atr
        hi20, lo20 = lag(roll(h, 20, "max"), 1), lag(roll(l, 20, "min"), 1)
        x["breakout_20"] = np.where(np.isnan(hi20), np.nan, (c > hi20).astype(float))
        x["breakdown_20"] = np.where(np.isnan(lo20), np.nan, (c < lo20).astype(float))
        # opening range: the first 15 minutes
        or_n = max(1, 15 // mins)
        in_or = slot < or_n
        # (every opening-range bar comes before slot or_n - 1, so the session's value is known from then on)
        orh = np.where(slot >= or_n - 1, pd.Series(np.where(in_or, h, np.nan)).groupby(sid).transform("max").to_numpy(), np.nan)
        orl = np.where(slot >= or_n - 1, pd.Series(np.where(in_or, l, np.nan)).groupby(sid).transform("min").to_numpy(), np.nan)
        ready = slot >= or_n
        x["or_ready"] = ready.astype(float)
        x["or_pos"] = np.where(ready, (c - orl) / (orh - orl), np.nan)
        x["or_width_datr"] = np.where(ready | (slot == or_n - 1), (orh - orl) / datr, np.nan)
        # gaps
        x["gap_pct"] = (sess_open / prev_close - 1) * 100
        x["gap_datr"] = (sess_open - prev_close) / datr
        touched = np.where(sess_open >= prev_close, slo <= prev_close, shi >= prev_close)
        x["gap_filled"] = np.where(np.isnan(prev_close), np.nan, touched.astype(float))
        # liquidity (previous sessions)
        if daily.n:
            val = daily.c * daily.v / 1e7
            x["value_cr"] = _daily_at(daily, day, roll(val, 20, "median"))
            x["amihud"] = _daily_at(daily, day, roll(np.abs(dret) / np.where(val > 0, val, np.nan), 20, "mean", 10) * 1000)
            mid = np.log((daily.h + daily.l) / 2)
            lc = np.log(daily.c)
            prod = (lc - mid) * (lc - np.r_[mid[1:], np.nan])  # Abdi-Ranaldo: (c_t - eta_t)(c_t - eta_t+1), known at t+1's close
            s2 = roll(lag(prod, 1), 20, "mean", 10)  # lag: the pair (t-1, t) is known at t's close
            x["spread_bps"] = _daily_at(daily, day, np.sqrt(np.maximum(4 * s2, 0)) * 1e4)
        else:
            x["value_cr"] = x["amihud"] = x["spread_bps"] = np.full(n, np.nan)
        x["zero_vol_share"] = lag(roll((v <= 0).astype(float), 75), 1)
        # timing
        x["minute"] = (b.minute - OPEN_MIN).astype(float)
        x["dow"] = ((day + 3) % 7).astype(float)
        if calendar is not None and len(calendar):
            cal = np.asarray(sorted(calendar), dtype=np.int64)
            ex = expiries(cal)
            pos = np.searchsorted(cal, day)
            nxt = np.searchsorted(ex, day)
            x["days_to_expiry"] = np.where(nxt < len(ex), np.searchsorted(cal, ex[np.minimum(nxt, len(ex) - 1)]) - pos, np.nan).astype(float)
        else:
            x["days_to_expiry"] = np.full(n, np.nan)
        # market and regime
        x["mkt_ret_open"] = np.full(n, np.nan)
        x["rs_open"] = np.full(n, np.nan)
        x["rs_12"] = np.full(n, np.nan)
        if market is not None and market.n:
            k = np.searchsorted(market.t, b.t)
            k = np.minimum(k, market.n - 1)
            same = market.t[k] == b.t
            mday = market.day
            mst = np.r_[0, np.flatnonzero(np.diff(mday)) + 1]
            msid = np.cumsum(np.r_[0, (np.diff(mday) != 0).astype(int)])
            mopen = market.o[mst[msid]]
            mro = (market.c / mopen - 1) * 100
            m12 = (market.c / lag(market.c, 12) - 1) * 100
            x["mkt_ret_open"] = np.where(same, mro[k], np.nan)
            x["rs_open"] = x["ret_open"] - x["mkt_ret_open"]
            x["rs_12"] = (c / lag(c, 12) - 1) * 100 - np.where(same, m12[k], np.nan)
        x["mkt_trend"] = x["mkt_rv_rank"] = x["beta60"] = np.full(n, np.nan)
        if market_daily is not None and market_daily.n:
            md = market_daily
            mtr = np.where(md.c > ema(md.c, 50), 1.0, -1.0)
            mtr[np.isnan(ema(md.c, 50))] = np.nan
            x["mkt_trend"] = _daily_at(md, day, mtr)
            mret = np.diff(np.log(md.c), prepend=np.nan)
            x["mkt_rv_rank"] = _daily_at(md, day, roll_rank(roll(mret, 20, "std"), 250))
            if daily.n:
                s_ret = pd.Series(dret, index=daily.day)
                m_ret = pd.Series(mret, index=md.day)
                j = pd.concat([s_ret, m_ret], axis=1, join="inner").dropna()
                if len(j) > 60:
                    cov = j.iloc[:, 0].rolling(60).cov(j.iloc[:, 1])
                    var = j.iloc[:, 1].rolling(60).var()
                    beta = (cov / var)
                    bd = Bars("beta", j.index.to_numpy() * 86400 - IST_OFFSET + 3600, *(np.zeros(len(j)),) * 5, 1440)
                    x["beta60"] = _daily_at(bd, day, beta.to_numpy())
        x["vix"] = x["vix_rank"] = np.full(n, np.nan)
        if vix_daily is not None and vix_daily.n:
            x["vix"] = _daily_at(vix_daily, day, vix_daily.c)
            x["vix_rank"] = _daily_at(vix_daily, day, roll_rank(vix_daily.c, 250))
        # failed breakouts
        bo = x["breakout_20"] == 1
        bd = x["breakdown_20"] == 1
        x["failed_bo"] = _failed(bo, hi20, c, sid, below=True)
        x["failed_bd"] = _failed(bd, lo20, c, sid, below=False)
        was_up = pd.Series(ready & (c > orh)).groupby(sid).cummax().to_numpy().astype(bool)
        was_dn = pd.Series(ready & (c < orl)).groupby(sid).cummax().to_numpy().astype(bool)
        x["failed_or_up"] = (ready & was_up & (c < orh)).astype(float)
        x["failed_or_down"] = (ready & was_dn & (c > orl)).astype(float)
        # price action
        rng = h - l
        lw = np.minimum(o, c) - l
        uw = h - np.maximum(o, c)
        big = rng >= atr
        x["pin_low"] = (big & (lw >= 0.6 * rng) & (c >= l + 0.7 * rng)).astype(float)
        x["pin_high"] = (big & (uw >= 0.6 * rng) & (c <= h - 0.7 * rng)).astype(float)
        x["made_sess_low"] = (l <= slo).astype(float)
        x["made_sess_high"] = (h >= shi).astype(float)
        inside_prev = (lag(h) <= lag(h, 2)) & (lag(l) >= lag(l, 2))
        x["inside_break_up"] = (inside_prev & (c > lag(h)) & (sid == lag(sid, 2))).astype(float)
        x["inside_break_down"] = (inside_prev & (c < lag(l)) & (sid == lag(sid, 2))).astype(float)
    for k in x:
        x[k] = np.asarray(x[k], dtype=float)
        x[k][~np.isfinite(x[k])] = np.nan
    return Features(b.symbol, b, atr, datr, slot, sid, x)


def _failed(flag: np.ndarray, level: np.ndarray, c: np.ndarray, sid: np.ndarray, below: bool, within: int = 6) -> np.ndarray:
    """1 when a breakout (flag) in the last `within` bars of this session has its level crossed back."""
    n = len(c)
    out = np.zeros(n)
    last_i, last_lv = -10**9, np.nan
    for i in range(n):
        if i and sid[i] != sid[i - 1]:
            last_i, last_lv = -10**9, np.nan
        if 0 < i - last_i <= within and (c[i] < last_lv if below else c[i] > last_lv):
            out[i] = 1.0
        if flag[i]:
            last_i, last_lv = i, level[i]
    return out


# --- cross-section -------------------------------------------------------------------------------------------------------

PANEL_COLS = ("ret_open", "rs_open", "vwap_dist")


def panel_rows(f: Features) -> np.ndarray:
    """The per-stock columns cross_section() needs: (n, 3) float32, with the bars' times."""
    return np.column_stack([f.x[k] for k in PANEL_COLS]).astype(np.float32)


def cross_section(times: Dict[str, np.ndarray], cols: Dict[str, np.ndarray], sectors: Dict[str, str]) -> Dict[str, Dict[str, np.ndarray]]:
    """Sector strength without the stock itself, rank in its sector, rank among all by relative strength, and breadth
    (share above VWAP), at each stock's own bar times. Every value uses the other stocks' bars of the same time."""
    syms = sorted(times)
    grid = np.unique(np.concatenate([times[s] for s in syms])) if syms else np.zeros(0, np.int64)
    T, S = len(grid), len(syms)
    P = np.full((S, T, len(PANEL_COLS)), np.nan, dtype=np.float32)
    pos = {}
    for i, s in enumerate(syms):
        p = np.searchsorted(grid, times[s])
        pos[s] = p
        P[i, p] = cols[s]
    ro, rs, vd = P[:, :, 0], P[:, :, 1], P[:, :, 2]
    have = ~np.isnan(vd)
    breadth = np.where(have.sum(0) > 0, (vd > 0).sum(0) / np.maximum(have.sum(0), 1), np.nan)
    rs_rank = _col_rank(rs)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    sec_of = np.array([sectors.get(s, "Other") for s in syms])
    sec_mean = np.full((S, T), np.nan, dtype=np.float32)
    sec_rank = np.full((S, T), np.nan, dtype=np.float32)
    for sec in np.unique(sec_of):
        idx = np.flatnonzero(sec_of == sec)
        block = ro[idx]
        cnt = (~np.isnan(block)).sum(0)
        tot = np.nansum(block, axis=0)
        for j, i in enumerate(idx):
            own = block[j]
            m = ~np.isnan(own)
            k = cnt - m
            sec_mean[i] = np.where(k > 0, (tot - np.where(m, own, 0)) / np.maximum(k, 1), np.nan)
        sec_rank[idx] = _col_rank(block) if len(idx) > 1 else np.nan
    for i, s in enumerate(syms):
        p = pos[s]
        out[s] = {"sector_ret_open": sec_mean[i, p].astype(float), "sector_rank": sec_rank[i, p].astype(float),
                  "rs_rank": rs_rank[i, p].astype(float), "breadth_vwap": breadth[p].astype(float)}
    return out


def _col_rank(a: np.ndarray) -> np.ndarray:
    """Rank of each value within its column (0 lowest, 1 highest), NaN stays NaN."""
    S, T = a.shape
    if S < 2:
        return np.full(a.shape, np.nan, dtype=np.float32)
    filled = np.where(np.isnan(a), np.inf, a)
    order = np.argsort(filled, axis=0, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(S)[:, None].repeat(T, 1), axis=0)
    cnt = (~np.isnan(a)).sum(0)
    out = np.where(np.isnan(a), np.nan, ranks / np.maximum(cnt - 1, 1)).astype(np.float32)
    out[:, cnt < 2] = np.nan
    return out


MODEL_FEATURES: List[str] = [k for k in FEATURES if k not in ("or_ready",)] + list(CROSS)
