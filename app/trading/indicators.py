"""
Technical indicators for intraday trading: the ones traders use, computed on a Frame of bars. Every value at bar t uses
only bars up to t (no look-ahead): channels and swing levels that need later bars are defined on earlier ones (a
Donchian channel is the range of the bars *before* t; a swing high counts only once the bars after it have printed).

Each indicator is registered with its parameters and outputs (REGISTRY), so a strategy can name any of them and the
dashboard can list them. Indices have no volume of their own: their frame carries the front futures contract's volume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

IST_OFFSET = 19800  # seconds east of UTC
SESSION_OPEN_MIN, SESSION_CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30
DAY_MINUTES = SESSION_CLOSE_MIN - SESSION_OPEN_MIN  # 375: a "1d" bar is the whole session
SESSION_OPEN = 9 * 60 + 15  # NSE, minutes after midnight IST
SESSION_CLOSE = 15 * 60 + 30

Arr = np.ndarray


# --- the frame --------------------------------------------------------------------------------------------------------


class Frame:
    """Bars of one instrument at one interval, oldest first: [epoch s, open, high, low, close, volume]. Indicator
    values are computed once and kept (get)."""

    def __init__(self, bars: Sequence[Sequence[float]], interval_minutes: int, symbol: str = "") -> None:
        a = np.asarray(bars, dtype=float).reshape(-1, 6) if len(bars) else np.zeros((0, 6))
        self.symbol = symbol
        self.interval = int(interval_minutes)
        self.t = a[:, 0].astype(np.int64)
        self.open, self.high, self.low, self.close, self.volume = (a[:, i] for i in range(1, 6))
        self.n = len(self.t)
        local = self.t + IST_OFFSET
        self.day = local // 86400  # IST day number
        self.minute = (local % 86400) // 60  # minute of the day, IST
        self._cache: Dict[tuple, Dict[str, Arr]] = {}
        self._higher: Dict[int, Tuple["Frame", Arr]] = {}
        self.has_volume = bool(self.n and np.nansum(self.volume) > 0)

    def get(self, ind: str, params: Optional[dict] = None, out: Optional[str] = None) -> Arr:
        spec = REGISTRY.get(ind)
        if spec is None:
            raise KeyError(f"unknown indicator: {ind}")
        p = spec.resolve(params or {})
        key = (ind, tuple(sorted(p.items())))
        if key not in self._cache:
            with np.errstate(divide="ignore", invalid="ignore"):
                res = spec.fn(self, **p)
            self._cache[key] = {k: np.asarray(v, dtype=float) for k, v in res.items()}
        res = self._cache[key]
        name = out or spec.outputs[0][0]
        if name not in res:
            raise KeyError(f"{ind} has no output {name!r} (it has {', '.join(res)})")
        return res[name]

    def last(self, ind: str, params: Optional[dict] = None, out: Optional[str] = None, at: int = -1) -> Optional[float]:
        if not self.n:
            return None
        v = self.get(ind, params, out)[at]
        return None if not np.isfinite(v) else float(v)

    def higher(self, minutes: int) -> Tuple["Frame", Arr]:
        """These bars combined into a longer interval (aligned to 09:15; DAY_MINUTES or more = the whole day), and for
        each of these bars the index of the last longer bar that had finished by its close (-1 = none yet). A rule on
        the 15-minute chart is read at a 5-minute bar from the last finished 15-minute bar, never the one still forming."""
        hit = self._higher.get(minutes)
        if hit is not None:
            return hit
        if not self.n:
            out = (Frame([], minutes, self.symbol), np.zeros(0, np.int64))
            self._higher[minutes] = out
            return out
        whole_day = minutes >= DAY_MINUTES
        k = np.zeros(self.n, np.int64) if whole_day else np.floor_divide(self.minute - SESSION_OPEN_MIN, minutes)
        key = self.day * 10000 + k
        new = np.r_[True, key[1:] != key[:-1]]
        gid = np.cumsum(new) - 1
        starts = np.flatnonzero(new)
        ends = np.r_[starts[1:], self.n] - 1
        start_min = np.full(len(starts), SESSION_OPEN_MIN) if whole_day else SESSION_OPEN_MIN + k[starts] * minutes
        end_min = np.full(len(starts), SESSION_CLOSE_MIN) if whole_day else np.minimum(start_min + minutes, SESSION_CLOSE_MIN)
        t = self.day[starts] * 86400 + start_min * 60 - IST_OFFSET
        with np.errstate(invalid="ignore"):
            bars = np.column_stack([
                t.astype(float), self.open[starts], np.fmax.reduceat(self.high, starts), np.fmin.reduceat(self.low, starts),
                self.close[ends], np.add.reduceat(np.nan_to_num(self.volume), starts),
            ])
        finished = self.minute + self.interval >= end_min[gid]
        idx = np.where(finished, gid, gid - 1).astype(np.int64)
        out = (Frame(bars, minutes, self.symbol), idx)
        self._higher[minutes] = out
        return out

    def day_starts(self) -> Arr:
        """Index of each bar's first bar of its day."""
        first = np.r_[True, self.day[1:] != self.day[:-1]] if self.n else np.zeros(0, bool)
        idx = np.where(first, np.arange(self.n), 0)
        return np.maximum.accumulate(idx) if self.n else idx


# --- helpers ------------------------------------------------------------------------------------------------------------


def _s(x: Arr) -> pd.Series:
    return pd.Series(x, dtype=float)


def _src(f: Frame, source: str) -> Arr:
    return {
        "close": f.close, "open": f.open, "high": f.high, "low": f.low, "volume": f.volume,
        "hl2": (f.high + f.low) / 2, "hlc3": (f.high + f.low + f.close) / 3, "ohlc4": (f.open + f.high + f.low + f.close) / 4,
    }[source]


def sma(x: Arr, n: int) -> Arr:
    return _s(x).rolling(n, min_periods=n).mean().values


def _seeded(x: Arr, n: int, alpha: float) -> Arr:
    """An exponential average that starts from the simple average of its first n values and is unknown (NaN) before
    that, as TA-Lib's EMA and Wilder's (and TradingView's) RMA do. Started from the first value instead, the early
    values leaned on that one bar: on real 5-minute bars RSI was up to 38 points off and ADX 66 at their first values."""
    s = _s(x)
    first = s.first_valid_index()
    out = np.full(len(x), np.nan)
    if first is None or len(x) - first < n:
        return out
    w = s.iloc[first + n - 1:].copy()
    w.iloc[0] = s.iloc[first:first + n].mean()
    out[first + n - 1:] = w.ewm(alpha=alpha, adjust=False).mean().values
    return out


def ema(x: Arr, n: int) -> Arr:
    return _seeded(x, n, 2 / (n + 1))


def rma(x: Arr, n: int) -> Arr:
    """Wilder's smoothing (RSI, ATR, ADX)."""
    return _seeded(x, n, 1 / n)


def change(x: Arr) -> Arr:
    """Bar-to-bar change, NaN on the first bar. A change within float rounding is 0, as in TA-Lib: prices sit on a tick
    grid, so a derived price such as (H+L+C)/3 that did not move can still differ in its last bit, and its sign then
    sent a whole bar's money flow the wrong way."""
    d = np.diff(x, prepend=np.nan)
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(d) <= 1e-9 * np.abs(x), 0.0, d)


def wma(x: Arr, n: int) -> Arr:
    w = np.arange(1, n + 1, dtype=float)
    return _s(x).rolling(n, min_periods=n).apply(lambda v: float(np.dot(v, w) / w.sum()), raw=True).values


def shift(x: Arr, k: int = 1) -> Arr:
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[: len(x) - k]
    return out


def true_range(f: Frame) -> Arr:
    pc = shift(f.close)
    tr = np.maximum(f.high - f.low, np.maximum(np.abs(f.high - pc), np.abs(f.low - pc)))
    tr[0:1] = (f.high - f.low)[0:1]
    return tr


def atr(f: Frame, n: int = 14) -> Arr:
    return rma(true_range(f), n)


def linreg_end(x: Arr, n: int) -> Arr:
    """The least-squares line through the last n values, at the last of them (TradingView's ta.linreg(x, n, 0)); NaN
    while any of them is."""
    out = np.full(len(x), np.nan)
    if n < 1 or len(x) < n:
        return out
    w = np.lib.stride_tricks.sliding_window_view(np.asarray(x, dtype=float), n)
    idx = np.arange(n, dtype=float) - (n - 1) / 2
    den = float((idx * idx).sum()) or 1.0
    out[n - 1:] = w.mean(axis=1) + (w @ idx) / den * idx[-1]
    return out


def hh(x: Arr, n: int) -> Arr:
    return _s(x).rolling(n, min_periods=n).max().values


def ll(x: Arr, n: int) -> Arr:
    return _s(x).rolling(n, min_periods=n).min().values


def _per_day(f: Frame, values: Arr, how: str) -> Arr:
    """Cumulative per IST day: 'sum', 'max', 'min', or 'first'."""
    g = _s(values).groupby(f.day)
    if how == "sum":
        return g.cumsum().values
    if how == "max":
        return g.cummax().values
    if how == "min":
        return g.cummin().values
    return g.transform("first").values


def _prev_day(f: Frame) -> Dict[str, Arr]:
    """Each bar's previous day's open, high, low and close (NaN on the frame's first day). The bars are oldest first,
    so each day is one run of bars: numpy over the runs (a pandas group-by took several milliseconds a frame)."""
    if not f.n:
        return {k: np.zeros(0) for k in ("open", "high", "low", "close")}
    new = np.r_[True, f.day[1:] != f.day[:-1]]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], f.n] - 1
    run = np.cumsum(new) - 1
    daily = {"open": f.open[starts], "high": np.fmax.reduceat(f.high, starts), "low": np.fmin.reduceat(f.low, starts), "close": f.close[ends]}
    return {k: np.r_[np.nan, v[:-1]][run] for k, v in daily.items()}


# --- the registry -------------------------------------------------------------------------------------------------------


@dataclass
class Param:
    name: str
    default: float
    lo: float = 1
    hi: float = 500
    label: str = ""
    choices: Tuple[str, ...] = ()  # a choice parameter (e.g. source = close/hl2/...)

    def check(self, v):
        if self.choices:
            v = str(v)
            if v not in self.choices:
                raise ValueError(f"{self.name} is one of {', '.join(self.choices)}")
            return v
        try:
            x = float(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{self.name} must be a number") from exc
        if not (self.lo <= x <= self.hi) or math.isnan(x):
            raise ValueError(f"{self.name} must be between {self.lo:g} and {self.hi:g}")
        return int(x) if float(self.default).is_integer() and not isinstance(self.default, float) else x


@dataclass
class Indicator:
    id: str
    name: str
    category: str  # trend | momentum | volume | volatility | levels | patterns | price | session
    fn: Callable[..., Dict[str, Arr]]
    params: List[Param] = field(default_factory=list)
    outputs: List[Tuple[str, str]] = field(default_factory=lambda: [("value", "Value")])
    overlay: bool = False  # on the price scale (an average, a band, a level)
    signal: bool = False  # outputs are 1/0 (a pattern or a state)
    description: str = ""
    needs_volume: bool = False
    # Bars it needs before its values settle: `warmup` times its longest length (averages and windows 3x; Wilder's
    # smoothing 10x: on real 5-minute bars RSI 14 read from 3x its length was up to 6.6 points, ADX up to 32 points,
    # off the long-history value, and under 0.07 at 10x), and at least `warmup_bars` whatever its lengths (an ATR 14
    # inside it; the parabolic SAR, which depends on where it starts).
    warmup: float = 3.0
    warmup_bars: int = 0

    def resolve(self, given: dict) -> dict:
        known = {p.name: p for p in self.params}
        bad = [k for k in given if k not in known]
        if bad:
            raise ValueError(f"{self.id} has no parameter {bad[0]!r} (it has {', '.join(known) or 'none'})")
        return {p.name: p.check(given.get(p.name, p.default)) for p in self.params}

    def describe(self) -> dict:
        return {
            "id": self.id, "name": self.name, "category": self.category, "description": self.description,
            "params": [{"name": p.name, "label": p.label or p.name, "default": p.default, "min": p.lo, "max": p.hi, "choices": list(p.choices)} for p in self.params],
            "outputs": [{"name": n, "label": lab} for n, lab in self.outputs], "overlay": self.overlay, "signal": self.signal,
            "needs_volume": self.needs_volume,
        }


REGISTRY: Dict[str, Indicator] = {}
SOURCES = ("close", "open", "high", "low", "hl2", "hlc3", "ohlc4")


def P(name: str, default, lo: float = 1, hi: float = 500, label: str = "") -> Param:
    return Param(name, default, lo, hi, label)


def SRC(default: str = "close") -> Param:
    return Param("source", default, 0, 0, "Source", SOURCES)


def reg(id: str, name: str, category: str, params=(), outputs=(("value", "Value"),), **kw):
    def wrap(fn):
        REGISTRY[id] = Indicator(id, name, category, fn, list(params), list(outputs), **kw)
        return fn
    return wrap


# --- price and session --------------------------------------------------------------------------------------------------


@reg("price", "Price", "price", outputs=(("close", "Close"), ("open", "Open"), ("high", "High"), ("low", "Low"), ("volume", "Volume"),
     ("hl2", "(H+L)/2"), ("hlc3", "(H+L+C)/3"), ("ohlc4", "(O+H+L+C)/4"), ("change_pct", "Bar change %"), ("body_pct", "Body % of range"),
     ("range_pct", "Range % of price"), ("upper_wick_pct", "Upper wick % of range"), ("lower_wick_pct", "Lower wick % of range")), overlay=True,
     description="The bar itself: open, high, low, close, volume and its shape.")
def _price(f: Frame):
    rng = f.high - f.low
    return {
        "close": f.close, "open": f.open, "high": f.high, "low": f.low, "volume": f.volume,
        "hl2": _src(f, "hl2"), "hlc3": _src(f, "hlc3"), "ohlc4": _src(f, "ohlc4"),
        "change_pct": (f.close / shift(f.close) - 1) * 100,
        "body_pct": np.abs(f.close - f.open) / rng * 100,
        "range_pct": rng / f.close * 100,
        "upper_wick_pct": (f.high - np.maximum(f.open, f.close)) / rng * 100,
        "lower_wick_pct": (np.minimum(f.open, f.close) - f.low) / rng * 100,
    }


@reg("session", "Session clock", "session", outputs=(("minutes_since_open", "Minutes since 09:15"), ("minutes_to_close", "Minutes to 15:30"), ("bar_of_day", "Bar number today")),
     description="Where the bar is in the trading day (IST).")
def _session(f: Frame):
    start = f.day_starts()
    return {
        "minutes_since_open": (f.minute - SESSION_OPEN + f.interval).astype(float),
        "minutes_to_close": (SESSION_CLOSE - f.minute - f.interval).astype(float),
        "bar_of_day": (np.arange(f.n) - start + 1).astype(float),
    }


# --- trend --------------------------------------------------------------------------------------------------------------


@reg("sma", "Simple moving average (SMA)", "trend", [P("period", 20), SRC()], overlay=True, description="Average of the last N closes.")
def _sma(f, period, source):
    return {"value": sma(_src(f, source), period)}


@reg("ema", "Exponential moving average (EMA)", "trend", [P("period", 20), SRC()], overlay=True,
     description="Average that weights recent bars more; 9/21/50/200 are the usual periods.")
def _ema(f, period, source):
    return {"value": ema(_src(f, source), period)}


@reg("wma", "Weighted moving average (WMA)", "trend", [P("period", 20), SRC()], overlay=True)
def _wma(f, period, source):
    return {"value": wma(_src(f, source), period)}


@reg("hma", "Hull moving average (HMA)", "trend", [P("period", 21, 4), SRC()], overlay=True, description="Fast, smooth average with little lag.")
def _hma(f, period, source):
    x = _src(f, source)
    raw = 2 * wma(x, max(1, period // 2)) - wma(x, period)
    return {"value": wma(raw, max(1, int(round(math.sqrt(period)))))}


@reg("dema", "Double EMA (DEMA)", "trend", [P("period", 20), SRC()], overlay=True)
def _dema(f, period, source):
    e1 = ema(_src(f, source), period)
    return {"value": 2 * e1 - ema(e1, period)}


@reg("tema", "Triple EMA (TEMA)", "trend", [P("period", 20), SRC()], overlay=True)
def _tema(f, period, source):
    e1 = ema(_src(f, source), period)
    e2 = ema(e1, period)
    return {"value": 3 * e1 - 3 * e2 + ema(e2, period)}


@reg("zlema", "Zero-lag EMA", "trend", [P("period", 20), SRC()], overlay=True)
def _zlema(f, period, source):
    x = _src(f, source)
    lag = max(1, (period - 1) // 2)
    return {"value": ema(x + (x - shift(x, lag)), period)}


@reg("vwma", "Volume-weighted moving average (VWMA)", "trend", [P("period", 20)], overlay=True, needs_volume=True)
def _vwma(f, period):
    return {"value": _s(f.close * f.volume).rolling(period, min_periods=period).sum().values / _s(f.volume).rolling(period, min_periods=period).sum().values}


@reg("kama", "Kaufman adaptive moving average (KAMA)", "trend", [P("period", 10, 2), P("fast", 2, 1, 50), P("slow", 30, 2, 200)], overlay=True)
def _kama(f, period, fast, slow):
    c = f.close
    out = np.full(f.n, np.nan)
    if f.n <= period:
        return {"value": out}
    fsc, ssc = 2 / (fast + 1), 2 / (slow + 1)
    prev = c[period - 1]  # the start (TA-Lib's): not shown, the first value is the next bar's
    for i in range(period, f.n):
        moved = abs(c[i] - c[i - period])
        vol = np.sum(np.abs(np.diff(c[i - period : i + 1])))
        er = moved / vol if vol > 0 else 0.0
        sc = (er * (fsc - ssc) + ssc) ** 2
        prev = prev + sc * (c[i] - prev)
        out[i] = prev
    return {"value": out}


@reg("supertrend", "Supertrend", "trend", [P("period", 10), P("multiplier", 3.0, 0.5, 10)], outputs=(("value", "Line"), ("direction", "Direction")),
     overlay=True, description="A trailing line from ATR: price above it = uptrend (+1), below = downtrend (-1).", warmup=10)
def _supertrend(f, period, multiplier):
    # TradingView's ta.supertrend (its direction is -1 for up; here +1 is up): a band only tightens, unless the
    # previous close was beyond it; it starts in a downtrend.
    a = atr(f, period)
    hl2 = (f.high + f.low) / 2
    up, dn = (hl2 - multiplier * a).tolist(), (hl2 + multiplier * a).tolist()
    cl, ok = f.close.tolist(), np.isfinite(a).tolist()
    line, d = np.full(f.n, np.nan), np.full(f.n, np.nan)
    fu = fd = prev_d = math.nan
    for i in range(f.n):
        if not ok[i]:
            continue
        pc = cl[i - 1] if i else cl[i]
        fu = up[i] if math.isnan(fu) or up[i] > fu or pc < fu else fu
        fd = dn[i] if math.isnan(fd) or dn[i] < fd or pc > fd else fd
        if math.isnan(prev_d):
            prev_d = -1.0
        elif prev_d < 0:
            prev_d = 1.0 if cl[i] > fd else -1.0
        else:
            prev_d = -1.0 if cl[i] < fu else 1.0
        d[i], line[i] = prev_d, fu if prev_d > 0 else fd
    return {"value": line, "direction": d}


@reg("psar", "Parabolic SAR", "trend", [P("step", 0.02, 0.001, 0.5), P("max_step", 0.2, 0.01, 1)], outputs=(("value", "SAR"), ("direction", "Direction")), overlay=True, warmup_bars=200)
def _psar(f, step, max_step):
    # Wilder's parabolic SAR as TA-Lib computes it: the value at a bar is the stop for that bar; touching it turns the
    # trend, and the new stop starts at the old trend's extreme but never inside this bar's or the last bar's range.
    out, d = np.full(f.n, np.nan), np.full(f.n, np.nan)
    if f.n < 2:
        return {"value": out, "direction": d}
    hi, lo = f.high.tolist(), f.low.tolist()
    fell, rose = lo[0] - lo[1], hi[1] - hi[0]
    up = not (fell > 0 and rose < fell)  # the first trend: down if the second bar fell more than it rose (TA-Lib's -DM)
    ep, sar = (hi[1], lo[0]) if up else (lo[1], hi[0])
    af = step
    new_h, new_l = hi[1], lo[1]
    for i in range(1, f.n):
        prev_h, prev_l, new_h, new_l = new_h, new_l, hi[i], lo[i]
        if up:
            if new_l <= sar:
                up, sar = False, max(ep, prev_h, new_h)
                out[i], d[i] = sar, -1.0
                af, ep = step, new_l
                sar = max(sar + af * (ep - sar), prev_h, new_h)
                continue
            out[i], d[i] = sar, 1.0
            if new_h > ep:
                ep, af = new_h, min(af + step, max_step)
            sar = min(sar + af * (ep - sar), prev_l, new_l)
        else:
            if new_h >= sar:
                up, sar = True, min(ep, prev_l, new_l)
                out[i], d[i] = sar, 1.0
                af, ep = step, new_h
                sar = min(sar + af * (ep - sar), prev_l, new_l)
                continue
            out[i], d[i] = sar, -1.0
            if new_l < ep:
                ep, af = new_l, min(af + step, max_step)
            sar = max(sar + af * (ep - sar), prev_h, new_h)
    return {"value": out, "direction": d}


@reg("ichimoku", "Ichimoku cloud", "trend", [P("tenkan", 9), P("kijun", 26), P("senkou", 52)],
     outputs=(("tenkan", "Conversion line"), ("kijun", "Base line"), ("span_a", "Leading span A"), ("span_b", "Leading span B"), ("cloud_top", "Cloud top"), ("cloud_bottom", "Cloud bottom")),
     overlay=True, description="The cloud at each bar is the one projected 26 bars ahead, counting this bar as the first (25 bars "
                               "earlier, as TradingView draws it), so it uses no later data.")
def _ichimoku(f, tenkan, kijun, senkou):
    t = (hh(f.high, tenkan) + ll(f.low, tenkan)) / 2
    k = (hh(f.high, kijun) + ll(f.low, kijun)) / 2
    lead = max(0, kijun - 1)  # TradingView: offset = displacement - 1
    a = shift((t + k) / 2, lead)
    b = shift((hh(f.high, senkou) + ll(f.low, senkou)) / 2, lead)
    return {"tenkan": t, "kijun": k, "span_a": a, "span_b": b, "cloud_top": np.fmax(a, b), "cloud_bottom": np.fmin(a, b)}


@reg("adx", "ADX / DMI", "trend", [P("period", 14)], outputs=(("adx", "ADX"), ("plus_di", "+DI"), ("minus_di", "-DI")),
     description="Trend strength: ADX above 25 = a strong trend, below 20 = no trend. +DI above -DI = up.", warmup=10)
def _adx(f, period):
    up, dn = np.diff(f.high, prepend=np.nan), -np.diff(f.low, prepend=np.nan)
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pdm[0] = mdm[0] = np.nan
    tr = true_range(f)
    tr[0:1] = np.nan  # as the moves: TradingView's DMI starts both at the second bar
    tr = rma(tr, period)
    pdi = 100 * rma(pdm, period) / tr
    mdi = 100 * rma(mdm, period) / tr
    both = pdi + mdi
    dx = 100 * np.abs(pdi - mdi) / np.where(both == 0, 1.0, both)
    return {"adx": rma(dx, period), "plus_di": pdi, "minus_di": mdi}


@reg("aroon", "Aroon", "trend", [P("period", 25, 2)], outputs=(("up", "Aroon up"), ("down", "Aroon down"), ("oscillator", "Oscillator")))
def _aroon(f, period):
    w = period + 1
    # Bars since the latest highest high (lowest low) within the last period + 1 bars.
    since_hi = _s(f.high).rolling(w, min_periods=w).apply(lambda v: float(np.argmax(v[::-1])), raw=True).values
    since_lo = _s(f.low).rolling(w, min_periods=w).apply(lambda v: float(np.argmin(v[::-1])), raw=True).values
    up = 100 * (period - since_hi) / period
    dn = 100 * (period - since_lo) / period
    return {"up": up, "down": dn, "oscillator": up - dn}


@reg("linreg", "Linear regression slope", "trend", [P("period", 20, 3), SRC()], outputs=(("slope_pct", "Slope (% per bar)"), ("r2", "Fit (R²)"), ("value", "Regression line")), overlay=False)
def _linreg(f, period, source):
    x = _src(f, source)
    idx = np.arange(period, dtype=float)
    xm = idx.mean()
    den = ((idx - xm) ** 2).sum()

    def slope(v):
        return float(((idx - xm) * (v - v.mean())).sum() / den)

    def r2(v):
        s = slope(v)
        fit = v.mean() + s * (idx - xm)
        tot = ((v - v.mean()) ** 2).sum()
        return float(1 - ((v - fit) ** 2).sum() / tot) if tot > 0 else 0.0

    sl = _s(x).rolling(period, min_periods=period).apply(slope, raw=True).values
    mean = sma(x, period)
    return {"slope_pct": sl / x * 100, "r2": _s(x).rolling(period, min_periods=period).apply(r2, raw=True).values, "value": mean + sl * (period - 1 - xm)}


@reg("vortex", "Vortex indicator", "trend", [P("period", 14, 2)], outputs=(("plus", "VI+"), ("minus", "VI-")))
def _vortex(f, period):
    vmp = np.abs(f.high - shift(f.low))
    vmm = np.abs(f.low - shift(f.high))
    trs = _s(true_range(f)).rolling(period, min_periods=period).sum().values
    return {"plus": _s(vmp).rolling(period, min_periods=period).sum().values / trs, "minus": _s(vmm).rolling(period, min_periods=period).sum().values / trs}


@reg("ma_dist", "Distance from a moving average", "trend", [P("period", 20), Param("kind", "ema", 0, 0, "Average", ("ema", "sma"))],
     outputs=(("atr", "In ATRs"), ("pct", "In %")), description="How far the close is from the average: + above, - below.", warmup_bars=140)
def _ma_dist(f, period, kind):
    m = ema(f.close, period) if kind == "ema" else sma(f.close, period)
    return {"atr": (f.close - m) / atr(f, 14), "pct": (f.close / m - 1) * 100}


# --- momentum -----------------------------------------------------------------------------------------------------------


def rsi_of(x: Arr, n: int) -> Arr:
    d = np.diff(x, prepend=np.nan)
    g, l_ = rma(np.where(d > 0, d, 0.0) * np.where(np.isnan(d), np.nan, 1), n), rma(np.where(d < 0, -d, 0.0) * np.where(np.isnan(d), np.nan, 1), n)
    return 100 - 100 / (1 + g / l_)


@reg("rsi", "Relative strength index (RSI)", "momentum", [P("period", 14, 2), SRC()], description="0–100: above 70 overbought, below 30 oversold; 50 splits up and down momentum.", warmup=10)
def _rsi(f, period, source):
    r = rsi_of(_src(f, source), period)
    return {"value": np.where(np.isfinite(r), r, np.nan)}


@reg("stoch", "Stochastic oscillator", "momentum", [P("k", 14, 2), P("d", 3), P("smooth", 3)], outputs=(("k", "%K"), ("d", "%D")))
def _stoch(f, k, d, smooth):
    lo, hi = ll(f.low, k), hh(f.high, k)
    raw = 100 * (f.close - lo) / (hi - lo)
    kk = sma(raw, smooth)
    return {"k": kk, "d": sma(kk, d)}


@reg("stochrsi", "Stochastic RSI", "momentum", [P("period", 14, 2), P("k", 3), P("d", 3)], outputs=(("k", "%K"), ("d", "%D")), warmup=10)
def _stochrsi(f, period, k, d):
    r = rsi_of(f.close, period)
    raw = 100 * (r - ll(r, period)) / (hh(r, period) - ll(r, period))
    kk = sma(raw, k)
    return {"k": kk, "d": sma(kk, d)}


@reg("macd", "MACD", "momentum", [P("fast", 12), P("slow", 26), P("signal", 9)], outputs=(("macd", "MACD line"), ("signal", "Signal line"), ("hist", "Histogram")),
     description="Fast EMA minus slow EMA; crossing its signal line marks a momentum turn.")
def _macd(f, fast, slow, signal):
    m = ema(f.close, fast) - ema(f.close, slow)
    s = ema(m, signal)
    return {"macd": m, "signal": s, "hist": m - s}


@reg("ppo", "Percentage price oscillator (PPO)", "momentum", [P("fast", 12), P("slow", 26), P("signal", 9)], outputs=(("ppo", "PPO"), ("signal", "Signal"), ("hist", "Histogram")))
def _ppo(f, fast, slow, signal):
    sl = ema(f.close, slow)
    p = (ema(f.close, fast) - sl) / sl * 100
    s = ema(p, signal)
    return {"ppo": p, "signal": s, "hist": p - s}


@reg("cci", "Commodity channel index (CCI)", "momentum", [P("period", 20, 2)], description="Above +100 strong up, below -100 strong down.")
def _cci(f, period):
    tp = _src(f, "hlc3")
    m = sma(tp, period)
    md = _s(tp).rolling(period, min_periods=period).apply(lambda v: float(np.mean(np.abs(v - v.mean()))), raw=True).values
    return {"value": (tp - m) / (0.015 * md)}


@reg("willr", "Williams %R", "momentum", [P("period", 14, 2)], description="-100 to 0: above -20 overbought, below -80 oversold.")
def _willr(f, period):
    hi, lo = hh(f.high, period), ll(f.low, period)
    return {"value": -100 * (hi - f.close) / (hi - lo)}


@reg("roc", "Rate of change (ROC)", "momentum", [P("period", 10), SRC()], description="% change over N bars.")
def _roc(f, period, source):
    x = _src(f, source)
    return {"value": (x / shift(x, period) - 1) * 100}


@reg("momentum", "Momentum", "momentum", [P("period", 10), SRC()], description="Price change over N bars, in rupees.")
def _mom(f, period, source):
    x = _src(f, source)
    return {"value": x - shift(x, period)}


@reg("tsi", "True strength index (TSI)", "momentum", [P("long", 25, 2), P("short", 13, 2), P("signal", 7)], outputs=(("tsi", "TSI"), ("signal", "Signal")))
def _tsi(f, long, short, signal):
    m = np.diff(f.close, prepend=np.nan)
    t = 100 * ema(ema(m, long), short) / ema(ema(np.abs(m), long), short)
    return {"tsi": t, "signal": ema(t, signal)}


@reg("uo", "Ultimate oscillator", "momentum", [P("fast", 7), P("mid", 14), P("slow", 28)])
def _uo(f, fast, mid, slow):
    pc = shift(f.close)
    bp = f.close - np.minimum(f.low, pc)  # unknown on the first bar (no previous close), as in TA-Lib and TradingView
    tr = np.maximum(f.high, pc) - np.minimum(f.low, pc)

    def avg(n):
        return _s(bp).rolling(n, min_periods=n).sum().values / _s(tr).rolling(n, min_periods=n).sum().values

    return {"value": 100 * (4 * avg(fast) + 2 * avg(mid) + avg(slow)) / 7}


@reg("ao", "Awesome oscillator", "momentum", [P("fast", 5), P("slow", 34)])
def _ao(f, fast, slow):
    hl2 = _src(f, "hl2")
    return {"value": sma(hl2, fast) - sma(hl2, slow)}


@reg("trix", "TRIX", "momentum", [P("period", 15, 2)])
def _trix(f, period):
    e = ema(ema(ema(f.close, period), period), period)
    return {"value": (e / shift(e) - 1) * 10000}


@reg("cmo", "Chande momentum oscillator", "momentum", [P("period", 14, 2)])
def _cmo(f, period):
    # Chande's sums of the last N changes, as TradingView's ta.cmo (TA-Lib smooths them the RSI way instead); the
    # first bar has no change, so the first value is N bars in.
    d = change(f.close)
    known = np.where(np.isnan(d), np.nan, 1.0)
    up = _s(np.where(d > 0, d, 0.0) * known).rolling(period, min_periods=period).sum().values
    dn = _s(np.where(d < 0, -d, 0.0) * known).rolling(period, min_periods=period).sum().values
    return {"value": 100 * (up - dn) / (up + dn)}


@reg("elder_ray", "Elder-ray (bull / bear power)", "momentum", [P("period", 13)], outputs=(("bull", "Bull power"), ("bear", "Bear power")))
def _elder(f, period):
    e = ema(f.close, period)
    return {"bull": f.high - e, "bear": f.low - e}


# --- volume -------------------------------------------------------------------------------------------------------------


@reg("volume_sma", "Volume average", "volume", [P("period", 20)], needs_volume=True, description="Average volume of the last N bars.")
def _vsma(f, period):
    return {"value": sma(f.volume, period)}


@reg("volume_ema", "Volume EMA", "volume", [P("period", 20)], needs_volume=True)
def _vema(f, period):
    return {"value": ema(f.volume, period)}


@reg("rvol", "Relative volume (RVOL)", "volume", [P("period", 20)], needs_volume=True,
     description="This bar's volume ÷ the average of the N bars before it: 2 = twice the usual.")
def _rvol(f, period):
    prior = shift(sma(f.volume, period))
    return {"value": np.where(prior > 0, f.volume / prior, np.nan)}  # no volume to compare with: unknown, not infinite


@reg("rvol_tod", "Relative volume at this time of day", "volume", [P("days", 10, 2, 60)], needs_volume=True,
     description="This bar's volume ÷ the average volume of the same bar (time of day) on the previous N days: fair at the open and the close, when volume is always high.")
def _rvol_tod(f, days):
    # The mean of the same bar's volume on its previous `days` occurrences (at least max(2, days // 3) of them), as
    # groupby(minute).shift(1).rolling(days).mean() but with running sums over the bars sorted by time of day (a pandas
    # group-by with a function per time of day took about 30 ms a frame).
    days, n = int(days), f.n
    if not n:
        return {"value": np.zeros(0)}
    order = np.lexsort((np.arange(n), f.minute))
    vs, m = f.volume[order], f.minute[order]
    first = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
    group_start = first[np.cumsum(np.r_[True, m[1:] != m[:-1]]) - 1]
    ok = ~np.isnan(vs)
    total = np.r_[0.0, np.cumsum(np.where(ok, vs, 0.0))]
    count = np.r_[0, np.cumsum(ok)]
    i = np.arange(n)
    lo = np.maximum(group_start, i - days)
    s, c = total[i] - total[lo], count[i] - count[lo]
    mean = np.where(c >= max(2, days // 3), s / np.maximum(c, 1), np.nan)
    prior = np.empty(n)
    prior[order] = mean
    # Unknown, not infinite, where those days traded nothing then: in Upstox's past 1-minute bars from about August
    # to 4 December 2026, 15:15-15:29 held no trades but one closing print (a closing auction).
    return {"value": np.where(prior > 0, f.volume / prior, np.nan)}


@reg("volume_z", "Volume spike (z-score)", "volume", [P("period", 20, 3)], needs_volume=True,
     description="How unusual this bar's volume is: (volume − average) ÷ standard deviation of the N bars before it. Above 3 = a spike.")
def _vz(f, period):
    s = _s(f.volume)
    m = s.rolling(period, min_periods=period).mean().shift(1).values
    sd = s.rolling(period, min_periods=period).std().shift(1).values
    return {"value": np.where(sd > 0, (f.volume - m) / sd, np.nan)}


@reg("day_volume", "Volume so far today", "volume", outputs=(("value", "Shares today"), ("vs_avg", "vs average day (same time)")), needs_volume=True)
def _dayvol(f):
    today = _per_day(f, f.volume, "sum")
    df = pd.DataFrame({"d": f.day, "m": f.minute, "c": today})
    prior = df.groupby("m")["c"].transform(lambda s: s.shift(1).rolling(10, min_periods=2).mean()).values
    return {"value": today, "vs_avg": today / prior}


@reg("obv", "On-balance volume (OBV)", "volume", [P("signal", 20)], outputs=(("value", "OBV"), ("signal", "OBV average")), needs_volume=True,
     description="Running total of volume on up bars minus down bars; rising OBV confirms an up move.")
def _obv(f, signal):
    d = np.sign(np.diff(f.close, prepend=f.close[:1]))
    o = np.cumsum(d * f.volume)
    return {"value": o, "signal": ema(o, signal)}


@reg("ad", "Accumulation / distribution", "volume", needs_volume=True)
def _ad(f):
    rng = f.high - f.low
    mfm = np.where(rng > 0, ((f.close - f.low) - (f.high - f.close)) / np.where(rng > 0, rng, 1), 0.0)
    return {"value": np.cumsum(mfm * f.volume)}


@reg("cmf", "Chaikin money flow (CMF)", "volume", [P("period", 20)], needs_volume=True, description="-1 to +1: above 0 = buying pressure.")
def _cmf(f, period):
    rng = f.high - f.low
    mfm = np.where(rng > 0, ((f.close - f.low) - (f.high - f.close)) / np.where(rng > 0, rng, 1), 0.0)
    return {"value": _s(mfm * f.volume).rolling(period, min_periods=period).sum().values / _s(f.volume).rolling(period, min_periods=period).sum().values}


@reg("mfi", "Money flow index (MFI)", "volume", [P("period", 14, 2)], needs_volume=True, description="RSI weighted by volume: above 80 overbought, below 20 oversold.")
def _mfi(f, period):
    tp = _src(f, "hlc3")
    rmf = tp * f.volume
    d = change(tp)  # an unchanged typical price is neither inflow nor outflow, even when rounding says otherwise
    known = np.where(np.isnan(d), np.nan, 1.0)
    pos = _s(np.where(d > 0, rmf, 0.0) * known).rolling(period, min_periods=period).sum().values
    neg = _s(np.where(d < 0, rmf, 0.0) * known).rolling(period, min_periods=period).sum().values
    return {"value": 100 * pos / (pos + neg)}


@reg("vwap", "VWAP (session) with bands", "volume", [P("mult1", 1.0, 0.1, 5, "Band 1 (σ)"), P("mult2", 2.0, 0.1, 5, "Band 2 (σ)")],
     outputs=(("vwap", "VWAP"), ("upper1", "Upper band 1"), ("lower1", "Lower band 1"), ("upper2", "Upper band 2"), ("lower2", "Lower band 2")),
     overlay=True, needs_volume=True, description="Today's volume-weighted average price, restarting each session, with standard-deviation bands.")
def _vwap(f, mult1, mult2):
    tp = _src(f, "hlc3")
    v = f.volume
    cv = _per_day(f, v, "sum")
    vw = _per_day(f, tp * v, "sum") / cv
    x = tp - _per_day(f, tp, "first")  # about the day's first price: E[x²] - E[x]² of prices themselves lost digits
    var = _per_day(f, v * x * x, "sum") / cv - (vw - (tp - x)) ** 2
    sd = np.sqrt(np.clip(var, 0, None))
    return {"vwap": vw, "upper1": vw + mult1 * sd, "lower1": vw - mult1 * sd, "upper2": vw + mult2 * sd, "lower2": vw - mult2 * sd}


@reg("vwap_dist", "Distance from VWAP", "volume", outputs=(("atr", "In ATRs"), ("pct", "In %")), needs_volume=True,
     description="How far the close is from today's VWAP: + above, - below. Far from VWAP = stretched.", warmup_bars=140)
def _vwap_dist(f):
    vw = _vwap(f, 1.0, 2.0)["vwap"]
    return {"atr": (f.close - vw) / atr(f, 14), "pct": (f.close / vw - 1) * 100}


@reg("force_index", "Force index", "volume", [P("period", 13)], needs_volume=True)
def _force(f, period):
    return {"value": ema(np.diff(f.close, prepend=np.nan) * f.volume, period)}


@reg("vpt", "Volume price trend", "volume", needs_volume=True)
def _vpt(f):
    pc = shift(f.close)
    return {"value": np.nancumsum(f.volume * (f.close / pc - 1))}


@reg("pvo", "Percentage volume oscillator (PVO)", "volume", [P("fast", 12), P("slow", 26), P("signal", 9)], outputs=(("pvo", "PVO"), ("signal", "Signal"), ("hist", "Histogram")), needs_volume=True)
def _pvo(f, fast, slow, signal):
    sl = ema(f.volume, slow)
    p = (ema(f.volume, fast) - sl) / sl * 100
    s = ema(p, signal)
    return {"pvo": p, "signal": s, "hist": p - s}


@reg("eom", "Ease of movement", "volume", [P("period", 14)], needs_volume=True)
def _eom(f, period):
    hl2 = _src(f, "hl2")
    raw = (hl2 - shift(hl2)) * (f.high - f.low) / np.maximum(f.volume, 1) * 1e6
    return {"value": sma(raw, period)}


@reg("volume_profile", "Volume profile (session)", "volume", [P("value_area", 70, 50, 95, "Value area %")],
     outputs=(("poc", "Point of control"), ("vah", "Value area high"), ("val", "Value area low")), overlay=True, needs_volume=True,
     description="Where today's volume traded so far: the busiest price (POC) and the range holding most of the volume.")
def _vprofile(f, value_area):
    poc, vah, val = np.full(f.n, np.nan), np.full(f.n, np.nan), np.full(f.n, np.nan)
    start = f.day_starts()
    hist: Dict[int, float] = {}
    width = 1.0
    base = 0.0
    for i in range(f.n):
        if i == 0 or start[i] == i:
            hist = {}
            base = f.open[i]
            width = max(base * 0.001, 0.05)
        lo_b, hi_b = int(math.floor((f.low[i] - base) / width)), int(math.floor((f.high[i] - base) / width))
        nb = max(1, hi_b - lo_b + 1)
        for b in range(lo_b, hi_b + 1):
            hist[b] = hist.get(b, 0.0) + f.volume[i] / nb
        total = sum(hist.values())
        if total <= 0:
            continue
        top = max(hist, key=hist.get)
        lo_k, hi_k, acc = top, top, hist[top]
        while acc < total * value_area / 100:
            up, dn = hist.get(hi_k + 1, -1.0), hist.get(lo_k - 1, -1.0)
            if up < 0 and dn < 0:
                break
            if up >= dn:
                hi_k += 1
                acc += max(up, 0)
            else:
                lo_k -= 1
                acc += max(dn, 0)
        poc[i] = base + (top + 0.5) * width
        vah[i], val[i] = base + (hi_k + 1) * width, base + lo_k * width
    return {"poc": poc, "vah": vah, "val": val}


# --- volatility ---------------------------------------------------------------------------------------------------------


@reg("atr", "Average true range (ATR)", "volatility", [P("period", 14, 2)], description="The usual size of a bar, in rupees.", warmup=10)
def _atr(f, period):
    return {"value": atr(f, period)}


@reg("natr", "ATR %", "volatility", [P("period", 14, 2)], description="ATR as a % of the price: compares volatility across stocks.", warmup=10)
def _natr(f, period):
    return {"value": atr(f, period) / f.close * 100}


@reg("bbands", "Bollinger bands", "volatility", [P("period", 20, 2), P("mult", 2.0, 0.5, 5)],
     outputs=(("upper", "Upper"), ("middle", "Middle"), ("lower", "Lower"), ("percent_b", "%B (0 = lower, 1 = upper)"), ("bandwidth", "Bandwidth %")), overlay=True)
def _bb(f, period, mult):
    m = sma(f.close, period)
    sd = _s(f.close).rolling(period, min_periods=period).std(ddof=0).values
    up, lo = m + mult * sd, m - mult * sd
    return {"upper": up, "middle": m, "lower": lo, "percent_b": (f.close - lo) / (up - lo), "bandwidth": (up - lo) / m * 100}


@reg("keltner", "Keltner channels", "volatility", [P("period", 20, 2), P("mult", 2.0, 0.5, 5), P("atr_period", 10, 2)],
     outputs=(("upper", "Upper"), ("middle", "Middle"), ("lower", "Lower")), overlay=True, warmup=10)
def _keltner(f, period, mult, atr_period):
    m = ema(f.close, period)
    a = atr(f, atr_period)
    return {"upper": m + mult * a, "middle": m, "lower": m - mult * a}


@reg("donchian", "Donchian channel (breakout levels)", "volatility", [P("period", 20, 2)], outputs=(("upper", "Highest high"), ("lower", "Lowest low"), ("middle", "Middle")),
     overlay=True, description="Highest high and lowest low of the N bars *before* this one: a close above the upper line is a breakout.")
def _donchian(f, period):
    up, lo = shift(hh(f.high, period)), shift(ll(f.low, period))
    return {"upper": up, "lower": lo, "middle": (up + lo) / 2}


@reg("stdev", "Standard deviation of returns", "volatility", [P("period", 20, 2)], description="Volatility of bar-to-bar returns, in %.")
def _stdev(f, period):
    r = (f.close / shift(f.close) - 1) * 100
    return {"value": _s(r).rolling(period, min_periods=period).std(ddof=0).values}  # population, as TA-Lib and TradingView


@reg("squeeze", "Squeeze (Bollinger inside Keltner)", "volatility", [P("period", 20, 2), P("bb_mult", 2.0, 0.5, 5), P("kc_mult", 1.5, 0.5, 5)],
     outputs=(("on", "Squeeze on (1/0)"), ("fired", "Squeeze released this bar (1/0)"), ("momentum", "Momentum")), signal=False,
     description="Bands contract inside the Keltner channel before a big move; 'fired' marks the release.", warmup=10)
def _squeeze(f, period, bb_mult, kc_mult):
    b = _bb(f, period, bb_mult)
    k = _keltner(f, period, kc_mult, period)
    on = (b["upper"] < k["upper"]) & (b["lower"] > k["lower"])
    valid = np.isfinite(b["upper"]) & np.isfinite(k["upper"])
    on_f = np.where(valid, on.astype(float), np.nan)
    prev = shift(on_f)
    fired = np.where(np.isfinite(prev) & valid, ((prev == 1) & (on_f == 0)).astype(float), np.nan)
    mid = (hh(f.high, period) + ll(f.low, period)) / 2
    # The squeeze's momentum (John Carter's TTM, LazyBear's on TradingView): the close's distance from the middle of
    # the channel and the average, smoothed by a regression line over the last N bars (its value at this bar).
    return {"on": on_f, "fired": fired, "momentum": linreg_end(f.close - (mid + sma(f.close, period)) / 2, period)}


@reg("chop", "Choppiness index", "volatility", [P("period", 14, 2)], description="Above 61.8 = choppy, sideways; below 38.2 = trending.")
def _chop(f, period):
    s = _s(true_range(f)).rolling(period, min_periods=period).sum().values
    return {"value": 100 * np.log10(s / (hh(f.high, period) - ll(f.low, period))) / math.log10(period)}


# --- levels -------------------------------------------------------------------------------------------------------------


@reg("orb", "Opening range", "levels", [P("minutes", 15, 1, 120)], outputs=(("high", "High"), ("low", "Low"), ("mid", "Middle"), ("width_pct", "Width %")),
     overlay=True, description="High and low of the first N minutes after 09:15; known only once those minutes are over.")
def _orb(f, minutes):
    end = SESSION_OPEN + minutes
    inside = f.minute < end
    hi = np.where(inside, f.high, np.nan)
    lo = np.where(inside, f.low, np.nan)
    rh = pd.Series(hi).groupby(f.day).transform("max").values
    rl = pd.Series(lo).groupby(f.day).transform("min").values
    done = f.minute + f.interval >= end
    rh, rl = np.where(done, rh, np.nan), np.where(done, rl, np.nan)
    return {"high": rh, "low": rl, "mid": (rh + rl) / 2, "width_pct": (rh - rl) / rl * 100}


@reg("prev_day", "Previous day's levels", "levels", outputs=(("high", "Previous high"), ("low", "Previous low"), ("close", "Previous close"), ("open", "Previous open")), overlay=True)
def _prevday(f):
    return _prev_day(f)


@reg("day", "Today so far", "levels", outputs=(("open", "Today's open"), ("high", "High so far"), ("low", "Low so far"), ("change_pct", "Change from previous close %"), ("range_position", "Position in today's range (0–1)")), overlay=True)
def _day(f):
    o = _per_day(f, f.open, "first")
    hi, lo = _per_day(f, f.high, "max"), _per_day(f, f.low, "min")
    pc = _prev_day(f)["close"]
    return {"open": o, "high": hi, "low": lo, "change_pct": (f.close / pc - 1) * 100, "range_position": (f.close - lo) / (hi - lo)}


@reg("gap", "Opening gap", "levels", description="Today's open vs the previous close, in %.")
def _gap(f):
    return {"value": (_per_day(f, f.open, "first") / _prev_day(f)["close"] - 1) * 100}


@reg("pivots", "Pivot points", "levels", [Param("kind", "classic", 0, 0, "Kind", ("classic", "fibonacci", "camarilla", "woodie"))],
     outputs=(("p", "P"), ("r1", "R1"), ("r2", "R2"), ("r3", "R3"), ("s1", "S1"), ("s2", "S2"), ("s3", "S3")), overlay=True,
     description="Support and resistance from the previous day's high, low and close.")
def _pivots(f, kind):
    pd_ = _prev_day(f)
    h, l_, c = pd_["high"], pd_["low"], pd_["close"]
    r = h - l_
    if kind == "camarilla":
        return {"p": (h + l_ + c) / 3, "r1": c + 1.1 * r / 12, "r2": c + 1.1 * r / 6, "r3": c + 1.1 * r / 4, "s1": c - 1.1 * r / 12, "s2": c - 1.1 * r / 6, "s3": c - 1.1 * r / 4}
    if kind == "woodie":
        p = (h + l_ + 2 * c) / 4
        return {"p": p, "r1": 2 * p - l_, "r2": p + r, "r3": h + 2 * (p - l_), "s1": 2 * p - h, "s2": p - r, "s3": l_ - 2 * (h - p)}
    p = (h + l_ + c) / 3
    if kind == "fibonacci":
        return {"p": p, "r1": p + 0.382 * r, "r2": p + 0.618 * r, "r3": p + r, "s1": p - 0.382 * r, "s2": p - 0.618 * r, "s3": p - r}
    return {"p": p, "r1": 2 * p - l_, "r2": p + r, "r3": h + 2 * (p - l_), "s1": 2 * p - h, "s2": p - r, "s3": l_ - 2 * (h - p)}


@reg("swing", "Swing high / low", "levels", [P("strength", 5, 1, 50, "Bars each side")], outputs=(("high", "Last swing high"), ("low", "Last swing low")), overlay=True,
     description="The last peak and trough with N lower (higher) bars on each side; known only N bars after it.")
def _swing(f, strength):
    n, k = f.n, strength
    sh, sl = np.full(n, np.nan), np.full(n, np.nan)
    cur_h, cur_l = np.nan, np.nan
    for t in range(n):
        i = t - k  # the candidate confirmed at t
        if i - k >= 0:
            win_h = f.high[i - k : t + 1]
            win_l = f.low[i - k : t + 1]
            if f.high[i] == win_h.max():
                cur_h = f.high[i]
            if f.low[i] == win_l.min():
                cur_l = f.low[i]
        sh[t], sl[t] = cur_h, cur_l
    return {"high": sh, "low": sl}


def _swings(f: Frame, k: int):
    """Confirmed swing points in order: (confirmed at bar t, at bar i, price, +1 high / -1 low). A swing high at i is
    the highest of the k bars on each side, so it is known only at t = i + k. Computed once per frame and size (many
    engines read the same swings); a tuple, so no reader can change another's."""
    cache = f.__dict__.setdefault("_swing_points", {})
    hit = cache.get(int(k))
    if hit is None:
        hit = cache[int(k)] = tuple(_swing_points(f, int(k)))
    return hit


def _swing_points(f: Frame, k: int):
    w = 2 * k + 1
    hi = pd.Series(f.high).rolling(w, center=True, min_periods=w).max().to_numpy()
    lo = pd.Series(f.low).rolling(w, center=True, min_periods=w).min().to_numpy()
    with np.errstate(invalid="ignore"):
        ih = np.flatnonzero(np.isfinite(f.high) & (f.high == hi))
        il = np.flatnonzero(np.isfinite(f.low) & (f.low == lo))
    out = [(int(i) + k, int(i), float(f.high[i]), 1) for i in ih] + [(int(i) + k, int(i), float(f.low[i]), -1) for i in il]
    out.sort(key=lambda x: (x[0], -x[3]))
    return out


# --- market structure and "smart money" levels --------------------------------------------------------------------------


@reg("structure", "Market structure (HH/HL, BOS, CHoCH)", "structure", [P("strength", 3, 1, 20, "Swing bars each side")],
     outputs=(("trend", "Structure (+1 HH/HL, -1 LH/LL, kept until the other forms; 0 before either)"), ("bos_up", "Break of structure up"), ("bos_down", "Break of structure down"),
              ("choch_up", "Change of character up"), ("choch_down", "Change of character down"), ("last_high", "Last swing high"), ("last_low", "Last swing low")),
     description="Swing structure: higher highs and higher lows (+1) or lower highs and lower lows (-1). A close through the last swing "
                 "in the trend's direction is a break of structure (BOS); against it, a change of character (CHoCH), the first sign of a turn.")
def _structure(f, strength):
    from ..intelligence import incremental  # imported here: incremental imports this module

    fills = {k: 0.0 for k in ("trend", "bos_up", "bos_down", "choch_up", "choch_down")} | {"last_high": np.nan, "last_low": np.nan}
    o, _ = incremental.run(f, ("structure", int(strength)), lambda src, out: _structure_walk(src, out, int(strength)), fills)
    return o


def _structure_walk(src, o, strength):
    """_structure bar by bar (a generator a longer frame of the same bars continues: intelligence/incremental.py)."""
    j = 0
    highs, lows = [], []
    state = 0.0
    broken_h = broken_l = None
    t = 0
    while True:
        sw = src.swings(strength)
        close = src.close
        trend, bos_u, bos_d, ch_u, ch_d, lh, ll = (o[k] for k in ("trend", "bos_up", "bos_down", "choch_up", "choch_down", "last_high", "last_low"))
        while t < src.n:
            while j < len(sw) and sw[j][0] <= t:
                (highs if sw[j][3] == 1 else lows).append(sw[j][2])
                j += 1
            if len(highs) >= 2 and len(lows) >= 2:
                if highs[-1] > highs[-2] and lows[-1] > lows[-2]:
                    state = 1.0
                elif highs[-1] < highs[-2] and lows[-1] < lows[-2]:
                    state = -1.0
            if highs and t and np.isfinite(close[t]):
                h = highs[-1]
                if close[t] > h >= close[t - 1] and broken_h != h:
                    (ch_u if state < 0 else bos_u)[t] = 1
                    broken_h = h
            if lows and t and np.isfinite(close[t]):
                lo = lows[-1]
                if close[t] < lo <= close[t - 1] and broken_l != lo:
                    (ch_d if state > 0 else bos_d)[t] = 1
                    broken_l = lo
            trend[t] = state
            lh[t] = highs[-1] if highs else np.nan
            ll[t] = lows[-1] if lows else np.nan
            t += 1
        yield


@reg("fvg", "Fair value gap", "structure", [P("min_atr", 0.1, 0, 5, "Least gap, in ATR")],
     outputs=(("bull", "New bullish gap"), ("bear", "New bearish gap"), ("bull_top", "Open bullish gap top"), ("bull_bottom", "Open bullish gap bottom"),
              ("bear_top", "Open bearish gap top"), ("bear_bottom", "Open bearish gap bottom"), ("in_bull", "Price back in a bullish gap"),
              ("in_bear", "Price back in a bearish gap")), overlay=True,
     description="A three-bar imbalance: a bar's low above the high two bars before (bullish) or its high below that low (bearish). "
                 "The latest gap stays open until the price trades through it; a return into it is a common retest entry.", warmup_bars=140)
def _fvg(f, min_atr):
    n = f.n
    a = f.get("atr", {"period": 14})
    bull, bear, in_b, in_s = (np.zeros(n) for _ in range(4))
    bt, bb, st, sb = (np.full(n, np.nan) for _ in range(4))
    cur_b = cur_s = None
    for t in range(n):
        if t >= 2 and np.isfinite(a[t]):
            if f.low[t] - f.high[t - 2] > min_atr * a[t]:
                bull[t], cur_b = 1, (f.low[t], f.high[t - 2])
            if f.low[t - 2] - f.high[t] > min_atr * a[t]:
                bear[t], cur_s = 1, (f.low[t - 2], f.high[t])
        if cur_b is not None and not bull[t]:
            if f.low[t] < cur_b[1]:
                cur_b = None  # filled
            elif f.low[t] <= cur_b[0]:
                in_b[t] = 1
        if cur_s is not None and not bear[t]:
            if f.high[t] > cur_s[0]:
                cur_s = None
            elif f.high[t] >= cur_s[1]:
                in_s[t] = 1
        if cur_b is not None:
            bt[t], bb[t] = cur_b
        if cur_s is not None:
            st[t], sb[t] = cur_s
    return {"bull": bull, "bear": bear, "bull_top": bt, "bull_bottom": bb, "bear_top": st, "bear_bottom": sb, "in_bull": in_b, "in_bear": in_s}


@reg("sweep", "Liquidity sweep", "structure", [P("lookback", 20, 3, 200, "Bars back")],
     outputs=(("low_swept", "Swept the lows, closed back above (bullish)"), ("high_swept", "Swept the highs, closed back below (bearish)")),
     description="A bar runs the stops beyond the last N bars' low (high) and closes back inside: trapped sellers (buyers), often a turn.")
def _sweep(f, lookback):
    ph = pd.Series(f.high).rolling(lookback, min_periods=lookback).max().shift(1).to_numpy()
    pl = pd.Series(f.low).rolling(lookback, min_periods=lookback).min().shift(1).to_numpy()
    with np.errstate(invalid="ignore"):
        return {"low_swept": ((f.low < pl) & (f.close > pl)).astype(float), "high_swept": ((f.high > ph) & (f.close < ph)).astype(float)}


@reg("order_block", "Order block", "structure", [P("displacement", 1.5, 0.5, 10, "Strong bar, in ATR")],
     outputs=(("bull_top", "Bullish block top"), ("bull_bottom", "Bullish block bottom"), ("bear_top", "Bearish block top"), ("bear_bottom", "Bearish block bottom"),
              ("in_bull", "Price back at a bullish block"), ("in_bear", "Price back at a bearish block")), overlay=True,
     description="The last opposite bar before a strong move (a bar of at least N ATR): where large orders likely sat. A block holds "
                 "until the price closes through it; a return to it is a common entry.", warmup_bars=140)
def _order_block(f, displacement):
    n = f.n
    a = f.get("atr", {"period": 14})
    bt, bb, st, sb = (np.full(n, np.nan) for _ in range(4))
    in_b, in_s = np.zeros(n), np.zeros(n)
    cur_b = cur_s = None
    for t in range(1, n):
        if np.isfinite(a[t]):
            body = f.close[t] - f.open[t]
            if body >= displacement * a[t] and f.close[t - 1] < f.open[t - 1]:
                cur_b = (f.high[t - 1], f.low[t - 1])
            elif -body >= displacement * a[t] and f.close[t - 1] > f.open[t - 1]:
                cur_s = (f.high[t - 1], f.low[t - 1])
        if cur_b is not None and f.close[t] < cur_b[1]:
            cur_b = None
        if cur_s is not None and f.close[t] > cur_s[0]:
            cur_s = None
        if cur_b is not None:
            bt[t], bb[t] = cur_b
            in_b[t] = float(f.low[t] <= cur_b[0] and f.close[t] >= cur_b[1] and f.open[t] > cur_b[0])
        if cur_s is not None:
            st[t], sb[t] = cur_s
            in_s[t] = float(f.high[t] >= cur_s[1] and f.close[t] <= cur_s[0] and f.open[t] < cur_s[1])
    return {"bull_top": bt, "bull_bottom": bb, "bear_top": st, "bear_bottom": sb, "in_bull": in_b, "in_bear": in_s}


@reg("double_top_bottom", "Double top / bottom", "structure", [P("strength", 5, 2, 30, "Swing bars each side"), P("tolerance", 0.3, 0.05, 3, "Peaks within %")],
     outputs=(("double_top", "Double top: neckline broken"), ("double_bottom", "Double bottom: neckline broken")),
     description="Two swing highs (lows) at about the same price with a dip (rally) between; the signal is the close through that neckline.")
def _double(f, strength, tolerance):
    n = f.n
    top, bot = np.zeros(n), np.zeros(n)
    sw = _swings(f, strength)
    j = 0
    hs: List[tuple] = []
    ls: List[tuple] = []
    armed_top = armed_bot = None  # neckline price
    for t in range(n):
        while j < len(sw) and sw[j][0] <= t:
            pt = sw[j]
            j += 1
            (hs if pt[3] == 1 else ls).append(pt)
            if pt[3] == 1 and len(hs) >= 2 and ls and abs(hs[-1][2] / hs[-2][2] - 1) * 100 <= tolerance:
                mid = [q[2] for q in reversed(ls[-20:]) if hs[-2][1] < q[1] < hs[-1][1]]
                armed_top = min(mid) if mid else armed_top
            if pt[3] == -1 and len(ls) >= 2 and hs and abs(ls[-1][2] / ls[-2][2] - 1) * 100 <= tolerance:
                mid = [q[2] for q in reversed(hs[-20:]) if ls[-2][1] < q[1] < ls[-1][1]]
                armed_bot = max(mid) if mid else armed_bot
        if t and armed_top is not None and f.close[t] < armed_top <= f.close[t - 1]:
            top[t], armed_top = 1, None
        if t and armed_bot is not None and f.close[t] > armed_bot >= f.close[t - 1]:
            bot[t], armed_bot = 1, None
    return {"double_top": top, "double_bottom": bot}


@reg("fib", "Fibonacci retracement", "levels", [P("strength", 5, 1, 50, "Swing bars each side")],
     outputs=(("r382", "38.2% retracement"), ("r500", "50% retracement"), ("r618", "61.8% retracement"), ("r786", "78.6% retracement"),
              ("ext1272", "127.2% extension"), ("ext1618", "161.8% extension"), ("direction", "Last leg (+1 up, -1 down)")), overlay=True,
     description="Retracement and extension levels of the last swing leg: from the last swing low to the swing high after it (an up "
                 "leg), or the reverse.")
def _fib(f, strength):
    n = f.n
    outs = {k: np.full(n, np.nan) for k in ("r382", "r500", "r618", "r786", "ext1272", "ext1618", "direction")}
    sw = _swings(f, strength)
    j = 0
    last_h = last_l = None  # (bar, price)
    for t in range(n):
        while j < len(sw) and sw[j][0] <= t:
            if sw[j][3] == 1:
                last_h = (sw[j][1], sw[j][2])
            else:
                last_l = (sw[j][1], sw[j][2])
            j += 1
        if last_h is None or last_l is None:
            continue
        hi, lo = last_h[1], last_l[1]
        rng = hi - lo
        if rng <= 0:
            continue
        up = last_h[0] > last_l[0]
        for k, r in (("r382", 0.382), ("r500", 0.5), ("r618", 0.618), ("r786", 0.786)):
            outs[k][t] = hi - r * rng if up else lo + r * rng
        for k, r in (("ext1272", 1.272), ("ext1618", 1.618)):
            outs[k][t] = lo + r * rng if up else hi - r * rng
        outs["direction"][t] = 1 if up else -1
    return outs


# --- chart patterns and supply / demand zones -----------------------------------------------------------------------------


def _zigzag(f: Frame, k: int, keep: int):
    """Confirmed swings made to alternate high, low, high...: of two highs (lows) in a row the higher (lower) is kept.
    Each change in order: (confirmed at bar t, the last `keep` points then, the point it replaced or None), a point
    being (bar, price, +1 high / -1 low). A point is there only from the bar its swing was confirmed."""
    out = []
    pts: List[tuple] = []
    for t, i, p, s in _swings(f, k):
        dropped = None
        if pts and pts[-1][2] == s:
            if not (p > pts[-1][1] if s == 1 else p < pts[-1][1]):
                continue
            dropped = pts.pop()
        pts.append((i, p, s))
        if len(pts) > 4 * keep:
            del pts[:-keep]
        out.append((t, tuple(pts[-keep:]), dropped))
    return out


def _fit(pts) -> Tuple[float, float, float, float]:
    """Least-squares line through points (bar, price, ...): (a bar, the line's price there, slope per bar, the largest miss)."""
    x0, y0 = pts[0][0], pts[0][1]
    if len(pts) == 2:
        return x0, y0, (pts[1][1] - y0) / (pts[1][0] - x0), 0.0
    m = len(pts)
    sx = sy = sxx = sxy = 0.0
    for q in pts:
        x, y = q[0] - x0, q[1]
        sx, sy, sxx, sxy = sx + x, sy + y, sxx + x * x, sxy + x * y
    b = (m * sxy - sx * sy) / (m * sxx - sx * sx)
    mx, my = x0 + sx / m, sy / m
    miss = 0.0
    for q in pts:
        miss = max(miss, abs(q[1] - my - b * (q[0] - mx)))
    return mx, my, b, miss


def _warm(f: Frame, *arrs: Arr) -> None:
    """Unknown (NaN) while ATR 14 is: the patterns are measured in it."""
    a = f.get("atr", {"period": 14})
    bad = ~np.isfinite(a)
    for x in arrs:
        x[bad] = np.nan


@reg("head_shoulders", "Head and shoulders", "structure", [P("strength", 5, 2, 30, "Swing bars each side"), P("tolerance", 1.0, 0.1, 5, "Shoulders within, in ATR")],
     outputs=(("pattern", "Pattern (1 top, -1 inverse, 0 none)"), ("neckline", "Neckline"),
              ("break_down", "Top: close below the neckline"), ("break_up", "Inverse: close above the neckline"),
              ("target", "Measured-move target"), ("right_shoulder", "Right shoulder (stop level)")), overlay=True,
     description="Three swing highs, the middle one (the head) above the two about-level shoulders, with a line (the neckline) through the "
                 "two lows between: a top (1). The inverse (-1) is the same upside down, a bottom. It counts from the bar the right shoulder "
                 "was confirmed. The signal is the close through the neckline; the target is the head's height above the neckline, "
                 "measured from there. It ends on a close beyond the head, at the target, or when it has lasted as long as it took to form.", warmup_bars=140)
def _head_shoulders(f, strength, tolerance):
    n = f.n
    a = f.get("atr", {"period": 14})
    pat, bdown, bup = np.zeros(n), np.zeros(n), np.zeros(n)
    neck, tgt, rsh = (np.full(n, np.nan) for _ in range(3))
    cl, hi, lo, al = f.close.tolist(), f.high.tolist(), f.low.tolist(), a.tolist()
    ev = _zigzag(f, strength, 5)
    ev.append((n, (), None))
    j = 0
    cur = None  # [sign, neck bar, neck price, neck slope, height, head, right shoulder, its point, lasts, last bar, broken, target]
    for t in range(n):
        while ev[j][0] <= t:
            _, pts, dropped = ev[j]
            j += 1
            new = None
            if len(pts) == 5 and al[t] > 0:
                (i1, p1, _), (j1, q1, _), (i2, p2, _), (j2, q2, _), (i3, p3, s) = pts
                slope = (q2 - q1) / (j2 - j1)
                line = lambda x: q1 + slope * (x - j1)  # noqa: E731
                if (s * p2 > s * p1 and s * p2 > s * p3 and abs(p1 - p3) <= tolerance * al[t]
                        and s * (p1 - line(i1)) > 0 and s * (p3 - line(i3)) > 0):
                    new = [s, j1, q1, slope, s * (p2 - line(i2)), p2, p3, pts[-1], i3 - i1, 0, False, 0.0]
            if new is not None:
                cur = new
                cur[9] = t + cur[8]
            elif cur is not None and dropped == cur[7]:
                cur = None  # its right shoulder was outdone: not this pattern any more
        if cur is None:
            continue
        s, j1, q1, slope, height, head, shoulder, _, span, last, broken, target = cur
        if s * cl[t] > s * head or t > last:
            cur = None
            continue
        nk = q1 + slope * (t - j1)
        if not broken:
            target = nk - s * height
            if t and s * cl[t] < s * nk and s * cl[t - 1] >= s * (nk - slope):
                (bdown if s == 1 else bup)[t] = 1
                cur[10], cur[11], cur[9] = True, target, t + span
                broken = True
        pat[t], neck[t], tgt[t], rsh[t] = s, nk, target, shoulder
        if lo[t] <= target if s == 1 else hi[t] >= target:
            cur = None  # reached
    _warm(f, pat, bdown, bup)
    return {"pattern": pat, "neckline": neck, "break_down": bdown, "break_up": bup, "target": tgt, "right_shoulder": rsh}


def _line_pattern(f: Frame, strength: int, touches: int, tolerance: float, classify) -> Dict[str, Arr]:
    """Triangles, wedges and rectangles: a line through the highs and one through the lows of the last `touches` swing
    points, as they stood when the last was confirmed (from that bar on). classify(rise of the upper line, rise of the
    lower line, gap at the first point, gap now; in ATR, and the tolerance) gives the pattern's code, 0 = not this one.
    Every point must be within `tolerance` ATR of its line, every close since the first point inside the lines give or
    take that, and the last close strictly inside. It lasts until a close outside a line (a breakout, flagged that bar),
    the lines meet, it has lasted as long as it took to form, a newer one forms, or its last point is outdone by a more
    extreme swing."""
    n = f.n
    a = f.get("atr", {"period": 14})
    code, bup, bdown = np.zeros(n), np.zeros(n), np.zeros(n)
    upper, lower = np.full(n, np.nan), np.full(n, np.nan)
    c = f.close
    cl, al = c.tolist(), a.tolist()
    ev = _zigzag(f, strength, touches)
    ev.append((n, (), None))
    j = 0
    cur = None  # (code, upper bar, upper price, upper slope, lower bar, lower price, lower slope, last bar, last point)
    for t in range(n):
        while ev[j][0] <= t:
            _, pts, dropped = ev[j]
            j += 1
            new = None
            at = al[t]
            if len(pts) == touches and at > 0:
                odd = pts[0][2] == 1  # the points alternate: highs are every other one
                ux, uy, ub, umiss = _fit(pts[0::2] if odd else pts[1::2])
                lx, ly, lb, lmiss = _fit(pts[1::2] if odd else pts[0::2])
                first = pts[0][0]
                span = pts[-1][0] - first
                tol = tolerance * at
                g0 = uy + ub * (first - ux) - ly - lb * (first - lx)
                g1 = uy + ub * (t - ux) - ly - lb * (t - lx)
                k = classify(ub * span / at, lb * span / at, g0 / at, g1 / at, tolerance) if umiss <= tol and lmiss <= tol else 0
                if k:
                    xs = np.arange(first, t)
                    up_, lo_ = uy + ub * (xs - ux), ly + lb * (xs - lx)
                    cc = c[first:t]
                    if (cc <= up_ + tol).all() and (cc >= lo_ - tol).all() and lo_[-1] < cc[-1] < up_[-1]:
                        last = t + span
                        if ub < lb:  # narrowing: over where the lines meet
                            last = min(last, int(t + g1 / (lb - ub)))
                        new = (k, ux, uy, ub, lx, ly, lb, last, pts[-1])
            if new is not None:
                cur = new
            elif cur is not None and dropped == cur[8]:
                cur = None
        if cur is None:
            continue
        k, ux, uy, ub, lx, ly, lb, last, _ = cur
        if t > last:
            cur = None
            continue
        u, lw = uy + ub * (t - ux), ly + lb * (t - lx)
        code[t], upper[t], lower[t] = k, u, lw
        if cl[t] > u:
            bup[t], cur = 1, None
        elif cl[t] < lw:
            bdown[t], cur = 1, None
    _warm(f, code, bup, bdown)
    return {"code": code, "upper": upper, "lower": lower, "breakout_up": bup, "breakout_down": bdown}


def _triangle_kind(du, dl, g0, g1, tol):
    if not 0 < g1 < g0:
        return 0
    if abs(du) <= tol and dl > tol:
        return 1  # ascending: flat top, rising lows
    if abs(dl) <= tol and du < -tol:
        return 2  # descending: flat bottom, falling highs
    return 3 if du < -tol and dl > tol else 0


def _wedge_kind(du, dl, g0, g1, tol):
    if g1 <= 0 or dl - du <= tol:  # must narrow by more than the tolerance
        return 0
    if du > tol and dl > tol:
        return 1
    return -1 if du < -tol and dl < -tol else 0


def _rectangle_kind(du, dl, g0, g1, tol):
    return 1 if abs(du) <= tol and abs(dl) <= tol and g1 > 2 * tol else 0


_LINE_PARAMS = [P("strength", 3, 1, 20, "Swing bars each side"), P("touches", 5, 4, 10, "Swing points"), P("tolerance", 1.0, 0.1, 5, "Lines within, in ATR")]
_LINE_OUTS = (("upper", "Upper line"), ("lower", "Lower line"), ("breakout_up", "Breakout up (close above the upper line)"),
              ("breakout_down", "Breakout down (close below the lower line)"))


@reg("triangle", "Triangle", "structure", _LINE_PARAMS, outputs=(("type", "Type (1 ascending, 2 descending, 3 symmetric, 0 none)"), *_LINE_OUTS), overlay=True,
     description="Lines through the last few swing highs and swing lows closing in on each other: a flat top over rising lows "
                 "(ascending, 1), a flat bottom under falling highs (descending, 2), or both sloping in (symmetric, 3). A line is flat "
                 "if it moves less than the tolerance across the pattern. It counts from the bar its last swing was confirmed; the "
                 "signal is the first close outside a line.", warmup_bars=140)
def _triangle(f, strength, touches, tolerance):
    r = _line_pattern(f, strength, touches, tolerance, _triangle_kind)
    r["type"] = r.pop("code")
    return r


@reg("wedge", "Rising / falling wedge", "structure", _LINE_PARAMS, outputs=(("type", "Type (1 rising, -1 falling, 0 none)"), *_LINE_OUTS), overlay=True,
     description="Lines through the last few swing highs and swing lows both rising (1) or both falling (-1) and closing in on each "
                 "other: the move is tiring. A rising wedge usually breaks down, a falling one up. It counts from the bar its last "
                 "swing was confirmed; the signal is the first close outside a line.", warmup_bars=140)
def _wedge(f, strength, touches, tolerance):
    r = _line_pattern(f, strength, touches, tolerance, _wedge_kind)
    r["type"] = r.pop("code")
    return r


@reg("rectangle", "Rectangle range", "structure", _LINE_PARAMS,
     outputs=(("active", "In a range (1 = yes)"), ("upper", "Top"), ("lower", "Bottom"), *_LINE_OUTS[2:]), overlay=True,
     description="The last few swing highs at about one price and the swing lows at another (both lines flat within the tolerance, "
                 "at least twice the tolerance apart): a sideways range. It counts from the bar its last swing was confirmed; the "
                 "signal is the first close outside it.", warmup_bars=140)
def _rectangle(f, strength, touches, tolerance):
    r = _line_pattern(f, strength, touches, tolerance, _rectangle_kind)
    r["active"] = r.pop("code")
    return r


def _flag_side(hi: Arr, lo: Arr, cl: Arr, is_top: Arr, base: Arr, a: Arr, flag_bars: int):
    """Bull flags (a bear flag is a bull flag of the negated prices): after a pole's top, 3 to `flag_bars` bars that make no
    new high, give back at most half the pole, and drift sideways or down (closes' slope at most 0.05 ATR a bar); the
    breakout is a close above the flag's high."""
    n = len(hi)
    on, brk = np.zeros(n), np.zeros(n)
    size, fh_o, fl_o, tg = (np.full(n, np.nan) for _ in range(4))
    pole_at = np.full(n, -1)
    hl, ll_, cll, tops, bases, al = hi.tolist(), lo.tolist(), cl.tolist(), is_top.tolist(), base.tolist(), a.tolist()
    p = -1
    top = ht = sz = slope_cap = fh = fl = sx = sy = sxx = sxy = 0.0
    valid = False
    for t in range(n):
        if p >= 0:
            L = t - p
            if valid and cll[t] > fh:
                on[t], brk[t], size[t], fh_o[t], fl_o[t], tg[t], pole_at[t] = 1, 1, sz, fh, fl, fh + ht, p
                p = -1
            elif hl[t] > top or L > flag_bars:
                p = -1
            else:
                fh, fl = max(fh, hl[t]), min(fl, ll_[t])
                if fl < top - 0.5 * ht:
                    p = -1
                else:
                    c = cll[t]
                    sx, sy, sxx, sxy = sx + L, sy + c, sxx + L * L, sxy + L * c
                    valid = L >= 3 and (L * sxy - sx * sy) <= slope_cap * (L * sxx - sx * sx)
                    if valid:
                        on[t], size[t], fh_o[t], fl_o[t], tg[t], pole_at[t] = 1, sz, fh, fl, fh + ht, p
        if tops[t]:
            p, top = t, hl[t]
            ht = top - bases[t]
            sz, slope_cap = ht / al[t], 0.05 * al[t]
            fh, fl, sx, sy, sxx, sxy, valid = -math.inf, math.inf, 0.0, 0.0, 0.0, 0.0, False
    return on, brk, size, fh_o, fl_o, tg, pole_at


@reg("flag", "Flag / pennant", "structure", [P("pole", 5.0, 1, 20, "Pole, in ATR"), P("pole_bars", 8, 2, 50, "Pole within bars"), P("flag_bars", 15, 3, 100, "Flag up to bars")],
     outputs=(("pattern", "Pattern (1 bull, -1 bear, 0 none)"), ("pole_atr", "Pole, in ATR"), ("breakout_up", "Bull flag breakout"),
              ("breakout_down", "Bear flag breakout"), ("flag_high", "Flag high"), ("flag_low", "Flag low"), ("target", "Measured-move target")), overlay=True,
     description="A sharp move (the pole: at least N ATR within M bars) and then a short pause of 3 bars or more that drifts sideways or "
                 "back against it without giving back more than half (a flag, or a pennant when it narrows). The signal is the close "
                 "beyond the pause's high (bull) or low (bear); the target is the pole's length again from there.", warmup_bars=140)
def _flag(f, pole, pole_bars, flag_bars):
    a = f.get("atr", {"period": 14})
    w = pole_bars + 1
    hh_ = pd.Series(f.high).rolling(w, min_periods=w).max().to_numpy()
    ll_ = pd.Series(f.low).rolling(w, min_periods=w).min().to_numpy()
    with np.errstate(invalid="ignore"):
        bull_top = (f.high >= hh_) & (f.high - ll_ >= pole * a)
        bear_bot = (f.low <= ll_) & (hh_ - f.low >= pole * a)
    on_u, brk_u, sz_u, fh_u, fl_u, tg_u, at_u = _flag_side(f.high, f.low, f.close, bull_top, ll_, a, flag_bars)
    on_d, brk_d, sz_d, fh_d, fl_d, tg_d, at_d = _flag_side(-f.low, -f.high, -f.close, bear_bot, -hh_, a, flag_bars)
    bear = (on_d > 0) & ((on_u == 0) | (at_d > at_u))  # both at once: the newer pole
    pattern = np.where(bear, -1.0, on_u)
    pick = lambda u, d: np.where(bear, d, u)  # noqa: E731
    out = {"pattern": pattern, "pole_atr": pick(sz_u, sz_d), "breakout_up": brk_u, "breakout_down": brk_d,
           "flag_high": pick(fh_u, -fl_d), "flag_low": pick(fl_u, -fh_d), "target": pick(tg_u, -tg_d)}
    _warm(f, out["pattern"], brk_u, brk_d)
    unknown = ~np.isfinite(hh_)
    for k in ("pattern", "breakout_up", "breakout_down"):
        out[k][unknown] = np.nan
    return out


def _first(mask: Arr, start: int, n: int) -> int:
    """The first bar from `start` where mask holds (n if none)."""
    hit = np.flatnonzero(mask[start:])
    return start + int(hit[0]) if len(hit) else n


@reg("supply_demand", "Supply and demand zones", "structure", [P("departure", 1.5, 0.5, 10, "Departure bar, in ATR"), P("base_bars", 3, 1, 10, "Base up to, bars")],
     outputs=(("demand_low", "Nearest demand zone low"), ("demand_high", "Nearest demand zone high"), ("supply_low", "Nearest supply zone low"),
              ("supply_high", "Nearest supply zone high"), ("demand_dist", "Distance down to demand, in ATR"), ("supply_dist", "Distance up to supply, in ATR"),
              ("in_demand", "Price in a demand zone"), ("in_supply", "Price in a supply zone"), ("demand_fresh", "Demand zone fresh (first visit)"),
              ("supply_fresh", "Supply zone fresh (first visit)")), overlay=True,
     description="Where price left in a hurry: 1 to N small bars (bodies at most half their range: the base) and then a strong bar "
                 "(a body of at least K ATR) leaving them. Up from the base = a demand zone (from the base's lowest low to its highest "
                 "body top), where buyers are likely to step in again; down = a supply zone. A zone holds until a close through it. "
                 "Shown: the nearest of each, the distance to it (0 inside), whether price is in it, and whether it is fresh (price had "
                 "not come back to it before this bar: a zone's first test is the strongest).", warmup_bars=140)
def _supply_demand(f, departure, base_bars):
    n = f.n
    a = f.get("atr", {"period": 14})
    o, h, l_, c = f.open, f.high, f.low, f.close
    idx = np.arange(n)
    with np.errstate(invalid="ignore"):
        body, rng = np.abs(c - o), h - l_
        base = (rng > 0) & (body <= 0.5 * rng)
        run = idx - np.maximum.accumulate(np.where(base, -1, idx))  # small bars in a row, ending at each bar
        prev_run = np.r_[0, run[:-1]] if n else run
        strong = (body >= departure * a) & (prev_run >= 1)
    zones: Dict[int, list] = {1: [], -1: []}  # (born, low, high, closed through at, first revisited at)
    for t in np.flatnonzero(strong):
        b = int(min(prev_run[t], base_bars))
        s = slice(t - b, t)
        if c[t] > o[t] and c[t] > h[s].max():
            lo_z, hi_z = l_[s].min(), np.maximum(o[s], c[s]).max()
            zones[1].append((t, lo_z, hi_z, _first(c < lo_z, t + 1, n), _first(l_ <= hi_z, t + 1, n)))
        elif c[t] < o[t] and c[t] < l_[s].min():
            lo_z, hi_z = np.minimum(o[s], c[s]).min(), h[s].max()
            zones[-1].append((t, lo_z, hi_z, _first(c > hi_z, t + 1, n), _first(h >= lo_z, t + 1, n)))
    out: Dict[str, Arr] = {}
    for side, name in ((1, "demand"), (-1, "supply")):
        best, who = np.full(n, -np.inf), np.full(n, -1)
        for z, (born, lo_z, hi_z, dead, _) in enumerate(zones[side]):
            seg = best[born:dead]
            m = (hi_z if side == 1 else -lo_z) >= seg  # the nearest: the highest demand, the lowest supply; ties to the newer
            seg[m] = hi_z if side == 1 else -lo_z
            who[born:dead][m] = z
        has = who >= 0
        zs = np.asarray(zones[side], dtype=float).reshape(-1, 5)
        row = zs[np.maximum(who, 0)] if len(zs) else np.full((n, 5), np.nan)
        zlo, zhi = np.where(has, row[:, 1], np.nan), np.where(has, row[:, 2], np.nan)
        with np.errstate(invalid="ignore"):
            if side == 1:
                dist, inside = np.maximum(c - zhi, 0) / a, l_ <= zhi
            else:
                dist, inside = np.maximum(zlo - c, 0) / a, h >= zlo
            out[f"{name}_low"], out[f"{name}_high"], out[f"{name}_dist"] = zlo, zhi, dist
            out[f"in_{name}"] = (has & (idx > row[:, 0]) & inside).astype(float)
            out[f"{name}_fresh"] = (has & (row[:, 4] >= idx)).astype(float)
    _warm(f, out["in_demand"], out["in_supply"], out["demand_fresh"], out["supply_fresh"])
    return out


# --- more trend, volume and volatility ----------------------------------------------------------------------------------


@reg("ema_ribbon", "EMA ribbon", "trend", [P("fastest", 8, 2, 100, "Fastest EMA"), P("slowest", 55, 5, 400, "Slowest EMA"), P("count", 6, 3, 12, "EMAs")],
     outputs=(("aligned", "Aligned (+1 all rising in order, -1 falling, 0 tangled)"), ("width_atr", "Width, in ATR"), ("compressed", "Compressed (1 = tight)"),
              ("expanding", "Expanding (1 = widening)")),
     description="Several EMAs from fast to slow. Aligned in order = a clean trend; a tight ribbon (compression) often comes before a "
                 "move, and a widening one shows it under way.", warmup_bars=140)
def _ribbon(f, fastest, slowest, count):
    periods = np.unique(np.round(np.geomspace(fastest, max(slowest, fastest + 1), count)).astype(int))
    m = np.vstack([ema(f.close, int(p)) for p in periods])
    a = f.get("atr", {"period": 14})
    with np.errstate(invalid="ignore"):
        d = np.diff(m, axis=0)
        bull = np.all(d < 0, axis=0)  # faster above slower
        bear = np.all(d > 0, axis=0)
        width = (m.max(axis=0) - m.min(axis=0)) / a  # unknown until every EMA is
        q = pd.Series(width).rolling(100, min_periods=30).quantile(0.2).to_numpy()
        aligned = np.where(bull, 1.0, np.where(bear, -1.0, 0.0))
        aligned[~np.isfinite(m).all(axis=0)] = np.nan
        return {"aligned": aligned, "width_atr": width, "compressed": (width <= q).astype(float),
                "expanding": ((width > shift(width)) & (shift(width) > shift(width, 2)) & (shift(width, 2) > shift(width, 3))).astype(float)}


@reg("ema_slope", "EMA slope", "trend", [P("period", 20, 2, 400, "EMA period"), P("bars", 5, 1, 100, "Over bars")],
     outputs=(("pct", "Change %"), ("atr", "Change, in ATR")),
     description="How steeply an EMA rises or falls over the last N bars: in % and in ATRs (comparable across stocks).", warmup_bars=140)
def _ema_slope(f, period, bars):
    e = ema(f.close, period)
    ch = e - shift(e, bars)
    return {"pct": ch / shift(e, bars) * 100, "atr": ch / f.get("atr", {"period": 14})}


@reg("anchored_vwap", "Anchored VWAP", "volume", [Param("anchor", "swing_low", 0, 0, "Anchor", ("swing_low", "swing_high", "week", "gap")), P("strength", 5, 1, 50, "Swing bars each side")],
     outputs=(("value", "Anchored VWAP"),), overlay=True, needs_volume=True,
     description="The volume-weighted average price since an event: the last swing low or high (known once confirmed), the week's "
                 "first bar, or today's open after a gap. Where buyers (sellers) since then break even.")
def _avwap(f, anchor, strength):
    n = f.n
    tp = _src(f, "hlc3")
    v = np.nan_to_num(f.volume)
    cpv, cv = np.cumsum(tp * v), np.cumsum(v)
    out = np.full(n, np.nan)
    if anchor in ("swing_low", "swing_high"):
        want = -1 if anchor == "swing_low" else 1
        sw = [x for x in _swings(f, strength) if x[3] == want]
        j, at = 0, None
        for t in range(n):
            while j < len(sw) and sw[j][0] <= t:
                at = sw[j][1]
                j += 1
            if at is not None:
                vol = cv[t] - (cv[at - 1] if at else 0)
                out[t] = (cpv[t] - (cpv[at - 1] if at else 0)) / vol if vol > 0 else np.nan
        return {"value": out}
    starts = f.day_starts()
    if anchor == "week":
        wk = (f.day + 3) // 7  # epoch day 0 was a Thursday: weeks start on Monday
        first = np.r_[True, wk[1:] != wk[:-1]]
        idx = np.maximum.accumulate(np.where(first, np.arange(n), 0))
    else:  # gap: today's open, when today opened away from yesterday's range; else unknown
        idx = starts
    for t in range(n):
        at = idx[t]
        if anchor == "gap":
            prev = np.flatnonzero(f.day[:at] == f.day[at - 1]) if at else []
            if not len(prev) or f.low[prev].min() <= f.open[at] <= f.high[prev].max():
                continue
        vol = cv[t] - (cv[at - 1] if at else 0)
        out[t] = (cpv[t] - (cpv[at - 1] if at else 0)) / vol if vol > 0 else np.nan
    return {"value": out}


@reg("hv", "Historical volatility", "volatility", [P("period", 20, 5, 400, "Bars")],
     outputs=(("annualized", "Annualized %"), ("today", "Realized today, annualized %"), ("rank", "Rank vs the last 100 bars (0–100)")),
     description="How much the price has moved: the standard deviation of bar returns, scaled to a year; today's realized volatility "
                 "so far; and where the current reading sits among recent ones.")
def _hv(f, period):
    r = np.log(f.close / shift(f.close))
    per_year = math.sqrt(252 * 375 / max(1, f.interval))
    hv = pd.Series(r).rolling(period, min_periods=period).std(ddof=0).to_numpy() * per_year * 100  # TradingView's
    starts = f.day_starts()
    r2 = np.where(np.arange(f.n) == starts, 0.0, np.nan_to_num(r) ** 2)
    cs = np.cumsum(r2)
    base = np.where(starts > 0, cs[np.maximum(starts - 1, 0)], 0.0)
    cnt = np.arange(f.n) - starts
    today = np.where(cnt > 1, np.sqrt((cs - base) / np.maximum(cnt, 1)) * per_year * 100, np.nan)
    rank = pd.Series(hv).round(9).rolling(100, min_periods=20).rank(pct=True).to_numpy() * 100  # equal readings tie, whatever the rounding
    return {"annualized": hv, "today": today, "rank": rank}


@reg("volume_roc", "Volume rate of change", "volume", [P("period", 10, 1, 200, "Bars back")], needs_volume=True,
     description="This bar's volume against the volume N bars ago, % (volume picking up or drying out).")
def _vroc(f, period):
    prev = shift(f.volume, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"value": np.where(prev > 0, (f.volume / prev - 1) * 100, np.nan)}


@reg("divergence", "Divergence", "momentum", [Param("against", "rsi", 0, 0, "Compared with", ("rsi", "macd", "obv")), P("lookback", 20, 5, 200, "Bars back")],
     outputs=(("bearish", "Bearish divergence"), ("bullish", "Bullish divergence")),
     description="The price makes a new N-bar high but RSI / MACD / OBV does not (bearish), or a new low that the indicator does not "
                 "confirm (bullish): the move is losing strength.", warmup_bars=140)
def _div(f, against, lookback):
    if against == "rsi":
        x = rsi_of(f.close, 14)
    elif against == "macd":
        x = ema(f.close, 12) - ema(f.close, 26)
    else:
        x = np.cumsum(np.sign(np.nan_to_num(f.close - shift(f.close))) * np.nan_to_num(f.volume))
    roll = lambda a, fn: getattr(pd.Series(a).rolling(lookback, min_periods=lookback), fn)().shift(1).to_numpy()  # noqa: E731
    ph, pl, xh, xl = roll(f.high, "max"), roll(f.low, "min"), roll(x, "max"), roll(x, "min")
    with np.errstate(invalid="ignore"):
        return {"bearish": ((f.high > ph) & (x < xh)).astype(float), "bullish": ((f.low < pl) & (x > xl)).astype(float)}


# --- candlestick patterns -----------------------------------------------------------------------------------------------


def _parts(f: Frame):
    body = np.abs(f.close - f.open)
    rng = f.high - f.low
    upper = f.high - np.maximum(f.open, f.close)
    lower = np.minimum(f.open, f.close) - f.low
    bull, bear = f.close > f.open, f.close < f.open
    avg_body = shift(sma(body, 10))
    down = shift(f.close) < shift(f.close, 4)  # the bars before fell
    up = shift(f.close) > shift(f.close, 4)
    return body, rng, upper, lower, bull, bear, avg_body, down, up


def _pattern(id: str, name: str, desc: str):
    def wrap(fn):
        def run(f: Frame):
            sig = fn(f, *_parts(f)).astype(float)
            sig[: min(f.n, 5)] = np.nan
            return {"signal": sig}
        REGISTRY[id] = Indicator(id, name, "patterns", run, [], [("signal", "Pattern (1 = yes)")], signal=True, description=desc)
        return fn
    return wrap


def b1(x: Arr) -> Arr:
    """x one bar earlier, False where unknown."""
    out = np.zeros(len(x), bool)
    out[1:] = x[:-1]
    return out


@_pattern("doji", "Doji", "Open and close nearly equal: indecision.")
def _doji(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (body <= 0.1 * rng)


@_pattern("hammer", "Hammer", "Long lower wick after a fall: buyers stepped in.")
def _hammer(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (lower >= 2 * body) & (upper <= 0.25 * rng) & (body > 0.05 * rng) & down


@_pattern("inverted_hammer", "Inverted hammer", "Long upper wick after a fall.")
def _ihammer(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (upper >= 2 * body) & (lower <= 0.25 * rng) & (body > 0.05 * rng) & down


@_pattern("shooting_star", "Shooting star", "Long upper wick after a rise: sellers pushed back.")
def _star(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (upper >= 2 * body) & (lower <= 0.25 * rng) & (body > 0.05 * rng) & up


@_pattern("hanging_man", "Hanging man", "Hammer shape after a rise.")
def _hanging(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (rng > 0) & (lower >= 2 * body) & (upper <= 0.25 * rng) & (body > 0.05 * rng) & up


@_pattern("bullish_engulfing", "Bullish engulfing", "An up bar whose body covers the previous down bar's.")
def _beng(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return bull & b1(bear) & (f.open <= shift(f.close)) & (f.close >= shift(f.open)) & (body > shift(body))


@_pattern("bearish_engulfing", "Bearish engulfing", "A down bar whose body covers the previous up bar's.")
def _seng(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return bear & b1(bull) & (f.open >= shift(f.close)) & (f.close <= shift(f.open)) & (body > shift(body))


@_pattern("bullish_harami", "Bullish harami", "A small up bar inside the previous large down bar.")
def _bharami(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return bull & b1(bear) & (shift(body) > avg) & (f.close < shift(f.open)) & (f.open > shift(f.close))


@_pattern("bearish_harami", "Bearish harami", "A small down bar inside the previous large up bar.")
def _sharami(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return bear & b1(bull) & (shift(body) > avg) & (f.close > shift(f.open)) & (f.open < shift(f.close))


@_pattern("piercing", "Piercing line", "After a down bar, opens lower and closes above its middle.")
def _pierce(f, body, rng, upper, lower, bull, bear, avg, down, up):
    mid = (shift(f.open) + shift(f.close)) / 2
    return bull & b1(bear) & (f.open < shift(f.close)) & (f.close > mid) & (f.close < shift(f.open))


@_pattern("dark_cloud", "Dark cloud cover", "After an up bar, opens higher and closes below its middle.")
def _dark(f, body, rng, upper, lower, bull, bear, avg, down, up):
    mid = (shift(f.open) + shift(f.close)) / 2
    return bear & b1(bull) & (f.open > shift(f.close)) & (f.close < mid) & (f.close > shift(f.open))


@_pattern("morning_star", "Morning star", "Large down bar, small bar, then a strong up bar: a bottom.")
def _mstar(f, body, rng, upper, lower, bull, bear, avg, down, up):
    b2 = shift(body, 2)
    mid2 = (shift(f.open, 2) + shift(f.close, 2)) / 2
    bear2 = shift(f.close, 2) < shift(f.open, 2)
    return bull & bear2 & (b2 > shift(avg, 2)) & (shift(body) <= 0.3 * b2) & (f.close > mid2)


@_pattern("evening_star", "Evening star", "Large up bar, small bar, then a strong down bar: a top.")
def _estar(f, body, rng, upper, lower, bull, bear, avg, down, up):
    b2 = shift(body, 2)
    mid2 = (shift(f.open, 2) + shift(f.close, 2)) / 2
    bull2 = shift(f.close, 2) > shift(f.open, 2)
    return bear & bull2 & (b2 > shift(avg, 2)) & (shift(body) <= 0.3 * b2) & (f.close < mid2)


@_pattern("three_white_soldiers", "Three white soldiers", "Three up bars in a row, each closing higher and near its high (an upper wick at most "
          "30% of the body), the second and third opening within the bar before's body or at its close.")
def _tws(f, body, rng, upper, lower, bull, bear, avg, down, up):
    c, o = f.close, f.open
    near = bull & (upper <= 0.3 * body)  # each of the three, not only the last (as its description always said)
    opens_in = (o > shift(o)) & (o <= shift(c))  # bars run on without gaps in the day: opening at the last close counts
    return near & b1(near) & b1(b1(near)) & (c > shift(c)) & (shift(c) > shift(c, 2)) & opens_in & b1(opens_in)


@_pattern("three_black_crows", "Three black crows", "Three down bars in a row, each closing lower and near its low (a lower wick at most "
          "30% of the body), the second and third opening within the bar before's body or at its close.")
def _tbc(f, body, rng, upper, lower, bull, bear, avg, down, up):
    c, o = f.close, f.open
    near = bear & (lower <= 0.3 * body)
    opens_in = (o < shift(o)) & (o >= shift(c))
    return near & b1(near) & b1(b1(near)) & (c < shift(c)) & (shift(c) < shift(c, 2)) & opens_in & b1(opens_in)


@_pattern("inside_bar", "Inside bar", "High and low inside the previous bar's: a pause before a move.")
def _inside(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (f.high <= shift(f.high)) & (f.low >= shift(f.low))


@_pattern("outside_bar", "Outside bar", "High above and low below the previous bar's.")
def _outside(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return (f.high > shift(f.high)) & (f.low < shift(f.low))


@_pattern("marubozu_bull", "Bullish marubozu", "A full up bar with almost no wicks.")
def _mbull(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return bull & (rng > 0) & (body >= 0.9 * rng) & (body > avg)


@_pattern("marubozu_bear", "Bearish marubozu", "A full down bar with almost no wicks.")
def _mbear(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return bear & (rng > 0) & (body >= 0.9 * rng) & (body > avg)


@_pattern("tweezer_bottom", "Tweezer bottom", "Two bars with the same low, a down bar then an up bar.")
def _tbot(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return bull & b1(bear) & (np.abs(f.low - shift(f.low)) <= 0.0005 * f.close)


@_pattern("tweezer_top", "Tweezer top", "Two bars with the same high, an up bar then a down bar.")
def _ttop(f, body, rng, upper, lower, bull, bear, avg, down, up):
    return bear & b1(bull) & (np.abs(f.high - shift(f.high)) <= 0.0005 * f.close)


# --- the catalog for the dashboard --------------------------------------------------------------------------------------

CATEGORIES = [
    ("trend", "Trend and moving averages"), ("structure", "Market structure, chart patterns and smart-money levels"), ("momentum", "Momentum and oscillators"), ("volume", "Volume"),
    ("volatility", "Volatility and channels"), ("levels", "Levels and session"), ("patterns", "Candlestick patterns"),
    ("price", "The bar"), ("session", "Time of day"),
]


def catalog() -> dict:
    return {
        "categories": [{"id": c, "label": lab} for c, lab in CATEGORIES],
        "indicators": [REGISTRY[k].describe() for k in REGISTRY],
    }


# The snapshot kept with every trade (what the learner compares across trades): one number per entry.
SNAPSHOT: List[Tuple[str, str, dict, str]] = [
    ("rsi", "rsi", {}, "value"), ("adx", "adx", {}, "adx"), ("di_spread", "adx", {}, "plus_di"), ("rvol", "rvol", {}, "value"),
    ("rvol_tod", "rvol_tod", {}, "value"), ("volume_z", "volume_z", {}, "value"), ("vwap_dist_atr", "vwap_dist", {}, "atr"),
    ("ema20_dist_atr", "ma_dist", {"period": 20}, "atr"), ("ema50_dist_atr", "ma_dist", {"period": 50}, "atr"),
    ("bb_percent_b", "bbands", {}, "percent_b"), ("bb_width", "bbands", {}, "bandwidth"), ("natr", "natr", {}, "value"),
    ("supertrend_dir", "supertrend", {}, "direction"), ("macd_hist", "macd", {}, "hist"), ("stoch_k", "stoch", {}, "k"),
    ("cci", "cci", {}, "value"), ("mfi", "mfi", {}, "value"), ("cmf", "cmf", {}, "value"), ("chop", "chop", {}, "value"),
    ("minutes_since_open", "session", {}, "minutes_since_open"), ("day_change_pct", "day", {}, "change_pct"),
    ("range_position", "day", {}, "range_position"), ("gap_pct", "gap", {}, "value"), ("roc10", "roc", {}, "value"),
    ("structure_trend", "structure", {}, "trend"), ("ribbon_aligned", "ema_ribbon", {}, "aligned"), ("ribbon_width_atr", "ema_ribbon", {}, "width_atr"),
    ("hv_rank", "hv", {}, "rank"), ("ema20_slope_atr", "ema_slope", {}, "atr"),
]


def snapshot(f: Frame, at: int = -1) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    for name, ind, params, outp in SNAPSHOT:
        try:
            v = f.last(ind, params, outp, at)
        except Exception:  # noqa: BLE001 - a missing input (no volume on an index) is just unknown
            v = None
        if name == "di_spread" and v is not None:
            m = f.last("adx", {}, "minus_di", at)
            v = None if m is None else v - m
        if name == "macd_hist" and v is not None:
            c = f.close[at]
            v = v / c * 100 if c else None
        out[name] = None if v is None else round(float(v), 4)
    return out


# The market intelligence engines' detectors (app/intelligence) register here too, so a rule, a backtest and the
# snapshot read the same numbers. Imported last: they build on the indicators above.
from .. import intelligence as _intelligence  # noqa: E402,F401
