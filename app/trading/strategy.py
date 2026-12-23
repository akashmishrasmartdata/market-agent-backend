"""
Trading strategies as data: entry and exit rules over any indicator (app/trading/indicators.py), plus how the stop,
target, trailing stop and holding time are set. The built-in strategies and the user's own are the same kind of object,
so every one can be backtested, switched on or off, and traded by the autonomous agent the same way.

A rule is a condition tree:
    {"all": [cond, ...]} / {"any": [cond, ...]} / {"not": cond} /
    {"left": operand, "op": "gt|gte|lt|lte|eq|cross_above|cross_below|rising|falling|between|near|is|is_not",
     "right": operand, "bars": n, "low": operand, "high": operand, "pct": x}
and an operand is a number, a price field ("close"), an indicator
    {"ind": "ema", "params": {"period": 9}, "out": "value", "shift": 0, "mult": 1, "add_atr": 0, "tf": "15m"}
("tf", optional, a longer chart than the strategy's own: read from its last finished bar), a custom formula over
indicators {"formula": "(ema(9) - ema(21)) / atr(14)"} (app/trading/formula.py), or a live-only fact
{"ctx": "model_prob_up"} (the models, news and market breadth at the moment: known live, not in the past bars, so a
strategy using one cannot be backtested).

Beyond the rules: the market regimes and regime tags it trades in, how it enters (a market order, or a limit order a
little better than the signal price that waits a few bars), whether it books part of the profit early (scale-out),
and whether it is an intraday strategy (closed the same day) or a swing / positional one on daily bars (held for days,
run by the swing runner in app/trading/swing.py).

Signals are read at the close of a bar, and acted on after it: no rule sees a later bar.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from . import formula as formulas
from .indicators import DAY_MINUTES, REGISTRY, Frame
from ..intelligence import registry as intel

TIMEFRAMES = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60}
# Charts an operand may be read from (multi-timeframe rules): the strategy's own, or a longer one it divides into.
OPERAND_TFS = {**TIMEFRAMES, "1d": DAY_MINUTES}
TF_TEXT = {"1d": "daily"}
REGIMES = ("bullish", "bearish", "sideways", "volatile", "uncertain")
# Indicator parameters that are a number of bars (the ones that decide how much history an indicator needs).
LENGTH_PARAMS = {"period", "slow", "slowest", "fast", "signal", "lookback", "long", "short", "mid", "smooth", "senkou", "kijun", "tenkan",
                 "k", "d", "strength", "pole_bars", "flag_bars"}
# Indicators that read the previous session (its high, low or close), and the minutes of an NSE session.
SESSION_INDICATORS = {"prev_day": 1, "day": 1, "gap": 1, "pivots": 1, "vp": 6}  # vp: up to the previous week
SESSION_MINUTES = 375
TICK = 0.05  # NSE's price step for most stocks and the index futures
PRICE_FIELDS = ("close", "open", "high", "low", "volume", "hl2", "hlc3", "ohlc4")
CONTEXT = {
    "model_prob_up": "The price and direction models' chance of a rise (0–1)",
    "model_expected_return_pct": "The models' expected move over the holding time, %",
    "models_agree": "1 when the price and direction models point the same way, else 0",
    "news_sentiment": "News sentiment of the last day, -1 to +1 (FinBERT)",
    "nifty_change_pct": "Nifty 50 change today, %",
    "breadth": "Share of the Nifty 500 above its previous close (0–1)",
    "sector_change_pct": "The stock's sector's average change today, %",
    "scanner_score": "The scanner's opportunity score (0–100)",
    "relative_strength_pct": "The stock's change today minus the Nifty 50's, % (above 0 = stronger than the market)",
    "book_imbalance": "Order book: (bid quantity − ask quantity) / both, over the 5 best levels, -1 to +1 (above 0 = more buyers waiting)",
    "expected_volatility_pct": "Volatility the GARCH model expects over the holding time, %",
    "regime_turbulent_prob": "The hidden Markov model's chance that the market is in its turbulent state now (0–1)",
    "anomaly_score": "How unusual the latest bars are (Isolation Forest): 0 normal to 1 very unusual",
    "fundamental_score": "The company's fundamental health score (0–100)",
    "news_shock": "1 when an unusual burst of news hit the stock in the last hour, else 0",
    "pcr": "Index options: put-call ratio of open interest",
    "max_pain_gap_pct": "Index options: how far the futures are from the max-pain strike, % (+ above)",
    "atm_iv": "Index options: implied volatility of the at-the-money options, %",
}
# Extra labels on the regime (app/trading/regime.py): a strategy can need some or avoid some.
REGIME_TAGS = {
    "strong": "a strong trend (ADX high, the trend's EMAs well apart)",
    "momentum": "a fast move with volume behind it",
    "quiet": "low volatility (bands tight, ATR well below normal): breakouts are being prepared",
    "turbulent": "the hidden Markov model sees its turbulent state",
    "anomaly": "unusual market activity right now (Isolation Forest)",
    "event": "a market-moving event is due or under way (results, RBI policy, budget...)",
}
# Asked for often, but not computable from the data there is: said so in the catalog instead of faked.
UNAVAILABLE = [
    {"name": "Cumulative volume delta (CVD)", "why": "needs every trade's aggressor side (bought at the ask or sold at the bid); Upstox's feed gives prices and volumes, not that"},
    {"name": "Order-flow imbalance / footprint charts", "why": "the same: needs trade-by-trade aggressor data; the order book's resting bids and asks are used instead (book_imbalance)"},
    {"name": "Implied volatility of a stock", "why": "only for instruments with options; the option chain page shows it for indices and F&O stocks"},
]
OPS = ("gt", "gte", "lt", "lte", "eq", "cross_above", "cross_below", "rising", "falling", "between", "near", "is", "is_not")
OP_TEXT = {"gt": ">", "gte": "≥", "lt": "<", "lte": "≤", "eq": "=", "cross_above": "crosses above", "cross_below": "crosses below"}


class StrategyError(ValueError):
    pass


# --- operands ------------------------------------------------------------------------------------------------------------


def norm_operand(x: Any, where: str) -> dict:
    """Any accepted operand form -> {"value": n} | {"ind", "params", "out", "shift", "mult", "add_atr"} | {"ctx": name}."""
    if isinstance(x, bool):
        return {"value": 1.0 if x else 0.0}
    if isinstance(x, (int, float)):
        return {"value": float(x)}
    if isinstance(x, str):
        if x in PRICE_FIELDS:
            return {"ind": "price", "params": {}, "out": x, "shift": 0, "mult": 1.0, "add_atr": 0.0}
        try:
            return {"value": float(x)}
        except ValueError:
            raise StrategyError(f"{where}: {x!r} is not a price field ({', '.join(PRICE_FIELDS)}) or a number") from None
    if not isinstance(x, dict):
        raise StrategyError(f"{where}: an operand is a number, a price field or an indicator")
    if "value" in x:
        try:
            return {"value": float(x["value"])}
        except (TypeError, ValueError):
            raise StrategyError(f"{where}: value must be a number") from None
    if "ctx" in x:
        if x["ctx"] not in CONTEXT:
            raise StrategyError(f"{where}: unknown live fact {x['ctx']!r} (known: {', '.join(CONTEXT)})")
        return {"ctx": x["ctx"]}
    if "formula" in x:
        text = str(x.get("formula") or "").strip()
        try:
            formulas.compile_formula(text)
        except formulas.FormulaError as exc:
            raise StrategyError(f"{where}: formula: {exc}") from None
        o = {"formula": text}
        tf = x.get("tf")
        if tf not in (None, ""):
            if tf not in OPERAND_TFS:
                raise StrategyError(f"{where}: tf is one of {', '.join(OPERAND_TFS)}")
            o["tf"] = tf
        return o
    if "price" in x and "ind" not in x:
        x = {**x, "ind": "price", "out": x["price"]}
    ind = x.get("ind")
    spec = REGISTRY.get(str(ind))
    if spec is None:
        raise StrategyError(f"{where}: unknown indicator {ind!r}")
    params = x.get("params") or {}
    try:
        params = spec.resolve(params)
    except ValueError as exc:
        raise StrategyError(f"{where}: {exc}") from None
    outs = [o for o, _ in spec.outputs]
    out = x.get("out") or outs[0]
    if out not in outs:
        raise StrategyError(f"{where}: {spec.name} has no output {out!r} (it has {', '.join(outs)})")
    try:
        sh, mult, add = int(x.get("shift", 0)), float(x.get("mult", 1.0)), float(x.get("add_atr", 0.0))
    except (TypeError, ValueError):
        raise StrategyError(f"{where}: shift, mult and add_atr are numbers") from None
    if not 0 <= sh <= 200:
        raise StrategyError(f"{where}: shift is 0–200 bars")
    o = {"ind": spec.id, "params": params, "out": out, "shift": sh, "mult": mult, "add_atr": add}
    tf = x.get("tf")
    if tf not in (None, ""):
        if tf not in OPERAND_TFS:
            raise StrategyError(f"{where}: tf is one of {', '.join(OPERAND_TFS)}")
        o["tf"] = tf
    return o


def operand_values(o: dict, f: Frame, ctx: Optional[dict]) -> np.ndarray:
    if "value" in o:
        return np.full(f.n, o["value"])
    if "ctx" in o:
        out = np.full(f.n, np.nan)
        v = (ctx or {}).get(o["ctx"])
        if v is not None and f.n:
            out[-1] = float(v)  # a live fact is known only now: the last bar
        return out
    tf = o.get("tf")
    if tf and OPERAND_TFS[tf] != f.interval:
        hf, idx = f.higher(OPERAND_TFS[tf])
        inner = operand_values({k: v for k, v in o.items() if k != "tf"}, hf, None)
        out = np.full(f.n, np.nan)
        ok = idx >= 0
        out[ok] = inner[idx[ok]]
        return out
    if "formula" in o:
        return formulas.evaluate(formulas.compile_formula(o["formula"]), f)
    x = f.get(o["ind"], o["params"], o["out"])
    if o["shift"]:
        y = np.full(f.n, np.nan)
        y[o["shift"]:] = x[: f.n - o["shift"]]
        x = y
    if o["mult"] != 1.0:
        x = x * o["mult"]
    if o["add_atr"]:
        x = x + o["add_atr"] * f.get("atr", {"period": 14})
    return x


SHORT = {
    "vwap": "VWAP", "orb": "ORB", "prev_day": "Previous day", "day": "Today", "pivots": "Pivots", "session": "Session",
    "donchian": "Donchian", "bbands": "Bollinger", "keltner": "Keltner", "supertrend": "Supertrend", "swing": "Swing",
    "squeeze": "Squeeze", "volume_profile": "Volume profile", "vwap_dist": "Distance from VWAP", "ma_dist": "Distance from MA",
    "ichimoku": "Ichimoku", "day_volume": "Volume today", "elder_ray": "Elder-ray", "linreg": "Regression", "gap": "Gap",
    "adx": "ADX", "rvol_tod": "RVOL at this time of day", "volume_z": "Volume z-score", "psar": "Parabolic SAR",
}
HIDDEN = {("vwap", "vwap"): ("mult1", "mult2")}  # parameters that do not change this output


def operand_text(o: dict) -> str:
    if "value" in o:
        return f"{o['value']:g}"
    if "ctx" in o:
        return o["ctx"].replace("_", " ")
    if "formula" in o:
        return f"[{o['formula']}]" + (f" ({TF_TEXT.get(o['tf'], o['tf'])})" if o.get("tf") else "")
    spec = REGISTRY[o["ind"]]
    if o["ind"] == "price":
        base = o["out"].replace("_", " ").capitalize()
    else:
        abbrev = re.search(r"\(([^)]+)\)", spec.name)
        short = SHORT.get(spec.id) or (abbrev.group(1) if abbrev else spec.name)
        defaults = {p.name: p.default for p in spec.params}
        hide = HIDDEN.get((spec.id, o["out"]), ())
        shown = [
            f"{v:g}" if isinstance(v, (int, float)) else str(v)
            for k, v in o["params"].items()
            if k not in hide and (isinstance(v, (int, float)) or v != defaults.get(k))
        ]
        base = f"{short}({', '.join(shown)})" if shown else short
        if len(spec.outputs) > 1:
            label = dict(spec.outputs)[o["out"]]
            if label.lower() not in (short.lower(), "value"):
                base = f"{base} {label if label[:1] in '+-%' or label.isupper() else label.lower()}"
    if o["shift"]:
        base += f" {o['shift']} bar{'s' if o['shift'] > 1 else ''} ago"
    if o["mult"] != 1.0:
        base = f"{o['mult']:g} × {base}"
    if o["add_atr"]:
        base += f" {'+' if o['add_atr'] > 0 else '−'} {abs(o['add_atr']):g} ATR"
    if o.get("tf"):
        base += f" ({TF_TEXT.get(o['tf'], o['tf'])})"
    return base


# --- conditions ----------------------------------------------------------------------------------------------------------


def norm_cond(c: Any, where: str = "rule", depth: int = 0) -> dict:
    if depth > 6:
        raise StrategyError(f"{where}: rules nest at most 6 deep")
    if not isinstance(c, dict):
        raise StrategyError(f"{where}: a rule is an object")
    for g in ("all", "any"):
        if g in c:
            items = c[g]
            if not isinstance(items, list) or not items:
                raise StrategyError(f"{where}: '{g}' needs a list of rules")
            if len(items) > 20:
                raise StrategyError(f"{where}: at most 20 rules in a group")
            return {g: [norm_cond(x, f"{where}.{g}[{i}]", depth + 1) for i, x in enumerate(items)]}
    if "not" in c:
        return {"not": norm_cond(c["not"], f"{where}.not", depth + 1)}
    op = c.get("op")
    if op not in OPS:
        raise StrategyError(f"{where}: op is one of {', '.join(OPS)}")
    out: Dict[str, Any] = {"op": op, "left": norm_operand(c.get("left"), f"{where}.left")}
    if op in ("gt", "gte", "lt", "lte", "eq", "cross_above", "cross_below", "near"):
        out["right"] = norm_operand(c.get("right"), f"{where}.right")
    if op in ("rising", "falling"):
        bars = int(c.get("bars", 1) or 1)
        if not 1 <= bars <= 100:
            raise StrategyError(f"{where}: bars is 1–100")
        out["bars"] = bars
    if op == "between":
        out["low"] = norm_operand(c.get("low"), f"{where}.low")
        out["high"] = norm_operand(c.get("high"), f"{where}.high")
    if op == "near":
        pct = float(c.get("pct", 0.2))
        if not 0 < pct <= 10:
            raise StrategyError(f"{where}: near needs pct between 0 and 10")
        out["pct"] = pct
    return out


def evaluate(c: dict, f: Frame, ctx: Optional[dict] = None) -> np.ndarray:
    """True/False at every bar (unknown = False)."""
    if "all" in c:
        r = np.ones(f.n, bool)
        for x in c["all"]:
            r &= evaluate(x, f, ctx)
        return r
    if "any" in c:
        r = np.zeros(f.n, bool)
        for x in c["any"]:
            r |= evaluate(x, f, ctx)
        return r
    if "not" in c:
        inner = c["not"]
        # "not" of an unknown stays unknown (False): a missing value never passes a rule.
        return ~evaluate(inner, f, ctx) & _known(inner, f, ctx)
    op = c["op"]
    a = operand_values(c["left"], f, ctx)
    with np.errstate(invalid="ignore"):
        if op in ("is", "is_not"):
            r = a > 0.5 if op == "is" else a <= 0.5
            return r & np.isfinite(a)
        if op in ("rising", "falling"):
            k = c["bars"]
            prev = np.full(f.n, np.nan)
            prev[k:] = a[:-k] if k < f.n else prev[k:]
            r = a > prev if op == "rising" else a < prev
            return r & np.isfinite(a) & np.isfinite(prev)
        if op == "between":
            lo, hi = operand_values(c["low"], f, ctx), operand_values(c["high"], f, ctx)
            return (a >= lo) & (a <= hi) & np.isfinite(a) & np.isfinite(lo) & np.isfinite(hi)
        b = operand_values(c["right"], f, ctx)
        ok = np.isfinite(a) & np.isfinite(b)
        if op == "near":
            return ok & (np.abs(a - b) <= np.abs(b) * c["pct"] / 100)
        if op in ("cross_above", "cross_below"):
            pa, pb = np.r_[np.nan, a[:-1]], np.r_[np.nan, b[:-1]]
            okp = ok & np.isfinite(pa) & np.isfinite(pb)
            return okp & ((pa <= pb) & (a > b) if op == "cross_above" else (pa >= pb) & (a < b))
        r = {"gt": a > b, "gte": a >= b, "lt": a < b, "lte": a <= b, "eq": np.isclose(a, b)}[op]
        return r & ok


def _known(c: dict, f: Frame, ctx: Optional[dict]) -> np.ndarray:
    if "all" in c or "any" in c:
        r = np.ones(f.n, bool)
        for x in c.get("all") or c.get("any"):
            r &= _known(x, f, ctx)
        return r
    if "not" in c:
        return _known(c["not"], f, ctx)
    r = np.isfinite(operand_values(c["left"], f, ctx))
    for k in ("right", "low", "high"):
        if k in c:
            r &= np.isfinite(operand_values(c[k], f, ctx))
    return r


def cond_text(c: dict) -> str:
    if "all" in c:
        return " and ".join(f"({cond_text(x)})" if ("any" in x) else cond_text(x) for x in c["all"])
    if "any" in c:
        return " or ".join(f"({cond_text(x)})" if ("all" in x) else cond_text(x) for x in c["any"])
    if "not" in c:
        return f"not ({cond_text(c['not'])})"
    op, left = c["op"], operand_text(c["left"])
    if c["left"].get("out") == "direction":
        right = (c.get("right") or {}).get("value")
        if op == "is" or (op in ("gt", "gte") and right == 0):
            return f"{left} is up"
        if op == "is_not" or (op in ("lt", "lte") and right == 0):
            return f"{left} is down"
    if op == "is":
        return left
    if op == "is_not":
        return f"no {left}"
    if op in ("rising", "falling"):
        return f"{left} {op} over {c['bars']} bar{'s' if c['bars'] > 1 else ''}"
    if op == "between":
        return f"{left} between {operand_text(c['low'])} and {operand_text(c['high'])}"
    if op == "near":
        return f"{left} within {c['pct']:g}% of {operand_text(c['right'])}"
    return f"{left} {OP_TEXT[op]} {operand_text(c['right'])}"


def explain(c: dict, f: Frame, at: int = -1, ctx: Optional[dict] = None) -> List[dict]:
    """The leaf rules at one bar: each with its text, whether it held and the values compared (for the trade's record)."""
    leaves: List[dict] = []

    def walk(x: dict) -> None:
        for g in ("all", "any"):
            if g in x:
                for y in x[g]:
                    walk(y)
                return
        if "not" in x:
            walk(x["not"])
            return
        held = bool(evaluate(x, f, ctx)[at]) if f.n else False
        vals = {}
        for k in ("left", "right", "low", "high"):
            if k in x:
                v = operand_values(x[k], f, ctx)[at] if f.n else np.nan
                vals[k] = None if not np.isfinite(v) else round(float(v), 4)
        leaves.append({"rule": cond_text(x), "held": held, "values": vals})

    walk(c)
    return leaves


def operands(c: Optional[dict]) -> List[dict]:
    """Every operand of a rule tree."""
    if not c:
        return []
    for g in ("all", "any"):
        if g in c:
            return [o for x in c[g] for o in operands(x)]
    if "not" in c:
        return operands(c["not"])
    return [c[k] for k in ("left", "right", "low", "high") if isinstance(c.get(k), dict)]


def uses_context(c: Optional[dict]) -> bool:
    if not c:
        return False
    for g in ("all", "any"):
        if g in c:
            return any(uses_context(x) for x in c[g])
    if "not" in c:
        return uses_context(c["not"])
    return any("ctx" in c.get(k, {}) for k in ("left", "right", "low", "high"))


def indicators_used(c: Optional[dict]) -> List[str]:
    if not c:
        return []
    out: List[str] = []
    for g in ("all", "any"):
        if g in c:
            for x in c[g]:
                out += indicators_used(x)
            return out
    if "not" in c:
        return indicators_used(c["not"])
    for k in ("left", "right", "low", "high"):
        o = c.get(k) or {}
        if "ind" in o:
            out.append(o["ind"])
        elif "formula" in o:
            out += [k_ for k_, _ in formulas.indicators_in(formulas.compile_formula(o["formula"]))]
    return out


# --- the strategy --------------------------------------------------------------------------------------------------------


class Level(BaseModel):
    """Where the stop or target goes. stop: atr (multiple of ATR 14), pct, indicator (its value, e.g. VWAP or the
    opening range's low), swing (the last swing low/high of `value` bars a side). target: rr (multiple of the risk),
    atr, pct, indicator."""

    type: Literal["atr", "pct", "rr", "indicator", "swing"]
    value: float = Field(default=1.5, ge=0, le=100)
    operand: Optional[dict] = None  # the indicator for type = indicator (long side; short uses short_operand or the same)
    short_operand: Optional[dict] = None


class Trailing(BaseModel):
    type: Literal["none", "atr", "pct", "indicator"] = "none"
    value: float = Field(default=1.5, ge=0, le=100)
    after_r: float = Field(default=1.0, ge=0, le=20, description="Start trailing once the trade is this many R in profit")
    operand: Optional[dict] = None
    short_operand: Optional[dict] = None


class EntryOrder(BaseModel):
    """How a signal is entered: at the market at once; with a limit order a little better than the signal bar's
    close that waits a few bars (no fill = no trade: it gives up the moves that never pull back); or (stop, 17 Dec)
    once the price crosses the signal bar's high (a buy) or breaks its low (a sell short), waiting a few bars: the
    signal bar is a completed confirmation candle, and only a move beyond it is entered."""

    type: Literal["market", "limit", "stop"] = "market"
    offset_atr: float = Field(default=0.1, ge=0, le=3, description="limit: this many ATR better than the signal bar's close; stop: this many ATR beyond its high / low (at least one tick)")
    expire_bars: int = Field(default=2, ge=1, le=20, description="limit / stop: cancelled when not filled within this many bars")


class QualityGate(BaseModel):
    """A trade quality score out of 100 before an entry (app/trading/atps.py): trend 20, EMA alignment 15, volume 20,
    VWAP 10, market structure 10, AI 15, reward to risk 10. Any mandatory condition that fails rejects the trade
    whatever the score; under `min_score` it is not taken (from `watch_score` up it is put on the watchlist)."""

    min_score: int = Field(default=80, ge=0, le=100, description="Least score to trade (90 and up: high priority)")
    watch_score: int = Field(default=70, ge=0, le=100, description="From this score up to min_score: watchlist only, no trade")
    trend_tf: Literal["1m", "3m", "5m", "10m", "15m", "30m", "1h"] = Field(default="1h", description="The chart of the overall trend and the 200 EMA")
    confirm_tf: Literal["1m", "3m", "5m", "10m", "15m", "30m", "1h"] = Field(default="15m", description="The chart of the trend confirmation: EMA alignment, ADX, market structure")


class ScaleOut(BaseModel):
    """Book part of the position early: at `at_r` R of profit sell `fraction` of it, and (move_stop = entry) move the
    rest's stop to the entry, so the trade can no longer lose much."""

    enabled: bool = False
    at_r: float = Field(default=1.0, gt=0, le=10)
    fraction: float = Field(default=0.5, gt=0, lt=1)
    move_stop: Literal["entry", "none"] = "entry"


ROTATION_TEXT = {
    "momentum_12_1": "with the highest 12-month return leaving out the last month (momentum 12-1)",
    "nse_momentum": "with the highest momentum score (6- and 12-month returns, each divided by the 1-year volatility, normalised and averaged, as the Nifty200 Momentum 30)",
    "low_volatility": "with the lowest volatility of daily returns over the last year",
    "momentum_6m": "with the highest 6-month return, of those up over 6 months",
    "below_sma20": "furthest below their 20-day average (buy the dip)",
}


class Rotation(BaseModel):
    """A rotation strategy (the strategy trial, app/trading/trial.py): on each rebalance day it holds the `top` stocks of
    its universe by `score` (equal amounts), selling the ones that dropped out and buying the newcomers, at the day's
    close. `gate`: hold nothing while it is shut (dual momentum: the Nifty 50 under its 200-day average)."""

    score: Literal["momentum_12_1", "nse_momentum", "low_volatility", "momentum_6m", "below_sma20"]
    top: int = Field(default=10, ge=1, le=30)
    rebalance: Literal["weekly", "monthly", "half_yearly"] = "monthly"
    gate: Optional[Literal["nifty_above_sma200"]] = None


RULE_TEXT_KEYS = ("buy_when", "sell_short_when", "exit_long_when", "exit_short_when", "stop", "target", "trailing", "entry", "hold", "book")
TRIAL_KINDS = ("close_rules", "sar", "adx_di", "ichimoku", "supertrend_weekly", "bollinger_5m", "gem", "low_vol_30", "momentum_30", "rotation")
TRIAL_CATEGORIES = {"swing": "Swing", "positional": "Positional", "allocation": "Portfolio allocation", "intraday": "Intraday", "experimental": "Experimental"}


class TrialSpec(BaseModel):
    """How the strategy trial (app/trading/trial.py) trades a published strategy: `kind` names the code that follows
    its published rules (close_rules = the long_entry / long_exit rules at the close; rotation = `rotation`; the others
    are written out in trial.py), `rules` says them in words for the Strategies page, `verified` and `pending` say how
    far the published source could be checked (pending: SOURCE VERIFICATION PENDING or DATA PENDING items)."""

    kind: Literal["close_rules", "sar", "adx_di", "ichimoku", "supertrend_weekly", "bollinger_5m", "gem", "low_vol_30", "momentum_30", "rotation"]
    category: Literal["swing", "positional", "allocation", "intraday", "experimental"]
    universe: Literal["nifty50", "nifty100", "nifty200", "gem"] = "nifty50"
    source: str = Field(default="", max_length=600)
    verified: Literal["verified", "partly", "pending"] = "verified"
    pending: List[str] = Field(default_factory=list, max_length=12)
    rules: Dict[str, str] = Field(default_factory=dict, description="buy_when, sell_short_when, exit_long_when, exit_short_when, stop, target, "
                                                                     "trailing, entry, hold, book: the rules in words, as the trial trades them")


class StrategyDef(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    timeframe: Literal["1m", "3m", "5m", "10m", "15m", "30m", "1h", "1d"] = "5m"
    holding: Literal["intraday", "swing"] = Field(default="intraday", description="intraday: closed the same day; swing: daily bars, held for days (positional = a long max_hold_days)")
    max_hold_days: int = Field(default=10, ge=1, le=250, description="swing: the longest a position is held, trading days")
    instruments: Literal["stocks", "index", "both"] = "stocks"
    direction: Literal["long", "short", "both"] = "both"
    regimes: List[Literal["bullish", "bearish", "sideways", "volatile", "uncertain"]] = Field(default_factory=list, description="Allowed market regimes; empty = any")
    require_tags: List[Literal["strong", "momentum", "quiet", "turbulent", "anomaly", "event"]] = Field(default_factory=list, description="Regime tags that must all be present")
    avoid_tags: List[Literal["strong", "momentum", "quiet", "turbulent", "anomaly", "event"]] = Field(default_factory=list, description="No new trade while any of these tags is present")
    counter_trend: bool = Field(default=False, description="Allowed to buy in a falling market or sell short in a rising one (mean reversion)")
    session_start: str = "09:20"
    session_end: str = "15:00"
    long_entry: Optional[dict] = None
    short_entry: Optional[dict] = None
    long_exit: Optional[dict] = None
    short_exit: Optional[dict] = None
    stop: Level = Field(default_factory=lambda: Level(type="atr", value=1.5))
    target: Level = Field(default_factory=lambda: Level(type="rr", value=2.0))
    trailing: Trailing = Field(default_factory=Trailing)
    max_hold_minutes: int = Field(default=60, ge=1, le=375)
    min_rr: float = Field(default=1.5, ge=0, le=20)
    models: Literal["off", "confirm"] = Field(default="off", description="confirm = trade only when the models do not point the other way")
    entry: EntryOrder = Field(default_factory=EntryOrder)
    scale_out: ScaleOut = Field(default_factory=ScaleOut)
    quality: Optional[QualityGate] = Field(default=None, description="A trade quality score before each entry (the single strategy, ATPS)")
    # How it uses each market intelligence engine (app/intelligence): context, confirmation, mandatory or research_only
    # (the default, not stored). Mandatory engines' conditions join the entry rules, read on intelligence_tf.
    intelligence: Dict[str, str] = Field(default_factory=dict, description="Market intelligence engine -> context | confirmation | mandatory | research_only")
    intelligence_tf: Optional[Literal["1m", "3m", "5m", "10m", "15m", "30m", "1h", "1d"]] = Field(
        default=None, description="The chart the mandatory engines are read on (its own, or a longer one it divides into); none = its own")
    # The strategy trial (app/trading/trial.py, the owner's request of 23 Dec 2026): a published strategy kept as it is
    # published, in a paper book of its own (Rs 10 lakh, 10 positions of Rs 1 lakh), in and out at the day's close, out
    # on its exit rule or its rotation only (its stop and target are not used), never in the auto trader.
    own_book: bool = Field(default=False, description="Trades in its own paper book in the strategy trial (daily bars, at the close, exit rule only), not in the auto trader")
    rotation: Optional[Rotation] = Field(default=None, description="A rotation strategy (own_book): holds the top stocks by a score, rebalanced weekly, monthly or half-yearly")
    rank_by: Optional[dict] = Field(default=None, description="own_book: with more signals than free positions, the higher value first (rank_low_first: the lower)")
    rank_low_first: bool = False
    trial: Optional[TrialSpec] = Field(default=None, description="own_book: how the strategy trial trades it (its published rules, in code)")

    @property
    def coded(self) -> bool:
        """An own_book strategy whose rules are written out in the trial's code (not in long_entry / long_exit)."""
        return self.trial is not None and self.trial.kind not in ("close_rules", "rotation")

    @field_validator("session_start", "session_end")
    @classmethod
    def hhmm(cls, v: str) -> str:
        if not re.fullmatch(r"(0?9|1[0-5]):[0-5]\d", v):
            raise ValueError("a time between 09:15 and 15:30, as HH:MM")
        return v if len(v) == 5 else "0" + v

    @model_validator(mode="after")
    def rules(self) -> "StrategyDef":
        for k in ("long_entry", "short_entry", "long_exit", "short_exit"):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, norm_cond(v, k))
        if self.rotation is not None and not self.own_book:
            raise ValueError("a rotation strategy trades in its own book (own_book)")
        if self.trial is not None and not self.own_book:
            raise ValueError("a trial strategy trades in its own book (own_book)")
        if self.own_book:
            intraday = self.trial is not None and self.trial.kind == "bollinger_5m"
            if self.holding != ("intraday" if intraday else "swing"):
                raise ValueError("own_book strategies run on daily bars (holding swing, timeframe 1d)" if not intraday
                                 else "the 5-minute trial strategy is intraday (holding intraday)")
            if self.trial is not None and self.trial.kind == "rotation" and self.rotation is None:
                raise ValueError("a rotation trial strategy needs its rotation")
            if self.rotation is None and not self.coded and not self.long_exit:
                raise ValueError("an own_book strategy without a rotation needs long_exit rules: it has no stop and no target")
            if self.rank_by is not None:
                self.rank_by = norm_operand(self.rank_by, "rank_by")
        if self.direction in ("long", "both") and not self.long_entry and self.rotation is None and not self.coded:
            raise ValueError("a strategy that buys needs long_entry rules")
        if self.direction in ("short", "both") and not self.short_entry and not self.coded:
            raise ValueError("a strategy that sells short needs short_entry rules")
        for name, lev in (("stop", self.stop), ("target", self.target)):
            if name == "stop" and lev.type == "rr":
                raise ValueError("the stop is atr, pct, indicator or swing (rr is for the target)")
            if name == "target" and lev.type == "swing":
                raise ValueError("the target is rr, atr, pct or indicator")
            if lev.type == "indicator":
                if not lev.operand:
                    raise ValueError(f"the {name} of type indicator needs an operand")
                lev.operand = norm_operand(lev.operand, f"{name}.operand")
                lev.short_operand = norm_operand(lev.short_operand, f"{name}.short_operand") if lev.short_operand else None
            elif lev.value <= 0:
                raise ValueError(f"the {name}'s value must be above 0")
        if self.trailing.type == "indicator":
            if not self.trailing.operand:
                raise ValueError("an indicator trailing stop needs an operand")
            self.trailing.operand = norm_operand(self.trailing.operand, "trailing.operand")
            self.trailing.short_operand = norm_operand(self.trailing.short_operand, "trailing.short_operand") if self.trailing.short_operand else None
        if (self.timeframe == "1d") != (self.holding == "swing"):
            raise ValueError("a swing (positional) strategy runs on daily bars (timeframe 1d), and daily bars are for swing strategies only")
        if self.holding == "swing" and self.instruments != "stocks":
            raise ValueError("swing strategies trade stocks (index positions are intraday only)")
        if self.holding == "swing" and self.direction != "long":
            raise ValueError("swing strategies buy only: a stock cannot be sold short overnight in the cash market")
        if self.holding == "swing" and self.live_only:
            raise ValueError("swing strategies read daily bars only: live facts (ctx) such as news or the models are for intraday strategies")
        if self.scale_out.enabled and self.target.type == "rr" and self.scale_out.at_r >= self.target.value:
            raise ValueError(f"the scale-out ({self.scale_out.at_r:g}R) must come before the target ({self.target.value:g}R)")
        own = OPERAND_TFS[self.timeframe]
        try:
            self.intelligence = intel.check_modes(self.intelligence)
        except intel.IntelError as exc:
            raise ValueError(str(exc)) from None
        if self.intelligence_tf is not None:
            m = OPERAND_TFS[self.intelligence_tf]
            if m == own:
                self.intelligence_tf = None
            elif m < own or (self.intelligence_tf != "1d" and m % own):
                raise ValueError(f"intelligence_tf: a {self.timeframe} strategy reads the engines on its own chart or a longer one it divides into")
        for o in self.all_operands():
            tf = o.get("tf")
            if not tf:
                continue
            m = OPERAND_TFS[tf]
            if m == own:
                o.pop("tf")
            elif m < own or (tf != "1d" and m % own):
                longer = [k for k, v in OPERAND_TFS.items() if v > own and (k == "1d" or v % own == 0)]
                raise ValueError(f"a rule on the {tf} chart needs a strategy on a shorter one it divides into "
                                 f"(a {self.timeframe} strategy can read {', '.join(longer)})")
        if self.session_start >= self.session_end:
            raise ValueError("session_start must be before session_end")
        if self.quality is not None:
            if self.swing:
                raise ValueError("the quality score is for intraday strategies")
            for name, tf in (("trend_tf", self.quality.trend_tf), ("confirm_tf", self.quality.confirm_tf)):
                m = OPERAND_TFS[tf]
                if m < own or m % own:
                    raise ValueError(f"quality.{name}: a {self.timeframe} strategy scores on its own chart or a longer one it divides into")
            if self.quality.watch_score > self.quality.min_score:
                raise ValueError("quality.watch_score must not be above quality.min_score")
        return self

    # --- reading it --------------------------------------------------------------------------------------------------

    @property
    def minutes(self) -> int:
        return OPERAND_TFS[self.timeframe]

    @property
    def swing(self) -> bool:
        return self.holding == "swing"

    def all_operands(self) -> List[dict]:
        out: List[dict] = []
        for k in ("long_entry", "short_entry", "long_exit", "short_exit"):
            out += operands(getattr(self, k))
        for side in self.sides():
            r = self.mandatory_rule(side)
            if r is not None:
                out += operands(r)
        for lev in (self.stop, self.target, self.trailing):
            out += [o for o in (lev.operand, lev.short_operand) if isinstance(o, dict)]
        if isinstance(self.rank_by, dict):
            out.append(self.rank_by)
        return out

    def bars_needed(self) -> int:
        """Bars of its own chart its indicators need to settle: each indicator's warm-up (three times its longest length
        for an average, an EMA of 200 needing about 600 bars; ten times for Wilder's smoothing, RSI 14 about 140; at
        least the bars it needs whatever its lengths), a longer chart's (multi-timeframe, the daily one too) counted in
        this chart's bars. 0 for a swing strategy: live it reads years of daily bars (settle_bars() says how many it
        needs, for a backtest's warm-up)."""
        return 0 if self.swing else self.settle_bars()

    def settle_bars(self) -> int:
        """bars_needed() for any strategy, a swing one too (in daily bars)."""
        most = 0
        for o in self.all_operands():
            spec = REGISTRY.get(str(o.get("ind") or ""))
            if spec is None:
                continue
            try:
                p = spec.resolve(o.get("params") or {})
            except ValueError:
                continue
            longest = max([float(v) for k, v in p.items() if k in LENGTH_PARAMS and isinstance(v, (int, float))] or [0.0])
            scale = max(1, OPERAND_TFS[o["tf"]] // self.minutes) if o.get("tf") in OPERAND_TFS else 1
            most = max(most, int(max(spec.warmup * longest, spec.warmup_bars) * scale))
            # Lengths in sessions (Phase 6): RVOL at this time of day reads the last `days` sessions, the pivots and the
            # day's change the previous one. Counted as 0 before: a backtest's first 3 sessions had no RVOL of the day and
            # the next ones averaged fewer than 10 days, and a live 5-minute frame (600 bars) held 8 sessions, not 10.
            sessions = SESSION_INDICATORS.get(str(o.get("ind")), 0) + int(p.get("days") or 0)
            if sessions:
                most = max(most, sessions * (1 if self.swing else -(-SESSION_MINUTES // self.minutes)))
        return most

    @property
    def higher_tfs(self) -> List[str]:
        """The longer charts its rules read (multi-timeframe)."""
        return sorted({o["tf"] for o in self.all_operands() if o.get("tf")}, key=lambda k: OPERAND_TFS[k])

    @property
    def live_only(self) -> bool:
        return any(uses_context(getattr(self, k)) for k in ("long_entry", "short_entry", "long_exit", "short_exit"))

    def window(self) -> Tuple[int, int]:
        a, b = (int(x[:2]) * 60 + int(x[3:]) for x in (self.session_start, self.session_end))
        return a, b

    def sides(self) -> List[str]:
        return ["long", "short"] if self.direction == "both" else [self.direction]

    @property
    def mandatory(self) -> List[str]:
        """The intelligence engines whose conditions every entry must meet."""
        return [k for k, v in self.intelligence.items() if v == intel.MANDATORY]

    def mandatory_rule(self, side: str, only: Optional[str] = None) -> Optional[dict]:
        """The mandatory engines' conditions for `side`, as one rule (None: no mandatory engine)."""
        names = [only] if only else self.mandatory
        if not names:
            return None
        parts = [norm_cond(intel.rule(k, side, self.intelligence_tf), f"intelligence.{k}") for k in names]
        return parts[0] if len(parts) == 1 else {"all": parts}

    def _intel_frame(self, f: Frame) -> Tuple[Frame, np.ndarray]:
        """The frame the engines are read on (intelligence_tf, built from this one) and, for each of this frame's bars,
        the index of that frame's last finished bar (-1: none yet)."""
        if not self.intelligence_tf:
            return f, np.arange(f.n)
        return f.higher(OPERAND_TFS[self.intelligence_tf])

    def intel_known(self, f: Frame, module: str) -> np.ndarray:
        """At each bar: whether the engine is warmed up and has its data there (else a mandatory engine fails closed)."""
        m = intel.MODULES[module]
        g, idx = self._intel_frame(f)
        if not g.n:
            return np.zeros(f.n, bool)
        ok = np.arange(1, g.n + 1) >= m.warmup
        if m.warmup_sessions:
            ok &= np.cumsum(np.r_[True, g.day[1:] != g.day[:-1]]) > m.warmup_sessions
        if m.needs_volume and not g.has_volume:
            ok[:] = False
        return np.where(idx >= 0, ok[np.maximum(idx, 0)], False)

    def mandatory_failed(self, f: Frame, side: str, i: int = -1) -> List[str]:
        """The mandatory engines that do not allow this entry at bar i, and why: unknown (warming up, no data) fails
        closed, as a condition that does not hold does."""
        out = []
        on = f" on the {self.intelligence_tf} chart" if self.intelligence_tf else ""
        for k in self.mandatory:
            m = intel.MODULES[k]
            if not bool(self.intel_known(f, k)[i]):
                g, idx = self._intel_frame(f)
                j = int(idx[i]) if len(idx) else -1
                why = (m.warm(g, j) if j >= 0 else "no finished bar yet") or "no data"
                out.append(f"{m.label} (mandatory) unavailable{on}: {why}")
            elif not bool(evaluate(self.mandatory_rule(side, k), f)[i]):
                out.append(f"{m.label} (mandatory) not met{on}: {m.rule_text.get(side, 'its condition')}")
        return out

    def level_block(self, f: Frame, i: int, side: str, entry: float, stop: float, target: float) -> List[str]:
        """Mandatory engines that judge the trade's own levels (support / resistance against the target): why they
        reject these, read at bar i (backtest and live trader alike)."""
        out = []
        for k in self.mandatory:
            m = intel.MODULES[k]
            if m.level_check is None:
                continue
            g, idx = self._intel_frame(f)
            j = int(idx[i]) if len(idx) else -1
            why = "no finished bar yet" if j < 0 else m.level_check(g, j, side, entry, stop, target)
            if why:
                out.append(f"{m.label} (mandatory): {why}")
        return out

    def signals(self, f: Frame, ctx: Optional[dict] = None, mandatory: bool = True) -> Dict[str, np.ndarray]:
        """Entry signals at each bar's close, inside the session window, meeting the mandatory intelligence engines'
        conditions (mandatory=False: the rules alone, so the live trader can record what an engine rejected)."""
        if self.swing:
            inside = np.ones(f.n, bool)  # daily bars: no time-of-day window
        else:
            a, b = self.window()
            close_min = f.minute + f.interval  # the bar's closing minute
            inside = (close_min >= a) & (close_min <= b)
        out = {}
        for side in self.sides():
            rule = self.long_entry if side == "long" else self.short_entry
            if rule is None:  # a rotation (own_book): its entries are its rebalances, not bars' signals
                out[side] = np.zeros(f.n, bool)
                continue
            out[side] = evaluate(rule, f, ctx) & inside
            m = self.mandatory_rule(side) if mandatory else None
            if m is not None:
                out[side] &= evaluate(m, f, ctx)
                for k in self.mandatory:  # warming up / no data: no signal (fails closed), as decide() rejects it live
                    out[side] &= self.intel_known(f, k)
        return out

    def exit_signal(self, f: Frame, side: str, ctx: Optional[dict] = None) -> Optional[np.ndarray]:
        rule = self.long_exit if side == "long" else self.short_exit
        return evaluate(rule, f, ctx) if rule else None

    def levels(self, f: Frame, i: int, side: str, entry: float) -> Tuple[Optional[float], Optional[float], str]:
        """Stop and target for an entry at `entry` after the signal at bar i; (None, None, why) when they make no sense."""
        a = f.get("atr", {"period": 14})[i]
        if not np.isfinite(a) or a <= 0:
            return None, None, "no ATR yet (too few bars)"
        sgn = 1 if side == "long" else -1

        def level_at(lev: Level, kind: str) -> Optional[float]:
            if lev.type == "atr":
                return entry - sgn * lev.value * a if kind == "stop" else entry + sgn * lev.value * a
            if lev.type == "pct":
                return entry * (1 - sgn * lev.value / 100) if kind == "stop" else entry * (1 + sgn * lev.value / 100)
            if lev.type == "swing":
                v = f.get("swing", {"strength": max(1, int(lev.value or 5))}, "low" if side == "long" else "high")[i]
                return None if not np.isfinite(v) else v - sgn * 0.1 * a
            if lev.type == "indicator":
                op = (lev.short_operand if side == "short" and lev.short_operand else lev.operand)
                v = operand_values(op, f, None)[i]
                if not np.isfinite(v):
                    return None
                return v - sgn * 0.1 * a if kind == "stop" else v
            return None

        stop = level_at(self.stop, "stop")
        if stop is None:
            return None, None, f"the stop ({self.stop.type}) has no value yet"
        risk = sgn * (entry - stop)
        if risk <= 0:
            return None, None, "the stop is on the wrong side of the entry"
        if risk < 0.05 * a:
            return None, None, "the stop is closer than a twentieth of a bar's range"
        if self.target.type == "rr":
            target = entry + sgn * self.target.value * risk
        else:
            target = level_at(self.target, "target")
        if target is None:
            return None, None, f"the target ({self.target.type}) has no value yet"
        if sgn * (target - entry) <= 0:
            return None, None, "the target is on the wrong side of the entry"
        return float(stop), float(target), ""

    def trail(self, f: Frame, i: int, side: str, entry: float, stop: float, risk: float, best: float, atr_entry: float) -> float:
        """The stop after bar i's close (it only ever tightens). `best` = the best price since entry."""
        t = self.trailing
        sgn = 1 if side == "long" else -1
        if t.type == "none" or sgn * (best - entry) < t.after_r * risk:
            return stop
        if t.type == "atr":
            cand = best - sgn * t.value * atr_entry
        elif t.type == "pct":
            cand = best * (1 - sgn * t.value / 100)
        else:
            op = t.short_operand if side == "short" and t.short_operand else t.operand
            v = operand_values(op, f, None)[i]
            if not np.isfinite(v):
                return stop
            cand = float(v)
        return max(stop, cand) if side == "long" else min(stop, cand)

    def rules_text(self) -> Dict[str, Optional[str]]:
        def lev(l_: Level, kind: str) -> str:
            if l_.type == "rr":
                return f"{l_.value:g} × the risk"
            if l_.type == "atr":
                return f"{l_.value:g} ATR {'below/above' if kind == 'stop' else 'beyond'} the entry"
            if l_.type == "pct":
                return f"{l_.value:g}% from the entry"
            if l_.type == "swing":
                return f"beyond the last swing ({int(l_.value or 5)} bars a side)"
            return operand_text(l_.operand) + (f" / {operand_text(l_.short_operand)} (short)" if l_.short_operand else "")

        t = self.trailing
        trail = "none" if t.type == "none" else (
            f"{t.value:g} ATR behind the best price" if t.type == "atr" else f"{t.value:g}% behind the best price" if t.type == "pct" else operand_text(t.operand)
        ) + ("" if t.type == "none" else f", once {t.after_r:g}R in profit")
        return {
            "buy_when": cond_text(self.long_entry) if self.long_entry else None,
            "sell_short_when": cond_text(self.short_entry) if self.short_entry else None,
            "exit_long_when": cond_text(self.long_exit) if self.long_exit else None,
            "exit_short_when": cond_text(self.short_exit) if self.short_exit else None,
            "stop": lev(self.stop, "stop"), "target": lev(self.target, "target"), "trailing": trail,
            "hold": f"up to {self.max_hold_days} trading days (swing)" if self.swing else f"up to {self.max_hold_minutes} minutes, never overnight",
            "entry": "at the market" if self.entry.type == "market" else (
                f"limit order {self.entry.offset_atr:g} ATR better than the signal close, cancelled after {self.entry.expire_bars} bar(s)" if self.entry.type == "limit"
                else f"once the price crosses the signal candle's high (a buy) or breaks its low (a sell short), cancelled after {self.entry.expire_bars} bar(s)"),
            "quality": (f"a trade quality score of at least {self.quality.min_score}/100 (trend on the {self.quality.trend_tf} chart, confirmation on the "
                        f"{self.quality.confirm_tf}); {self.quality.watch_score}–{self.quality.min_score - 1}: watchlist only") if self.quality else None,
            "scale_out": (f"sell {self.scale_out.fraction:.0%} at {self.scale_out.at_r:g}R" + (", then the stop goes to the entry" if self.scale_out.move_stop == "entry" else ""))
            if self.scale_out.enabled else None,
            "tags": ("needs " + ", ".join(self.require_tags) if self.require_tags else "") + ("; " if self.require_tags and self.avoid_tags else "")
            + ("not when " + ", ".join(self.avoid_tags) if self.avoid_tags else "") or None,
            "intelligence": intel.modes_text(self.intelligence, self.intelligence_tf),
            "must_also": "; ".join(f"{lab}: {lg if self.direction != 'short' else sh}" + (f" (short: {sh})" if self.direction == "both" else "")
                                   for lab, lg, sh in intel.mandatory_text(self.intelligence)) or None,
            **(self._book_text() if self.own_book else {}),
        }

    def _book_text(self) -> Dict[str, Optional[str]]:
        """An own_book strategy's rules as the trial trades them: no stop, no target, the signal at the close, filled at the
        next session's open (trial.FILL; as published: at that close)."""
        out: Dict[str, Optional[str]] = {
            "stop": "none: out on its exit rule only (as published)", "target": "none: out on its exit rule only (as published)", "trailing": "none",
            "entry": ("the signal at the day's close (checked after 15:45 IST on the day's finished bars); filled at the next session's "
                      "open, plus slippage (as published: at that close)"),
            "hold": "until its exit rule says sell (no time limit), never sold short",
            "book": "its own paper book in the strategy trial: Rs 10 lakh, at most 10 positions of Rs 1 lakh, the Nifty 50 stocks, delivery charges",
        }
        if self.rank_by is not None:
            out["book"] += f"; more signals than free positions: the {'lowest' if self.rank_low_first else 'highest'} {operand_text(self.rank_by)} first"
        if self.trial is not None and self.trial.rules:  # the trial's own words for its published rules (trial.py)
            out.update({k: v for k, v in self.trial.rules.items() if k in RULE_TEXT_KEYS})
            return out
        r = self.rotation
        if r is not None:
            when = {"weekly": "each week, at its last close", "monthly": "each month, at its last close",
                    "half_yearly": "every six months, at the last close of June and December"}[r.rebalance]
            score = ROTATION_TEXT[r.score]
            out["buy_when"] = f"{when}: the {r.top} Nifty 50 stocks {score} (the index's members that day), Rs 1 lakh each, bought at the next " \
                              f"session's open" + (
                "; only while the Nifty 50 closes above its 200-day average (otherwise nothing is held)" if r.gate == "nifty_above_sma200" else "")
            out["exit_long_when"] = f"at a rebalance, when it is no longer among the {r.top}" + (" (or the Nifty 50 fell under its 200-day average)" if r.gate else "")
        return out

    def entry_trigger(self, f: Frame, i: int, side: str) -> Optional[float]:
        """A stop entry's price: beyond bar i's high (a buy) or low (a sell short) by offset_atr ATR, at least one tick
        (₹0.05), on the tick grid. None without a bar."""
        if f.n == 0 or not -f.n <= i < f.n:
            return None
        a = f.get("atr", {"period": 14})[i]
        off = max(TICK, self.entry.offset_atr * float(a) if np.isfinite(a) else TICK)
        if side == "long":
            return round(math.ceil((float(f.high[i]) + off) / TICK - 1e-9) * TICK, 2)
        return round(math.floor((float(f.low[i]) - off) / TICK + 1e-9) * TICK, 2)

    def tags_block(self, tags: List[str]) -> Optional[str]:
        """Why the regime's tags rule out a new trade now (None = they allow it)."""
        missing = [t for t in self.require_tags if t not in tags]
        if missing:
            return f"needs a market that is {', '.join(missing)} (now: {', '.join(tags) or 'no tags'})"
        bad = [t for t in self.avoid_tags if t in tags]
        if bad:
            return f"not traded while the market is {', '.join(bad)}"
        return None


# --- built-in strategies -----------------------------------------------------------------------------------------------


def I(ind: str, out: Optional[str] = None, **params) -> dict:  # noqa: E743 - short on purpose: the rules read like formulas
    d: Dict[str, Any] = {"ind": ind, "params": params}
    if out:
        d["out"] = out
    return d


def C(left, op: str, right=None, **kw) -> dict:
    d = {"left": left, "op": op, **kw}
    if right is not None:
        d["right"] = right
    return d


def ALL(*xs) -> dict:
    return {"all": list(xs)}


def ANY(*xs) -> dict:
    return {"any": list(xs)}


CTX = lambda name: {"ctx": name}  # noqa: E731


def ON(o: dict, tf: str) -> dict:
    """The operand read on a longer chart (multi-timeframe)."""
    return {**o, "tf": tf}


def F(text: str) -> dict:
    return {"formula": text}


# AI Adaptive Trend Pullback Strategy (ATPS, the owner's spec of 17 Dec 2026): the one strategy the agent trades. Its
# rules are the spec's BUY / SELL conditions that bars can check; the AI, the quality score and the risk rules are
# checked after them (app/trading/atps.py). Numbers the spec leaves open are named here.
ATPS_NAME = "AI Adaptive Trend Pullback Strategy"
ATPS_PULLBACK_BARS = 6  # the pullback: the last 6 bars of the entry chart, the confirmation candle included
ATPS_NEAR_EMA21_ATR = 0.25  # "price comes near the 21 EMA": its low (a buy) within 0.25 ATR of it, or through it
ATPS_MAX_STRETCH_ATR = 1.5  # "price already moved too far": the close more than 1.5 ATR beyond the 21 EMA
ATPS_STOP_BUFFER_ATR = 0.15  # the stop: the pullback's low less 0.15 ATR (the engine adds 0.1 ATR to any indicator stop: 0.25 ATR in all)
ATPS_TRAIL_ATR = 1.0  # the trailing stop once 1.5R in profit: 1 ATR behind the best price


def _atps(tf: str, confirm: str, trend: str, kind: str, hold: int, start: str, end: str, expire: int, *, fast: int = 9, slow: int = 21,
          mid: int = 50, long_ema: int = 200, adx: Optional[float] = 25, structure: bool = True, vwap: bool = True, rvol: Optional[float] = 1.5,
          falling_volume: bool = True, rsi: bool = True, near_atr: float = ATPS_NEAR_EMA21_ATR, stretch_atr: Optional[float] = ATPS_MAX_STRETCH_ATR,
          stop_atr: Optional[float] = None, rr: float = 2.0, trail: bool = True, models: str = "confirm", quality: Optional[int] = 80) -> dict:
    """ATPS's rules. The keywords default to version 1.0 (the spec's numbers; tests/data/atps_v1_0.json holds it, unchanged);
    the strategy research (discovery.py) varies them: the EMAs (fast > slow > mid on the confirmation chart, slow over mid
    and the price beyond the long EMA on the trend chart, the pullback to the slow EMA held beyond the mid one), each
    filter on or off (None / False), how near the pullback comes, the stop (None: beyond the pullback's swing; a number:
    that many ATRs), the target in R, the trailing stop, the models and the quality score (None: off)."""
    n = ATPS_PULLBACK_BARS
    pull_vol = F(f"avg(prev(volume, 1), {n - 1}) / avg(prev(volume, {n}), 20)")  # the pullback's bars against the 20 before them

    def conds(sgn: int) -> List[dict]:
        gt, lt = ("gt", "lt") if sgn > 0 else ("lt", "gt")
        out = [
            C(ON(I("ema", period=slow), trend), gt, ON(I("ema", period=mid), trend)),  # overall trend: bullish
            C(ON(I("price", "close"), trend), gt, ON(I("ema", period=long_ema), trend)),  # the higher chart's price above its 200 EMA
            C(ON(I("ema", period=fast), confirm), gt, ON(I("ema", period=slow), confirm)),  # EMA 9 > 21 > 50
            C(ON(I("ema", period=slow), confirm), gt, ON(I("ema", period=mid), confirm)),
        ]
        if adx is not None:
            out.append(C(ON(I("adx", "adx"), confirm), "gt", adx))  # trend strength
        if structure:
            out.append(C(ON(I("structure", "trend"), confirm), "is") if sgn > 0 else C(ON(I("structure", "trend"), confirm), "lt", 0))  # higher highs and higher lows
        if vwap:
            out.append(C("close", gt, I("vwap", "vwap")))
        if sgn > 0:
            out += [C(F(f"(lowest(low, {n}) - ema({slow})) / atr(14)"), "lte", near_atr),  # the pullback came to the 21 EMA...
                    C(F(f"lowest(close, {n}) - ema({mid})"), "gt", 0)]  # ...and held above the 50 EMA
        else:
            out += [C(F(f"(ema({slow}) - highest(high, {n})) / atr(14)"), "lte", near_atr),
                    C(F(f"ema({mid}) - highest(close, {n})"), "gt", 0)]
        if falling_volume:
            out.append(C(pull_vol, "lt", 1))  # on falling volume
        if sgn > 0:
            out += [C("close", "gt", "open"), C(F("(close - low) / (high - low)"), "gte", 0.5)]  # a completed bullish confirmation candle
        else:
            out += [C("close", "lt", "open"), C(F("(high - close) / (high - low)"), "gte", 0.5)]
        if rvol is not None:
            out.append(C(I("rvol", period=20), "gte", rvol))  # on 1.5 times the usual volume
        if rsi:
            out.append(C(I("rsi", period=14), "between", low=50, high=70) if sgn > 0 else C(I("rsi", period=14), "between", low=30, high=50))
        if stretch_atr is not None:
            out.append(C(F(f"(close - ema({slow})) / atr(14)" if sgn > 0 else f"(ema({slow}) - close) / atr(14)"), "lte", stretch_atr))  # not already stretched
        return out

    what = "stocks of the Nifty 500" if kind == "stocks" else "NIFTY and BANKNIFTY (on their futures: volume and VWAP)"
    stop = ({"type": "indicator", "operand": F(f"lowest(low, {n}) - {ATPS_STOP_BUFFER_ATR} * atr(14)"),
             "short_operand": F(f"highest(high, {n}) + {ATPS_STOP_BUFFER_ATR} * atr(14)")} if stop_atr is None else {"type": "atr", "value": float(stop_atr)})
    out = dict(
        name=ATPS_NAME + (" (stocks)" if kind == "stocks" else " (NIFTY / BANKNIFTY)"), timeframe=tf, instruments=kind, direction="both",
        regimes=["bullish", "bearish", "volatile", "uncertain"], avoid_tags=["event", "anomaly", "turbulent"],
        description=(f"The single strategy, on {what}: the {trend} chart's trend (21 EMA over the 50, price beyond the 200 EMA), the {confirm} chart's "
                     f"EMA 9 > 21 > 50 with ADX over 25 and higher highs and lows, the price beyond VWAP; a pullback to the 21 EMA on falling volume, "
                     f"then a completed {tf} confirmation candle on 1.5 times the usual volume with RSI 50–70 (30–50 for a sale); entered when the "
                     f"price crosses that candle's high (breaks its low). Stop beyond the pullback's swing, target 2R, trailing after 1.5R. The AI "
                     f"validates and a quality score of 80/100 is needed."),
        long_entry=ALL(*conds(1)), short_entry=ALL(*conds(-1)),
        stop=stop, target={"type": "rr", "value": rr if rr != int(rr) else int(rr)}, min_rr=rr if rr != int(rr) else int(rr),
        trailing={"type": "atr", "value": ATPS_TRAIL_ATR, "after_r": 1.5} if trail else None,
        max_hold_minutes=hold, session_start=start, session_end=end, models=models,
        entry={"type": "stop", "offset_atr": 0.0, "expire_bars": expire},
        quality={"min_score": quality, "watch_score": min(70, quality), "trend_tf": trend, "confirm_tf": confirm} if quality is not None else None,
    )
    if not trail:
        out.pop("trailing")
    if quality is None:
        out.pop("quality")
    return out


ATPS_STOCKS = "atps-stocks"
ATPS_INDEX = "atps-index"
ATPS_IDS = (ATPS_STOCKS, ATPS_INDEX)

BUILTINS: Dict[str, dict] = {
    # The single strategy (ATPS): stocks on 1h / 15m / 5m, held the day at most; the indices on 15m / 5m / 1m, 30 minutes.
    ATPS_STOCKS: _atps("5m", "15m", "1h", "stocks", 375, "09:30", "14:45", 2),
    ATPS_INDEX: _atps("1m", "5m", "15m", "index", 30, "09:30", "15:00", 3),
    "ema-crossover": dict(
        name="EMA crossover", timeframe="5m", direction="both",
        description="The 9 EMA crosses the 21 EMA, on the VWAP's side, with above-normal volume.",
        long_entry=ALL(C(I("ema", period=9), "cross_above", I("ema", period=21)), C("close", "gt", I("vwap", "vwap")), C(I("rvol"), "gt", 1.2)),
        short_entry=ALL(C(I("ema", period=9), "cross_below", I("ema", period=21)), C("close", "lt", I("vwap", "vwap")), C(I("rvol"), "gt", 1.2)),
        long_exit=C(I("ema", period=9), "cross_below", I("ema", period=21)), short_exit=C(I("ema", period=9), "cross_above", I("ema", period=21)),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 1.5, "after_r": 1}, max_hold_minutes=90,
    ),
    "momentum": dict(
        name="Momentum", timeframe="5m", direction="both", regimes=["bullish", "bearish", "volatile"],
        description="A strong move with a strong trend (ADX) and volume behind it, in the trend's direction.",
        long_entry=ALL(C(I("roc", period=10), "gt", 0.6), C(I("adx", "adx"), "gt", 25), C(I("adx", "plus_di"), "gt", I("adx", "minus_di")), C(I("rvol"), "gt", 1.5), C("close", "gt", I("ema", period=20))),
        short_entry=ALL(C(I("roc", period=10), "lt", -0.6), C(I("adx", "adx"), "gt", 25), C(I("adx", "minus_di"), "gt", I("adx", "plus_di")), C(I("rvol"), "gt", 1.5), C("close", "lt", I("ema", period=20))),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 1.5, "after_r": 1}, max_hold_minutes=60,
    ),
    "breakout": dict(
        name="Breakout", timeframe="5m", direction="long", regimes=["bullish", "volatile", "sideways"],
        description="The close breaks above the highest high of the last 20 bars on heavy volume (1.8× usual), with a trend forming (ADX over 18).",
        long_entry=ALL(C("close", "cross_above", I("donchian", "upper", period=20)), C(I("rvol"), "gt", 1.8), C(I("adx", "adx"), "gt", 18)),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 2, "after_r": 1}, max_hold_minutes=90,
    ),
    "breakdown": dict(
        name="Breakdown", timeframe="5m", direction="short", regimes=["bearish", "volatile", "sideways"],
        description="The close breaks below the lowest low of the last 20 bars on heavy volume (1.8× usual), with a trend forming (ADX over 18).",
        short_entry=ALL(C("close", "cross_below", I("donchian", "lower", period=20)), C(I("rvol"), "gt", 1.8), C(I("adx", "adx"), "gt", 18)),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 2, "after_r": 1}, max_hold_minutes=90,
    ),
    "trend-pullback": dict(
        name="Trend following (pullback)", timeframe="15m", direction="both", regimes=["bullish", "bearish"],
        description="In an uptrend (EMA 20 over EMA 50, Supertrend up) the price dips to the 20 EMA and closes back above it, RSI between 40 and 65 (not overbought); the mirror for downtrends (RSI between 35 and 60).",
        long_entry=ALL(C(I("ema", period=20), "gt", I("ema", period=50)), C(I("supertrend", "direction"), "is"), C("low", "lte", I("ema", period=20)), C("close", "gt", I("ema", period=20)), C(I("rsi"), "between", low=40, high=65)),
        short_entry=ALL(C(I("ema", period=20), "lt", I("ema", period=50)), C(I("supertrend", "direction"), "lt", 0), C("high", "gte", I("ema", period=20)), C("close", "lt", I("ema", period=20)), C(I("rsi"), "between", low=35, high=60)),
        stop={"type": "swing", "value": 3}, target={"type": "rr", "value": 2}, trailing={"type": "indicator", "operand": I("supertrend", "value"), "after_r": 1}, max_hold_minutes=120,
    ),
    "mean-reversion": dict(
        name="Mean reversion", timeframe="5m", direction="both", regimes=["sideways"], counter_trend=True,
        description="In a market without a trend (ADX under 20), buy a close below the lower Bollinger band with RSI under 30 and aim for the middle band; the mirror at the top.",
        long_entry=ALL(C("close", "lt", I("bbands", "lower")), C(I("rsi"), "lt", 30), C(I("adx", "adx"), "lt", 20)),
        short_entry=ALL(C("close", "gt", I("bbands", "upper")), C(I("rsi"), "gt", 70), C(I("adx", "adx"), "lt", 20)),
        stop={"type": "atr", "value": 1.0}, target={"type": "indicator", "operand": I("bbands", "middle")}, max_hold_minutes=60, min_rr=1.2,
    ),
    "vwap-reclaim": dict(
        name="VWAP reclaim", timeframe="5m", direction="both",
        description="The price crosses back over the day's VWAP with volume, the short EMAs agreeing.",
        long_entry=ALL(C("close", "cross_above", I("vwap", "vwap")), C(I("rvol"), "gt", 1.5), C(I("ema", period=9), "gt", I("ema", period=21))),
        short_entry=ALL(C("close", "cross_below", I("vwap", "vwap")), C(I("rvol"), "gt", 1.5), C(I("ema", period=9), "lt", I("ema", period=21))),
        long_exit=C("close", "cross_below", I("vwap", "vwap")), short_exit=C("close", "cross_above", I("vwap", "vwap")),
        stop={"type": "atr", "value": 1.0}, target={"type": "rr", "value": 2}, max_hold_minutes=60,
    ),
    "opening-range-breakout": dict(
        name="Opening range breakout (15 min)", timeframe="5m", direction="both", session_start="09:30", session_end="11:00",
        description="A close beyond the first 15 minutes' range, before 11:00, with more volume than usual at this time of day.",
        long_entry=ALL(C("close", "cross_above", I("orb", "high", minutes=15)), C(I("rvol_tod"), "gt", 1.3)),
        short_entry=ALL(C("close", "cross_below", I("orb", "low", minutes=15)), C(I("rvol_tod"), "gt", 1.3)),
        stop={"type": "indicator", "operand": I("orb", "mid", minutes=15)}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 1.5, "after_r": 1}, max_hold_minutes=120,
    ),
    "volume-spike": dict(
        name="Volume spike", timeframe="5m", direction="both",
        description="A bar with volume over 3 standard deviations above normal and a strong body, on the VWAP's side.",
        long_entry=ALL(C(I("volume_z"), "gt", 3), C("close", "gt", "open"), C(I("price", "body_pct"), "gt", 60), C("close", "gt", I("vwap", "vwap"))),
        short_entry=ALL(C(I("volume_z"), "gt", 3), C("close", "lt", "open"), C(I("price", "body_pct"), "gt", 60), C("close", "lt", I("vwap", "vwap"))),
        stop={"type": "atr", "value": 1.0}, target={"type": "rr", "value": 2}, max_hold_minutes=45,
    ),
    "support-resistance": dict(
        name="Support and resistance bounce", timeframe="5m", direction="both", counter_trend=True, regimes=["sideways", "bullish", "bearish"],
        description="The price tests the S1 pivot and closes back above it with a reversal candle (hammer, bullish engulfing or tweezer bottom); the mirror at R1 (shooting star, bearish engulfing or tweezer top). Out at the central pivot.",
        long_entry=ALL(C("low", "lte", I("pivots", "s1")), C("close", "gt", I("pivots", "s1")), ANY(C(I("hammer"), "is"), C(I("bullish_engulfing"), "is"), C(I("tweezer_bottom"), "is"))),
        short_entry=ALL(C("high", "gte", I("pivots", "r1")), C("close", "lt", I("pivots", "r1")), ANY(C(I("shooting_star"), "is"), C(I("bearish_engulfing"), "is"), C(I("tweezer_top"), "is"))),
        stop={"type": "swing", "value": 3}, target={"type": "indicator", "operand": I("pivots", "p")}, max_hold_minutes=90, min_rr=1.5,
    ),
    "macd-supertrend": dict(
        name="MACD with Supertrend", timeframe="15m", direction="both", regimes=["bullish", "bearish", "volatile"],
        description="MACD crosses its signal line in the direction of the Supertrend and the 50 EMA.",
        long_entry=ALL(C(I("macd", "macd"), "cross_above", I("macd", "signal")), C(I("supertrend", "direction"), "is"), C("close", "gt", I("ema", period=50))),
        short_entry=ALL(C(I("macd", "macd"), "cross_below", I("macd", "signal")), C(I("supertrend", "direction"), "lt", 0), C("close", "lt", I("ema", period=50))),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "indicator", "operand": I("supertrend", "value"), "after_r": 1}, max_hold_minutes=120,
    ),
    "squeeze-breakout": dict(
        name="Squeeze breakout", timeframe="15m", direction="both",
        description="Volatility contracts (Bollinger inside Keltner) and is released, in the direction of the momentum, on the same side of the 20 EMA.",
        long_entry=ALL(C(I("squeeze", "fired"), "is"), C(I("squeeze", "momentum"), "gt", 0), C("close", "gt", I("ema", period=20))),
        short_entry=ALL(C(I("squeeze", "fired"), "is"), C(I("squeeze", "momentum"), "lt", 0), C("close", "lt", I("ema", period=20))),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 1.5, "after_r": 1}, max_hold_minutes=120,
    ),
    "ai-prediction": dict(
        name="AI prediction", timeframe="5m", direction="both", models="confirm",
        description="The price and direction models expect a move worth trading (chance of a rise ≥ 60% and +0.3% or more), confirmed by the VWAP side. Uses live model answers, so it can only be paper-tested live.",
        long_entry=ALL(C(CTX("model_prob_up"), "gte", 0.6), C(CTX("model_expected_return_pct"), "gte", 0.3), C("close", "gt", I("vwap", "vwap"))),
        short_entry=ALL(C(CTX("model_prob_up"), "lte", 0.4), C(CTX("model_expected_return_pct"), "lte", -0.3), C("close", "lt", I("vwap", "vwap"))),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, max_hold_minutes=60,
    ),
    "news-momentum": dict(
        name="News momentum", timeframe="5m", direction="both",
        description="Clearly positive (negative) news with heavy volume and the price already moving that way. Uses live news, so it can only be paper-tested live.",
        long_entry=ALL(C(CTX("news_sentiment"), "gt", 0.3), C(I("rvol"), "gt", 2), C("close", "gt", I("vwap", "vwap")), C(I("day", "change_pct"), "gt", 1)),
        short_entry=ALL(C(CTX("news_sentiment"), "lt", -0.3), C(I("rvol"), "gt", 2), C("close", "lt", I("vwap", "vwap")), C(I("day", "change_pct"), "lt", -1)),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 1.5, "after_r": 1}, max_hold_minutes=90,
    ),
    "index-scalp": dict(
        name="Index scalp (1 min)", timeframe="1m", instruments="index", direction="both", session_start="09:25", session_end="15:05",
        description="Nifty / Bank Nifty: the 9 EMA crosses the 21 EMA on the VWAP's side with a trend (ADX over 20); out within 10 minutes.",
        long_entry=ALL(C(I("ema", period=9), "cross_above", I("ema", period=21)), C("close", "gt", I("vwap", "vwap")), C(I("adx", "adx"), "gt", 20)),
        short_entry=ALL(C(I("ema", period=9), "cross_below", I("ema", period=21)), C("close", "lt", I("vwap", "vwap")), C(I("adx", "adx"), "gt", 20)),
        stop={"type": "atr", "value": 1.0}, target={"type": "rr", "value": 2}, max_hold_minutes=10,
    ),
    "index-momentum": dict(
        name="Index momentum (3 min)", timeframe="3m", instruments="index", direction="both", session_start="09:30", session_end="15:00",
        description="Nifty / Bank Nifty break the 20-bar range with momentum; out within 30 minutes.",
        long_entry=ALL(C("close", "cross_above", I("donchian", "upper", period=20)), C(I("roc", period=5), "gt", 0.1), C(I("supertrend", "direction"), "is")),
        short_entry=ALL(C("close", "cross_below", I("donchian", "lower", period=20)), C(I("roc", period=5), "lt", -0.1), C(I("supertrend", "direction"), "lt", 0)),
        stop={"type": "atr", "value": 1.2}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 1.2, "after_r": 1}, max_hold_minutes=30,
    ),
    "ema-volume": dict(
        name="EMA + volume", timeframe="5m", direction="both", regimes=["bullish", "bearish"],
        description="EMAs stacked in order (9 over 21 over 50) with the 21 rising: the price pulls back to the 21 EMA (its dynamic support) and turns with above-normal volume and OBV confirming.",
        long_entry=ALL(C(I("ema", period=9), "gt", I("ema", period=21)), C(I("ema", period=21), "gt", I("ema", period=50)), C(I("ema_slope", "atr", period=21, bars=5), "gt", 0.3),
                       C(I("ma_dist", "atr", period=21), "between", low=0, high=0.6), C("close", "gt", "open"), C(I("rvol"), "gt", 1.3), C(I("obv", "value"), "gt", I("obv", "signal")), C("close", "gt", I("vwap", "vwap"))),
        short_entry=ALL(C(I("ema", period=9), "lt", I("ema", period=21)), C(I("ema", period=21), "lt", I("ema", period=50)), C(I("ema_slope", "atr", period=21, bars=5), "lt", -0.3),
                        C(I("ma_dist", "atr", period=21), "between", low=-0.6, high=0), C("close", "lt", "open"), C(I("rvol"), "gt", 1.3), C(I("obv", "value"), "lt", I("obv", "signal")), C("close", "lt", I("vwap", "vwap"))),
        long_exit=C("close", "lt", I("ema", period=50)), short_exit=C("close", "gt", I("ema", period=50)),
        stop={"type": "swing", "value": 3}, target={"type": "rr", "value": 2}, trailing={"type": "indicator", "operand": I("ema", period=21), "after_r": 1}, max_hold_minutes=120,
        scale_out={"enabled": True, "at_r": 1.0, "fraction": 0.5, "move_stop": "entry"},
    ),
    "price-action": dict(
        name="Price action (market structure)", timeframe="5m", direction="both", avoid_tags=["event"],
        description="Higher highs and higher lows, and the close breaks the last swing high (a break of structure) on the VWAP's side with volume; the mirror in a downtrend.",
        long_entry=ALL(C(I("structure", "trend"), "gt", 0), C(I("structure", "bos_up"), "is"), C("close", "gt", I("vwap", "vwap")), C(I("rvol"), "gt", 1.2)),
        short_entry=ALL(C(I("structure", "trend"), "lt", 0), C(I("structure", "bos_down"), "is"), C("close", "lt", I("vwap", "vwap")), C(I("rvol"), "gt", 1.2)),
        long_exit=C(I("structure", "choch_down"), "is"), short_exit=C(I("structure", "choch_up"), "is"),
        stop={"type": "swing", "value": 3}, target={"type": "rr", "value": 2}, max_hold_minutes=120,
    ),
    "volume-breakout": dict(
        name="Volume breakout", timeframe="5m", direction="both", avoid_tags=["event"],
        description="A close beyond the last 20 bars' range on at least twice the usual volume for this time of day, OBV agreeing and no divergence against it. Low-volume breaks (often false) are left out.",
        long_entry=ALL(C("close", "cross_above", I("donchian", "upper", period=20)), C(I("rvol_tod"), "gt", 2), C(I("obv", "value"), "gt", I("obv", "signal")), C(I("divergence", "bearish", against="obv"), "is_not")),
        short_entry=ALL(C("close", "cross_below", I("donchian", "lower", period=20)), C(I("rvol_tod"), "gt", 2), C(I("obv", "value"), "lt", I("obv", "signal")), C(I("divergence", "bullish", against="obv"), "is_not")),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 1.5, "after_r": 1}, max_hold_minutes=90,
        entry={"type": "limit", "offset_atr": 0.15, "expire_bars": 2},
    ),
    "mtf-trend": dict(
        name="Multi-timeframe trend", timeframe="5m", direction="both",
        description="The hourly trend decides the side (1h EMA 20 over EMA 50 and rising); on the 5-minute chart the 9 EMA crosses the 21 EMA that way with volume.",
        long_entry=ALL(C({**I("ema", period=20), "tf": "1h"}, "gt", {**I("ema", period=50), "tf": "1h"}), C({**I("ema_slope", "pct", period=20, bars=3), "tf": "1h"}, "gt", 0),
                       C(I("ema", period=9), "cross_above", I("ema", period=21)), C(I("rvol"), "gt", 1.2)),
        short_entry=ALL(C({**I("ema", period=20), "tf": "1h"}, "lt", {**I("ema", period=50), "tf": "1h"}), C({**I("ema_slope", "pct", period=20, bars=3), "tf": "1h"}, "lt", 0),
                        C(I("ema", period=9), "cross_below", I("ema", period=21)), C(I("rvol"), "gt", 1.2)),
        stop={"type": "atr", "value": 1.5}, target={"type": "rr", "value": 2}, trailing={"type": "atr", "value": 1.5, "after_r": 1}, max_hold_minutes=120,
    ),
    "flag-breakout": dict(
        name="Flag breakout", timeframe="15m", direction="both", avoid_tags=["event"],
        description="A strong pole (5 ATR within 8 bars), a short pause that gives back at most half of it, then a close beyond the pause on above-usual volume. Target: the pole's length again from the break; stop beyond the pause.",
        long_entry=ALL(C(I("flag", "breakout_up"), "is"), C(I("rvol"), "gt", 1.2)),
        short_entry=ALL(C(I("flag", "breakout_down"), "is"), C(I("rvol"), "gt", 1.2)),
        stop={"type": "indicator", "value": 0, "operand": I("flag", "flag_low"), "short_operand": I("flag", "flag_high")},
        target={"type": "indicator", "value": 0, "operand": I("flag", "target")}, min_rr=1.5, max_hold_minutes=150,
    ),
    "head-shoulders": dict(
        name="Head and shoulders break", timeframe="15m", direction="both", avoid_tags=["event"],
        description="A head-and-shoulders top: short when the close breaks the neckline (the inverse pattern: long on the break up). Stop beyond the right shoulder, target the head's height from the neckline.",
        long_entry=ALL(C(I("head_shoulders", "break_up"), "is")),
        short_entry=ALL(C(I("head_shoulders", "break_down"), "is")),
        stop={"type": "indicator", "value": 0, "operand": I("head_shoulders", "right_shoulder")},
        target={"type": "indicator", "value": 0, "operand": I("head_shoulders", "target")}, min_rr=1.5, max_hold_minutes=180,
    ),
    "swing-ema-pullback": dict(
        name="Swing: EMA pullback (daily)", timeframe="1d", holding="swing", max_hold_days=15, direction="long",
        description="Daily uptrend (EMA 20 over 50 over 200): the price dips to the 20-day EMA and closes back above it with RSI 40–60 and normal or better volume. Held up to 15 trading days.",
        long_entry=ALL(C(I("ema", period=20), "gt", I("ema", period=50)), C(I("ema", period=50), "gt", I("ema", period=200)), C("low", "lte", I("ema", period=20)),
                       C("close", "gt", I("ema", period=20)), C(I("rsi"), "between", low=40, high=60), C(I("rvol"), "gt", 0.9)),
        long_exit=C("close", "lt", I("ema", period=50)),
        stop={"type": "swing", "value": 3}, target={"type": "rr", "value": 2.5}, trailing={"type": "atr", "value": 2.5, "after_r": 1.5}, min_rr=1.5,
    ),
    "swing-breakout": dict(
        name="Swing: 55-day breakout (daily)", timeframe="1d", holding="swing", max_hold_days=30, direction="long",
        description="A daily close above the highest high of the last 55 days on 1.5 times the usual volume, with a strong trend (ADX over 20). Held up to 30 trading days with a trailing stop.",
        long_entry=ALL(C("close", "cross_above", I("donchian", "upper", period=55)), C(I("rvol"), "gt", 1.5), C(I("adx", "adx"), "gt", 20)),
        stop={"type": "atr", "value": 2.0}, target={"type": "rr", "value": 3}, trailing={"type": "atr", "value": 3, "after_r": 1}, min_rr=2,
    ),
    "positional-trend": dict(
        name="Positional: trend following (daily)", timeframe="1d", holding="swing", max_hold_days=120, direction="long",
        description="The 50-day EMA crosses above the 200-day EMA with the trend strengthening (ADX over 20): a long-term position, out when the close falls under the 100-day EMA.",
        long_entry=ALL(C(I("ema", period=50), "cross_above", I("ema", period=200)), C(I("adx", "adx"), "gt", 20)),
        long_exit=C("close", "lt", I("ema", period=100)),
        stop={"type": "atr", "value": 3.0}, target={"type": "rr", "value": 4}, trailing={"type": "atr", "value": 4, "after_r": 1}, min_rr=2,
    ),
}

# The intraday trader's default strategies (swing ones run in the swing runner).
# The predefined strategy library's templates (app/intelligence/library.py): built-ins like the others, switched off
# until their owner switches them on, and not in a trader's default set.
from ..intelligence.library import TEMPLATES as _LIBRARY  # noqa: E402

LIBRARY_IDS = [k for k in _LIBRARY if k not in BUILTINS]
BUILTINS.update({k: v for k, v in _LIBRARY.items() if k in LIBRARY_IDS})
# NIFTY Options 5-Layer (app/trading/nifty_options.py, the owner's design of 22 Dec 2026): NIFTY options only, off until
# switched on, not in a trader's default set.
from .nifty_options import DEFINITION as _NIFTY_OPTIONS, SID as NIFTY_OPTIONS_ID  # noqa: E402

BUILTINS[NIFTY_OPTIONS_ID] = _NIFTY_OPTIONS
OPTIONS_IDS = [NIFTY_OPTIONS_ID]
# The strategy trial (app/trading/trial.py, the owner's request of 23 Dec 2026): eleven published strategies, each in a
# paper book of its own (own_book), off until switched on, never in the auto trader.
from .trial import DEFINITIONS as _TRIAL  # noqa: E402

BUILTINS.update(_TRIAL)
TRIAL_IDS = list(_TRIAL)
# What the Strategies page keeps (the owner's decision of 23 Dec 2026): ATPS (stocks, NIFTY / BANKNIFTY), NIFTY Options
# 5-Layer and the trial's eleven. Every other built-in stays in the code (the research, the lab and the tests use them)
# but is retired in the database: off, out of the list, never traded (store.ensure_builtins, config.RETIRE_OLD_STRATEGIES).
KEPT_IDS = [ATPS_STOCKS, ATPS_INDEX, NIFTY_OPTIONS_ID] + TRIAL_IDS
RETIRED_IDS = [k for k in BUILTINS if k not in KEPT_IDS]
INTRADAY_BUILTINS = [k for k, v in BUILTINS.items() if v.get("holding", "intraday") == "intraday" and not v.get("own_book")]
DEFAULT_INTRADAY = [k for k in INTRADAY_BUILTINS if k not in LIBRARY_IDS and k not in OPTIONS_IDS]  # a trader's strategies unless chosen otherwise
SWING_BUILTINS = [k for k, v in BUILTINS.items() if v.get("holding") == "swing" and not v.get("own_book")]


def builtin(id_: str) -> StrategyDef:
    return StrategyDef(**BUILTINS[id_])


def parse(d: dict) -> StrategyDef:
    """A strategy from JSON, with a plain error (StrategyError) when it does not hold together."""
    try:
        return StrategyDef(**d)
    except StrategyError:
        raise
    except Exception as exc:  # pydantic's ValidationError, or a StrategyError raised inside a validator
        msg = str(exc)
        errs = getattr(exc, "errors", None)
        if callable(errs):
            try:
                first = exc.errors()[0]  # type: ignore[attr-defined]
                loc = ".".join(str(x) for x in first.get("loc", ()))
                msg = f"{loc}: {first.get('msg')}" if loc else str(first.get("msg"))
            except Exception:  # noqa: BLE001
                pass
        raise StrategyError(msg.replace("Value error, ", "")) from None

