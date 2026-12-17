"""
Intraday research: the daily validation's honest test, on 5-minute, 15-minute and 1-hour bars (Upstox), and an
intraday forecast that always shows what that test found.

Validation (walk-forward, no look-ahead): for each instrument, cut-offs are spread over the bars of the last weeks
(5m: 60 days, 15m: 120, 1h: 365). At each cut-off every model forecasts h bars ahead from the bars before it only, and
is scored against what happened, next to the same baselines as the daily test (random walk, drift, momentum) and the
up/down models (LightGBM, XGBoost, trained on the past only). Metrics, the 95% intervals and the strict "proven" rule
are the daily ones (app/validation.py). Market conditions become parts of the session: the opening hour, midday and
the last hour, by when the forecast is made.

The ML server reads daily dates only: bars are sent in their order under stand-in dates (one weekday per bar), so the
models see the sequence of prices but not the clock time. Kronos's time-of-day features are therefore not used.

The forecast (GET /v1/intraday/forecast) gives the next bars' likely price and 10-90% range, with the latest intraday
validation of that bar size: "No proven edge" unless the test proved one at that horizon.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timedelta
from typing import Dict, List, Literal, Optional
from zoneinfo import ZoneInfo

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from . import config, validation
from .market.data import MarketDataError
from .market.upstox import HOURS
from .ml_server import MlServerError

logger = logging.getLogger("intraday")
IST = ZoneInfo("Asia/Kolkata")

BAR_MINUTES = {"5m": 5, "15m": 15, "1h": 60}
RESEARCH_DAYS = {"5m": 60, "15m": 120, "1h": 365}
DEFAULT_HORIZONS = {"5m": [1, 3, 6, 12], "15m": [1, 2, 4, 8], "1h": [1, 2, 3, 6]}
DEFAULT_SYMBOLS = ["^NSEI", "^NSEBANK", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS"]
SESSION_PARTS = ["opening hour", "midday", "last hour"]
MIN_BARS = config.FORECAST_LOOKBACK + 60  # bars before the first cut-off (the models' lookback and the baselines)
MAX_BODY = 5000  # the ML server's most candles in one request
UNIT = "bar(s)"


class IntradayParams(BaseModel):
    kind: Literal["intraday"] = "intraday"
    interval: Literal["5m", "15m", "1h"] = "15m"
    symbols: List[str] = Field(default_factory=lambda: list(DEFAULT_SYMBOLS), min_length=1, max_length=30)
    horizons: List[int] = Field(default_factory=list, max_length=6, description="Bars ahead; empty = the interval's usual ones")
    origins: int = Field(default=30, ge=4, le=60, description="Cut-offs per instrument, spread over the bars")
    days: Optional[int] = Field(default=None, ge=10, le=400, description="Calendar days of bars (default: 5m 60, 15m 120, 1h 365)")
    models: List[str] = Field(default_factory=lambda: ["kronos-mini", "chronos-2"], max_length=4)
    direction: bool = True
    samples: int = Field(default=8, ge=2, le=32)
    cost_bps: float = Field(default=3.0, ge=0, le=100, description="Cost per side (intraday), in basis points")
    bootstrap: int = Field(default=400, ge=0, le=5000)
    seed: int = 7

    @field_validator("horizons")
    @classmethod
    def valid_horizons(cls, v: List[int]) -> List[int]:
        if any(h < 1 or h > 20 for h in v):
            raise ValueError("horizons are 1 to 20 bars")
        return sorted(set(v))

    @model_validator(mode="after")
    def fill(self) -> "IntradayParams":
        if not self.horizons:
            self.horizons = list(DEFAULT_HORIZONS[self.interval])
        if self.days is None:
            self.days = RESEARCH_DAYS[self.interval]
        return self


# --- bars ------------------------------------------------------------------------------------------------------------


def stand_in_dates(n: int, start: date = date(2001, 1, 1)) -> List[str]:
    """n weekdays in a row: the ML server's daily dates, one per bar (the bars keep their order, not their times)."""
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def bar_minutes(interval: str) -> int:
    """Minutes in a bar of any size the strategies use (1m ... 30m, 1h, 1d = a session), not only the research ones."""
    if interval in BAR_MINUTES:
        return BAR_MINUTES[interval]
    n, unit = int(interval[:-1]), interval[-1]
    return n * 60 if unit == "h" else n * 375 if unit == "d" else n


def finished(bars: List[list], interval: str, now: Optional[float] = None) -> List[list]:
    """Without the newest bar while it is still forming."""
    now = now or time.time()
    if bars and bars[-1][0] + bar_minutes(interval) * 60 > now:
        return bars[:-1]
    return bars


def in_session(bars: List[list], exchange: str) -> List[list]:
    """Only bars that start inside the exchange's hours: Upstox adds a bar at the close (15:30 on NSE, the closing
    price only), which is not a trading interval."""
    (oh, om), (ch, cm) = HOURS.get(exchange, HOURS["NSE"])
    out = []
    for b in bars:
        local = datetime.fromtimestamp(b[0], IST)
        minute = local.hour * 60 + local.minute
        if oh * 60 + om <= minute < ch * 60 + cm:
            out.append(b)
    return out


def body_of(symbol: str, bars: List[list], dates: Optional[List[str]] = None) -> dict:
    return {
        "symbol": symbol, "dates": dates or stand_in_dates(len(bars)), "open": [b[1] for b in bars], "high": [b[2] for b in bars],
        "low": [b[3] for b in bars], "close": [b[4] for b in bars], "volume": [b[5] for b in bars],
    }


def session_part(t: int, exchange: str) -> str:
    (oh, om), (ch, cm) = HOURS.get(exchange, HOURS["NSE"])
    local = datetime.fromtimestamp(t, IST)
    minute = local.hour * 60 + local.minute
    if minute < oh * 60 + om + 60:
        return "opening hour"
    if minute >= ch * 60 + cm - 60:
        return "last hour"
    return "midday"


def next_bar_times(last_t: int, interval: str, exchange: str, n: int) -> List[int]:
    """Start times of the next n bars after the bar starting at last_t, inside the exchange's hours on weekdays
    (holidays are not known: a bar forecast for one is for the next session)."""
    step = timedelta(minutes=BAR_MINUTES[interval])
    (oh, om), (ch, cm) = HOURS.get(exchange, HOURS["NSE"])
    t = datetime.fromtimestamp(last_t, IST)
    out = []
    while len(out) < n:
        t = t + step
        open_t = t.replace(hour=oh, minute=om, second=0, microsecond=0)
        close_t = t.replace(hour=ch, minute=cm, second=0, microsecond=0)
        if t >= close_t or t.weekday() >= 5:
            d = t.date() + timedelta(days=1)
            while d.weekday() >= 5:
                d += timedelta(days=1)
            t = datetime(d.year, d.month, d.day, oh, om, tzinfo=IST)
        elif t < open_t:
            t = open_t
        out.append(int(t.timestamp()))
    return out


def cut_offs(n: int, origins: int, max_h: int) -> List[int]:
    hi = n - max_h
    lo = MIN_BARS
    if hi <= lo:
        return []
    return sorted(set(int(round(x)) for x in np.linspace(lo, hi, origins)))


# --- validation ------------------------------------------------------------------------------------------------------


async def run(market, ml, p: IntradayParams, progress: validation.Progress = None) -> dict:
    if not hasattr(market, "intraday_bars"):
        raise MarketDataError("intraday research needs Upstox (UPSTOX_ACCESS_TOKEN in Backend/.env)")
    started = time.monotonic()
    cost = p.cost_bps / 10000
    max_h = max(p.horizons)
    recs: Dict[tuple, List[dict]] = {}
    skipped, used, notes = [], [], []
    total = len(p.symbols)

    for k, sym in enumerate(p.symbols):
        if progress:
            await progress({"done": k, "total": total, "symbol": sym, "seconds": int(time.monotonic() - started)})
        try:
            inst, bars = await market.intraday_bars(sym, p.interval, p.days)
        except MarketDataError as exc:
            skipped.append({"symbol": sym, "reason": str(exc)[:200]})
            continue
        bars = in_session(finished(bars, p.interval), inst.exchange)
        bars = bars[-(MAX_BODY + max_h):] if len(bars) > MAX_BODY else bars
        cuts = cut_offs(len(bars), p.origins, max_h)
        if len(cuts) < 2:
            skipped.append({"symbol": sym, "reason": f"only {len(bars)} bars of {p.interval}: {MIN_BARS + max_h + 20}+ needed"})
            continue
        used.append(sym)
        dates = stand_in_dates(len(bars))
        start = max(0, cuts[0] - config.FORECAST_LOOKBACK - 20)
        body = body_of(sym, bars[start:], dates[start:])
        rel = [x - start for x in cuts]
        close = np.array([b[4] for b in bars], dtype=float)
        when = [datetime.fromtimestamp(b[0], IST) for b in bars]
        part = [session_part(b[0], inst.exchange) for b in bars]

        for h in p.horizons:
            for x in cuts:
                # Made at the close of bar x-1, for the close of bar x+h-1; labelled by when the next bar starts.
                base = {"symbol": sym, "date": when[x - 1], "regime": part[x], "last": float(close[x - 1]), "actual": float(close[x + h - 1])}
                for name, b in validation.baselines(close, x, h).items():
                    recs.setdefault((h, name), []).append({**base, "model": name, "likely": b["likely"], "low": b["range"][0], "high": b["range"][1], "prob_up": b["prob_up"]})
            if p.models:
                out, err = await validation._call(ml.evaluate, body, h, list(p.models), rel, p.samples)
                if err:
                    notes.append(f"{sym} {h} bar(s): price models failed: {err}")
                for m in (out or {}).get("models", []):
                    if m.get("status") != "ok":
                        notes.append(f"{sym} {h} bar(s) {m.get('model')}: {m.get('error')}")
                        continue
                    for pr in m["predictions"]:
                        x = pr["cut"] + start
                        if not (0 < x < len(bars)):
                            continue
                        recs.setdefault((h, m["model"]), []).append(
                            {"symbol": sym, "model": m["model"], "date": when[x - 1], "regime": part[x], "last": pr["last"], "actual": pr["actual"],
                             "likely": pr["likely"], "low": pr["low"], "high": pr["high"], "prob_up": pr["prob_up"]}
                        )
            if p.direction and h <= validation.DIRECTION_MAX_AHEAD:
                full = body_of(sym, bars, dates)
                out, err = await validation._call(ml.direction, full, h, True)
                if err:
                    notes.append(f"{sym} {h} bar(s): direction models failed: {err}")
                pos = {d: i for i, d in enumerate(dates)}
                first = cuts[0] - 1
                for m in (out or {}).get("models", []):
                    days = [x for x in m.get("days", []) if pos.get(x["date"], -1) >= first]
                    for j, x in enumerate(days):
                        i = pos[x["date"]]
                        if i + h >= len(close):
                            continue
                        recs.setdefault((h, f"{m['model']}-direction"), []).append(
                            {"symbol": sym, "model": f"{m['model']}-direction", "date": when[i], "regime": part[min(i + 1, len(part) - 1)],
                             "last": float(close[i]), "actual": float(close[i + h]), "prob_up": x["p"], "stride": j % h == 0}
                        )

    if progress:
        await progress({"done": total, "total": total, "symbol": None, "seconds": int(time.monotonic() - started), "scoring": True})
    report = await asyncio.to_thread(validation._report, recs, p, cost, used, skipped, notes, started, UNIT, SESSION_PARTS)
    minutes = BAR_MINUTES[p.interval]
    report["intraday"] = {"interval": p.interval, "bar_minutes": minutes, "horizon_minutes": {str(h): h * minutes for h in p.horizons}, "days": p.days}
    report["how_to_read"] = {
        **report["how_to_read"],
        "horizons": f"in bars of {p.interval}: 1 bar = {minutes} minutes ahead; a forecast near the close reaches into the next session",
        "trading": f"paper rule, {p.cost_bps:g} bps per side: long for h bars when P(up) >= 0.55 and the expected move beats the costs",
        "conditions": "by when the forecast is made: the session's opening hour, midday, or its last hour",
        "stand_in_dates": "the models see the bars in order under stand-in dates: price patterns, not the time of day",
        "caveats": f"the last {p.days} days only (one market period); intervals assume different cut-offs are independent",
    }
    return report


# --- the forecast ----------------------------------------------------------------------------------------------------


async def verdict(interval: str, ahead: int, symbol: Optional[str] = None) -> dict:
    """What the latest intraday validation of this bar size found at the tested horizon nearest to `ahead`."""
    rep = await validation.latest_report("intraday", interval)
    if not rep or not rep.get("horizons"):
        return {
            "validated": False, "proven": False,
            "text": f"Not validated yet: run the intraday validation for {interval} bars (Model validation, Intraday) before reading anything into this.",
        }
    hs = sorted(int(h) for h in rep["horizons"])
    h = min(hs, key=lambda x: (abs(x - ahead), x))
    models = rep["horizons"][str(h)]["models"]
    price = {m: v for m, v in models.items() if v.get("mase") is not None and m not in validation.BASELINES and v.get("n")}
    direc = {m: v for m, v in models.items() if v.get("balanced_accuracy") is not None and m not in validation.BASELINES}
    best = min(price, key=lambda m: price[m]["mase"]) if price else None
    best_dir = max(direc, key=lambda m: direc[m]["balanced_accuracy"]) if direc else None
    prefix = f"{h} {UNIT}:"
    proven_lines = [f for f in rep.get("findings", []) if f.startswith(prefix) and (("reliably better" in f and "not reliably" not in f) or "a real edge" in f) and "not proven" not in f]
    per = ((rep.get("by_symbol") or {}).get(symbol or "", {}) or {}).get(str(h)) if symbol else None
    minutes = (rep.get("intraday") or {}).get("bar_minutes") or BAR_MINUTES.get(interval, 15)
    period = rep.get("data", {}).get("period", {})
    tested = f"Tested on {len(rep.get('data', {}).get('symbols_used', []))} instruments, {str(period.get('from', ''))[:10]} to {str(period.get('to', ''))[:10]}"
    if proven_lines:
        text = f"{tested}: at {h} bar(s) ({h * minutes} min) ahead, " + " ".join(proven_lines).replace(prefix, "").strip()
    else:
        bits = []
        if best:
            bits.append(f"no price model reliably beat 'the price stays where it is' (best {best}, error ratio {price[best]['mase']:.3f})")
        if best_dir:
            bits.append(f"no up/down call had a reliable edge (best balanced accuracy {direc[best_dir]['balanced_accuracy']:.3f}, 0.5 = coin toss)")
        text = f"{tested}: at {h} bar(s) ({h * minutes} min) ahead, " + (" and ".join(bits) or "nothing could be scored") + ". Shown for study only: do not trade it."
    return {
        "validated": True, "proven": bool(proven_lines), "run_id": rep.get("run_id"), "finished_at": rep.get("finished_at"), "horizon_bars": h,
        "best_price_model": best, "mase": price[best]["mase"] if best else None, "mase_ci": price[best].get("mase_ci") if best else None,
        "best_direction_model": best_dir, "balanced_accuracy": direc[best_dir]["balanced_accuracy"] if best_dir else None,
        "balanced_accuracy_ci": direc[best_dir].get("balanced_accuracy_ci") if best_dir else None,
        "symbol_beats_random_walk": per.get("beats_random_walk") if per else None, "text": text,
    }


async def forecast(market, ml, symbol: str, interval: str, ahead: int, models: Optional[List[str]] = None) -> dict:
    if interval not in BAR_MINUTES:
        raise ValueError(f"interval is one of {', '.join(BAR_MINUTES)}")
    if not hasattr(market, "intraday_bars"):
        raise MarketDataError("intraday forecasts need Upstox (UPSTOX_ACCESS_TOKEN in Backend/.env)")
    ahead = max(1, min(int(ahead), 24))
    inst, bars = await market.intraday_bars(symbol, interval)
    bars = in_session(finished(bars, interval), inst.exchange)
    need = config.FORECAST_LOOKBACK + 30
    if len(bars) < need:
        raise MarketDataError(f"{symbol} has {len(bars)} bars of {interval}; an intraday forecast needs {need}")
    window = bars[-(config.FORECAST_LOOKBACK + config.FORECAST_BACKTEST_WINDOWS * ahead + 60):]
    dates = stand_in_dates(len(window) + ahead)
    fc = await ml.forecast(body_of(symbol, window, dates[: len(window)]), ahead, models or config.FORECAST_MODELS, dates[len(window):], config.FORECAST_BACKTEST_WINDOWS)
    ens = fc.get("ensemble") or {}
    if not ens.get("points"):
        errors = "; ".join(f"{m.get('model')}: {m.get('error')}" for m in fc.get("models", []) if m.get("status") != "ok")
        raise MlServerError(f"no model could forecast {symbol} ({errors or 'no answer'})")
    times = next_bar_times(window[-1][0], interval, inst.exchange, ahead)
    points = [{"time": t, "likely": p["likely"], "low": p["low"], "high": p["high"]} for t, p in zip(times, ens["points"])]
    fin = ens.get("final") or {}
    v = await verdict(interval, ahead, symbol)
    prob = fin.get("prob_up")
    if v["proven"] and prob is not None:
        signal = "UP bias (validated edge; paper only)" if prob >= 0.55 else "DOWN bias (validated edge; paper only)" if prob <= 0.45 else "No clear direction"
    else:
        signal = "No proven edge: for study, not for trading" if v["validated"] else "Not validated yet: for study only"
    return {
        "symbol": symbol, "name": inst.name, "interval": interval, "ahead": ahead, "bar_minutes": BAR_MINUTES[interval],
        "last_bar": {"time": window[-1][0], "close": window[-1][4]}, "points": points, "prob_up": prob, "expected_return": fin.get("expected_return"),
        "weights": ens.get("weights"), "backtest": ens.get("backtest"),
        "models": [{"model": m["model"], "status": m["status"], "error": m.get("error"), "backtest": m.get("backtest")} for m in fc.get("models", [])],
        "validation": v, "signal": signal,
        "note": "The models read the bars in order (not the time of day). Exchange holidays are not known: a bar forecast for one is for the next session.",
    }
