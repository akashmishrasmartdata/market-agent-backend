"""
Model validation: how each model would really have done on past dates, before any of its signals is trusted.

Walk-forward. For every instrument, cut-offs are spread over the last `span_years`. At each cut-off, every model
forecasts from the candles before it only (the ML server's /v1/finance/evaluate); the forecast is then compared with
what happened `h` trading days later. Measured against three simple baselines, computed here:

  random walk   the price stays where it is (the baseline every model must beat)
  drift         the price keeps its average daily move of the past year; P(up) = the past share of up moves
  momentum      the last 20 days' move continues; P(up) 0.55 after a rise, 0.45 after a fall

The direction models (LightGBM, XGBoost) are scored on every day of their own walk-forward test (the ML server trains
them on the past only, with a gap of `h` days), within the same period.

Metrics, per horizon, overall and per market condition (from the Nifty 50: bullish, bearish, sideways, volatile):

  price      MAE and RMSE of the return (%), MASE = error / random walk error (below 1 = better than no change),
             with a 95% interval from resampling the cut-off dates; share of real closes inside the 10-90% range
  direction  balanced accuracy (0.5 = no skill, whatever the up/down mix), precision and recall of "up", Brier score,
             calibration (forecast P(up) next to how often it went up)
  trading    a paper rule: long for h days when P(up) >= 0.55 and the expected move beats the costs; net return per
             trade after costs, win rate, Sharpe and maximum drawdown of the equal-weight curve, next to always long

No look-ahead: every input of a forecast is from before its cut-off. Today's index members only (survivorship bias).
"""

from __future__ import annotations

import asyncio
import bisect
import logging
import math
import time
from datetime import date
from typing import Awaitable, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from . import config
from .market import symbols
from .market.data import Candles, MarketDataError
from .ml_server import MlServerError

logger = logging.getLogger("validation")

DEFAULT_HORIZONS = [1, 3, 5, 10, 15, 30]
BASELINES = ["random_walk", "drift", "momentum"]
DIRECTION_MAX_AHEAD = 20  # the ML server's direction models
SYMBOL_BOOTSTRAP = 200  # resampling rounds for each instrument's own intervals
Z90 = 1.2816  # 10-90% range of a normal
MIN_HISTORY = 300  # candles before the first cut-off (a year for the baselines, plus the models' lookback)
REGIMES = ["bullish", "bearish", "sideways", "volatile"]

Progress = Optional[Callable[[dict], Awaitable[None]]]


class ValidationParams(BaseModel):
    symbols: List[str] = Field(default_factory=lambda: list(symbols.NIFTY50), min_length=1, max_length=60)
    horizons: List[int] = Field(default_factory=lambda: list(DEFAULT_HORIZONS), min_length=1, max_length=10)
    origins: int = Field(default=12, ge=2, le=60, description="Cut-offs per instrument, spread over span_years")
    span_years: float = Field(default=3.0, ge=0.5, le=8)
    models: List[str] = Field(default_factory=lambda: ["kronos-mini", "chronos-2"], max_length=6)
    # Slow models (kronos-small, kronos-base) on the first `heavy_symbols` instruments and `heavy_horizons` only.
    heavy_models: List[str] = Field(default_factory=list, max_length=4)
    heavy_symbols: int = Field(default=10, ge=1, le=60)
    heavy_horizons: List[int] = Field(default_factory=lambda: [1, 5], max_length=10)
    direction: bool = True
    samples: int = Field(default=8, ge=2, le=64)
    cost_bps: float = Field(default=10.0, ge=0, le=200, description="Cost per side (buy or sell), in basis points")
    bootstrap: int = Field(default=400, ge=0, le=5000)
    seed: int = 7

    @field_validator("horizons", "heavy_horizons")
    @classmethod
    def valid_horizons(cls, v: List[int]) -> List[int]:
        if any(h < 1 or h > 30 for h in v):
            raise ValueError("horizons are 1 to 30 trading days")
        return sorted(set(v))


# --- market conditions ----------------------------------------------------------------------------------------------


class Regimes:
    """The market condition on each day, from the Nifty 50: volatile when its 20-day volatility is 40% above its
    usual level (the median of the past two years); otherwise bullish / bearish when it moved more than 5% up / down
    over 60 trading days, else sideways. Each day uses only the days up to it."""

    def __init__(self, index: Candles) -> None:
        close = pd.Series(index.close)
        vol20 = np.log(close).diff().rolling(20).std() * math.sqrt(252)
        usual = vol20.rolling(500, min_periods=120).median()
        r60 = close.pct_change(60)
        self.dates = list(index.dates)
        self.labels: List[Optional[str]] = []
        for v, u, r in zip(vol20, usual, r60):
            if math.isnan(v) or math.isnan(r):
                self.labels.append(None)
            elif not math.isnan(u) and v > 1.4 * u:
                self.labels.append("volatile")
            else:
                self.labels.append("bullish" if r > 0.05 else "bearish" if r < -0.05 else "sideways")

    def on(self, day: date) -> Optional[str]:
        i = bisect.bisect_right(self.dates, day) - 1
        return self.labels[i] if i >= 0 else None


# --- cut-offs and baselines -----------------------------------------------------------------------------------------


def cut_offs(n: int, origins: int, span_years: float, max_h: int) -> List[int]:
    """Indexes of the cut-offs (history = candles[:cut]), evenly spread over the last span_years, each with max_h
    candles after it and MIN_HISTORY before it."""
    hi = n - max_h
    lo = max(MIN_HISTORY, hi - int(span_years * 252))
    if hi < lo:
        return []
    return sorted(set(int(round(x)) for x in np.linspace(lo, hi, origins)))


def baselines(close: np.ndarray, cut: int, h: int) -> Dict[str, dict]:
    past = close[:cut]
    last = float(past[-1])
    lr = np.diff(np.log(past[-251:]))
    sigma = float(np.std(lr, ddof=1)) * math.sqrt(h)
    mu = float(np.mean(lr)) * h
    long = past[-(500 + h):]
    moves = long[h:] / long[:-h] - 1
    base_rate = float((moves > 0).mean()) if len(moves) else 0.5
    r20 = last / float(past[-21]) - 1

    def band(centre: float) -> tuple:
        return centre * math.exp(-Z90 * sigma), centre * math.exp(Z90 * sigma)

    drift = last * math.exp(mu)
    mom = last * (1 + r20 * h / 20)
    return {
        "random_walk": {"likely": last, "range": band(last), "prob_up": None},
        "drift": {"likely": drift, "range": band(drift), "prob_up": base_rate},
        "momentum": {"likely": mom, "range": band(mom), "prob_up": 0.55 if r20 > 0 else 0.45},
    }


# --- scoring --------------------------------------------------------------------------------------------------------


def _round(x: Optional[float], d: int = 4) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else round(float(x), d)


def _balanced(call: np.ndarray, up: np.ndarray) -> Optional[float]:
    if up.all() or not up.any():
        return None
    return float(((call[up]).mean() + (~call[~up]).mean()) / 2)


def _cluster_ci(keys: List, fn: Callable[[np.ndarray], Optional[float]], rounds: int, seed: int) -> Optional[list]:
    """95% interval of fn(rows) when whole cut-off dates are resampled (rows of the same date move together)."""
    if rounds <= 0:
        return None
    groups: Dict = {}
    for i, k in enumerate(keys):
        groups.setdefault(k, []).append(i)
    blocks = list(groups.values())
    if len(blocks) < 5:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(rounds):
        pick = rng.integers(0, len(blocks), len(blocks))
        v = fn(np.concatenate([blocks[j] for j in pick]))
        if v is not None and not math.isnan(v):
            vals.append(v)
    if len(vals) < rounds // 2:
        return None
    return [_round(float(np.percentile(vals, 2.5))), _round(float(np.percentile(vals, 97.5)))]


def _curve(dates: List[date], net: np.ndarray, taken: np.ndarray, h: int) -> dict:
    """Equal-weight paper curve: on each cut-off date, the average net return of the trades taken (0 = in cash)."""
    by: Dict[date, list] = {}
    for d, r, t in zip(dates, net, taken):
        by.setdefault(d, [])
        if t:
            by[d].append(r)
    days = sorted(by)
    period = np.array([float(np.mean(by[d])) if by[d] else 0.0 for d in days])
    if len(period) < 2:
        return {"sharpe": None, "max_drawdown": None, "periods": int(len(period))}
    equity = np.cumprod(1 + period)
    peak = np.maximum.accumulate(np.concatenate([[1.0], equity]))[1:]
    sd = float(np.std(period, ddof=1))
    years = (days[-1] - days[0]).days / 365.25
    per_year = (len(period) - 1) / years if years > 0 else 252 / h  # how often a cut-off comes round
    return {
        "sharpe": _round(float(np.mean(period)) / sd * math.sqrt(per_year), 3) if sd > 0 else None,
        "max_drawdown": _round(float((equity / peak - 1).min())),
        "total_return": _round(float(equity[-1] - 1)),
        "periods": int(len(period)),
    }


def score(recs: List[dict], h: int, cost: float, rounds: int = 400, seed: int = 0) -> dict:
    """Metrics of one model over a set of forecasts (one dict per forecast: date, last, actual, and the model's
    likely / low / high / prob_up where it gives them)."""
    n = len(recs)
    if n == 0:
        return {"n": 0}
    last = np.array([r["last"] for r in recs], dtype=float)
    act = np.array([r["actual"] for r in recs], dtype=float) / last - 1
    dates = [r["date"] for r in recs]
    out: dict = {"n": n}
    pred = None
    if all(r.get("likely") is not None for r in recs):
        pred = np.array([r["likely"] for r in recs], dtype=float) / last - 1
        err = np.abs(pred - act)
        rw = np.abs(act)
        out["mae_pct"] = _round(100 * float(err.mean()), 3)
        out["rmse_pct"] = _round(100 * math.sqrt(float(((pred - act) ** 2).mean())), 3)
        out["mase"] = _round(float(err.sum() / rw.sum())) if rw.sum() > 0 else None
        out["mase_ci"] = _cluster_ci(dates, lambda ix: float(err[ix].sum() / rw[ix].sum()) if rw[ix].sum() > 0 else None, rounds, seed)
    if all(r.get("low") is not None and r.get("high") is not None for r in recs):
        actual = np.array([r["actual"] for r in recs], dtype=float)
        low = np.array([r["low"] for r in recs], dtype=float)
        high = np.array([r["high"] for r in recs], dtype=float)
        out["coverage_80"] = _round(float(((actual >= low) & (actual <= high)).mean()), 3)
    if all(r.get("prob_up") is not None for r in recs):
        p = np.array([r["prob_up"] for r in recs], dtype=float)
        up = act > 0
        call = p >= 0.5
        out["up_share"] = _round(float(up.mean()), 3)
        out["balanced_accuracy"] = _round(_balanced(call, up))
        out["balanced_accuracy_ci"] = _cluster_ci(dates, lambda ix: _balanced(call[ix], up[ix]), rounds, seed + 1)
        out["precision_up"] = _round(float(up[call].mean())) if call.any() else None
        out["recall_up"] = _round(float(call[up].mean())) if up.any() else None
        out["brier"] = _round(float(((p - up) ** 2).mean()))
        out["calibration"] = [
            {"p_from": a, "p_to": b, "n": int(m.sum()), "mean_p": _round(float(p[m].mean()), 3), "went_up": _round(float(up[m].mean()), 3)}
            for a, b in ((0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 1.01))
            for m in [(p >= a) & (p < b)]
            if m.any()
        ]
        # The paper rule: long for h days when P(up) >= 0.55 and (where the model gives a price) the expected move
        # beats the round-trip cost. Direction models are scored on every day: only every h-th day counts here, so
        # trades do not overlap.
        stride = np.array([r.get("stride", True) for r in recs], dtype=bool)
        taken = (p >= 0.55) & ((pred > 2 * cost) if pred is not None else True) & stride
        net = act - 2 * cost
        out["trading"] = {
            "trades": int(taken.sum()),
            "avg_net_return_pct": _round(100 * float(net[taken].mean()), 3) if taken.any() else None,
            "win_rate": _round(float((net[taken] > 0).mean()), 3) if taken.any() else None,
            "always_long_avg_net_return_pct": _round(100 * float(net[stride].mean()), 3) if stride.any() else None,
            **_curve([d for d, s in zip(dates, stride) if s], net[stride], taken[stride], h),
        }
    return out


# --- the run --------------------------------------------------------------------------------------------------------


async def _call(fn, *args, **kwargs):
    try:
        return await fn(*args, **kwargs), None
    except (MlServerError, MarketDataError, ValueError) as exc:
        return None, str(exc)[:300]


async def run(market, ml, params: ValidationParams, progress: Progress = None, records_out: Optional[list] = None) -> dict:
    """Runs the validation and returns the report. `market` must give enough history (10 years is best)."""
    started = time.monotonic()
    p = params
    cost = p.cost_bps / 10000
    max_h = max(p.horizons)
    index = await market.candles("^NSEI")
    reg = Regimes(index)
    recs: Dict[tuple, List[dict]] = {}  # (h, model) -> forecasts
    skipped, used, notes = [], [], []
    total = len(p.symbols)

    for k, sym in enumerate(p.symbols):
        if progress:
            await progress({"done": k, "total": total, "symbol": sym, "seconds": int(time.monotonic() - started)})
        try:
            c = await market.candles(sym)
        except MarketDataError as exc:
            skipped.append({"symbol": sym, "reason": str(exc)[:200]})
            continue
        cuts = cut_offs(len(c), p.origins, p.span_years, max_h)
        if len(cuts) < 2:
            skipped.append({"symbol": sym, "reason": f"only {len(c)} days of history (listed recently): {MIN_HISTORY + max_h + 60}+ needed"})
            continue
        start = max(0, cuts[0] - config.FORECAST_LOOKBACK - 20)  # send only what the models read (baselines run here)
        body = c.body()
        body = {key: (v[start:] if isinstance(v, list) else v) for key, v in body.items()}
        rel = [x - start for x in cuts]
        close = c.close
        heavy = k < p.heavy_symbols
        used.append(sym)

        for h in p.horizons:
            names = list(p.models) + ([m for m in p.heavy_models if m not in p.models] if heavy and h in p.heavy_horizons else [])
            day_of = {x: c.dates[x - 1] for x in cuts}
            # Baselines, from the candles before each cut-off.
            for x in cuts:
                d = day_of[x]
                base = {"symbol": sym, "date": d, "regime": reg.on(d), "last": float(close[x - 1]), "actual": float(close[x + h - 1])}
                for name, b in baselines(close, x, h).items():
                    recs.setdefault((h, name), []).append({**base, "model": name, "likely": b["likely"], "low": b["range"][0], "high": b["range"][1], "prob_up": b["prob_up"]})
            if names:
                out, err = await _call(ml.evaluate, body, h, names, rel, p.samples)
                if err:
                    notes.append(f"{sym} {h}d: price models failed: {err}")
                for m in (out or {}).get("models", []):
                    if m.get("status") != "ok":
                        notes.append(f"{sym} {h}d {m.get('model')}: {m.get('error')}")
                        continue
                    for pr in m["predictions"]:
                        x = pr["cut"] + start
                        d = day_of.get(x, c.dates[x - 1])
                        recs.setdefault((h, m["model"]), []).append(
                            {"symbol": sym, "model": m["model"], "date": d, "regime": reg.on(d), "last": pr["last"], "actual": pr["actual"],
                             "likely": pr["likely"], "low": pr["low"], "high": pr["high"], "prob_up": pr["prob_up"]}
                        )
            if p.direction and h <= DIRECTION_MAX_AHEAD:
                out, err = await _call(ml.direction, c.body(), h, True)
                if err:
                    notes.append(f"{sym} {h}d: direction models failed: {err}")
                first = c.dates[cuts[0] - 1]
                pos = {d: i for i, d in enumerate(c.dates)}
                for m in (out or {}).get("models", []):
                    days = [x for x in m.get("days", []) if date.fromisoformat(x["date"]) >= first]
                    for j, x in enumerate(days):
                        d = date.fromisoformat(x["date"])
                        i = pos.get(d)
                        if i is None or i + h >= len(close):
                            continue
                        recs.setdefault((h, f"{m['model']}-direction"), []).append(
                            {"symbol": sym, "model": f"{m['model']}-direction", "date": d, "regime": reg.on(d), "last": float(close[i]),
                             "actual": float(close[i + h]), "prob_up": x["p"], "stride": j % h == 0}
                        )

    if progress:
        await progress({"done": total, "total": total, "symbol": None, "seconds": int(time.monotonic() - started), "scoring": True})
    report = await asyncio.to_thread(_report, recs, p, cost, used, skipped, notes, started)
    if records_out is not None:
        for (h, _), v in recs.items():
            records_out.extend({**r, "horizon": h} for r in v)
    return report


def _report(
    recs: Dict[tuple, List[dict]], p, cost: float, used: List[str], skipped: List[dict], notes: List[str], started: float, unit: str = "day(s)",
    conditions: Optional[List[str]] = None,
) -> dict:
    """The report of a run. `unit` names a horizon step (day(s); bar(s) for intraday), `conditions` the market
    conditions the forecasts are split by."""
    conditions = conditions or REGIMES
    horizons: Dict[str, dict] = {}
    by_symbol: Dict[str, dict] = {}
    for h in p.horizons:
        models = sorted({m for (hh, m) in recs if hh == h}, key=lambda m: (m not in BASELINES, m))
        overall = {m: score(recs[(h, m)], h, cost, p.bootstrap, p.seed) for m in models}
        split: Dict[tuple, List[dict]] = {}
        for m in models:
            for r in recs[(h, m)]:
                split.setdefault((r["regime"], m), []).append(r)
        regimes = {}
        for rg in conditions:
            part = {m: score(split.get((rg, m), []), h, cost, 0) for m in models}
            if any(v["n"] for v in part.values()):
                regimes[rg] = part
        horizons[str(h)] = {"models": overall, "by_regime": regimes}
        for m in models:
            per: Dict[str, List[dict]] = {}
            for r in recs[(h, m)]:
                per.setdefault(r["symbol"], []).append(r)
            # Each instrument has only `origins` price forecasts per model, so its intervals come from resampling
            # them: the lowest error among a few models is often below 1 by luck alone.
            ci_rounds = min(p.bootstrap, SYMBOL_BOOTSTRAP) if not m.endswith("-direction") else 0
            for sym, rows in per.items():
                s = score(rows, h, cost, ci_rounds, p.seed)
                by_symbol.setdefault(sym, {}).setdefault(str(h), {})[m] = {k: s.get(k) for k in ("n", "mase", "mase_ci", "mae_pct", "coverage_80", "balanced_accuracy")}
    for sym, hs in by_symbol.items():
        for h, ms in hs.items():
            price = {m: v for m, v in ms.items() if v.get("mase") is not None and m != "random_walk"}
            best = min(price, key=lambda m: price[m]["mase"]) if price else None
            ci = price[best].get("mase_ci") if best else None
            direc = {m: v for m, v in ms.items() if v.get("balanced_accuracy") is not None}
            best_dir = max(direc, key=lambda m: direc[m]["balanced_accuracy"]) if direc else None
            hs[h] = {
                "models": ms,
                "best_price_model": best,
                # Only when the whole 95% interval of the lowest error is below the random walk's.
                "beats_random_walk": bool(ci and ci[1] < 1),
                "price_forecasts": price[best]["n"] if best else 0,
                "best_direction_model": best_dir,
            }
    return {
        "params": p.model_dump(),
        "data": {
            "symbols_used": used,
            "skipped": skipped,
            "forecasts": sum(len(v) for v in recs.values()),
            "regime_counts": {rg: sum(1 for r in recs.get((p.horizons[0], "random_walk"), []) if r["regime"] == rg) for rg in conditions},
            "period": _period(recs),
        },
        "horizons": horizons,
        "by_symbol": by_symbol,
        "findings": findings(horizons, p, unit) + symbol_findings(by_symbol, p, unit),
        "notes": notes[:200],
        "seconds": int(time.monotonic() - started),
        "how_to_read": {
            "mase": "error / random-walk error: below 1 beats 'the price stays where it is'; trust it when the whole mase_ci is below 1",
            "balanced_accuracy": "0.5 = no skill whatever the up/down mix; trust it when the whole interval is above 0.5",
            "coverage_80": "share of real closes inside the 10-90% range; 0.8 is right, lower = ranges too narrow",
            "trading": f"paper rule, {p.cost_bps:g} bps per side: long for h days when P(up) >= 0.55 and the expected move beats the costs",
            "many_checks": "every model is checked at every horizon, so about 1 check in 20 clears a 95% interval by chance: a result counts as proven only when the same model also clears at a neighbouring horizon",
            "by_symbol": f"each instrument has only {p.origins} price forecasts per model: best_price_model is the lowest error there, and beats_random_walk is true only when its whole 95% interval is below 1",
            "caveats": "today's Nifty 50 members only (survivorship bias); intervals assume different cut-off dates are independent",
        },
    }


def _period(recs: Dict[tuple, List[dict]]) -> dict:
    dates = [r["date"] for v in recs.values() for r in v]
    return {"from": min(dates).isoformat(), "to": max(dates).isoformat()} if dates else {}


def _clears(v: dict, kind: str) -> bool:
    if kind == "price":
        ci = v.get("mase_ci")
        return ci is not None and ci[1] < 1
    ci = v.get("balanced_accuracy_ci")
    return ci is not None and ci[0] > 0.5


def findings(horizons: Dict[str, dict], p, unit: str = "day(s)") -> List[str]:
    """Plain-words findings. Picking the best of several models at several horizons finds a 95% "winner" by chance
    about once in 20 checks, so a winner counts as proven only when the same model also clears at a neighbouring
    horizon; a lone pass is called a lead to re-test."""
    out = []
    order = sorted(horizons, key=int)

    def candidates(h: str, kind: str) -> Dict[str, dict]:
        ms = horizons[h]["models"]
        if kind == "price":
            return {m: v for m, v in ms.items() if v.get("mase") is not None and m != "random_walk" and v["n"]}
        return {m: v for m, v in ms.items() if v.get("balanced_accuracy") is not None and m not in BASELINES}

    checks = {kind: sum(len(candidates(h, kind)) for h in order) for kind in ("price", "direction")}

    def verdict(h: str, model: str, kind: str, proven: str, unproven: str) -> str:
        if not _clears(candidates(h, kind)[model], kind):
            return unproven
        i = order.index(h)
        near = [order[j] for j in (i - 1, i + 1) if 0 <= j < len(order)]
        again = [n for n in near if model in candidates(n, kind) and _clears(candidates(n, kind)[model], kind)]
        if again:
            return f"{proven} (it also clears at {' and '.join(again)} {unit})."
        return (
            f"clears its 95% interval here only. With {checks[kind]} model-horizon checks in this run, about "
            f"{max(1, round(checks[kind] / 20))} would do that by chance: a lead to re-test, not proven."
        )

    for h in order:
        block = horizons[h]
        ms = block["models"]
        price = candidates(h, "price")
        if price:
            best = min(price, key=lambda m: price[m]["mase"])
            v = price[best]
            ci = v.get("mase_ci")
            out.append(
                f"{h} {unit}: best price forecast {best} (MASE {v['mase']:.3f}"
                + (f", 95% {ci[0]:.3f}-{ci[1]:.3f}" if ci else "")
                + "): "
                + verdict(h, best, "price", "reliably better than the random walk", "not reliably better than the random walk.")
            )
        bands = {m: v["coverage_80"] for m, v in ms.items() if v.get("coverage_80") is not None and m not in BASELINES}
        if bands:
            worst = min(bands, key=bands.get)
            if bands[worst] < 0.7:
                out.append(f"{h} {unit}: {worst}'s 10-90% range held the real close {100 * bands[worst]:.0f}% of the time (80% expected): too narrow.")
        direc = candidates(h, "direction")
        if direc:
            best = max(direc, key=lambda m: direc[m]["balanced_accuracy"])
            v = direc[best]
            ci = v.get("balanced_accuracy_ci")
            out.append(
                f"{h} {unit}: best up/down call {best} (balanced accuracy {v['balanced_accuracy']:.3f}"
                + (f", 95% {ci[0]:.3f}-{ci[1]:.3f}" if ci else "")
                + "): "
                + verdict(h, best, "direction", "a real edge", "no reliable edge.")
            )
    sizes = [m for m in ("kronos-mini", "kronos-small", "kronos-base") if any(m in b["models"] for b in horizons.values())]
    if len(sizes) > 1:
        for h, block in horizons.items():
            ks = {m: block["models"][m]["mase"] for m in sizes if m in block["models"] and block["models"][m].get("mase") is not None}
            if len(ks) > 1:
                out.append(f"{h} {unit}, Kronos sizes (MASE, heavy models on the first {getattr(p, 'heavy_symbols', 0)} stocks only): " + ", ".join(f"{m} {v:.3f}" for m, v in ks.items()))
    return out


def symbol_findings(by_symbol: Dict[str, dict], p, unit: str = "day(s)") -> List[str]:
    """How many instruments have a model that beats the random walk, next to how many would by chance: each one's
    best is picked from several models, and each model's one-sided 95% test passes 2.5% of the time by luck."""
    out = []
    for h in sorted(p.horizons):
        rows = [hs[str(h)] for hs in by_symbol.values() if str(h) in hs and hs[str(h)].get("best_price_model")]
        if not rows:
            continue
        wins = [sym for sym, hs in by_symbol.items() if str(h) in hs and hs[str(h)].get("beats_random_walk")]
        chance = sum(
            1 - 0.975 ** sum(1 for m, v in r["models"].items() if m != "random_walk" and v.get("mase_ci") is not None)
            for r in rows
        )
        verdict = "no more than chance alone would give" if len(wins) <= 2 * chance else "more than chance alone would give"
        out.append(
            f"{h} {unit}, per instrument ({p.origins} forecasts each): the best model beats the random walk for "
            f"{len(wins)} of {len(rows)} ({', '.join(sorted(wins)[:12]) or 'none'}); about {chance:.0f} would by chance: {verdict}."
        )
    return out


def _cell(x, pct: bool = False) -> str:
    return "-" if x is None else (f"{100 * x:.0f}%" if pct else f"{x}")


def summary_markdown(report: dict) -> str:
    lines = [f"# Model validation ({report['data']['period'].get('from')} to {report['data']['period'].get('to')})", ""]
    lines.append(f"Instruments: {len(report['data']['symbols_used'])}; skipped: {len(report['data']['skipped'])}; forecasts scored: {report['data']['forecasts']}; time: {report['seconds']} s")
    lines.append(f"Market conditions at the cut-offs: {report['data']['regime_counts']}")
    lines += ["", "## Findings", ""] + [f"- {f}" for f in report["findings"]]
    for h, block in report["horizons"].items():
        lines += ["", f"## {h} trading day(s)", "", "| Model | n | MAE % | MASE (95%) | Range holds | Bal. acc. (95%) | Brier | Trades | Net/trade % | Always long % | Sharpe | Max DD |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for m, v in block["models"].items():
            t = v.get("trading") or {}

            ci = v.get("mase_ci")
            bci = v.get("balanced_accuracy_ci")
            mase = _cell(v.get("mase")) + (f" ({ci[0]}-{ci[1]})" if ci else "")
            bal = _cell(v.get("balanced_accuracy")) + (f" ({bci[0]}-{bci[1]})" if bci else "")
            lines.append(
                f"| {m} | {v['n']} | {_cell(v.get('mae_pct'))} | {mase} | {_cell(v.get('coverage_80'), True)} | {bal} | {_cell(v.get('brier'))} | "
                f"{_cell(t.get('trades'))} | {_cell(t.get('avg_net_return_pct'))} | {_cell(t.get('always_long_avg_net_return_pct'))} | "
                f"{_cell(t.get('sharpe'))} | {_cell(t.get('max_drawdown'), True)} |"
            )
        for rg, part in block["by_regime"].items():
            cells = ", ".join(f"{m} {v['mase']:.3f}" for m, v in part.items() if v.get("mase") is not None and m != "random_walk")
            if cells:
                lines.append(f"- {rg} (MASE): {cells}")
    if report["data"]["skipped"]:
        lines += ["", "## Skipped", ""] + [f"- {s['symbol']}: {s['reason']}" for s in report["data"]["skipped"]]
    return "\n".join(lines)


# --- runs in the database -------------------------------------------------------------------------------------------


async def start_run(params: ValidationParams) -> str:
    from . import db

    async with db.sessions()() as s:
        row = db.ValidationRun(params=params.model_dump(), progress={"done": 0, "total": len(params.symbols)})
        s.add(row)
        await s.commit()
        return row.id


async def finish_run(run_id: str, report: Optional[dict], error: Optional[str]) -> None:
    from . import db

    async with db.sessions()() as s:
        row = await s.get(db.ValidationRun, run_id)
        if row is None:
            return
        row.status = "done" if report is not None else "failed"
        row.report, row.error, row.finished_at = report, error, db.now()
        await s.commit()


def progress_saver(run_id: str, echo: bool = False) -> Callable[[dict], Awaitable[None]]:
    async def save(state: dict) -> None:
        from . import db

        if echo:
            print(f"[{state['seconds']:>5} s] {state['done']}/{state['total']} {state.get('symbol') or 'scoring'}", flush=True)
        async with db.sessions()() as s:
            row = await s.get(db.ValidationRun, run_id)
            if row is not None:
                row.progress = state
                await s.commit()

    return save


async def mark_interrupted() -> int:
    """Runs left 'running' by a restart can never finish: mark them failed (at start-up)."""
    from sqlalchemy import update

    from . import db

    async with db.sessions()() as s:
        res = await s.execute(
            update(db.ValidationRun).where(db.ValidationRun.status == "running").values(status="failed", error="interrupted: the backend restarted during the run", finished_at=db.now())
        )
        await s.commit()
        return res.rowcount or 0


async def latest_report(kind: str = "daily", interval: Optional[str] = None) -> Optional[dict]:
    """The newest finished validation report of this kind (daily, or intraday of one bar interval) with its run id
    and date, or None."""
    from sqlalchemy import select

    from . import db

    async with db.sessions()() as s:
        rows = (
            await s.execute(select(db.ValidationRun).where(db.ValidationRun.status == "done").order_by(db.ValidationRun.created_at.desc()).limit(50))
        ).scalars().all()
    for row in rows:
        params = row.params or {}
        if params.get("kind", "daily") != kind or (interval and params.get("interval") != interval):
            continue
        return {"run_id": row.id, "finished_at": db.aware(row.finished_at).isoformat() if row.finished_at else None, **(row.report or {})}
    return None
