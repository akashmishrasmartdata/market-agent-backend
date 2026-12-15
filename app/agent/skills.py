"""
Skills: what an agent can do, grouped by the specialist agent of the design that does it. The Supervisor (the LLM in
app/agent/runtime.py) calls them as tools; every number they return is computed here or by the ML server's models,
never by the LLM.

  Market Data Agent          market.find_symbol, market.quote, market.history
  Technical Analysis Agent   technical.analyze
  Fundamental Analysis Agent fundamental.snapshot
  News & Sentiment Agent     news.sentiment (FinBERT on the ML server; the LLM scores headlines when FinBERT is off)
  Economic Analysis Agent    macro.snapshot
  Prediction Agent           prediction.price_forecast (Kronos + Chronos-2), prediction.direction (LightGBM + XGBoost)
  Risk Management Agent      risk.assess
  Backtesting Agent          backtest.strategy, backtest.track_record, backtest.model_validation
  Recommendation Agent       report.market_prediction (everything above, combined by rules), report.watchlist_scan

All skills only read: there is no skill that places an order (paper trading only).
"""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Awaitable, Callable, Dict, List, Optional

import numpy as np

from .. import config
from ..analysis import indicators, report as report_mod, risk as risk_mod, strategy
from ..llm.base import LLM, LlmError, Usage
from ..market import symbols
from ..market.data import Candles, MarketData, MarketDataError, next_trading_days, resolve
from ..market.news import News
from ..ml_server import FinanceModels, MlServerError

GROUPS = {
    "market": "Market Data Agent",
    "technical": "Technical Analysis Agent",
    "fundamental": "Fundamental Analysis Agent",
    "news": "News & Sentiment Agent",
    "macro": "Economic Analysis Agent",
    "prediction": "Prediction Agent",
    "risk": "Risk Management Agent",
    "backtest": "Backtesting Agent",
    "report": "Recommendation Agent",
}


@dataclass
class SkillContext:
    market: MarketData
    news: News
    ml: FinanceModels
    llm: Optional[LLM] = None  # for scoring headlines when FinBERT is off
    agent_id: Optional[str] = None
    watchlist: List[str] = field(default_factory=list)
    min_confidence: str = "medium"
    # Callbacks into the database (none in unit tests).
    save_prediction: Optional[Callable[[dict], Awaitable[None]]] = None
    track_record: Optional[Callable[[Optional[str], int], Awaitable[dict]]] = None
    validation_report: Optional[Callable[[], Awaitable[Optional[dict]]]] = None
    record_spend: Optional[Callable[[str, str, str, Usage], Awaitable[None]]] = None
    options: Any = None  # market.options.OptionChains (Upstox only)


@dataclass
class SkillResult:
    ok: bool
    data: dict
    text: str
    report: Optional[dict] = None


@dataclass
class Skill:
    id: str
    group: str
    description: str
    input_schema: dict
    handler: Callable[[SkillContext, dict], Awaitable[SkillResult]]
    risk: str = "read"

    @property
    def tool_name(self) -> str:
        return tool_name(self.id)

    def public(self) -> dict:
        return {"id": self.id, "agent": GROUPS[self.group], "description": self.description, "inputs": self.input_schema, "risk": self.risk}


def tool_name(skill_id: str) -> str:
    """Tool names allow letters, digits, _ and - only: "market.quote" -> "market__quote"."""
    return skill_id.replace(".", "__")


def skill_id_of(name: str) -> str:
    return name.replace("__", ".")


class SkillFailed(Exception):
    pass


def _json(data: Any) -> str:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(text) > config.RESULT_CHARS:
        text = text[: config.RESULT_CHARS] + "...(cut)"
    return text


def ok(data: dict, report: Optional[dict] = None, text: Optional[str] = None) -> SkillResult:
    return SkillResult(ok=True, data=data, text=text or _json(data), report=report)


def _r(x: Optional[float], d: int = 2) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(round(float(x), d))


def _schema(props: dict, required: List[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


_EXAMPLES = "RELIANCE.NS, ^NSEI, GOLD.MCX, USDINR.CDS" if config.UPSTOX_ACCESS_TOKEN else "RELIANCE.NS, ^NSEI, GC=F"
SYMBOL = {"type": "string", "description": f'A symbol ({_EXAMPLES}) or a name ("Reliance", "Nifty 50", "Bank Nifty", "gold")'}
HORIZON = {"type": "integer", "minimum": 1, "maximum": 30, "description": "Trading days ahead (1 = next trading day)"}


async def _instrument(ctx: SkillContext, text: str) -> tuple:
    inst = await resolve(ctx.market, text)
    c = await ctx.market.candles(inst["symbol"])
    name = inst["name"] if inst["name"] != inst["symbol"] else (c.name or inst["symbol"])
    return {**inst, "name": name}, c


# --- Market Data Agent -----------------------------------------------------------------------------------------------


async def find_symbol(ctx: SkillContext, args: dict) -> SkillResult:
    q = str(args.get("query", "")).strip()
    hit = symbols.alias(q)
    found = [hit] if hit else (await ctx.market.search(q))[:6]
    return ok({"query": q, "matches": found})


def _money(c) -> dict:
    """The currency of a price, and for one quoted abroad, how it became rupees (the LLM says it this way)."""
    out = {"currency": c.currency}
    if c.converted_from:
        out["unit"] = c.unit
        out["price_note"] = (
            f"rupees{' ' + c.unit if c.unit else ''}: the international price in {c.converted_from}, converted at each "
            f"day's {c.converted_from}/INR rate (not an MCX or Indian retail price, which add import duty and GST)"
        )
    return out


async def quote(ctx: SkillContext, args: dict) -> SkillResult:
    inst, c = await _instrument(ctx, args["symbol"])
    last, prev = float(c.close[-1]), float(c.close[-2])
    year = slice(-252, None)
    out = {
        "symbol": inst["symbol"], "name": inst["name"], "kind": inst["kind"], **_money(c),
        "as_of": c.dates[-1].isoformat(), "close": _r(last), "previous_close": _r(prev), "change_pct": _r(100 * (last / prev - 1)),
        "high_52w": _r(float(np.max(c.high[year]))), "low_52w": _r(float(np.min(c.low[year]))),
        "note": "today's session is still open: close is the last finished day, live is the latest trade" if c.dropped_in_progress else "",
    }
    try:
        q = (await ctx.market.live([inst["symbol"]])).get(inst["symbol"])
    except Exception:  # noqa: BLE001 - the finished day still answers
        q = None
    if q is not None and q.currency == c.currency:
        x = q.out()
        out["live"] = {"price": _r(x["price"]), "change_pct_from_previous_close": _r(x["change_pct"]), "time_utc": x["price_time"], "market_open": x["market_open"]}
    return ok(out)


async def history(ctx: SkillContext, args: dict) -> SkillResult:
    inst, c = await _instrument(ctx, args["symbol"])
    days = max(5, min(int(args.get("days") or 30), 250))
    t = c.tail(days + 1)
    rows = [
        {"date": t.dates[i].isoformat(), "open": _r(t.open[i]), "high": _r(t.high[i]), "low": _r(t.low[i]), "close": _r(t.close[i]), "volume": int(t.volume[i])}
        for i in range(max(1, len(t) - 30), len(t))
    ]
    return ok(
        {
            "symbol": inst["symbol"], "name": inst["name"], **_money(c), "days": days,
            "from": t.dates[1].isoformat() if len(t) > 1 else t.dates[0].isoformat(), "to": t.dates[-1].isoformat(),
            "return_pct": _r(100 * (t.close[-1] / t.close[0] - 1)), "high": _r(float(np.max(t.high[1:]))), "low": _r(float(np.min(t.low[1:]))),
            "average_volume": int(np.mean(t.volume[1:])), "last_rows": rows,
        }
    )


# --- Technical Analysis Agent ----------------------------------------------------------------------------------------


async def technical(ctx: SkillContext, args: dict) -> SkillResult:
    inst, c = await _instrument(ctx, args["symbol"])
    if len(c) < 60:
        raise SkillFailed(f"{inst['symbol']} has only {len(c)} days of history; 60 are needed")
    out = indicators.analyze(c.close, c.high, c.low, c.volume)
    return ok({"symbol": inst["symbol"], "name": inst["name"], "as_of": c.dates[-1].isoformat(), **out})


# --- Fundamental Analysis Agent --------------------------------------------------------------------------------------

FUNDAMENTALS = {
    "marketCap": "market_cap", "trailingPE": "pe_trailing", "forwardPE": "pe_forward", "priceToBook": "price_to_book",
    "trailingEps": "eps_trailing", "returnOnEquity": "return_on_equity", "debtToEquity": "debt_to_equity",
    "revenueGrowth": "revenue_growth_yoy", "earningsGrowth": "earnings_growth_yoy", "profitMargins": "profit_margin",
    "operatingMargins": "operating_margin", "dividendYield": "dividend_yield", "beta": "beta", "bookValue": "book_value",
    "totalRevenue": "revenue_ttm", "totalDebt": "total_debt", "totalCash": "total_cash",
}


async def fundamentals(ctx: SkillContext, args: dict) -> SkillResult:
    inst = await resolve(ctx.market, args["symbol"])
    if inst["kind"] not in ("stock", "equity"):
        return ok({"symbol": inst["symbol"], "applicable": False, "reason": f"{inst['name']} is a {inst['kind']}: company fundamentals do not apply"})
    info = await ctx.market.info(inst["symbol"])
    facts = {v: info.get(k) for k, v in FUNDAMENTALS.items() if info.get(k) is not None}
    trading = info.get("currency") or ""
    reporting = info.get("financialCurrency") or trading
    out = {
        "symbol": inst["symbol"], "name": info.get("longName") or inst["name"], "sector": info.get("sector"), "industry": info.get("industry"),
        "currency": reporting, "facts": facts, "source": "Yahoo Finance (latest reported figures; ratios as Yahoo computes them)",
    }
    (t_rate, t_base), (r_rate, r_base) = await _rupees_per(ctx, trading), await _rupees_per(ctx, reporting)
    if t_rate is None or r_rate is None:
        return ok(out)  # no exchange rate: the amounts stay in the currency they were reported in
    for key, rate in [("market_cap", t_rate)] + [(k, r_rate) for k in REPORTED_MONEY]:
        if isinstance(facts.get(key), (int, float)):
            facts[key] = facts[key] * rate
    out["currency"] = "INR"
    abroad = sorted({b for b in (t_base, r_base) if b != "INR"})
    if abroad:
        out["converted_from"] = "/".join(abroad)
        out["price_note"] = f"amounts reported in {out['converted_from']}, converted to rupees at the latest exchange rate"
    return ok(out)


# Amounts in the company's reporting currency (market cap is in the trading currency).
REPORTED_MONEY = ("revenue_ttm", "total_debt", "total_cash", "eps_trailing", "book_value")


async def _rupees_per(ctx: SkillContext, currency: str):
    """(rupees per one unit of currency at the latest close, the base currency), or (None, currency) without a rate."""
    base, divide = symbols.SUBUNITS.get(currency, (currency, 1.0))
    if not base or base == "INR":
        return (1.0 / divide if base else None), base
    try:
        fx = await ctx.market.candles(symbols.fx_symbol(base))
    except MarketDataError:
        return None, base
    return float(fx.close[-1]) / divide, base


# --- News & Sentiment Agent ------------------------------------------------------------------------------------------

SENTIMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"i": {"type": "integer"}, "label": {"type": "string", "enum": ["positive", "negative", "neutral"]}, "score": {"type": "number"}},
                "required": ["i", "label", "score"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


async def _llm_sentiment(ctx: SkillContext, titles: List[str]) -> dict:
    if ctx.llm is None:
        raise SkillFailed("FinBERT is off on the ML server and no LLM is available to score headlines")
    prompt = "Rate each financial headline for the named company or market: positive, negative or neutral, and a score from -1 to 1.\n" + "\n".join(
        f"{i}. {t}" for i, t in enumerate(titles)
    )
    res = await ctx.llm.complete_json("You score the sentiment of financial news headlines for investors. Answer only with the JSON asked for.", prompt, SENTIMENT_SCHEMA, 4000)
    if ctx.record_spend:
        await ctx.record_spend("sentiment", ctx.llm.provider, res.model, res.usage)
    by_i = {int(x["i"]): x for x in res.data.get("items", []) if isinstance(x, dict)}
    results = []
    for i in range(len(titles)):
        x = by_i.get(i, {"label": "neutral", "score": 0.0})
        results.append({"label": x["label"], "score": max(-1.0, min(1.0, float(x["score"])))})
    avg = float(np.mean([r["score"] for r in results])) if results else 0.0
    return {
        "model": f"llm:{res.model}",
        "results": results,
        "summary": {"score": round(avg, 4), "label": "positive" if avg > 0.15 else "negative" if avg < -0.15 else "neutral",
                    "counts": {k: sum(1 for r in results if r["label"] == k) for k in ("positive", "negative", "neutral")}, "texts": len(results)},
    }


async def news_sentiment(ctx: SkillContext, args: dict) -> SkillResult:
    days = max(1, min(int(args.get("days") or 7), 30))
    limit = max(5, min(int(args.get("limit") or 20), 40))
    inst = await resolve(ctx.market, args["symbol"])
    name = inst["name"]
    query = f"{name} stock" if inst["kind"] in ("stock", "equity") else name
    short = name.split(" Limited")[0].split(" Ltd")[0]
    items = await ctx.news.headlines(query, days, limit, must_contain=[short, inst["symbol"].split(".")[0]])
    if not items:
        return ok({"symbol": inst["symbol"], "query": query, "days": days, "headlines": [], "summary": {"label": "neutral", "score": 0.0, "texts": 0}, "note": "no headlines found"})
    titles = [it["title"] for it in items]
    try:
        scored = await ctx.ml.sentiment(titles)
        source = "finbert (ML server; non-commercial licence)"
    except MlServerError as exc:
        if exc.status not in (503, None):
            raise
        scored = await _llm_sentiment(ctx, titles)
        source = scored["model"] + " (FinBERT unavailable)"
    headlines = [
        {"title": it["title"], "source": it["source"], "published": it["published"], "label": s["label"], "score": _r(s["score"], 3)}
        for it, s in zip(items, scored["results"])
    ]
    return ok({"symbol": inst["symbol"], "name": name, "query": query, "days": days, "scored_by": source, "summary": scored["summary"], "headlines": headlines})


# --- Economic Analysis Agent -----------------------------------------------------------------------------------------


async def macro(ctx: SkillContext, args: dict) -> SkillResult:
    async def one(sym: str, label: str) -> dict:
        try:
            c = await ctx.market.candles(sym)
            last = float(c.close[-1])
            m1 = float(c.close[-22]) if len(c) > 22 else float(c.close[0])
            return {"name": label, "symbol": sym, **_money(c), "as_of": c.dates[-1].isoformat(), "last": _r(last), "change_1d_pct": _r(100 * (last / c.close[-2] - 1)), "change_1m_pct": _r(100 * (last / m1 - 1))}
        except MarketDataError as exc:
            return {"name": label, "symbol": sym, "error": str(exc)}

    rows = await asyncio.gather(*(one(s, l) for s, l in symbols.macro_list()))
    return ok({"indicators": rows, "note": "India VIX is expected 30-day volatility of the Nifty in %; USD/INR rising = rupee weakening"})


# --- Prediction Agent ------------------------------------------------------------------------------------------------


def _forecast_window(horizon: int) -> int:
    return config.FORECAST_LOOKBACK + config.FORECAST_BACKTEST_WINDOWS * horizon + 60


def _direction_label(prob_up: float, expected_return: float) -> str:
    if prob_up >= 0.55 and expected_return > 0.002:
        return "bullish"
    if prob_up <= 0.45 and expected_return < -0.002:
        return "bearish"
    return "sideways"


async def _forecast(ctx: SkillContext, c: Candles, horizon: int, models: Optional[List[str]] = None) -> dict:
    days = next_trading_days(c.dates[-1], horizon)
    return await ctx.ml.forecast(
        c.body(last_n=_forecast_window(horizon)), horizon, models or config.FORECAST_MODELS, [d.isoformat() for d in days], config.FORECAST_BACKTEST_WINDOWS
    )


def _compact_forecast(fc: dict) -> dict:
    ens = fc.get("ensemble") or {}
    return {
        "last": fc.get("last"),
        "dates": fc.get("dates"),
        "ensemble": {k: ens.get(k) for k in ("final", "weights", "weight_basis", "backtest")},
        "ensemble_path": [{"date": p["date"], "likely": p["likely"], "low": p["low"], "high": p["high"]} for p in ens.get("points", [])],
        "models": [
            {"model": m["model"], "status": m["status"], "error": m.get("error"), "final": m.get("final"), "backtest": m.get("backtest"), "ms": m.get("ms")}
            for m in fc.get("models", [])
        ],
        "warnings": fc.get("warnings", []),
        "how_to_read": "skill = 1 - error / random-walk error in the backtest (above 0 beats 'tomorrow = today'); inside_band = share of actual closes inside the 10-90% range",
    }


async def price_forecast(ctx: SkillContext, args: dict) -> SkillResult:
    horizon = max(1, min(int(args.get("horizon_days") or 1), 30))
    inst, c = await _instrument(ctx, args["symbol"])
    models = [m for m in (args.get("models") or []) if isinstance(m, str)] or None
    fc = await _forecast(ctx, c, horizon, models)
    ens = fc.get("ensemble")
    if ens and ctx.save_prediction:
        fin = ens["final"]
        await ctx.save_prediction(
            {
                "symbol": inst["symbol"], "as_of": c.dates[-1], "horizon_days": horizon, "target_date": date.fromisoformat(fc["dates"][-1]),
                "last_close": float(c.close[-1]), "likely": fin["likely"], "low": fin["low"], "high": fin["high"], "prob_up": fin["prob_up"],
                "direction": _direction_label(fin["prob_up"], fin["expected_return"]), "confidence": "unrated", "signal": "-",
                "models": {"price": ens.get("weights")},
            }
        )
    return ok({"symbol": inst["symbol"], "name": inst["name"], **_money(c), "horizon_days": horizon, **_compact_forecast(fc)})


async def direction(ctx: SkillContext, args: dict) -> SkillResult:
    horizon = max(1, min(int(args.get("horizon_days") or 1), 20))
    inst, c = await _instrument(ctx, args["symbol"])
    out = await ctx.ml.direction(c.body(), horizon)
    return ok({"symbol": inst["symbol"], "name": inst["name"], "as_of": c.dates[-1].isoformat(), **{k: out[k] for k in ("ahead", "trained_days", "base_rate_up", "models", "ensemble")}})


async def ai_signal(ctx: SkillContext, args: dict) -> SkillResult:
    """The standard prediction output: direction, probability up, expected return and volatility over the horizon,
    the walk-forward validation status, plus the market state (hidden Markov model) and how unusual the latest days
    are (Isolation Forest). Each part that fails is reported, not guessed."""
    horizon = max(1, min(int(args.get("horizon_days") or 5), 20))
    algos = [a for a in (args.get("algorithms") or ["lightgbm", "xgboost"]) if a in ("lightgbm", "xgboost", "catboost", "random_forest", "logistic")][:5] or ["lightgbm", "xgboost"]
    inst, c = await _instrument(ctx, args["symbol"])
    if len(c) < 300:
        raise SkillFailed(f"{inst['symbol']} has only {len(c)} days of history; about 300 are needed")
    body = c.body()
    pred, rg, an = await asyncio.gather(
        ctx.ml.predict(body, horizon, f"{horizon} trading day{'s' if horizon > 1 else ''}", algos),
        ctx.ml.regime(body, 2), ctx.ml.anomaly(body, 20), return_exceptions=True,
    )
    def missing(e: Exception) -> bool:  # an ML server older than these endpoints
        return isinstance(e, MlServerError) and e.status == 404

    if isinstance(pred, Exception) and missing(pred):
        # Until the ML server is redeployed with /predict: the direction models it already has, under the same rule.
        try:
            dr = await ctx.ml.direction(body, horizon)
        except MlServerError as exc:
            raise SkillFailed(f"the prediction models could not answer: {exc}") from exc
        ens = dr.get("ensemble") or {}
        p_up = ens.get("prob_up")
        status = "PASSED" if ens.get("beats_baseline") else "FAILED"
        pred = {
            "probability_up": p_up, "model_validation_status": status,
            "direction": "NEUTRAL" if p_up is None or status != "PASSED" or abs(p_up - 0.5) < 0.05 else ("BULLISH" if p_up > 0.5 else "BEARISH"),
            "expected_return_pct": None, "expected_volatility": None, "forecast_horizon": f"{horizon} trading day{'s' if horizon > 1 else ''}",
            "models": [{"model": m.get("model"), "probability_up": m.get("prob_up"), "accuracy": (m.get("backtest") or {}).get("accuracy"),
                        "baseline_accuracy": (m.get("backtest") or {}).get("baseline_accuracy"), "status": m.get("status")} for m in dr.get("models") or []],
            "note": ("the ML server does not have the full prediction endpoint yet, so this comes from its direction models: PASSED means their "
                     "walk-forward accuracy beat always guessing the more common direction by more than 2 points; expected return and "
                     "volatility come once the ML server is redeployed"),
        }
    elif isinstance(pred, Exception):
        raise SkillFailed(f"the prediction models could not answer: {pred}")
    out = {"symbol": inst["symbol"], "name": inst["name"], "as_of": c.dates[-1].isoformat(),
           **{k: pred.get(k) for k in ("direction", "probability_up", "expected_return_pct", "expected_volatility", "forecast_horizon", "model_validation_status", "calibration")},
           "models": [{k: m.get(k) for k in ("model", "direction", "probability_up", "model_validation_status", "accuracy", "baseline_accuracy", "status")} for m in pred.get("models") or []],
           "rule": "direction is NEUTRAL unless the walk-forward check PASSED and the probability is at least 5 points from 50%"}
    if pred.get("note"):
        out["note"] = pred["note"]
    later = "not on the ML server yet (it needs a redeploy)"
    if isinstance(rg, Exception):
        out["regime"] = {"error": later if missing(rg) else str(rg)[:200]}
    else:
        out["regime"] = {"now": (rg.get("current") or {}).get("label"), "probability": (rg.get("current") or {}).get("probability"),
                         "expected_stay_days": rg.get("expected_stay_bars"), "states": [{k: x.get(k) for k in ("label", "volatility_pct", "probability_now")} for x in rg.get("states") or []],
                         "check": (rg.get("validation") or {}).get("status")}
    if isinstance(an, Exception):
        out["anomaly"] = {"error": later if missing(an) else str(an)[:200]}
    else:
        out["anomaly"] = {"latest_score": an.get("latest_score"), "is_anomaly": an.get("is_anomaly"), "standout": (an.get("standout") or [])[:3]}
    return ok(out)


# --- Risk Management Agent -------------------------------------------------------------------------------------------


async def _benchmark_aligned(ctx: SkillContext, c: Candles) -> Optional[np.ndarray]:
    """The Nifty 50 closes on the stock's own dates (for beta); None for non-NSE/BSE instruments or when missing."""
    if not (c.symbol.endswith(".NS") or c.symbol.endswith(".BO")):
        return None
    try:
        b = await ctx.market.candles("^NSEI")
    except MarketDataError:
        return None
    by_day = dict(zip(b.dates, b.close))
    if not all(d in by_day for d in c.dates[-260:]):
        return None
    days = c.dates[-260:]
    return np.array([by_day[d] for d in days])


async def _risk(ctx: SkillContext, c: Candles, horizon: int) -> dict:
    out = risk_mod.assess(c.close, horizon)
    bench = await _benchmark_aligned(ctx, c)
    if bench is not None:
        b = risk_mod.beta(c.close[-len(bench):], bench)
        if b is not None:
            out["beta_1y"] = b
    return out


async def risk(ctx: SkillContext, args: dict) -> SkillResult:
    horizon = max(1, min(int(args.get("horizon_days") or 1), 30))
    inst, c = await _instrument(ctx, args["symbol"])
    out = await _risk(ctx, c, horizon)
    return ok({"symbol": inst["symbol"], "name": inst["name"], "as_of": c.dates[-1].isoformat(), **out, "how_to_read": "var_95_horizon 0.03 = on 5% of past windows the loss over the horizon was more than 3%"})


# --- Backtesting Agent -----------------------------------------------------------------------------------------------


async def backtest_strategy(ctx: SkillContext, args: dict) -> SkillResult:
    inst, c = await _instrument(ctx, args["symbol"])
    name = args.get("strategy") or "sma_cross"
    out = strategy.backtest(c.close, name, float(args.get("years") or 3), float(args.get("cost_bps") if args.get("cost_bps") is not None else 10))
    return ok({"symbol": inst["symbol"], "name": inst["name"], "to": c.dates[-1].isoformat(), **out})


async def track_record(ctx: SkillContext, args: dict) -> SkillResult:
    if ctx.track_record is None:
        raise SkillFailed("the track record is not available here")
    sym = None
    if args.get("symbol"):
        sym = (await resolve(ctx.market, args["symbol"]))["symbol"]
    return ok(await ctx.track_record(sym, max(7, min(int(args.get("days") or 90), 365))))


def _compact_scores(v: dict) -> dict:
    t = v.get("trading") or {}
    out = {k: v.get(k) for k in ("n", "mae_pct", "mase", "mase_ci", "coverage_80", "balanced_accuracy", "balanced_accuracy_ci", "brier") if v.get(k) is not None}
    if t:
        out["paper_trading"] = {k: t.get(k) for k in ("trades", "avg_net_return_pct", "always_long_avg_net_return_pct", "sharpe", "max_drawdown")}
    return out


async def options_summary(ctx: SkillContext, args: dict) -> SkillResult:
    """The option chain's numbers for an index or F&O stock: PCR, max pain, support / resistance from open interest,
    ATM IV and the move the options price in by expiry. No table (the dashboard's Options page has it)."""
    if ctx.options is None:
        raise SkillFailed("option chains come from Upstox, which is not set up (UPSTOX_ACCESS_TOKEN)")
    c = await ctx.options.chain(str(args.get("underlying") or "NIFTY"), args.get("expiry") or None)
    s = c["summary"]
    data = {
        "underlying": c["underlying"], "name": c["name"], "expiry": c["expiry"], "lot_size": c["lot_size"], "as_of": c["as_of"],
        "next_expiries": [e["date"] for e in c["expiries"][:4]], **{k: s[k] for k in s if not k.startswith("most_")},
        "most_call_oi": s["most_ce_oi"], "most_put_oi": s["most_pe_oi"], "most_call_oi_added": s["most_ce_added"], "most_put_oi_added": s["most_pe_added"],
        "reading": c["notes"],
    }
    return ok(data)


async def model_validation(ctx: SkillContext, args: dict) -> SkillResult:
    if ctx.validation_report is None:
        raise SkillFailed("the model validation is not available here")
    rep = await ctx.validation_report()
    if not rep:
        return ok({"available": False, "note": "No model validation has been run yet (the owner starts one with POST /v1/validation/runs)."})
    hs = sorted(int(h) for h in rep["horizons"])
    want = args.get("horizon_days")
    h = str(min(hs, key=lambda x: abs(x - int(want)))) if want else None
    out: dict = {
        "available": True, "run_id": rep["run_id"], "finished_at": rep.get("finished_at"), "period": rep["data"]["period"],
        "instruments": len(rep["data"]["symbols_used"]), "findings": rep["findings"], "how_to_read": rep["how_to_read"],
    }
    for hh in ([h] if h else [str(x) for x in hs]):
        block = rep["horizons"][hh]
        out.setdefault("horizons", {})[hh] = {m: _compact_scores(v) for m, v in block["models"].items()}
        if h:
            out["by_market_condition"] = {rg: {m: v.get("mase") for m, v in part.items() if v.get("mase") is not None} for rg, part in block["by_regime"].items()}
    if args.get("symbol"):
        sym = (await resolve(ctx.market, args["symbol"]))["symbol"]
        mine = rep["by_symbol"].get(sym)
        out["instrument"] = {"symbol": sym, "results": ({h: mine[h]} if h and h in mine else mine) if mine else None}
        if not mine:
            out["instrument"]["note"] = f"{sym} was not in this validation run"
    return ok(out)


# --- Recommendation Agent --------------------------------------------------------------------------------------------


async def market_prediction(ctx: SkillContext, args: dict) -> SkillResult:
    horizon = max(1, min(int(args.get("horizon_days") or 1), 30))
    inst, c = await _instrument(ctx, args["symbol"])
    if len(c) < 260:
        why = f"{inst['symbol']} has {len(c)} days of history; a full prediction needs about a year (260)"
        if inst["symbol"] in symbols.FUTURES:
            why += ". Upstox gives only the current futures contract's history (expired contracts are not available)"
            instead = symbols.FORECAST_INSTEAD.get(inst["symbol"])
            why += f"; for a forecast use {instead}, the NSE ETF that follows the Indian price" if instead else "; its live price and chart are available"
        raise SkillFailed(why)

    async def sentiment() -> Optional[dict]:
        try:
            r = await news_sentiment(ctx, {"symbol": inst["symbol"], "days": 7, "limit": 20})
            return {**r.data["summary"], "scored_by": r.data.get("scored_by"), "headlines": r.data.get("headlines", [])[:5]}
        except (SkillFailed, MlServerError, LlmError, MarketDataError):
            return None

    async def direction_part() -> Optional[dict]:
        try:
            return await ctx.ml.direction(c.body(), min(horizon, 20))
        except MlServerError:
            return None

    fc, dr, sent, full_risk = await asyncio.gather(_forecast(ctx, c, horizon), direction_part(), sentiment(), _risk(ctx, c, horizon))
    tech = indicators.analyze(c.close, c.high, c.low, c.volume)
    rep = report_mod.combine(
        symbol=inst["symbol"], name=inst["name"], currency=c.currency, unit=c.unit, as_of=c.dates[-1].isoformat(), last_close=float(c.close[-1]),
        horizon_days=horizon, target_date=fc["dates"][-1], forecast=fc, direction=dr, technical=tech, sentiment=sent, risk=full_risk,
        min_confidence=ctx.min_confidence,
    )
    rep["risk"] = full_risk
    rep["converted_from"] = c.converted_from
    rep["forecast_path"] = _compact_forecast(fc)["ensemble_path"]  # for a chart; not in the LLM's text
    rep["technical"] = {k: tech.get(k) for k in ("rsi_14", "macd", "sma_20", "sma_50", "sma_200", "trend", "score", "reasons")}
    rep["news"] = sent
    if ctx.save_prediction:
        await ctx.save_prediction(
            {
                "symbol": inst["symbol"], "as_of": c.dates[-1], "horizon_days": horizon, "target_date": date.fromisoformat(fc["dates"][-1]),
                "last_close": float(c.close[-1]), "likely": rep["predicted_close"], "low": rep["range_models"][0], "high": rep["range_models"][1],
                "prob_up": rep["prob_up"], "direction": rep["direction"], "confidence": rep["confidence"], "signal": rep["signal"][:60],
                "models": rep["models"],
            }
        )
    text = _json(
        {
            "table": rep["table"], **({"price_note": _money(c)["price_note"]} if c.converted_from else {}),
            "why": rep["why"], "invalidation": rep["invalidation"], "signals": rep["signals"],
            "models": rep["models"], "news_top": (sent or {}).get("headlines"), "risk": full_risk, "technical_reasons": tech.get("reasons"),
            "disclaimer": rep["disclaimer"],
        }
    )
    return ok(rep, report=rep, text=text)


async def watchlist_scan(ctx: SkillContext, args: dict) -> SkillResult:
    horizon = max(1, min(int(args.get("horizon_days") or 5), 30))
    wanted = [s for s in (args.get("symbols") or []) if isinstance(s, str)] or ctx.watchlist or symbols.DEFAULT_WATCHLIST
    wanted = wanted[:10]
    sem = asyncio.Semaphore(2)

    async def one(text: str) -> dict:
        async with sem:
            try:
                inst, c = await _instrument(ctx, text)
                fc = await _forecast(ctx, c, horizon)
                fin = (fc.get("ensemble") or {}).get("final")
                if not fin:
                    return {"symbol": inst["symbol"], "error": "no model answered"}
                rk = risk_mod.assess(c.close, horizon)
                vol_h = (rk["volatility_60d_annual"] or 1e-9) * math.sqrt(horizon / 252)
                return {
                    "symbol": inst["symbol"], "name": inst["name"], **_money(c), "last_close": _r(float(c.close[-1])), "predicted_close": fin["likely"],
                    "expected_return_pct": _r(100 * fin["expected_return"]), "prob_up": fin["prob_up"],
                    "risk_adjusted": _r(fin["expected_return"] / vol_h, 3), "risk_level": rk["risk_level"],
                    "best_skill": ((fc.get("ensemble") or {}).get("backtest") or {}).get("best_skill"),
                }
            except (MarketDataError, MlServerError, ValueError) as exc:
                return {"symbol": text, "error": str(exc)[:200]}

    rows = await asyncio.gather(*(one(s) for s in wanted))
    ranked = sorted([r for r in rows if "error" not in r], key=lambda r: r["risk_adjusted"], reverse=True)
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    return ok(
        {
            "horizon_days": horizon, "ranked": ranked, "failed": [r for r in rows if "error" in r],
            "how_to_read": "risk_adjusted = expected return / expected volatility over the horizon; best_skill <= 0 means the models did not beat the random walk for that instrument",
        }
    )


# --- Registry --------------------------------------------------------------------------------------------------------

SKILLS: Dict[str, Skill] = {
    s.id: s
    for s in [
        Skill("market.find_symbol", "market", "Find the Yahoo symbol of a company, index, commodity or currency by name.", _schema({"query": {"type": "string", "description": "A name, e.g. 'Tata Motors' or 'bank nifty'"}}, ["query"]), find_symbol),
        Skill("market.quote", "market", "The latest price (live while the market is open, with its time) and the last finished day's close, change and 52-week range of an instrument.", _schema({"symbol": SYMBOL}, ["symbol"]), quote),
        Skill("market.history", "market", "Daily prices of an instrument over the last N trading days: return, high, low, the last rows.", _schema({"symbol": SYMBOL, "days": {"type": "integer", "minimum": 5, "maximum": 250}}, ["symbol"]), history),
        Skill("technical.analyze", "technical", "Technical analysis: RSI, MACD, moving averages, Bollinger, ATR, support, resistance, trend, and a bullish/bearish score with reasons.", _schema({"symbol": SYMBOL}, ["symbol"]), technical),
        Skill("fundamental.snapshot", "fundamental", "Company fundamentals: valuation (P/E, P/B), growth, margins, debt, dividend (stocks only).", _schema({"symbol": SYMBOL}, ["symbol"]), fundamentals),
        Skill("news.sentiment", "news", "Recent news headlines about an instrument with their sentiment (FinBERT) and the overall news sentiment.", _schema({"symbol": SYMBOL, "days": {"type": "integer", "minimum": 1, "maximum": 30}, "limit": {"type": "integer", "minimum": 5, "maximum": 40}}, ["symbol"]), news_sentiment),
        Skill(
            "market.option_chain", "market",
            "The option chain of an index (NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, NIFTYNXT50, SENSEX, BANKEX) or an F&O stock (e.g. RELIANCE.NS) for one expiry: put-call ratio, max pain, support and resistance from open interest, ATM implied volatility and the move the options price in by expiry. What the market holds, not a forecast.",
            _schema({"underlying": {"type": "string", "description": "NIFTY, BANKNIFTY, FINNIFTY, MIDCPNIFTY, NIFTYNXT50, SENSEX, BANKEX or an NSE stock (RELIANCE.NS)"}, "expiry": {"type": "string", "description": "YYYY-MM-DD; default the nearest expiry"}}, ["underlying"]),
            options_summary,
        ),
        Skill("macro.snapshot", "macro", "The economic backdrop from Indian markets: Nifty 50, Sensex, India VIX, USD/INR, gold, silver and crude oil (MCX and NSE futures with Upstox) with 1-day and 1-month changes.", _schema({}, []), macro),
        Skill(
            "prediction.price_forecast", "prediction",
            "Forecast an instrument's closing price for the next trading days with the platform's price models (Kronos, Chronos-2): the likely close, a 10-90% range, the chance of ending higher, each model's backtest against the random walk, and an ensemble. Future prices come only from here or report.market_prediction.",
            _schema({"symbol": SYMBOL, "horizon_days": HORIZON, "models": {"type": "array", "items": {"type": "string", "enum": ["kronos-mini", "kronos-small", "kronos-base", "chronos-2", "timesfm-2.5"]}, "description": "Optional: which price models (default kronos-mini + chronos-2; kronos-base is slower)"}}, ["symbol"]),
            price_forecast,
        ),
        Skill("prediction.direction", "prediction", "Probability the price is higher after N trading days, from LightGBM and XGBoost trained on the instrument's own history, with their walk-forward accuracy against the baseline.", _schema({"symbol": SYMBOL, "horizon_days": {"type": "integer", "minimum": 1, "maximum": 20}}, ["symbol"]), direction),
        Skill(
            "prediction.ai_signal", "prediction",
            "The standard AI prediction for an instrument over N trading days: direction (BULLISH / BEARISH / NEUTRAL), probability up, expected return and volatility (GARCH), whether the models passed their walk-forward check, the market state now (hidden Markov model: calm or turbulent) and whether the latest days are unusual (Isolation Forest). Models: LightGBM, XGBoost and optionally CatBoost, random forest, logistic regression.",
            _schema({"symbol": SYMBOL, "horizon_days": {"type": "integer", "minimum": 1, "maximum": 20}, "algorithms": {"type": "array", "items": {"type": "string", "enum": ["lightgbm", "xgboost", "catboost", "random_forest", "logistic"]}}}, ["symbol"]),
            ai_signal,
        ),
        Skill("risk.assess", "risk", "Risk over a horizon: volatility, Value at Risk (95%), worst past loss, max drawdown, beta vs the Nifty, risk level.", _schema({"symbol": SYMBOL, "horizon_days": HORIZON}, ["symbol"]), risk),
        Skill("backtest.strategy", "backtest", "Paper backtest of a simple rule (sma_cross, rsi_reversion, trend_200, buy_hold) with trading costs, against buy-and-hold.", _schema({"symbol": SYMBOL, "strategy": {"type": "string", "enum": list(strategy.STRATEGIES)}, "years": {"type": "number", "minimum": 1, "maximum": 5}, "cost_bps": {"type": "number", "minimum": 0, "maximum": 100}}, ["symbol", "strategy"]), backtest_strategy),
        Skill(
            "backtest.model_validation", "backtest",
            "How reliable each forecasting model really is: the latest walk-forward validation over the Nifty 50 (error vs the random walk with its 95% interval, range coverage, up/down balanced accuracy, paper trading after costs), per horizon, market condition and instrument. Use it for 'how accurate / reliable are your models' questions.",
            _schema({"symbol": SYMBOL, "horizon_days": HORIZON}, []),
            model_validation,
        ),
        Skill("backtest.track_record", "backtest", "How this platform's past predictions turned out (direction hit rate, error, range coverage), for one instrument or all.", _schema({"symbol": SYMBOL, "days": {"type": "integer", "minimum": 7, "maximum": 365}}, []), track_record),
        Skill(
            "report.market_prediction", "report",
            "The full market prediction report for one instrument and horizon: market data, technical analysis, news sentiment, price models, direction models, risk, combined by fixed rules into direction, probability, range, support/resistance, risk level, confidence and a paper signal (no signal when confidence is too low). Use this for any 'predict / outlook / should I' question about an instrument.",
            _schema({"symbol": SYMBOL, "horizon_days": HORIZON}, ["symbol"]),
            market_prediction,
        ),
        Skill("report.watchlist_scan", "report", "Rank up to 10 instruments (default: the agent's watchlist) by forecast return per unit of risk over a horizon.", _schema({"symbols": {"type": "array", "items": {"type": "string"}, "maxItems": 10}, "horizon_days": HORIZON}, []), watchlist_scan),
    ]
}


async def run_skill(skill: Skill, ctx: SkillContext, args: dict) -> SkillResult:
    """Runs a skill; never raises: a failure comes back as an error result the agent can explain."""
    try:
        return await asyncio.wait_for(skill.handler(ctx, args), timeout=config.SKILL_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        return SkillResult(False, {"error": "timeout"}, f"ERROR: {skill.id} took longer than {int(config.SKILL_TIMEOUT_SECONDS)} s")
    except (SkillFailed, MarketDataError, MlServerError, LlmError, ValueError, KeyError) as exc:
        msg = f"missing input {exc}" if isinstance(exc, KeyError) else str(exc)
        return SkillResult(False, {"error": msg}, f"ERROR: {msg}")
    except Exception as exc:  # noqa: BLE001 - a bug in one skill must not end the turn
        return SkillResult(False, {"error": type(exc).__name__}, f"ERROR: {skill.id} failed unexpectedly ({type(exc).__name__})")
