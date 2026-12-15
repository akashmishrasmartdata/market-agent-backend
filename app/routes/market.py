"""
The finance models (from the ML server; shown only here), the skills, running one skill directly (no LLM: numbers for
a dashboard), and the predictions with their track record. Every route needs X-API-Key.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from .. import config, db, predictions, validation
from ..agent.runtime import Runtime
from ..agent.skills import GROUPS, SKILLS, SkillContext, run_skill
from ..agent.types import AgentDefinition
from ..llm import LlmError
from ..market import symbols as symbols_mod
from ..market.data import MarketDataError, resolve
from ..market.upstox import HOURS, IST
from ..ml_server import MlServerError
from ..security import require_api_key

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)], tags=["market"])


def runtime(request: Request) -> Runtime:
    return request.app.state.runtime


@router.get("/models")
async def models(request: Request) -> dict:
    """The finance models on the ML server (Kronos, Chronos-2, LightGBM / XGBoost, FinBERT, FinGPT's status) with
    whether each is ready and its licence."""
    try:
        return await runtime(request).s.ml.models()
    except MlServerError as exc:
        raise HTTPException(503, f"The finance models could not be listed: {exc}. Check ML_SERVER_URL and ML_FINANCE_TOKEN.") from exc


@router.get("/skills")
async def skills() -> dict:
    by_agent: dict = {}
    for s in SKILLS.values():
        by_agent.setdefault(GROUPS[s.group], []).append(s.public())
    return {"agents": [{"agent": k, "skills": v} for k, v in by_agent.items()], "paper_trading_only": True}


class ToolBody(BaseModel):
    args: dict = Field(default_factory=dict)
    agent_id: Optional[str] = Field(default=None, description="Use this agent's watchlist and signal threshold, and file predictions under it")


@router.post("/tools/{skill_id}")
async def run_tool(skill_id: str, body: ToolBody, request: Request) -> dict:
    """Runs one skill directly, without the LLM, e.g. POST /v1/tools/report.market_prediction
    {"args": {"symbol": "^NSEI", "horizon_days": 5}}. Predictions made here are kept for the track record too."""
    skill = SKILLS.get(skill_id)
    if skill is None:
        raise HTTPException(404, f"No skill {skill_id!r}. The skills are listed at GET /v1/skills.")
    missing = [k for k in skill.input_schema.get("required", []) if k not in body.args]
    unknown = [k for k in body.args if k not in skill.input_schema.get("properties", {})]
    if missing or unknown:
        raise HTTPException(422, "Check the inputs: " + "; ".join(([f"missing {', '.join(missing)}"] if missing else []) + ([f"unknown {', '.join(unknown)}"] if unknown else [])))
    watchlist, min_conf = [], "medium"
    if body.agent_id:
        async with db.sessions()() as s:
            a = await s.get(db.Agent, body.agent_id)
        if a is None:
            raise HTTPException(404, "No agent with this id.")
        d = AgentDefinition.model_validate(a.definition)
        watchlist, min_conf = d.watchlist, d.guardrails.min_confidence_for_signal
    rt = runtime(request)
    try:
        llm = rt.s.llm_factory()
    except LlmError:
        llm = None  # only needed to score headlines when FinBERT is off

    async def record(purpose, provider, model, usage) -> None:
        await rt._spend(body.agent_id, None, purpose, provider, model, usage)

    async def save(p: dict) -> None:
        await predictions.save(body.agent_id, p)

    ctx = SkillContext(
        market=rt.s.market, news=rt.s.news, ml=rt.s.ml, llm=llm, agent_id=body.agent_id, watchlist=watchlist, min_confidence=min_conf,
        save_prediction=save, track_record=predictions.track_record, record_spend=record, validation_report=validation.latest_report,
        options=rt.s.options,
    )
    t0 = time.monotonic()
    res = await run_skill(skill, ctx, body.args)
    return {"skill": skill.id, "agent": GROUPS[skill.group], "ok": res.ok, "ms": int((time.monotonic() - t0) * 1000), "data": res.data, "error": None if res.ok else res.data.get("error")}


# --- market data for a dashboard (read only, no LLM, no ML server) ------------------------------------------------

QUOTES_AT_ONCE = 8  # parallel Yahoo fetches; answers are cached for MARKET_CACHE_SECONDS


def _num(x: float, d: int = 4) -> float:
    return float(round(float(x), d))


@router.get("/market/universe")
async def universe() -> dict:
    """What a dashboard can browse: the indices, commodities and currencies the platform knows, the current Nifty 50
    list and the default watchlist. With Upstox all of it is Indian (MCX, NSE currency futures); without it, gold, silver,
    crude and the dollar are prices abroad in rupees. "global" stays empty: no US or other foreign markets."""
    if config.UPSTOX_ACCESS_TOKEN:
        futures = symbols_mod.FUTURES
        lists = {
            "tiles": ["^NSEI", "^NSEBANK", "^BSESN", "^INDIAVIX", "USDINR.CDS", "GOLD.MCX", "SILVER.MCX", "CRUDEOIL.MCX"],
            "indices": list(symbols_mod.INDICES),
            "commodities": [s for s, v in futures.items() if v[0] == "MCX_FO"] + ["GOLDBEES.NS", "SILVERBEES.NS"],
            "currencies": [s for s, v in futures.items() if v[0] == "NCD_FO"],
        }
    else:
        lists = {
            "tiles": ["^NSEI", "^NSEBANK", "^BSESN", "^INDIAVIX", "INR=X", "GC=F", "SI=F", "BZ=F"],
            "indices": ["^NSEI", "^NSEBANK", "^CNXIT", "^BSESN", "^INDIAVIX"],
            "commodities": ["GC=F", "SI=F", "BZ=F", "GOLDBEES.NS", "SILVERBEES.NS"],
            "currencies": ["INR=X"],
        }
    names = {**symbols_mod.NAMES_BY_SYMBOL, **{s: v[1] for s, v in symbols_mod.INDICES.items()}, **{s: v[2] for s, v in symbols_mod.FUTURES.items()}}
    return {
        **lists,
        "global": [],
        "nifty50": list(symbols_mod.NIFTY50),
        "watchlist": list(symbols_mod.DEFAULT_WATCHLIST),
        "names": names,
    }


@router.get("/market/search")
async def search(request: Request, q: str) -> dict:
    q = q.strip()[:100]
    if not q:
        return {"query": q, "matches": []}
    hit = symbols_mod.alias(q)
    try:
        found = [hit] if hit else (await runtime(request).s.market.search(q))[:8]
    except MarketDataError as exc:
        raise HTTPException(502, f"The symbol search did not answer: {exc}. Try again in a moment.") from exc
    return {"query": q, "matches": found}


@router.get("/market/candles")
async def candles(request: Request, symbol: str, days: int = 260) -> dict:
    """Daily candles for a chart: the last `days` trading days (up to the history the server keeps)."""
    market = runtime(request).s.market
    try:
        inst = await resolve(market, symbol)
        c = await market.candles(inst["symbol"])
    except MarketDataError as exc:
        raise HTTPException(404, f"{exc}. Use a Yahoo symbol such as RELIANCE.NS or ^NSEI, or a name such as Bank Nifty.") from exc
    t = c.tail(max(5, min(days, len(c))))
    return {
        "symbol": inst["symbol"], "name": inst["name"] if inst["name"] != inst["symbol"] else (c.name or inst["symbol"]), "kind": inst["kind"],
        "currency": c.currency, "unit": c.unit, "converted_from": c.converted_from,
        "as_of": c.dates[-1].isoformat(), "in_progress_dropped": c.dropped_in_progress, "history_days": len(c),
        "columns": ["date", "open", "high", "low", "close", "volume"],
        "candles": [
            [t.dates[i].isoformat(), _num(t.open[i]), _num(t.high[i]), _num(t.low[i]), _num(t.close[i]), int(t.volume[i])] for i in range(len(t))
        ],
    }


@router.get("/market/quotes")
async def quotes(request: Request, symbols: str, spark_days: int = 30, live: bool = True) -> dict:
    """Several instruments at once (comma-separated, up to 60): the latest price and its change from the previous
    close (live while the market is open, with price_time; live=false gives the last finished day), the 52-week range
    and the last finished closes for a sparkline (as_of is that day). One that fails comes back with its error; the
    others still answer."""
    wanted: List[str] = list(dict.fromkeys(s.strip() for s in symbols.split(",") if s.strip()))[:60]
    if not wanted:
        raise HTTPException(422, "Give at least one symbol, e.g. ?symbols=^NSEI,RELIANCE.NS")
    market = runtime(request).s.market
    sem = asyncio.Semaphore(QUOTES_AT_ONCE)
    spark = max(5, min(spark_days, 120))

    async def one(text: str) -> dict:
        async with sem:
            try:
                inst = await resolve(market, text)
                c = await market.candles(inst["symbol"])
            except MarketDataError as exc:
                return {"symbol": text, "error": str(exc)[:200]}
        last, prev = float(c.close[-1]), float(c.close[-2])
        year = slice(-252, None)
        return {
            "symbol": inst["symbol"], "name": inst["name"] if inst["name"] != inst["symbol"] else (c.name or inst["symbol"]),
            "kind": inst["kind"], "currency": c.currency, "unit": c.unit, "converted_from": c.converted_from, "as_of": c.dates[-1].isoformat(),
            "close": _num(last), "previous_close": _num(prev), "change": _num(last - prev), "change_pct": _num(100 * (last / prev - 1), 3),
            "high_52w": _num(max(c.high[year])), "low_52w": _num(min(c.low[year])),
            "spark": [_num(x) for x in c.close[-spark:]],
        }

    rows = await asyncio.gather(*(one(s) for s in wanted))
    if live:
        merge_live(rows, await market.live([r["symbol"] for r in rows if "error" not in r]))
    return {"quotes": rows}


CHART_INTERVALS = ("1m", "3m", "5m", "10m", "15m", "30m", "1h", "1d", "1w", "1mo")


def group_bars(rows: List[list], interval: str) -> List[list]:
    """Daily bars (midnight IST times) into weekly (Monday) or monthly (1st) bars: first open, highest high, lowest
    low, last close, total volume. The newest week or month is the one still forming."""
    out: List[list] = []
    key_of = (lambda d: d - timedelta(days=d.weekday())) if interval == "1w" else (lambda d: d.replace(day=1))
    cur = None
    for r in rows:
        d = datetime.fromtimestamp(int(r[0]), IST).date()
        k = key_of(d)
        if cur != k:
            cur = k
            out.append([int(datetime(k.year, k.month, k.day, tzinfo=IST).timestamp()), r[1], r[2], r[3], r[4], r[5] or 0])
        else:
            b = out[-1]
            b[2], b[3], b[4], b[5] = max(b[2], r[2]), min(b[3], r[3]), r[4], (b[5] or 0) + (r[5] or 0)
    return out


@router.get("/market/bars")
async def bars(request: Request, symbol: str, interval: str = "1d") -> dict:
    """Bars for the trading chart, oldest first, as [time, open, high, low, close, volume] with time in epoch seconds
    (a daily bar's is midnight IST). interval 1m, 3m, 5m, 10m, 15m, 30m or 1h: the last days plus today's bars so far,
    from Upstox (the newest bar still forming while the market is open). 1d: every finished day, plus today's bar so far
    with Upstox. 1w / 1mo: the daily bars grouped by week (from Monday) or month. session_open (IST) is where intraday bars start each day; volume is 0 for indices. The live stream
    (/v1/market/stream) carries each trade in between, so a chart can move its newest bar."""
    if interval not in CHART_INTERVALS:
        raise HTTPException(422, f"interval must be one of {', '.join(CHART_INTERVALS)}")
    market = runtime(request).s.market
    try:
        inst = await resolve(market, symbol)
        sym = inst["symbol"]
        if interval in ("1d", "1w", "1mo"):
            c = await market.candles(sym)
            rows = [[int(datetime(d.year, d.month, d.day, tzinfo=IST).timestamp()), *(float(x[k]) for x in (c.open, c.high, c.low, c.close, c.volume))] for k, d in enumerate(c.dates)]
            today = await market.today_bar(sym) if hasattr(market, "today_bar") else None
            if today and rows and today[0] > rows[-1][0]:
                rows.append(today)
            if interval != "1d":
                rows = group_bars(rows, interval)
            currency, unit, name, opens = c.currency, c.unit, c.name, None
        else:
            if not hasattr(market, "intraday_bars"):
                raise HTTPException(400, "Intraday charts need Upstox: put UPSTOX_ACCESS_TOKEN in Backend/.env and restart the backend.")
            i, rows = await market.intraday_bars(sym, interval)
            currency, unit, name = i.currency, i.unit, f"{i.name} · {i.contract}" if i.contract else i.name
            opens = "%02d:%02d" % HOURS[i.exchange][0]
    except MarketDataError as exc:
        raise HTTPException(404, f"No chart for {symbol}: {exc}") from exc
    if not rows:
        raise HTTPException(404, f"No {interval} bars for {symbol} yet.")
    return {
        "symbol": sym, "name": name or inst["name"], "kind": inst["kind"], "currency": currency, "unit": unit, "interval": interval,
        "session_open": opens, "bars": [[int(r[0]), *(_num(x) for x in r[1:6])] for r in rows],
    }


STREAM_SYMBOLS = 300  # per dashboard
STREAM_BATCH_SECONDS = 0.25  # trades within this go out as one message
STREAM_KEEPALIVE_SECONDS = 10


def _event(data: dict, name: Optional[str] = None) -> str:
    return (f"event: {name}\n" if name else "") + f"data: {json.dumps(data, separators=(',', ':'))}\n\n"


@router.get("/market/stream")
async def stream(request: Request, symbols: str) -> StreamingResponse:
    """Live prices pushed the moment they trade (Server-Sent Events), from Upstox's WebSocket feed. Symbols are
    comma-separated (up to 300; ones Upstox does not carry are left out). Messages:
    - data: {"quotes": [{symbol, currency, price, previous_close, change, change_pct, price_time, market_open}]}, the
      newest trade of each symbol that traded (several trades within a quarter second go out as one message);
    - event "status": {"live": bool, "error"}: whether the feed is connected (while not, poll /v1/market/quotes);
    - event "off": no live feed here (no Upstox token): poll /v1/market/quotes instead."""
    wanted: List[str] = list(dict.fromkeys(s.strip() for s in symbols.split(",") if s.strip()))[:STREAM_SYMBOLS]
    feed = runtime(request).s.feed

    async def events():
        if feed is None:
            yield _event({"reason": "Prices are pushed live only with Upstox (UPSTOX_ACCESS_TOKEN)"}, "off")
            return
        listener = await feed.watch(wanted)
        try:
            yield "retry: 3000\n\n"
            live: Optional[bool] = None
            while True:
                if feed.connected != live:
                    live = feed.connected
                    yield _event({"live": live, "error": feed.error}, "status")
                try:
                    await asyncio.wait_for(listener.event.wait(), STREAM_KEEPALIVE_SECONDS)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                await asyncio.sleep(STREAM_BATCH_SECONDS)
                batch = listener.take()
                if batch:
                    yield _event({"quotes": [{"symbol": q.symbol, "currency": q.currency, **q.out()} for q in batch]})
        finally:
            feed.unwatch(listener)

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def merge_live(rows: List[dict], live: dict) -> None:
    """Puts each row's live price over its last finished close (only when both are in the same currency)."""
    for r in rows:
        q = live.get(r.get("symbol"))
        if q is None or "error" in r or q.currency != r.get("currency"):
            continue
        x = q.out()
        r.update(
            close=x["price"], previous_close=x["previous_close"], change=x["change"], change_pct=x["change_pct"], price_time=x["price_time"],
            market_open=x["market_open"], high_52w=max(r["high_52w"], x["price"]), low_52w=min(r["low_52w"], x["price"]),
        )


def prediction_out(p: db.Prediction) -> dict:
    return {
        "id": p.id, "agent_id": p.agent_id, "symbol": p.symbol, "made_at": db.aware(p.made_at).isoformat() if p.made_at else None,
        "as_of": p.as_of.isoformat(), "horizon_days": p.horizon_days, "target_date": p.target_date.isoformat(), "last_close": p.last_close,
        "likely": p.likely, "low": p.low, "high": p.high, "prob_up": p.prob_up, "direction": p.direction, "confidence": p.confidence,
        "signal": p.signal, "models": p.models, "actual_close": p.actual_close, "outcome": p.outcome,
        # Prices are in rupees (abroad-quoted ones converted); indices and yields are points.
        "currency": "" if symbols_mod.is_points(p.symbol) else "INR",
    }


async def _symbol(request: Request, text: Optional[str]) -> Optional[str]:
    if not text:
        return None
    try:
        return (await resolve(runtime(request).s.market, text))["symbol"]
    except MarketDataError as exc:
        raise HTTPException(404, f"{exc}. Use a Yahoo symbol such as RELIANCE.NS or ^NSEI.") from exc


@router.get("/predictions")
async def list_predictions(request: Request, symbol: Optional[str] = None, agent_id: Optional[str] = None, checked: Optional[bool] = None, limit: int = 100) -> dict:
    sym = await _symbol(request, symbol)
    q = select(db.Prediction).order_by(db.Prediction.made_at.desc()).limit(max(1, min(limit, 1000)))
    if sym:
        q = q.where(db.Prediction.symbol == sym)
    if agent_id:
        q = q.where(db.Prediction.agent_id == agent_id)
    if checked is not None:
        q = q.where(db.Prediction.actual_close.is_not(None) if checked else db.Prediction.actual_close.is_(None))
    async with db.sessions()() as s:
        rows = (await s.execute(q)).scalars().all()
    return {"predictions": [prediction_out(p) for p in rows]}


@router.post("/predictions/evaluate")
async def evaluate(request: Request) -> dict:
    """Checks every prediction whose date has passed against the real close (the scheduler also does this hourly)."""
    return await predictions.evaluate(runtime(request).s.market)


@router.get("/predictions/track-record")
async def track_record(request: Request, symbol: Optional[str] = None, days: int = 90) -> dict:
    return await predictions.track_record(await _symbol(request, symbol), max(7, min(days, 365)))
