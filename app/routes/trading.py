"""
The autonomous intraday paper-trading agents (app/trading): agents and their controls, positions, trades with their
reviews, the activity log, daily reports, the Nifty 500 scan, replays of past days, the strategies (built-in and the
user's own, from rules or from a description), backtests, indicators and what the agent has learned.
Also the orders and hand-made changes (exit, part exit, new stop / target, cancel or move a resting order), the
safety and governance engine (global kill switch, limits, circuit breakers, live-trading permission, audit log), the
portfolio across traders and the status of every engine. Every route needs X-API-Key. Paper trading unless every
live gate is open (see /governance); nothing here places a real order by itself.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import case, delete, desc, func, select

from .. import config, db
from ..llm import LlmError
from ..llm.pricing import cost_usd
from ..security import require_api_key
from ..trading import allocation, atps, compare, engines as engines_mod, history, lab, learning, portfolio as portfolio_mod, store
from ..trading import markets as markets_mod
from ..trading import risk as risk_mod
from ..trading import strategy as strategies
from ..trading.engine import TraderConfig
from ..trading.governance import Breakers, Governance, Limits
from ..trading.indicators import catalog
from ..trading.manager import ReplayParams, TradingError, TradingManager
from ..trading.paperrun import RunError, RunSettings
from ..trading.pipelines import PipelineError
from ..trading.optimize import OptimizeError
from ..trading import discovery
from ..trading.discovery import DiscoveryError
from ..trading.versus import VersusError

router = APIRouter(prefix="/v1/trading", dependencies=[Depends(require_api_key)], tags=["trading"])


def _mgr(request: Request) -> TradingManager:
    return request.app.state.trading


def _market(request: Request):
    return request.app.state.runtime.s.market


def _plan(request: Request) -> Optional[dict]:
    """The running agent's trade plan settings, for backtests (none running: the defaults)."""
    tr = next(iter(getattr(_mgr(request), "live", {}).values()), None)
    return lab.plan_of(tr.cfg) if tr is not None else None


def _fail(exc: Exception, status: int = 400):
    msg = str(exc)
    raise HTTPException(getattr(exc, "status", status), f"{msg[:1].upper()}{msg[1:]}" + ("" if msg.endswith(".") else ".")) from exc


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return db.aware(dt).isoformat() if dt else None


# --- agents ------------------------------------------------------------------------------------------------------------------


class AgentIn(BaseModel):
    name: str = Field(default="Intraday paper trader", min_length=1, max_length=200)
    settings: TraderConfig = Field(default_factory=TraderConfig)


class AgentUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    settings: Optional[TraderConfig] = None


async def _switched_on() -> Optional[dict]:
    """What a trader runs on a single-strategy server, not its saved settings: the strategies switched on (Strategies
    page) and the indices and stocks they chose (Trader._load_strategies does the same)."""
    if not config.SINGLE_STRATEGY:
        return None
    ids = await store.switched_on()
    rows = await store.load_strategies(ids) if ids else {}
    idx, stocks = set(), False
    for sid in ids:
        r = rows.get(sid)
        try:
            sd = strategies.parse(r.definition) if r is not None else None
        except strategies.StrategyError:
            sd = None
        if sd is None or sd.swing:
            continue
        stocks = stocks or sd.instruments != "index"
        if sd.instruments != "stocks":
            idx |= set(markets_mod.indices(markets_mod.of(r)))
    return {"strategies": ids, "underlyings": [u for u in markets_mod.INDEX_IDS if u in idx], "trade_stocks": stocks}


def agent_out(a: db.TradingAgent, snap: Optional[dict] = None, on: Optional[dict] = None) -> dict:
    st = a.state or {}
    try:
        settings = TraderConfig.model_validate(a.settings or {}).model_dump()  # every field, new ones with their defaults
    except Exception:  # noqa: BLE001 - settings saved by an older build that no longer validate are shown as stored
        settings = a.settings
    if on is not None and isinstance(settings, dict):
        # the switches and the strategies' choices decide what trades (Trader._load_strategies)
        settings = {**settings, "strategies": list(on["strategies"]), "trade_stocks": on["trade_stocks"],
                    "index": {**(settings.get("index") or {}), "underlyings": list(on["underlyings"]), "enabled": bool(on["underlyings"])}}
    return {"id": a.id, "name": a.name, "status": a.status, "settings": settings, "created_at": _iso(a.created_at), "updated_at": _iso(a.updated_at),
            "running": snap is not None, "live": snap, "state": {k: st.get(k) for k in ("day", "suspended", "outlook", "llm", "killed", "day_start_equity", "peak_equity")},
            "real_orders_enabled": config.LIVE_TRADING_ENABLED, "single_strategy": config.SINGLE_STRATEGY}


def _paper_only(cfg: Optional[TraderConfig]) -> None:
    """A paper-only server (LIVE_TRADING_ENABLED off) never saves a trader set to the real broker."""
    if cfg is not None and cfg.execution.broker != "paper" and not config.LIVE_TRADING_ENABLED:
        raise HTTPException(400, "Choose Paper as the broker. " + config.PAPER_ONLY_TEXT)


def _valid_hours(cfg: Optional[TraderConfig]) -> None:
    """The trading hours (risk.start_trading, no_new_after, square_off) are saved only as real HH:MM times inside the
    session, in order: a bad one would otherwise be read by every look at the open positions."""
    problems = risk_mod.hours_problems(cfg.risk) if cfg is not None else []
    if problems:
        raise HTTPException(400, "The trading hours were not saved: " + "; ".join(problems) + ".")


@router.get("/agents")
async def agents(request: Request) -> dict:
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.TradingAgent).order_by(db.TradingAgent.created_at))).scalars().all()
        stats = dict((await s.execute(select(db.TradingTrade.agent_id, func.count()).where(db.TradingTrade.mode == "live").group_by(db.TradingTrade.agent_id))).all())
    out = []
    on = await _switched_on()
    for a in rows:
        snap = _mgr(request).snapshot(a.id)
        d = agent_out(a, None, on)
        d["running"] = snap is not None
        d["summary"] = None if snap is None else {k: snap.get(k) for k in ("equity", "day_pnl", "realized")} | {"open": len(snap["positions"])}
        d["trades"] = stats.get(a.id, 0)
        out.append(d)
    return {"agents": out, "live_ready": _mgr(request).live_problem() is None, "live_problem": _mgr(request).live_problem()}


@router.post("/agents", status_code=201)
async def create_agent(body: AgentIn) -> dict:
    _paper_only(body.settings)
    _valid_hours(body.settings)
    await store.ensure_builtins()
    async with db.sessions()() as s:
        a = db.TradingAgent(name=body.name.strip(), settings=body.settings.model_dump(mode="json"), state={})
        s.add(a)
        await s.commit()
    return agent_out(a, None, await _switched_on())


@router.get("/agents/{agent_id}")
async def agent(agent_id: str, request: Request) -> dict:
    async with db.sessions()() as s:
        a = await s.get(db.TradingAgent, agent_id)
        if a is None:
            raise HTTPException(404, "That trading agent does not exist (deleted?).")
        day_rows = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == agent_id, db.TradingDay.mode == "live").order_by(desc(db.TradingDay.day)).limit(1))).scalars().all()
        tot = (await s.execute(select(func.count(), func.coalesce(func.sum(db.TradingTrade.net), 0.0), func.sum(case((db.TradingTrade.net > 0, 1), else_=0)))
                               .where(db.TradingTrade.agent_id == agent_id, db.TradingTrade.mode == "live", db.TradingTrade.status == "closed"))).one()
    out = agent_out(a, _mgr(request).snapshot(agent_id), await _switched_on())
    out["totals"] = {"trades": tot[0], "net": round(float(tot[1] or 0), 2), "wins": int(tot[2] or 0)}
    out["last_day"] = day_out(day_rows[0]) if day_rows else None
    out["live_problem"] = _mgr(request).live_problem()
    return out


@router.put("/agents/{agent_id}")
async def update_agent(agent_id: str, body: AgentUpdate, request: Request) -> dict:
    _paper_only(body.settings)
    _valid_hours(body.settings)
    async with db.sessions()() as s:
        a = await s.get(db.TradingAgent, agent_id)
        if a is None:
            raise HTTPException(404, "That trading agent does not exist (deleted?).")
        if body.name:
            a.name = body.name.strip()
        if body.settings is not None:
            a.settings = body.settings.model_dump(mode="json")
        await s.commit()
    if body.settings is not None:
        await _mgr(request).apply_settings(agent_id, body.settings, body.name)
    return await agent(agent_id, request)


@router.delete("/agents/{agent_id}", status_code=204)
async def delete_agent(agent_id: str, request: Request) -> Response:
    if _mgr(request).snapshot(agent_id) is not None:
        raise HTTPException(409, "Stop the agent first (that closes its open positions), then delete it.")
    async with db.sessions()() as s:
        for model in (db.TradingTrade, db.TradingEvent, db.TradingDay):
            await s.execute(delete(model).where(model.agent_id == agent_id))
        await s.execute(delete(db.TradingAgent).where(db.TradingAgent.id == agent_id))
        await s.commit()
    return Response(status_code=204)


# --- what it did ---------------------------------------------------------------------------------------------------------


def trade_out(t: db.TradingTrade, full: bool = False) -> dict:
    d = {
        "id": t.id, "agent_id": t.agent_id, "day": (history.ist_day(t.entry_time) or date.today()).isoformat(), "mode": t.mode, "status": t.status, "strategy_id": t.strategy_id, "strategy": t.strategy_name, "timeframe": t.timeframe,
        "symbol": t.symbol, "underlying": t.underlying, "sector": t.sector, "instrument": t.instrument, "side": t.side, "qty": t.qty, "lot": t.lot,
        "entry_price": t.entry_price, "watch_entry": t.watch_entry, "stop": t.stop, "target": t.target, "cur_stop": t.cur_stop,
        "entry_time": _iso(t.entry_time), "exit_time": _iso(t.exit_time), "exit_price": t.exit_price, "exit_reason": t.exit_reason,
        "gross": t.gross, "charges": t.charges, "net": t.net, "r": t.r, "risk_rupees": t.risk_rupees, "margin": t.margin,
        "mfe_r": (t.track or {}).get("mfe_r"), "mae_r": (t.track or {}).get("mae_r"),
        "outcome": (t.review or {}).get("outcome"), "quality": (t.review or {}).get("quality"),
        # A data gap (app/trading/gaps.py): minutes held without a price, and an exit price still waiting for the bars.
        "gap_minutes": sum(float(g.get("minutes") or 0) for g in (t.track or {}).get("gaps") or []) or None,
        "price_pending": bool((t.track or {}).get("price_pending")), "repriced": bool((t.track or {}).get("repriced")),
    }
    if full:
        d.update({"decision": t.decision, "review": t.review, "path": (t.track or {}).get("path")})
    return d


@router.get("/agents/{agent_id}/trades")
async def trades(agent_id: str, status: Optional[str] = None, mode: str = "live", limit: int = 200) -> dict:
    async with db.sessions()() as s:
        q = select(db.TradingTrade).where(db.TradingTrade.agent_id == agent_id, db.TradingTrade.mode == mode)
        if status:
            q = q.where(db.TradingTrade.status == status)
        rows = (await s.execute(q.order_by(desc(db.TradingTrade.entry_time)).limit(max(1, min(limit, 2000))))).scalars().all()
    return {"trades": [trade_out(t) for t in rows]}


@router.get("/trades/{trade_id}")
async def trade(trade_id: str) -> dict:
    """One trade's full report: its numbers, why it was taken and closed in words, the money, the orders and the
    timeline, besides the decision and the review as the trader saved them."""
    async with db.sessions()() as s:
        t = await s.get(db.TradingTrade, trade_id)
        if t is None:
            raise HTTPException(404, "That trade does not exist. It may have been deleted with its trader.")
        agent = await s.get(db.TradingAgent, t.agent_id)
        orders = (await s.execute(select(db.TradingOrder).where(db.TradingOrder.trade_id == t.id).order_by(db.TradingOrder.created_at))).scalars().all()
        start, end = history.window(t)
        logged = (
            await s.execute(
                select(db.TradingEvent)
                .where(db.TradingEvent.agent_id == t.agent_id, db.TradingEvent.mode == t.mode, db.TradingEvent.at >= start, db.TradingEvent.at <= end)
                .order_by(db.TradingEvent.at)
                .limit(2000)
            )
        ).scalars().all()
    mine = [e for e in logged if (e.data or {}).get("trade_id") == t.id]
    out = trade_out(t, full=True)
    out.update(
        {
            "agent": agent.name if agent else None,
            "held_minutes": history._held_minutes(t),
            "story": history.story(t),
            "money": history.money(t),
            "orders": [order_out(o) for o in orders],
            "timeline": history.timeline(t, orders, mine),
            "partials": (t.track or {}).get("partials") or [],
        }
    )
    return out


@router.get("/history")
async def trade_history(
    days: int = 30, start: Optional[date] = None, end: Optional[date] = None, agent_id: Optional[str] = None, outcome: Optional[str] = None,
    q: Optional[str] = None, mode: str = "live",
) -> dict:
    """Every trade of every trader (or one), grouped by IST day, with each day's totals and the totals of the range.
    days=0 means from the first trade; start / end (YYYY-MM-DD, IST) override days. outcome: win | loss | open."""
    today = history.ist_day(datetime.now(timezone.utc))
    end = end or today
    if start is None and days > 0:
        start = end - timedelta(days=days - 1)
    async with db.sessions()() as s:
        query = select(db.TradingTrade).where(db.TradingTrade.mode == mode, db.TradingTrade.entry_time < history.ist_start(end + timedelta(days=1)))
        if start is not None:
            query = query.where(db.TradingTrade.entry_time >= history.ist_start(start))
        if agent_id:
            query = query.where(db.TradingTrade.agent_id == agent_id)
        rows = (await s.execute(query.order_by(desc(db.TradingTrade.entry_time)).limit(5000))).scalars().all()
        agents = (await s.execute(select(db.TradingAgent.id, db.TradingAgent.name))).all()
    names = {i: n for i, n in agents}
    trades = []
    for t in rows:
        d = trade_out(t)
        d["agent"] = names.get(t.agent_id, "deleted trader")
        d["held_minutes"] = history._held_minutes(t)
        trades.append(d)
    if outcome == "win":
        trades = [t for t in trades if t["status"] == "closed" and (t["net"] or 0) > 0]
    elif outcome == "loss":
        trades = [t for t in trades if t["status"] == "closed" and (t["net"] or 0) < 0]
    elif outcome == "open":
        trades = [t for t in trades if t["status"] == "open"]
    if q and q.strip():
        needle = q.strip().lower()
        trades = [t for t in trades if any(needle in (t.get(k) or "").lower() for k in ("symbol", "underlying", "strategy", "agent", "exit_reason"))]
    return {
        "start": start.isoformat() if start else None,
        "end": end.isoformat(),
        "totals": history.summary(trades),
        "days": history.by_day(trades),
        "agents": [{"id": i, "name": n} for i, n in agents],
        "capped": len(rows) >= 5000,
    }


@router.get("/agents/{agent_id}/events")
async def events(agent_id: str, mode: str = "live", kind: Optional[str] = None, limit: int = 200) -> dict:
    async with db.sessions()() as s:
        q = select(db.TradingEvent).where(db.TradingEvent.agent_id == agent_id, db.TradingEvent.mode == mode)
        if kind:
            q = q.where(db.TradingEvent.kind.in_(kind.split(",")))
        rows = (await s.execute(q.order_by(desc(db.TradingEvent.at), desc(db.TradingEvent.created_at)).limit(max(1, min(limit, 2000))))).scalars().all()
    return {"events": [{"id": e.id, "kind": e.kind, "symbol": e.symbol, "message": e.message, "data": e.data, "at": _iso(e.at)} for e in rows]}


def day_out(d: db.TradingDay) -> dict:
    return {"day": d.day.isoformat(), "mode": d.mode, "start_equity": d.start_equity, "end_equity": d.end_equity, "report": d.report, "llm_review": d.llm_review}


@router.get("/agents/{agent_id}/days")
async def days(agent_id: str, mode: str = "live", limit: int = 60) -> dict:
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == agent_id, db.TradingDay.mode == mode).order_by(desc(db.TradingDay.day)).limit(limit))).scalars().all()
    return {"days": [day_out(d) for d in rows]}


@router.get("/agents/{agent_id}/watchlist")
async def watchlist(agent_id: str, request: Request, limit: int = 500) -> dict:
    w = _mgr(request).watchlist(agent_id)
    w["rows"] = w["rows"][: max(1, min(limit, 600))]
    return w


@router.get("/agents/{agent_id}/opportunities")
async def opportunities(agent_id: str, request: Request, limit: int = 100) -> dict:
    return {"decisions": _mgr(request).decisions(agent_id, limit)}


# --- replays ---------------------------------------------------------------------------------------------------------------


@router.post("/agents/{agent_id}/replays", status_code=202)
async def start_replay(agent_id: str, body: ReplayParams, request: Request) -> dict:
    try:
        return await _mgr(request).replay(agent_id, body)
    except TradingError as exc:
        _fail(exc)


@router.get("/agents/{agent_id}/replays")
async def replays(agent_id: str, request: Request) -> dict:
    return {"runs": await _mgr(request).replay_runs(agent_id)}


@router.get("/agents/{agent_id}/replays/{run_id}/vs-live")
async def replay_vs_live(agent_id: str, run_id: str, request: Request) -> dict:
    """A replayed day against the agent's live paper trades of that day, trade by trade."""
    run = next((r for r in await _mgr(request).replay_runs(agent_id) if r.get("id") == run_id), None)
    if run is None:
        raise HTTPException(404, "That replay does not exist (cleared?).")
    if run.get("status") != "done":
        raise HTTPException(409, "That replay has not finished yet: compare it with live once it is done.")
    return await compare.replay_vs_live(agent_id, run)


# --- extended paper runs (app/trading/paperrun.py) -------------------------------------------------------------------------


@router.get("/agents/{agent_id}/run")
async def paper_run(agent_id: str, request: Request) -> dict:
    """The trader's paper run and its scorecard so far: sessions (watched %, gaps, trades, result, replay check), the
    results after charges with their 90% range, drawdown, per strategy and market regime, the verdict; and earlier runs."""
    try:
        await _mgr(request)._agent(agent_id)
    except TradingError as exc:
        _fail(exc)
    return await _mgr(request).runs.scorecard(agent_id)


@router.post("/agents/{agent_id}/run", status_code=201)
async def start_paper_run(agent_id: str, body: RunSettings, request: Request) -> dict:
    """Starts a paper run: its length, the trades it needs and its pass marks are fixed now, before any result."""
    try:
        run = await _mgr(request).runs.start_run(agent_id, body)
    except (RunError, TradingError) as exc:
        _fail(exc)
    return await _mgr(request).runs.scorecard(run["agent_id"])


@router.post("/agents/{agent_id}/run/end")
async def end_paper_run(agent_id: str, request: Request) -> dict:
    try:
        await _mgr(request).runs.end_run(agent_id)
    except RunError as exc:
        _fail(exc)
    return await _mgr(request).runs.scorecard(agent_id)


@router.get("/agents/{agent_id}/health")
async def session_health(agent_id: str, request: Request, day: Optional[date] = None) -> dict:
    """A session's health minute by minute (o watched with prices, d no quotes, s the trader stuck, - not watched)."""
    from ..trading.views import IST

    d = day or datetime.now(IST).date()
    return {"health": await _mgr(request).runs.health_of(agent_id, d)}


# --- AI-enhanced vs traditional (app/trading/versus.py) ------------------------------------------------------------------


class VersusIn(BaseModel):
    strategies: List[str] = Field(default_factory=list, max_length=40, description="Empty: the running agent's strategies (none running: the built-ins)")
    symbols: List[str] = Field(default_factory=list, max_length=60, description="Empty: the backtests' default stocks")
    days: Optional[int] = Field(default=None, ge=10, le=400, description="Calendar days of bars (default 120)")
    trade_outcome: bool = Field(default=True, description="Also walk the trade-outcome model (on the ML server)")


@router.get("/versus")
async def versus_view(request: Request) -> dict:
    """The last comparison of the AI layers against the traditional rules (arms, each layer's verdict, per strategy), the one
    running, earlier ones, and the live record: the signals each check refused, followed to their outcome."""
    return await _mgr(request).versus.view()


@router.post("/versus", status_code=202)
async def versus_start(body: VersusIn, request: Request) -> dict:
    m = _mgr(request)
    tr = next(iter(getattr(m, "live", {}).values()), None)
    try:
        return await m.versus.start(body.strategies or None, body.symbols or None, body.days, body.trade_outcome, _plan(request),
                                    default_ids=list(tr.cfg.strategies) if tr is not None else None)
    except VersusError as exc:
        _fail(exc)


# --- continuous optimisation (app/trading/optimize.py) -------------------------------------------------------------------


class OptimizerSettingsIn(BaseModel):
    auto_apply: Optional[bool] = Field(default=None, description="Apply a change that passes as the strategy's next version (paper-only server, no paper run "
                                       "using it). Saved, but in effect only when the server allows it (OPTIMIZER_AUTO_APPLY, off by default)")
    every_days: Optional[int] = Field(default=None, ge=1, le=60, description="Days between two runs of one strategy")
    days: Optional[int] = Field(default=None, ge=45, le=400, description="Calendar days of bars a run uses")


@router.get("/optimizer")
async def optimizer_view(request: Request) -> dict:
    """The optimizer's settings, the run going on, and per strategy its last runs and the changes it applied (followed live)."""
    return await _mgr(request).optimizer.view()


@router.put("/optimizer/settings")
async def optimizer_settings(body: OptimizerSettingsIn, request: Request) -> dict:
    return await _mgr(request).optimizer.set_settings(**body.model_dump())


@router.post("/optimizer/{sid}/run", status_code=202)
async def optimizer_run(sid: str, request: Request) -> dict:
    try:
        return await _mgr(request).optimizer.start(sid, "manual")
    except OptimizeError as exc:
        _fail(exc)


@router.post("/optimizer/{sid}/apply")
async def optimizer_apply(sid: str, request: Request) -> dict:
    """Applies the last run's passed change (proposed because auto-apply was off or a paper run used the strategy)."""
    try:
        return await _mgr(request).optimizer.apply(sid)
    except OptimizeError as exc:
        _fail(exc)


@router.post("/optimizer/{sid}/undo")
async def optimizer_undo(sid: str, request: Request) -> dict:
    """The rules before the optimizer's last applied change, restored as the strategy's next version."""
    try:
        return await _mgr(request).optimizer.undo(sid)
    except OptimizeError as exc:
        _fail(exc)


# --- strategy research: ATPS v1.1 (app/trading/discovery.py) -----------------------------------------------------------------


class ResearchRunIn(BaseModel):
    kind: Literal["stocks", "index"] = "stocks"
    trials: int = Field(default=discovery.TRIALS, ge=20, le=600, description="Parameter sets the search tries on the training sessions")
    days: Optional[int] = Field(default=None, ge=30, le=400, description="Calendar days of bars to test (after the indicators' warm-up)")


class DecisionIn(BaseModel):
    by: Optional[str] = Field(default=None, max_length=80, description="Who decided (kept in the audit history)")
    note: str = Field(default="", max_length=500)


@router.get("/research")
async def research_view(request: Request) -> dict:
    """The strategy research page: each ATPS version's state (validated or not), the candidates' stages, the runs, the
    audit history and whether autonomous trading is on."""
    return await _mgr(request).discovery.state()


@router.get("/research/runs/{rid}")
async def research_report(rid: str, request: Request) -> dict:
    rep = await _mgr(request).discovery.report(rid)
    if rep is None:
        raise HTTPException(404, "That research run does not exist.")
    return rep


@router.post("/research/run", status_code=202)
async def research_run(body: ResearchRunIn, request: Request) -> dict:
    """Starts a research run on the server (its bars from Upstox; after the close)."""
    try:
        return await _mgr(request).discovery.start(body.kind, body.trials, body.days)
    except DiscoveryError as exc:
        _fail(exc)


@router.post("/research/{sid}/approve")
async def research_approve(sid: str, body: DecisionIn, request: Request) -> dict:
    """The owner's approval: the candidate that passed every gate and the shadow paper test becomes the strategy's next version."""
    try:
        return await _mgr(request).discovery.approve(sid, body.by, body.note)
    except DiscoveryError as exc:
        _fail(exc)


@router.post("/research/{sid}/reject")
async def research_reject(sid: str, body: DecisionIn, request: Request) -> dict:
    try:
        return await _mgr(request).discovery.reject(sid, body.by, body.note)
    except DiscoveryError as exc:
        _fail(exc)


@router.post("/research/{sid}/rollback")
async def research_rollback(sid: str, body: DecisionIn, request: Request) -> dict:
    """The rules before the approved version come back (as the next version); autonomous trading stops until a version is approved again."""
    try:
        return await _mgr(request).discovery.rollback(sid, body.by, body.note)
    except DiscoveryError as exc:
        _fail(exc)


@router.get("/live-vs-backtest")
async def live_vs_backtest() -> dict:
    """Each strategy's paper (and replayed) trades of its current rules against the backtest of those rules."""
    rows = await store.load_strategies()
    sts = [{"id": r.id, "name": r.name, "version": r.version, "backtest": r.backtest} for r in rows.values()]
    return {"strategies": compare.live_vs_backtest(sts, await store.samples()), "min_trades": compare.MIN_TRADES}


# --- indicators and strategies -----------------------------------------------------------------------------------------------


@router.get("/indicators")
async def indicators() -> dict:
    from ..trading import formula

    return catalog() | {"context": strategies.CONTEXT, "ops": list(strategies.OPS), "timeframes": [*strategies.TIMEFRAMES, "1d"], "operand_timeframes": list(strategies.OPERAND_TFS), "regimes": list(strategies.REGIMES),
                        "unavailable": strategies.UNAVAILABLE, "tags": strategies.REGIME_TAGS,
                        "formula": {"prices": list(formula.PRICE), "helpers": list(formula.HELPERS), "max_length": formula.MAX_LEN,
                                    "example": "(close - ema(20)) / atr(14)", "how": "price fields, + - * /, any indicator by its key with its parameters in order (ema(20), bbands(20, 2, out=\"upper\")), and abs, max, min, prev(x, n), change(x, n), avg(x, n), highest(x, n), lowest(x, n), sum(x, n)"}}


async def _live_stats() -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for t in await store.samples():
        if t.get("source") != "live" or t.get("r") is None:
            continue
        a = out.setdefault(t.get("strategy") or "?", {"trades": 0, "wins": 0, "sum_r": 0.0})
        a["trades"] += 1
        a["wins"] += t["r"] > 0
        a["sum_r"] += t["r"]
    return {k: {"trades": v["trades"], "win_rate": round(v["wins"] / v["trades"], 3), "avg_r": round(v["sum_r"] / v["trades"], 3)} for k, v in out.items()}


async def _approved() -> dict:
    return await store.Cache().get(discovery.APPROVED_KEY) or {}


def _out(r, live: Optional[dict], approved: dict) -> dict:
    """A strategy as the pages show it, with what it may do (discovery.permission): paper-trade on its own, or shadow only."""
    out = store.strategy_out(r, live)
    out["governance"] = discovery.permission(r, approved, bool(config.REQUIRE_VALIDATED_STRATEGY))
    if out.get("own_book"):  # the strategy trial (trial.py): its own paper book, not the auto trader's paper or shadow
        out["governance"] = {"status": "trial", "mode": "trial", "why": "Trades only in its own paper book in the strategy trial (Rs 10 lakh, checked "
                             "after 15:45 IST, a signal at a close filled at the next open, out on its own rules): never in the auto "
                             "trader, never a real order."}
    return out


@router.get("/strategies")
async def list_strategies() -> dict:
    rows = {k: r for k, r in (await store.load_strategies()).items() if not store.is_retired(r)}  # retired: out of the page (23 Dec 2026)
    live = await _live_stats()
    approved = await _approved()
    order = list(strategies.BUILTINS)
    items = sorted(rows.values(), key=lambda r: (r.source == "builtin", order.index(r.id) if r.id in order else 0, r.created_at or datetime.min))
    outs = [_out(r, live.get(r.id), approved) for r in items]
    return {"strategies": outs,
            # On a single-strategy server only the switched-on ones are read by the traders (one or several; none = no new
            # trades); of those, only an approved version of the master strategy paper-trades, the rest are watched in
            # shadow only. The others stay for research (backtests, the lab).
            "single_strategy": config.SINGLE_STRATEGY, "trades_with": [r.id for r in items if store.is_on(r)] if config.SINGLE_STRATEGY else None,
            "paper_trades_with": [o["id"] for o in outs if o["governance"]["mode"] == "paper" and o.get("trading")] if config.SINGLE_STRATEGY else None,
            "shadow_only": [o["id"] for o in outs if o["governance"]["mode"] == "shadow"] if config.SINGLE_STRATEGY else None,
            "validated_gate": bool(config.REQUIRE_VALIDATED_STRATEGY), "master": list(atps.IDS), "may_be_approved": list(discovery.masters())}


@router.get("/strategies/{sid}/shadow")
async def strategy_shadow(sid: str, limit: int = 200) -> dict:
    """Shadow monitoring: the would-be trades of this strategy while it was switched on without permission to paper-trade
    (kept apart from the paper portfolio), with their record in R after estimated costs."""
    rows = await store.Cache().get(store.SHADOW_KEY + sid) or []
    return {"strategy": sid, "summary": store.shadow_summary(rows), "trades": rows[-max(1, min(limit, store.SHADOW_KEEP)):][::-1]}


@router.get("/atps")
async def atps_info() -> dict:
    """The single strategy (AI Adaptive Trend Pullback Strategy): the owner's configuration, its timeframes, the quality
    score's parts and bands, what every trader is held to, and its two built-ins as they are now."""
    await store.ensure_builtins()
    rows = await store.load_strategies(list(atps.IDS))
    live = await _live_stats()
    out = atps.summary(config.SINGLE_STRATEGY)
    approved = await _approved()
    out["strategies"] = [_out(rows[k], live.get(k), approved) for k in atps.IDS if k in rows]
    return out


class StrategyIn(BaseModel):
    definition: Dict[str, Any]
    source: Literal["user", "words"] = "user"
    why: str = Field(default="", max_length=300, description="What changed, kept with the new version")


def _parse(d: dict) -> strategies.StrategyDef:
    try:
        return strategies.parse(d)
    except strategies.StrategyError as exc:
        _fail(exc)


@router.post("/strategies/check")
async def check_strategy(body: StrategyIn) -> dict:
    sd = _parse(body.definition)
    return {"definition": sd.model_dump(mode="json"), "rules": sd.rules_text(), "live_only": sd.live_only}


@router.post("/strategies", status_code=201)
async def create_strategy(body: StrategyIn) -> dict:
    sd = _parse(body.definition)
    async with db.sessions()() as s:
        row = db.TradingStrategy(id=db.new_id(), name=sd.name, source=body.source, definition=sd.model_dump(mode="json"))
        s.add(row)
        await store.add_version(s, row, "written from your description" if body.source == "words" else "created")
        await s.commit()
    return _out(row, None, await _approved())


@router.get("/strategies/{sid}")
async def get_strategy(sid: str) -> dict:
    rows = await store.load_strategies([sid])
    if sid not in rows:
        raise HTTPException(404, "That strategy does not exist (deleted?).")
    return _out(rows[sid], (await _live_stats()).get(sid), await _approved())


@router.put("/strategies/{sid}")
async def update_strategy(sid: str, body: StrategyIn) -> dict:
    if why := discovery.locked(sid):
        raise HTTPException(409, why)
    sd = _parse(body.definition)
    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, sid)
        if row is None:
            raise HTTPException(404, "That strategy does not exist (deleted?).")
        new = sd.model_dump(mode="json")
        try:  # compared field by field as saved now: a rule stored with fewer fields (an older proposal) is not "changed"
            same = new == strategies.parse(row.definition).model_dump(mode="json")
        except strategies.StrategyError:
            same = False
        if not same:
            row.definition, row.name, row.backtest = new, sd.name, None  # changed rules need a new backtest
            await store.add_version(s, row, body.why or "edited")
        await s.commit()
    return _out(row, None, await _approved())


@router.get("/strategies/{sid}/versions")
async def strategy_versions(sid: str) -> dict:
    rows = await store.versions(sid)
    if not rows:
        raise HTTPException(404, "That strategy does not exist (deleted?).")
    cur = (await store.load_strategies([sid]))[sid]
    out = []
    for v in rows:
        try:
            rules = strategies.parse(v.definition).rules_text()
        except strategies.StrategyError as exc:
            rules = {"error": str(exc)}
        out.append({"version": v.version, "name": v.name, "why": v.why, "at": v.created_at.isoformat() if v.created_at else None, "rules": rules,
                    "definition": v.definition, "backtest": v.backtest, "current": v.definition == cur.definition})
    return {"versions": out}


@router.post("/strategies/{sid}/versions/{version}/restore")
async def restore_version(sid: str, version: int) -> dict:
    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, sid)
        v = (await s.execute(select(db.TradingStrategyVersion).where(db.TradingStrategyVersion.strategy_id == sid, db.TradingStrategyVersion.version == version))).scalar()
        if row is None or v is None:
            raise HTTPException(404, "That version does not exist.")
        sd = _parse(v.definition)
        row.definition, row.name, row.backtest = sd.model_dump(mode="json"), sd.name, v.backtest
        await store.add_version(s, row, f"restored version {version}")
        await s.commit()
    return _out(row, None, await _approved())


@router.delete("/strategies/{sid}", status_code=204)
async def delete_strategy(sid: str) -> Response:
    if sid in strategies.BUILTINS:
        raise HTTPException(400, "A built-in strategy cannot be deleted; pause it instead.")
    async with db.sessions()() as s:
        held = (await s.execute(select(func.count()).select_from(db.TradingTrade).where(
            db.TradingTrade.strategy_id == sid, db.TradingTrade.status == "open", db.TradingTrade.mode == "live"))).scalar_one()
        if held:
            raise HTTPException(409, f"This strategy still has {held} open position{'s' if held != 1 else ''}. Pause it now and delete it once "
                                     f"{'they are' if held != 1 else 'it is'} closed, so its exit rule keeps managing {'them' if held != 1 else 'it'}.")
        await s.execute(delete(db.TradingStrategy).where(db.TradingStrategy.id == sid))
        await s.execute(delete(db.TradingStrategyVersion).where(db.TradingStrategyVersion.strategy_id == sid))
        await s.commit()
    return Response(status_code=204)


class BacktestIn(BaseModel):
    definition: Optional[Dict[str, Any]] = Field(default=None, description="An unsaved strategy; omitted = the saved one")
    symbols: List[str] = Field(default_factory=list, max_length=30)
    days: Optional[int] = Field(default=None, ge=5, le=400)


@router.post("/strategies/{sid}/backtest")
async def backtest_strategy(sid: str, body: BacktestIn, request: Request) -> dict:
    saved = None
    if sid != "draft":
        rows = await store.load_strategies([sid])
        saved = rows.get(sid)
        if saved is None:
            raise HTTPException(404, "That strategy does not exist (deleted?).")
    sd = _parse(body.definition or (saved.definition if saved else {}))
    if sd.own_book:
        raise HTTPException(409, f"{sd.name} trades in its own paper book in the strategy trial: its backtest (the last year and 2021-25, "
                                 "on the Nifty 50) and its live book are on the Strategy trial page.")
    try:
        res = await lab.backtest(_market(request), sd, body.symbols or None, body.days, _plan(request))
    except lab.LabError as exc:
        _fail(exc)
    if saved is not None and body.definition is None:
        # Only a test at least as big as the standard one may replace the saved verdict (and the live size it sets).
        why_not = lab.standard_test(sd, body.symbols or None, body.days)
        res["saved"] = why_not is None
        if why_not is None:
            await lab.save_backtest(sid, sd, res)
        else:
            res["not_saved_why"] = (f"Not saved as this strategy's verdict: {why_not}. Leave the stocks and days empty to run the standard test, "
                                    "which updates the verdict.")
    res.pop("_trades", None)
    return res


class SwitchIn(BaseModel):
    on: bool
    # Switching on a strategy that may not paper-trade on its own: the owner saw that it is watched in shadow only.
    confirm: bool = False


@router.post("/strategies/{sid}/trading")
async def switch_strategy(sid: str, body: SwitchIn, request: Request) -> dict:
    """The owner's On / Off switch (single-strategy server): the traders read only switched-on strategies, one or several.
    Of those, only an approved version of the master strategy paper-trades on its own; the others are watched in shadow
    only (discovery.permission). Switching one off stops its new trades; a position it holds is still managed and closed
    by its own exit rules."""
    if not config.SINGLE_STRATEGY:
        raise HTTPException(409, "This server trades every active strategy: use Pause / Activate instead of the switch.")
    approved = await _approved()
    gate = bool(config.REQUIRE_VALIDATED_STRATEGY)
    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, sid)
        if row is None:
            raise HTTPException(404, "That strategy does not exist (deleted?).")
        if body.on:
            why = store.switch_refusal(row)
            if why:
                raise HTTPException(409, f"{row.name} cannot trade: {why}.")
            own_book = bool((row.definition or {}).get("own_book"))  # the strategy trial's paper book (trial.py): no gate, no half size
            perm = discovery.permission(SimpleNamespace(id=row.id, version=row.version, trading=True, backtest=row.backtest), approved, gate)
            if own_book:
                pass
            elif perm["mode"] != "paper" and not body.confirm:
                raise HTTPException(409, f"{row.name} may not paper-trade on its own ({perm['why']}) It would be watched in shadow only. "
                                         "Confirm to switch it on for shadow monitoring.")
            elif perm["mode"] == "paper" and not store.is_validated(row) and not gate and not body.confirm:
                verdict = (row.backtest or {}).get("verdict") or "never backtested"
                raise HTTPException(409, f"{row.name} is not validated ({verdict}): it would paper-trade at half size. Confirm to switch it on anyway.")
            row.trading, row.status, row.status_note = True, "active", ""
        else:
            row.trading = False
        await s.commit()
    m = _mgr(request)
    for tr in m.live.values():
        tr._strats_at = 0.0  # the traders read the switches again on their next scan, not in 30 s
    perm = discovery.permission(row, approved, gate)
    trial = bool((row.definition or {}).get("own_book"))
    await m.gov.audit("strategy_on" if body.on else "strategy_off", sid,
                      f"{row.name} switched {'on' if body.on else 'off'} " + ("for the strategy trial (its own paper book)" if trial else "for trading")
                      + (f" ({perm['status'].replace('_', ' ')}: {perm['mode']})" if body.on and not trial else ""))
    return _out(row, (await _live_stats()).get(sid), approved)


_UNIVERSE: Dict[int, Any] = {}


async def _nifty500(request: Request) -> List[Any]:
    """The Nifty 500 members (the trader's universe), as the running trader reads them, else from the same cache."""
    from ..trading.universe import Universe
    tr = next(iter(getattr(_mgr(request), "live", {}).values()), None)
    uni = getattr(getattr(tr, "view", None), "universe", None)
    if uni is None:
        mk = _market(request)
        uni = _UNIVERSE.get(id(mk))
        if uni is None:
            uni = _UNIVERSE[id(mk)] = Universe(mk, store.Cache())
    return await uni.members()


@router.get("/markets")
async def tradable_markets(request: Request) -> dict:
    """Where a strategy may trade (Strategies page): the indices with options and futures, each with today's futures
    contract (None: not found today, so it cannot trade today), and the Nifty 500 stocks."""
    mk = _market(request)

    async def fut(u: str) -> Optional[dict]:
        if not hasattr(mk, "index_future"):
            return None
        try:
            f = await asyncio.wait_for(mk.index_future(u), 20)
        except Exception:  # noqa: BLE001 - shown as not found today
            return None
        return {"contract": f["contract"], "lot_size": f["lot_size"]} if f else None

    futs = await asyncio.gather(*(fut(u) for u in markets_mod.INDEX_IDS))
    members = await _nifty500(request)
    return {"indices": [{"id": u, "name": n, "exchange": ex, "options": o, "future": f}
                        for (u, (n, ex, o)), f in zip(markets_mod.INDICES.items(), futs)],
            "default_index": markets_mod.DEFAULT_INDEX, "max_stocks": markets_mod.MAX_STOCKS, "fixed_index": markets_mod.FIXED_INDEX,
            "stocks": [{"symbol": m.symbol, "name": m.name, "industry": m.industry} for m in members],
            "not_tradable": "Sector indices such as Nifty IT or Nifty Pharma have no options or futures, so they cannot be traded."}


class MarketsIn(BaseModel):
    index: Optional[Union[Literal["all"], List[str]]] = None
    stocks: Optional[Union[Literal["all"], List[str]]] = None


@router.put("/strategies/{sid}/markets")
async def strategy_markets(sid: str, body: MarketsIn, request: Request) -> dict:
    """Where a strategy trades: one index or several (or all), and every Nifty 500 stock or only the ones picked."""
    members = None
    if body.stocks not in (None, "all"):
        try:
            members = {m.symbol for m in await _nifty500(request)}
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"The Nifty 500 list could not be read ({exc}); try again in a minute.") from exc
    fixed = markets_mod.FIXED_INDEX.get(sid)
    if fixed and body.index is not None and body.index != fixed:
        raise HTTPException(400, f"This strategy trades {', '.join(fixed)} options only; its index cannot be changed.")
    try:
        change = markets_mod.check(body.index, body.stocks, members)
    except markets_mod.MarketsError as exc:
        _fail(exc)
    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, sid)
        if row is None:
            raise HTTPException(404, "That strategy does not exist (deleted?).")
        row.markets = {**markets_mod.of(row), **change}
        await s.commit()
    m = _mgr(request)
    for tr in m.live.values():
        tr._strats_at = 0.0  # read again at the next scan
    try:
        instruments = strategies.parse(row.definition).instruments
    except strategies.StrategyError:
        instruments = "both"
    await m.gov.audit("strategy_markets", sid, f"{row.name} trades {markets_mod.text(markets_mod.of(row), instruments)}")
    return _out(row, (await _live_stats()).get(sid), await _approved())


@router.post("/strategies/{sid}/{action}")
async def strategy_status(sid: str, action: Literal["pause", "activate", "reset"]) -> dict:
    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, sid)
        if row is None:
            raise HTTPException(404, "That strategy does not exist (deleted?).")
        if action == "reset":
            if sid not in strategies.BUILTINS:
                raise HTTPException(400, "Only a built-in strategy can be reset to its original rules.")
            sd = strategies.builtin(sid)
            if sd.model_dump(mode="json") != row.definition:
                row.definition, row.name, row.backtest = sd.model_dump(mode="json"), sd.name, None
                await store.add_version(s, row, "reset to the built-in rules")
        else:
            if store.is_retired(row):
                raise HTTPException(409, f"{row.name} is retired (23 Dec 2026): only ATPS, NIFTY Options 5-Layer and the strategy trial's eleven are kept.")
            row.status = "paused" if action == "pause" else "active"
            row.status_note = "paused by you" if action == "pause" else ""
        await s.commit()
    return _out(row, None, await _approved())


class DraftIn(BaseModel):
    text: str = Field(min_length=10, max_length=4000)


@router.post("/strategies/draft")
async def draft_strategy(body: DraftIn, request: Request) -> dict:
    runtime = request.app.state.runtime
    try:
        llm = runtime.s.llm_factory()
        out = await lab.draft(llm, body.text)
    except LlmError as exc:
        _fail(exc, 503)
    except lab.LabError as exc:
        _fail(exc)
    for res in out.pop("_results", []):
        desc_ = runtime.s.llm_factory.describe() if hasattr(runtime.s.llm_factory, "describe") else {"provider": "anthropic"}
        async with db.sessions()() as s:
            s.add(db.Spend(purpose="strategy draft", provider=desc_.get("provider", "?"), model=res.model, input_tokens=res.usage.input_tokens,
                           output_tokens=res.usage.output_tokens, cost_usd=cost_usd(desc_.get("provider", "anthropic"), res.model, res.usage)))
            await s.commit()
    return out


# --- learning --------------------------------------------------------------------------------------------------------------


@router.get("/learning")
async def learning_view(request: Request) -> dict:
    samples = await store.samples()
    ln = learning.Learner(samples)
    props = await store.Cache().get("learning:proposals") or {"items": []}
    meta = await _mgr(request).meta.load()
    rows = await store.load_strategies()
    names = {k: v.name for k, v in rows.items()}
    factors = ln.factor_table()
    for f in factors:
        if f["factor"] in ("strategy",):
            f["value_label"] = names.get(f["value"], f["value"])
    alloc = allocation.compute(samples)
    alloc_rows = [{"regime": reg, "strategy": sid, "strategy_name": names.get(sid, sid), **{k: a.get(k) for k in ("n", "mean_r", "belief_r", "p_positive", "p_best", "factor", "why")}}
                  for reg, by in alloc.items() for sid, a in by.items()]
    return {"summary": ln.summary(), "factors": factors, "models": ln.model_table(), "breakdown": ln.breakdown(), "meta": meta, "allocation": alloc_rows,
            "proposals": [p | {"strategy_name": names.get(p["strategy"], p["strategy"])} for p in props.get("items", [])], "proposals_at": props.get("at")}


# --- model retraining pipelines ------------------------------------------------------------------------------------------


@router.get("/pipelines")
async def pipelines_view(request: Request) -> dict:
    """Each model's retraining pipeline: what it does, its champion in use, its last runs (data, scores, decision), live
    drift, and the trader's model calls scored at their own horizon over the last sessions (live_track)."""
    m = _mgr(request)
    out = await m.pipelines.status()
    track = await m.pipelines.track()
    out["live_track"] = [{"model": k[0], "timeframe": k[1], "how": k[2], **v} for k, v in sorted(track.items())]
    return out


class PipelineUseIn(BaseModel):
    use: bool = Field(description="false = the trader stops using this pipeline's champion (it goes back to fitting on each call)")


@router.put("/pipelines/{key}")
async def pipeline_use(key: str, body: PipelineUseIn, request: Request) -> dict:
    m = _mgr(request)
    try:
        out = await m.pipelines.set_use(key, body.use)
    except PipelineError as exc:
        _fail(exc)
    await m.gov.audit("pipeline_use", key, f"the trader {'uses' if body.use else 'no longer uses'} the {key} pipeline's model")
    return out


@router.post("/pipelines/{key}/run", status_code=202)
async def pipeline_run(key: str, request: Request) -> dict:
    """Runs one pipeline now, in the background (GET /pipelines shows it running, then its result)."""
    m = _mgr(request)
    try:
        m.pipelines.start(key, "manual")
    except PipelineError as exc:
        _fail(exc)
    await m.gov.audit("pipeline_run", key, "run by hand")
    return {"started": key}


@router.get("/pipelines/candidates")
async def pipeline_candidates(request: Request) -> dict:
    """Every model that passed its checks and waits for the owner's approval (MODEL_AUTO_PROMOTE off): per pipeline
    and slot, the candidate, its metrics, when and why, and the champion it would replace. Nothing here is in use."""
    m = _mgr(request)
    return {"auto_promote": config.MODEL_AUTO_PROMOTE, "candidates": await m.pipelines.candidates()}


async def _decide_candidate(request: Request, key: str, slot: str, body: DecisionIn, approve: bool) -> dict:
    m = _mgr(request)
    try:
        out = await m.pipelines.decide(key, slot, approve, by=body.by, note=body.note)
    except PipelineError as exc:
        _fail(exc)
    what = "approved: it is the champion in use from now" if approve else "rejected: the champion in use stays"
    await m.gov.audit("model_approved" if approve else "model_rejected", key, f"the {key} candidate for {slot} {what}",
                      {"slot": slot, "candidate": out.get("candidate"), "replaced": out.get("replaced"), "note": body.note}, actor=body.by or "owner")
    return out


@router.post("/pipelines/{key}/candidates/{slot}/approve")
async def pipeline_candidate_approve(key: str, slot: str, body: DecisionIn, request: Request) -> dict:
    """The owner approves a pending model: it becomes the slot's champion and the traders use it at once. The only way
    a new model is put to use while MODEL_AUTO_PROMOTE is off (trade_outcome uses the slot "all")."""
    return await _decide_candidate(request, key, slot, body, True)


@router.post("/pipelines/{key}/candidates/{slot}/reject")
async def pipeline_candidate_reject(key: str, slot: str, body: DecisionIn, request: Request) -> dict:
    """The owner rejects a pending model: it is dropped and the champion in use (if any) stays."""
    return await _decide_candidate(request, key, slot, body, False)


class SentimentLabelIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    label: Literal["positive", "neutral", "negative"]


class SentimentLabelsIn(BaseModel):
    labels: List[SentimentLabelIn] = Field(min_length=1, max_length=200)


@router.get("/pipelines/finbert/labels")
async def finbert_labels(request: Request, limit: int = 50) -> dict:
    lab = await _mgr(request).pipelines.labels()
    n = max(1, min(limit, 500))
    return {"human": len(lab["human"]), "market": len(lab["market"]), "pending": len(lab["pending"]),
            "latest_human": list(reversed(lab["human"]))[:n], "latest_market": list(reversed(lab["market"]))[:n]}


@router.post("/pipelines/finbert/labels")
async def finbert_add_labels(body: SentimentLabelsIn, request: Request) -> dict:
    """Headlines labelled by a person (positive / neutral / negative): FinBERT is checked against them on its next run."""
    try:
        return await _mgr(request).pipelines.add_labels([x.model_dump() for x in body.labels])
    except PipelineError as exc:
        _fail(exc)


class ProposalIn(BaseModel):
    strategy: str
    change: Dict[str, Any]
    apply: bool = Field(default=True, description="Apply when the backtest says it helps; false = only test")
    symbols: List[str] = Field(default_factory=list, max_length=30)


@router.post("/learning/proposals/test")
async def test_proposal(body: ProposalIn, request: Request) -> dict:
    rows = await store.load_strategies([body.strategy])
    row = rows.get(body.strategy)
    if row is None:
        raise HTTPException(404, "That strategy does not exist (deleted?).")
    if body.change.get("status") == "paused":
        if not body.apply:
            return {"applied": False, "why": "pausing needs no test: send apply true to pause it"}
        async with db.sessions()() as s:
            r = await s.get(db.TradingStrategy, body.strategy)
            r.status, r.status_note = "paused", "paused from a learning proposal"
            await s.commit()
        return {"applied": True, "why": "paused"}
    try:
        res = await lab.test_change(_market(request), row.definition, body.change, body.symbols or None, plan=_plan(request))
    except (lab.LabError, strategies.StrategyError) as exc:
        _fail(exc)
    new_bt = res.pop("_new")
    res["applied"] = False
    why_not = lab.standard_test(strategies.parse(row.definition), body.symbols or None, None)
    if body.apply and res["better"] and why_not:
        res["not_applied_why"] = f"Not applied: {why_not}. Test it on the standard stocks to apply it."
    if body.apply and res["better"] and not why_not and (locked := discovery.locked(body.strategy)):
        res["not_applied_why"] = f"Not applied: {locked}"
    elif body.apply and res["better"] and not why_not:
        async with db.sessions()() as s:
            r = await s.get(db.TradingStrategy, body.strategy)
            r.definition = res["definition"]
            await store.add_version(s, r, "learning: " + ", ".join(f"{k} {v}" for k, v in body.change.items()))
            await s.commit()
        await lab.save_backtest(body.strategy, strategies.parse(res["definition"]), new_bt)
        res["applied"] = True
    return res


# --- orders and hand-made changes ---------------------------------------------------------------------------------------------


def order_out(o: db.TradingOrder) -> dict:
    return {"id": o.id, "trade_id": o.trade_id, "purpose": o.purpose, "broker": o.broker, "broker_order_id": o.broker_order_id, "symbol": o.symbol,
            "side": o.side, "order_type": o.order_type, "qty": o.qty, "filled_qty": o.filled_qty, "limit_price": o.limit_price, "trigger_price": o.trigger_price,
            "avg_price": o.avg_price, "status": o.status, "reason": o.reason, "created_at": _iso(o.created_at), "updated_at": _iso(o.updated_at)}


@router.get("/agents/{agent_id}/orders")
async def orders(agent_id: str, mode: str = "live", status: Optional[str] = None, limit: int = 200) -> dict:
    async with db.sessions()() as s:
        q = select(db.TradingOrder).where(db.TradingOrder.agent_id == agent_id, db.TradingOrder.mode == mode)
        if status:
            q = q.where(db.TradingOrder.status == status)
        rows = (await s.execute(q.order_by(desc(db.TradingOrder.created_at)).limit(max(1, min(limit, 2000))))).scalars().all()
    return {"orders": [order_out(o) for o in rows]}


class ExitIn(BaseModel):
    fraction: float = Field(default=1.0, gt=0, le=1, description="1 = the whole position; 0.5 = half (whole lots)")
    closed_in_upstox_at: Optional[float] = Field(default=None, gt=0, description="a real position already closed in Upstox by hand: marked closed "
                                                 "here at this price (no order is sent)")


class ModifyIn(BaseModel):
    stop: Optional[float] = Field(default=None, gt=0)
    target: Optional[float] = Field(default=None, gt=0)


class OrderModifyIn(BaseModel):
    limit: float = Field(gt=0)


@router.post("/agents/{agent_id}/trades/{trade_id}/exit")
async def exit_trade(agent_id: str, trade_id: str, body: ExitIn, request: Request) -> dict:
    try:
        return await _mgr(request).manual_exit(agent_id, trade_id, body.fraction, body.closed_in_upstox_at)
    except TradingError as exc:
        _fail(exc)


@router.post("/agents/{agent_id}/trades/{trade_id}/modify")
async def modify_trade(agent_id: str, trade_id: str, body: ModifyIn, request: Request) -> dict:
    if body.stop is None and body.target is None:
        raise HTTPException(422, "Give a new stop, a new target or both.")
    try:
        return await _mgr(request).modify_position(agent_id, trade_id, body.stop, body.target)
    except TradingError as exc:
        _fail(exc)


@router.post("/agents/{agent_id}/orders/{order_id}/cancel")
async def cancel_order(agent_id: str, order_id: str, request: Request) -> dict:
    try:
        return await _mgr(request).cancel_order(agent_id, order_id)
    except TradingError as exc:
        _fail(exc)


@router.post("/agents/{agent_id}/orders/{order_id}/modify")
async def modify_order(agent_id: str, order_id: str, body: OrderModifyIn, request: Request) -> dict:
    try:
        return await _mgr(request).modify_order(agent_id, order_id, body.limit)
    except TradingError as exc:
        _fail(exc)


@router.delete("/agents/{agent_id}/swing/orders/{symbol}")
async def cancel_swing_order(agent_id: str, symbol: str, request: Request) -> dict:
    m = _mgr(request)
    tr = m.live.get(agent_id)
    if tr is None:
        raise HTTPException(409, "That trader is not running.")
    if not tr.swing.cancel_order(symbol):
        raise HTTPException(404, f"No swing order waits for {symbol}.")
    await m.gov.audit("cancel_order", agent_id, f"swing order for {symbol} cancelled by hand")
    return {"cancelled": True}


# --- safety and governance ----------------------------------------------------------------------------------------------------


class GovernanceIn(BaseModel):
    limits: Optional[Limits] = None
    breakers: Optional[Breakers] = None


class KillAllIn(BaseModel):
    reason: str = Field(default="", max_length=300)


class LiveIn(BaseModel):
    phrase: str = Field(max_length=100, description="Type the exact phrase shown on the Safety page")
    max_order_value: float = Field(default=50_000, ge=1_000, le=10_000_000)
    note: str = Field(default="", max_length=500)


async def _governance(m: TradingManager) -> dict:
    await m.ready()
    out = m.gov.snapshot()
    books = m.books()
    out["portfolio_room"] = m.gov.portfolio_room(books)
    async with db.sessions()() as s:
        agents = (await s.execute(select(db.TradingAgent))).scalars().all()
    out["traders"] = []
    for a in agents:
        broker = ((a.settings or {}).get("execution") or {}).get("broker", "paper")
        out["traders"].append({"agent_id": a.id, "name": a.name, "status": a.status, "broker": broker, **m.gov.live_status(a.id, broker)})
    return out


@router.get("/governance")
async def governance(request: Request) -> dict:
    return await _governance(_mgr(request))


@router.put("/governance")
async def update_governance(body: GovernanceIn, request: Request) -> dict:
    m = _mgr(request)
    await m.ready()
    await m.gov.update(body.limits, body.breakers)
    return await _governance(m)


@router.post("/governance/kill-all")
async def kill_all(body: KillAllIn, request: Request) -> dict:
    return await _mgr(request).kill_all(body.reason.strip())


@router.post("/governance/release-all")
async def release_all(request: Request) -> dict:
    return await _mgr(request).release_all()


@router.delete("/governance/breakers/{name}")
async def clear_breaker(name: str, request: Request) -> dict:
    m = _mgr(request)
    await m.ready()
    if name not in m.gov.s.active:
        raise HTTPException(404, "That breaker is not active.")
    await m.gov.clear(name)
    return await _governance(m)


@router.post("/agents/{agent_id}/live")
async def grant_live(agent_id: str, body: LiveIn, request: Request) -> dict:
    m = _mgr(request)
    await m.ready()
    try:
        await m._agent(agent_id)
        await m.gov.grant_live(agent_id, body.phrase, body.max_order_value, body.note)
    except (TradingError, ValueError) as exc:
        _fail(exc)
    return await _governance(m)


@router.delete("/agents/{agent_id}/live")
async def revoke_live(agent_id: str, request: Request) -> dict:
    m = _mgr(request)
    await m.ready()
    await m.gov.revoke_live(agent_id)
    return await _governance(m)


@router.get("/audit")
async def audit(target: Optional[str] = None, limit: int = 200) -> dict:
    return {"entries": await Governance.audit_log(max(1, min(limit, 1000)), target)}


# --- the portfolio and the engines -------------------------------------------------------------------------------------------


@router.get("/portfolio")
async def portfolio(request: Request) -> dict:
    return await portfolio_mod.overview(_mgr(request))


@router.get("/engines")
async def engines(request: Request) -> dict:
    return await engines_mod.status(_mgr(request))


# Last: its path would otherwise catch POST /agents/{id}/replays.
@router.post("/agents/{agent_id}/{action}")
async def control(agent_id: str, action: Literal["start", "pause", "resume", "stop", "kill"], request: Request) -> dict:
    m = _mgr(request)
    try:
        return await getattr(m, action)(agent_id)
    except TradingError as exc:
        _fail(exc)
