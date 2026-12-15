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

from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import case, delete, desc, func, select

from .. import db
from ..llm import LlmError
from ..llm.pricing import cost_usd
from ..security import require_api_key
from ..trading import allocation, engines as engines_mod, history, lab, learning, portfolio as portfolio_mod, store
from ..trading import strategy as strategies
from ..trading.engine import TraderConfig
from ..trading.governance import Breakers, Governance, Limits
from ..trading.indicators import catalog
from ..trading.manager import ReplayParams, TradingError, TradingManager

router = APIRouter(prefix="/v1/trading", dependencies=[Depends(require_api_key)], tags=["trading"])


def _mgr(request: Request) -> TradingManager:
    return request.app.state.trading


def _market(request: Request):
    return request.app.state.runtime.s.market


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


def agent_out(a: db.TradingAgent, snap: Optional[dict] = None) -> dict:
    st = a.state or {}
    try:
        settings = TraderConfig.model_validate(a.settings or {}).model_dump()  # every field, new ones with their defaults
    except Exception:  # noqa: BLE001 - settings saved by an older build that no longer validate are shown as stored
        settings = a.settings
    return {"id": a.id, "name": a.name, "status": a.status, "settings": settings, "created_at": _iso(a.created_at), "updated_at": _iso(a.updated_at),
            "running": snap is not None, "live": snap, "state": {k: st.get(k) for k in ("day", "suspended", "outlook", "llm", "killed", "day_start_equity", "peak_equity")}}


@router.get("/agents")
async def agents(request: Request) -> dict:
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.TradingAgent).order_by(db.TradingAgent.created_at))).scalars().all()
        stats = dict((await s.execute(select(db.TradingTrade.agent_id, func.count()).where(db.TradingTrade.mode == "live").group_by(db.TradingTrade.agent_id))).all())
    out = []
    for a in rows:
        snap = _mgr(request).snapshot(a.id)
        d = agent_out(a, None)
        d["running"] = snap is not None
        d["summary"] = None if snap is None else {k: snap.get(k) for k in ("equity", "day_pnl", "realized")} | {"open": len(snap["positions"])}
        d["trades"] = stats.get(a.id, 0)
        out.append(d)
    return {"agents": out, "live_ready": _mgr(request).live_problem() is None, "live_problem": _mgr(request).live_problem()}


@router.post("/agents", status_code=201)
async def create_agent(body: AgentIn) -> dict:
    await store.ensure_builtins()
    async with db.sessions()() as s:
        a = db.TradingAgent(name=body.name.strip(), settings=body.settings.model_dump(mode="json"), state={})
        s.add(a)
        await s.commit()
    return agent_out(a)


@router.get("/agents/{agent_id}")
async def agent(agent_id: str, request: Request) -> dict:
    async with db.sessions()() as s:
        a = await s.get(db.TradingAgent, agent_id)
        if a is None:
            raise HTTPException(404, "That trading agent does not exist (deleted?).")
        day_rows = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == agent_id, db.TradingDay.mode == "live").order_by(desc(db.TradingDay.day)).limit(1))).scalars().all()
        tot = (await s.execute(select(func.count(), func.coalesce(func.sum(db.TradingTrade.net), 0.0), func.sum(case((db.TradingTrade.net > 0, 1), else_=0)))
                               .where(db.TradingTrade.agent_id == agent_id, db.TradingTrade.mode == "live", db.TradingTrade.status == "closed"))).one()
    out = agent_out(a, _mgr(request).snapshot(agent_id))
    out["totals"] = {"trades": tot[0], "net": round(float(tot[1] or 0), 2), "wins": int(tot[2] or 0)}
    out["last_day"] = day_out(day_rows[0]) if day_rows else None
    out["live_problem"] = _mgr(request).live_problem()
    return out


@router.put("/agents/{agent_id}")
async def update_agent(agent_id: str, body: AgentUpdate, request: Request) -> dict:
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


@router.get("/strategies")
async def list_strategies() -> dict:
    rows = await store.load_strategies()
    live = await _live_stats()
    order = list(strategies.BUILTINS)
    items = sorted(rows.values(), key=lambda r: (r.source == "builtin", order.index(r.id) if r.id in order else 0, r.created_at or datetime.min))
    return {"strategies": [store.strategy_out(r, live.get(r.id)) for r in items]}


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
    return store.strategy_out(row)


@router.get("/strategies/{sid}")
async def get_strategy(sid: str) -> dict:
    rows = await store.load_strategies([sid])
    if sid not in rows:
        raise HTTPException(404, "That strategy does not exist (deleted?).")
    return store.strategy_out(rows[sid], (await _live_stats()).get(sid))


@router.put("/strategies/{sid}")
async def update_strategy(sid: str, body: StrategyIn) -> dict:
    sd = _parse(body.definition)
    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, sid)
        if row is None:
            raise HTTPException(404, "That strategy does not exist (deleted?).")
        new = sd.model_dump(mode="json")
        if new != row.definition:
            row.definition, row.name, row.backtest = new, sd.name, None  # changed rules need a new backtest
            await store.add_version(s, row, body.why or "edited")
        await s.commit()
    return store.strategy_out(row)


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
    return store.strategy_out(row)


@router.delete("/strategies/{sid}", status_code=204)
async def delete_strategy(sid: str) -> Response:
    if sid in strategies.BUILTINS:
        raise HTTPException(400, "A built-in strategy cannot be deleted; pause it instead.")
    async with db.sessions()() as s:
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
    try:
        res = await lab.backtest(_market(request), sd, body.symbols or None, body.days)
    except lab.LabError as exc:
        _fail(exc)
    if saved is not None and body.definition is None:
        await lab.save_backtest(sid, sd, res)
    res.pop("_trades", None)
    return res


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
            row.status = "paused" if action == "pause" else "active"
            row.status_note = "paused by you" if action == "pause" else ""
        await s.commit()
    return store.strategy_out(row)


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
        async with db.sessions()() as s:
            r = await s.get(db.TradingStrategy, body.strategy)
            r.status, r.status_note = "paused", "paused from a learning proposal"
            await s.commit()
        return {"applied": True, "why": "paused"}
    try:
        res = await lab.test_change(_market(request), row.definition, body.change, body.symbols or None)
    except (lab.LabError, strategies.StrategyError) as exc:
        _fail(exc)
    new_bt = res.pop("_new")
    res["applied"] = False
    if body.apply and res["better"]:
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


class ModifyIn(BaseModel):
    stop: Optional[float] = Field(default=None, gt=0)
    target: Optional[float] = Field(default=None, gt=0)


class OrderModifyIn(BaseModel):
    limit: float = Field(gt=0)


@router.post("/agents/{agent_id}/trades/{trade_id}/exit")
async def exit_trade(agent_id: str, trade_id: str, body: ExitIn, request: Request) -> dict:
    try:
        return await _mgr(request).manual_exit(agent_id, trade_id, body.fraction)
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
