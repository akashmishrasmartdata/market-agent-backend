"""
The market intelligence layer (app/intelligence): the engines and how a strategy can use each, the predefined strategy
library, an instrument's snapshot (every engine on Upstox's 1-minute bars, with each engine's status and data quality),
the option chain read into the snapshot's options part, a strategy's intelligence modes, and the research studies
(feature contribution, pattern performance). Every route needs X-API-Key.

Nothing here places a trade or switches a strategy on. Changing a strategy's modes makes a new version of it (not
validated until it passes the research and is approved); the frozen ATPS versions are never changed here: their modes
go to a separate research copy.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .. import db
from ..intelligence import candles, library, options_intelligence as opt_intel, options_recorder, registry, snapshot, warmup
from ..intelligence.research import StudyError
from ..intraday import finished, in_session
from ..market.data import MarketDataError, resolve
from ..market.options import OptionsError
from ..security import require_api_key
from ..trading import atps, discovery, store
from ..trading import strategy as strategies
from ..trading.indicators import Frame
from ..trading.swing import daily_bars
from ..trading.views import IST, days_for

router = APIRouter(prefix="/v1/intelligence", dependencies=[Depends(require_api_key)], tags=["intelligence"])

INDEX_NAMES = {"NIFTY": "^NSEI", "NIFTY50": "^NSEI", "^NSEI": "^NSEI", "BANKNIFTY": "^NSEBANK", "^NSEBANK": "^NSEBANK", "FINNIFTY": "^CNXFIN",
               "^CNXFIN": "^CNXFIN", "SENSEX": "^BSESN", "^BSESN": "^BSESN"}
UNDERLYING_OF = {"^NSEI": "NIFTY", "^NSEBANK": "BANKNIFTY", "^CNXFIN": "FINNIFTY", "^BSESN": "SENSEX"}
SNAPSHOT_DAYS = days_for(1, warmup.MIN_SESSIONS["1m"] * warmup.bars_per_session("1m"))  # calendar days of 1-minute bars: 10 sessions
CHART_TFS = ("3m", "5m", "10m", "15m", "30m", "1h")  # loaded on their own, each with its own history (warmup.MIN_SESSIONS)
DAILY_SESSIONS = 500  # daily bars kept for the snapshot's daily chart (at least warmup.MIN_SESSIONS["1d"] when there are)
IV_KEY = "intel:iv:"  # + underlying: {date: ATM IV}, recorded once a day from the chains read here
_OPTIONS: Dict[str, tuple] = {}  # underlying -> (chain as_of, options part): cached by the chain's own time, not with the bars
FROZEN = set(atps.IDS)


def _mgr(request: Request):
    return request.app.state.trading


def _fail(exc: Exception, status: int = 400):
    msg = str(exc)
    raise HTTPException(getattr(exc, "status", status), f"{msg[:1].upper()}{msg[1:]}" + ("" if msg.endswith(".") else ".")) from exc


@router.get("/catalog")
async def catalog() -> dict:
    """The engines (what each reads, its data quality, the modes it allows, what MANDATORY means for it), the modes,
    the research preset and what cannot be computed from the data there is."""
    return registry.catalog()


@router.get("/library")
async def library_view() -> dict:
    """The predefined strategies by concept, with each one's state (switched on, verdict, modes): all start switched off
    and research only."""
    await store.ensure_builtins()
    rows = await store.load_strategies([e["strategy_id"] for e in library.entries()])
    out = []
    for e in library.entries():
        r = rows.get(e["strategy_id"])
        sd = None
        if r is not None:
            try:
                sd = strategies.parse(r.definition)
            except strategies.StrategyError:
                sd = None
        out.append({**e, "name": r.name if r else None, "trading": store.is_on(r) if r else False, "validated": store.is_validated(r) if r else False,
                    "verdict": ((r.backtest or {}).get("verdict") if r else None) or "not tested", "timeframe": sd.timeframe if sd else None,
                    "modes": dict(sd.intelligence) if sd else {}, "frozen": e["strategy_id"] in FROZEN})
    concepts: Dict[str, List[dict]] = {}
    for x in out:
        concepts.setdefault(x["concept"], []).append(x)
    return {"concepts": [{"concept": k, "strategies": v} for k, v in concepts.items()], "count": len(out),
            "note": "Every library strategy starts switched off with every engine research only. None may paper-trade on its own: only an "
                    "approved version of the master strategy (ATPS) does. Switched on (Strategies page), a library strategy is watched in "
                    "shadow only: its signals are checked and their would-be outcomes recorded, nothing is traded."}


# --- the snapshot ----------------------------------------------------------------------------------------------------------


async def _bars(market, symbol: str) -> tuple:
    """1-minute bars for the snapshot (finished, in session) and where their volume comes from: an index has none, so
    its front-month futures' volume is put on the index's bars (minute by minute; a minute the futures did not trade
    has none)."""
    spot = INDEX_NAMES.get(symbol.upper())
    if spot is None:
        sym = (await resolve(market, symbol))["symbol"]
        inst, b = await market.intraday_bars(sym, "1m", SNAPSHOT_DAYS)
        return sym, in_session(finished(b, "1m"), inst.exchange), None
    inst, b = await market.intraday_bars(spot, "1m", SNAPSHOT_DAYS)
    b = in_session(finished(b, "1m"), inst.exchange)
    vol_from = None
    fut = await _future(market, spot, symbol)
    if fut:
        try:
            b = _with_volume(b, in_session(finished(await market.key_bars(fut["key"], "1m", SNAPSHOT_DAYS, name=fut["contract"]), "1m"), inst.exchange))
            vol_from = fut["contract"]
        except MarketDataError:
            vol_from = None
    if vol_from is None:
        b = [[*x[:5], 0.0] for x in b]  # an index's own volume is not traded volume: none, so the volume engines say unavailable
    return spot, b, vol_from


async def _future(market, spot: str, symbol: str) -> Optional[dict]:
    return await market.index_future(UNDERLYING_OF.get(spot, symbol.upper())) if hasattr(market, "index_future") else None


def _with_volume(b: List[list], fb: List[list]) -> List[list]:
    vol = {int(x[0]): float(x[5] or 0) for x in fb}
    return [[*x[:5], vol.get(int(x[0]), 0.0)] for x in b]


async def _charts(market, sym: str, vol_from: Optional[str], now: float) -> tuple:
    """Each longer timeframe's own finished bars, with the history its minimum sessions need (warmup.MIN_SESSIONS: 15
    sessions of 3-minute bars ... 90 of hourly, up to 500 daily), loaded on their own instead of built from the 1-minute
    bars, cleaned (candles.clean: duplicates, future and off-grid bars dropped, nothing filled) and checked. A timeframe
    that cannot be loaded is built from the 1-minute bars instead, and says so (its check's status)."""
    charts: Dict[str, Frame] = {}
    checks: Dict[str, dict] = {}
    if not hasattr(market, "key_bars") or not hasattr(market, "_resolve"):
        return charts, checks
    inst = await market._resolve(sym)
    if inst is None:
        return charts, checks
    fut = await _future(market, sym, sym) if vol_from else None
    for tf in CHART_TFS:
        m = snapshot.TFS[tf]
        days = days_for(m, warmup.MIN_SESSIONS[tf] * warmup.bars_per_session(tf))
        try:
            b = in_session(finished(await market.key_bars(inst.key, tf, days, name=sym), tf, now), inst.exchange)
            if fut:
                b = _with_volume(b, await market.key_bars(fut["key"], tf, days, name=fut["contract"]))
            elif sym in UNDERLYING_OF:
                b = [[*x[:5], 0.0] for x in b]
        except MarketDataError as exc:
            checks[tf] = {"status": "UNAVAILABLE", "why": f"its own bars could not be loaded ({exc}); built from the 1-minute bars"}
            continue
        arr, rep = candles.clean(b, m, now)
        if len(arr):
            charts[tf] = Frame(arr, m, sym)
        checks[tf] = rep
    try:
        c = await market.candles(sym)
        b = daily_bars(c)[-DAILY_SESSIONS:]
        if sym in UNDERLYING_OF:
            b = [[*x[:5], 0.0] for x in b]
        arr, rep = candles.clean(b, candles.DAY_MINUTES, now)
        if len(arr):
            charts["1d"] = Frame(arr, snapshot.TFS["1d"], sym)
        checks["1d"] = rep
    except (MarketDataError, AttributeError, TypeError) as exc:
        checks["1d"] = {"status": "UNAVAILABLE", "why": f"daily bars could not be loaded ({exc}); built from the 1-minute bars"}
    return charts, checks


async def _options_part(request: Request, underlying: str) -> Optional[dict]:
    """The chain read into the options part (PCR, OI build-up, max pain, IV and its percentile, writing, skew): cached
    by the chain's own time; today's ATM IV recorded for the percentile."""
    o = request.app.state.runtime.s.options
    if o is None:
        return None
    chain = await o.chain(underlying)
    as_of = chain.get("as_of")
    hit = _OPTIONS.get(underlying)
    if hit and hit[0] == as_of:
        return hit[1]
    cache = store.Cache()
    hist = await cache.get(IV_KEY + underlying) or {}
    iv = (chain.get("summary") or {}).get("atm_iv")
    today = datetime.now(IST).date().isoformat()
    if iv:
        hist = {**{k: v for k, v in hist.items() if k >= (datetime.now(IST).date().replace(year=datetime.now(IST).year - 1)).isoformat()}, today: iv}
        await cache.put(IV_KEY + underlying, hist)
    part = opt_intel.analyse(chain, None, {k: v for k, v in hist.items() if k != today})
    fb = {"buildup": None, "why": "the futures' quote could not be read"}
    vix = None
    market = request.app.state.runtime.s.market
    try:
        if hasattr(market, "index_future") and hasattr(market, "full_quotes"):
            fut = await market.index_future(underlying)
            keys = ([fut["key"]] if fut else []) + [options_recorder.VIX_KEY]
            q = await market.full_quotes(keys)
            fq = q.get(fut["key"]) if fut else None  # full_quotes is keyed by instrument key
            if fq:
                fb = await options_recorder.futures_buildup(cache, underlying, today, options_recorder._f(fq.get("last_price")), options_recorder._f(fq.get("oi")))
            vix = options_recorder._f((q.get(options_recorder.VIX_KEY) or {}).get("last_price"))
    except (MarketDataError, KeyError, TypeError) as exc:
        fb = {"buildup": None, "why": f"the futures' quote could not be read ({exc})"}
    part.update({"underlying": underlying, "expiry": chain.get("expiry"), "lot_size": chain.get("lot_size"), "as_of": as_of,
                 "iv_days_recorded": len(hist), "futures_buildup": fb.get("buildup"), "futures_buildup_why": fb.get("why"),
                 "futures_buildup_detail": fb, "india_vix": vix})
    _OPTIONS[underlying] = (as_of, part)
    return part


@router.get("/snapshot")
async def get_snapshot(symbol: str, request: Request, timeframe: Literal["1m", "3m", "5m", "10m", "15m", "30m", "1h"] = "5m",
                       options: bool = True) -> dict:
    """Every engine's view of one stock or index from Upstox's 1-minute bars (last finished bar of each timeframe)."""
    market = request.app.state.runtime.s.market
    if not hasattr(market, "key_bars"):
        raise HTTPException(400, "The snapshot reads Upstox's 1-minute bars: set UPSTOX_ACCESS_TOKEN in Backend/.env and restart the backend.")
    try:
        sym, b, vol_from = await _bars(market, symbol)
    except MarketDataError as exc:
        raise HTTPException(400, f"No bars for {symbol}: {exc}") from exc
    if len(b) < 30:
        raise HTTPException(400, f"Only {len(b)} finished 1-minute bars for {symbol}: too few for a snapshot.")
    now = time.time()
    base, rep = candles.clean(b, 1, now)
    try:
        charts, checks = await _charts(market, sym, vol_from, now)
    except MarketDataError:
        charts, checks = {}, {}
    checks["1m"] = rep
    t0 = time.perf_counter()
    snap = snapshot.build(Frame(base, 1, sym), sym, tf=timeframe, volume_from=vol_from, now=now, charts=charts, checks=checks)
    snap["compute_ms"] = round(1000 * (time.perf_counter() - t0), 1)
    opt = None
    if options and sym in UNDERLYING_OF:
        try:
            opt = await _options_part(request, UNDERLYING_OF[sym])
        except (OptionsError, MarketDataError) as exc:
            opt = {"available": False, "why": str(exc)}
    return snapshot.with_options(snap, opt)


@router.get("/performance")
async def performance(request: Request) -> dict:
    """The engines' speed and load: the worker pool (queue, busy, refused, timeouts, wait / run / answer p50-p99 by
    kind, process memory and CPU), the incremental walks kept, and each running trader's scan speed (index pass,
    monitoring during scans, rules, engines)."""
    from ..intelligence import incremental, workers

    mgr = getattr(request.app.state, "trading", None)
    traders = {}
    for aid, tr in (getattr(mgr, "live", None) or {}).items():
        try:
            traders[aid] = tr.speed()
        except Exception as exc:  # noqa: BLE001 - one trader's figures do not hide the others
            traders[aid] = {"error": str(exc)[:200]}
    return {"pool": workers.POOL.status(), "incremental": incremental.status(), "traders": traders,
            "targets_ms": {"index_eval": 500, "stock_eval": 200, "full_scan_502": 5000, "position_monitoring": 250, "cached_retrieval": 5}}


@router.get("/options/recorder")
async def options_recorder_status(request: Request) -> dict:
    """What the option chain recorder has kept (days of snapshots, daily IV, futures OI, VIX) and whether it runs."""
    rec = getattr(request.app.state, "options_recorder", None)
    out = await options_recorder.status(store.Cache())
    out["running"] = rec is not None
    out["last"] = rec.last if rec is not None else None
    return out


@router.get("/options")
async def get_options(request: Request, underlying: str = "NIFTY") -> dict:
    try:
        part = await _options_part(request, underlying.upper())
    except OptionsError as exc:
        raise HTTPException(400, f"No option chain: {exc}") from exc
    except MarketDataError as exc:
        raise HTTPException(503, f"The option chain could not be read: {exc}") from exc
    if part is None:
        raise HTTPException(400, "Option chains come from Upstox: set UPSTOX_ACCESS_TOKEN in Backend/.env and restart the backend.")
    return part


# --- a strategy's modes ----------------------------------------------------------------------------------------------------


class ModesIn(BaseModel):
    intelligence: Dict[str, str] = Field(default_factory=dict, description="engine -> context | confirmation | mandatory | research_only")
    intelligence_tf: Optional[Literal["1m", "3m", "5m", "10m", "15m", "30m", "1h", "1d"]] = None
    why: str = Field(default="", max_length=300)
    research_copy: bool = Field(default=False, description="Save as a new strategy (switched off) instead of a new version of this one")


@router.put("/strategies/{sid}/modes")
async def set_modes(sid: str, body: ModesIn, request: Request) -> dict:
    """How a strategy uses each engine. A change is a new version (it then is not validated until it passes the research
    and is approved); ATPS's frozen versions are not changed: research_copy makes a separate research strategy."""
    m = _mgr(request)
    if sid in FROZEN and not body.research_copy:
        raise HTTPException(409, f"{atps.NAME} is frozen: its versions are kept as they are. Save the modes as a research copy instead "
                                 "(a separate strategy, switched off).")
    if not body.research_copy:
        if why := discovery.locked(sid):
            raise HTTPException(409, why)
        if why := await m.paper_run_using(sid):
            raise HTTPException(409, why)
    try:
        modes = registry.check_modes(body.intelligence)
    except registry.IntelError as exc:
        _fail(exc)
    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, sid)
        if row is None:
            raise HTTPException(404, "That strategy does not exist (deleted?).")
        d = dict(row.definition or {})
        d["intelligence"], d["intelligence_tf"] = modes, body.intelligence_tf
        try:
            sd = strategies.parse(d)
        except strategies.StrategyError as exc:
            _fail(exc)
        new = sd.model_dump(mode="json")
        text = registry.modes_text(modes, sd.intelligence_tf) or "every engine research only"
        if body.research_copy:
            suffix = " (research copy)"
            name = sd.name[: 120 - len(suffix)].rstrip() + suffix  # names are at most 120 characters; the modes go in the version note
            new["name"] = name
            try:
                new = strategies.parse(new).model_dump(mode="json")  # the copy as saved must read back
            except strategies.StrategyError as exc:
                _fail(exc)
            copy = db.TradingStrategy(id=db.new_id(), name=name, source="user", definition=new)
            s.add(copy)
            await store.add_version(s, copy, f"research copy of {row.name} (version {row.version}): {body.why or text}")
            await s.commit()
            out_row, action, target = copy, "strategy_research_copy", copy.id
        else:
            try:
                same = new == strategies.parse(row.definition).model_dump(mode="json")
            except strategies.StrategyError:
                same = False
            if not same:
                row.definition, row.name, row.backtest = new, sd.name, None  # new rules: a new backtest, a new validation
                await store.add_version(s, row, f"intelligence modes: {body.why or text}")
            await s.commit()
            out_row, action, target = row, "strategy_intelligence", sid
    for tr in m.live.values():
        tr._strats_at = 0.0  # the traders read their strategies again on the next scan
    await m.gov.audit(action, target, f"{out_row.name}: {text}" + (f" (from {sid})" if body.research_copy else ""),
                      data={"modes": modes, "intelligence_tf": body.intelligence_tf, "from": sid})
    return store.strategy_out(out_row)


# --- studies -----------------------------------------------------------------------------------------------------------------


class ContributionIn(BaseModel):
    symbols: List[str] = Field(default_factory=list, max_length=30)
    days: Optional[int] = Field(default=None, ge=10, le=400)
    exact: bool = Field(default=True, description="Also re-run the backtest with each engine mandatory (the exact ablation)")


class PatternsIn(BaseModel):
    symbols: List[str] = Field(default_factory=list, max_length=60)
    days: Optional[int] = Field(default=None, ge=10, le=400)
    timeframe: Literal["1m", "3m", "5m", "10m", "15m", "30m"] = "5m"
    target_atr: float = Field(default=2.0, ge=0.5, le=6)
    horizon: int = Field(default=12, ge=2, le=100)


@router.get("/studies")
async def studies(request: Request) -> dict:
    return await _mgr(request).intel_studies.view()


@router.get("/studies/contribution/{sid}")
async def contribution_result(sid: str) -> dict:
    res = await store.Cache().get("intel:contribution:" + sid)
    if res is None:
        raise HTTPException(404, "No contribution study of this strategy yet: start one.")
    return res


@router.post("/studies/contribution/{sid}", status_code=202)
async def contribution_start(sid: str, body: ContributionIn, request: Request) -> dict:
    rows = await store.load_strategies([sid])
    if sid not in rows:
        raise HTTPException(404, "That strategy does not exist (deleted?).")
    try:
        sd = strategies.parse(rows[sid].definition)
    except strategies.StrategyError as exc:
        _fail(exc)
    m = _mgr(request)
    tr = next(iter(getattr(m, "live", {}).values()), None)
    from ..trading import lab
    try:
        return await m.intel_studies.start_contribution(sid, sd, body.symbols or None, body.days, lab.plan_of(tr.cfg) if tr is not None else None, body.exact)
    except StudyError as exc:
        _fail(exc)


@router.post("/studies/patterns", status_code=202)
async def patterns_start(body: PatternsIn, request: Request) -> dict:
    try:
        return await _mgr(request).intel_studies.start_patterns(body.symbols or None, body.days, body.timeframe, body.target_atr, body.horizon)
    except StudyError as exc:
        _fail(exc)
