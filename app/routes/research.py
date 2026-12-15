"""
Option chains (Upstox) and intraday research: the intraday forecast with its validation, and starting an intraday
validation run. Every route needs X-API-Key.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select

from .. import db, intraday, validation
from ..market.data import MarketDataError, resolve
from ..market.options import UNDERLYINGS, OptionsError
from ..ml_server import MlServerError
from ..security import require_api_key

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)], tags=["research"])
logger = logging.getLogger("research")

NEEDS_UPSTOX = "Option chains come from Upstox: set UPSTOX_ACCESS_TOKEN in Backend/.env and restart the backend."


def _options(request: Request):
    o = request.app.state.runtime.s.options
    if o is None:
        raise HTTPException(400, NEEDS_UPSTOX)
    return o


# --- option chains ----------------------------------------------------------------------------------------------------


@router.get("/options/underlyings")
async def underlyings() -> dict:
    return {
        "indices": [{"id": k, "name": v[2], "symbol": v[1]} for k, v in UNDERLYINGS.items()],
        "stocks": "any F&O stock by its NSE symbol, e.g. RELIANCE.NS",
    }


@router.get("/options/expiries")
async def expiries(underlying: str, request: Request) -> dict:
    try:
        return await _options(request).expiries(underlying)
    except MarketDataError as exc:
        raise HTTPException(400, f"No option chain: {exc}") from exc


@router.get("/options/chain")
async def chain(underlying: str, request: Request, expiry: Optional[str] = None) -> dict:
    try:
        return await _options(request).chain(underlying, expiry)
    except OptionsError as exc:
        raise HTTPException(400, f"No option chain: {exc}") from exc
    except MarketDataError as exc:
        raise HTTPException(503, f"The option chain could not be read: {exc}") from exc


# --- intraday ---------------------------------------------------------------------------------------------------------


@router.get("/intraday/forecast")
async def intraday_forecast(symbol: str, request: Request, interval: str = "15m", ahead: int = 8, models: Optional[str] = None) -> dict:
    rt = request.app.state.runtime
    try:
        sym = (await resolve(rt.s.market, symbol))["symbol"]
        wanted: Optional[List[str]] = [m.strip() for m in models.split(",") if m.strip()] if models else None
        return await intraday.forecast(rt.s.market, rt.s.ml, sym, interval, ahead, wanted)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except MarketDataError as exc:
        raise HTTPException(400, f"No intraday forecast: {exc}") from exc
    except MlServerError as exc:
        raise HTTPException(503, f"The finance models could not forecast: {exc}") from exc


@router.get("/intraday/verdict")
async def intraday_verdict(interval: str = "15m", ahead: int = 8, symbol: Optional[str] = None) -> dict:
    return await intraday.verdict(interval, ahead, symbol)


@router.post("/validation/intraday-runs", status_code=202)
async def start_intraday(params: intraday.IntradayParams, request: Request) -> dict:
    """Starts an intraday validation run in the background (one run of any kind at a time)."""
    rt = request.app.state.runtime
    if not hasattr(rt.s.market, "intraday_bars"):
        raise HTTPException(400, "Intraday research needs Upstox bars: set UPSTOX_ACCESS_TOKEN in Backend/.env and restart the backend.")
    async with db.sessions()() as s:
        busy = (await s.execute(select(db.ValidationRun).where(db.ValidationRun.status == "running"))).scalars().first()
    if busy is not None:
        raise HTTPException(409, f"A validation run is already going ({busy.id}). Wait for it to finish, then start this one.")
    async with db.sessions()() as s:
        row = db.ValidationRun(params=params.model_dump(), progress={"done": 0, "total": len(params.symbols)})
        s.add(row)
        await s.commit()
        run_id = row.id

    async def work() -> None:
        try:
            report = await intraday.run(rt.s.market, rt.s.ml, params, validation.progress_saver(run_id))
            await validation.finish_run(run_id, report, None)
        except Exception as exc:  # noqa: BLE001 - recorded on the run
            logger.exception("intraday validation run %s failed", run_id)
            await validation.finish_run(run_id, None, f"{type(exc).__name__}: {exc}"[:1000])

    task = asyncio.create_task(work(), name=f"intraday-validation-{run_id}")
    tasks = request.app.state.background
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {"id": run_id, "status": "running", "follow": f"/v1/validation/runs/{run_id}"}
