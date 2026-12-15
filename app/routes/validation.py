"""
Model validation runs: start one (it runs in the background, often an hour or more for the whole Nifty 50), follow its
progress, read its report. Every route needs X-API-Key.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from sqlalchemy import select

from .. import db, validation
from ..market.data import YahooMarketData
from ..security import require_api_key

router = APIRouter(prefix="/v1/validation", dependencies=[Depends(require_api_key)], tags=["validation"])
logger = logging.getLogger("validation")


def _iso(dt) -> Optional[str]:
    dt = db.aware(dt)
    return dt.isoformat() if dt else None


def run_out(r: db.ValidationRun, full: bool = False) -> dict:
    out = {
        "id": r.id, "status": r.status, "created_at": _iso(r.created_at), "finished_at": _iso(r.finished_at), "progress": r.progress,
        "error": r.error, "params": {k: r.params.get(k) for k in ("horizons", "origins", "span_years", "models", "heavy_models", "direction", "interval", "days")} | {"kind": r.params.get("kind", "daily")},
        "symbols": len(r.params.get("symbols", [])),
    }
    if r.report:
        out["findings"] = r.report.get("findings")
    if full:
        out["report"] = r.report
    return out


@router.post("/runs", status_code=202)
async def start(params: validation.ValidationParams, request: Request) -> dict:
    """Starts a validation run in the background. One at a time: the models run on the shared ML server."""
    async with db.sessions()() as s:
        busy = (await s.execute(select(db.ValidationRun).where(db.ValidationRun.status == "running"))).scalars().first()
    if busy is not None:
        raise HTTPException(409, f"A validation run is already going ({busy.id}). Wait for it to finish, or follow it at GET /v1/validation/runs/{busy.id}.")
    rt = request.app.state.runtime
    market = YahooMarketData(years=10) if isinstance(rt.s.market, YahooMarketData) else rt.s.market
    run_id = await validation.start_run(params)

    async def work() -> None:
        try:
            report = await validation.run(market, rt.s.ml, params, validation.progress_saver(run_id))
            await validation.finish_run(run_id, report, None)
        except Exception as exc:  # noqa: BLE001 - recorded on the run
            logger.exception("validation run %s failed", run_id)
            await validation.finish_run(run_id, None, f"{type(exc).__name__}: {exc}"[:1000])

    task = asyncio.create_task(work(), name=f"validation-{run_id}")
    tasks = request.app.state.background
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return {"id": run_id, "status": "running", "follow": f"/v1/validation/runs/{run_id}"}


@router.get("/runs")
async def runs(limit: int = 20) -> dict:
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.ValidationRun).order_by(db.ValidationRun.created_at.desc()).limit(max(1, min(limit, 200))))).scalars().all()
    return {"runs": [run_out(r) for r in rows]}


@router.get("/runs/{run_id}")
async def get_run(run_id: str, format: str = "json"):
    """The run with its full report; ?format=markdown gives the summary tables as text."""
    async with db.sessions()() as s:
        r = await s.get(db.ValidationRun, run_id)
    if r is None:
        raise HTTPException(404, "No validation run with this id. The runs are listed at GET /v1/validation/runs.")
    if format == "markdown":
        if not r.report:
            raise HTTPException(409, f"This run has no report yet (status: {r.status}).")
        return PlainTextResponse(validation.summary_markdown(r.report), media_type="text/markdown")
    return run_out(r, full=True)
