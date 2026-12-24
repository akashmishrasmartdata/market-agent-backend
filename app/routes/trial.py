"""
The strategy trial (app/trading/trial.py): the eleven published strategies' paper books side by side, their reference
backtests, and the owner's other strategies over the same days. Every route needs X-API-Key.

Switching a strategy on or off is the Strategies page's switch (POST /v1/trading/strategies/{id}/trading). Nothing here
places an order: the trial is paper only.
"""

from __future__ import annotations

import time
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from ..security import require_api_key
from ..trading import store, trial as T

router = APIRouter(prefix="/v1/trading/trial", dependencies=[Depends(require_api_key)], tags=["strategy-trial"])


def _trial(request: Request) -> Optional[T.Trial]:
    return getattr(request.app.state, "trial", None)


@router.get("")
async def trial_overview(request: Request) -> dict:
    """Every trial strategy: its switch, its book since it started (value, return, open positions, closed trades' win
    rate), its backtest before the trial, the last runs, and ATPS / NIFTY Options 5-Layer's paper record since then."""
    out = await T.overview(store.Cache(), _trial(request))
    out["running"] = _trial(request) is not None
    return out


@router.get("/{sid}")
async def trial_book(sid: str) -> dict:
    """One book in full: its positions, every closed trade and its value each day."""
    if sid not in T.IDS:
        raise HTTPException(404, "That is not one of the strategy trial's strategies.")
    cache = store.Cache()
    books = await cache.get(T.BOOKS_KEY) or {}
    b = books.get(sid)
    old = await T.archived(cache, sid)
    why = T.stale(b, (await store.load_strategies([sid])).get(sid)) if b is not None else None
    if why:  # another engine's or other rules' book: the next run archives it; until then it is listed with the archived
        old, b = [T.waiting(b, why)] + old, None
    if b is None:
        return {"id": sid, "book": None, "closed": [], "equity": [], "reference": T.reference().get(sid), "archived": old}
    return {"id": sid, "book": T.summary(b, T._last_closes(b)), "closed": b["closed"][::-1], "equity": b["equity"], "reference": T.reference().get(sid),
            "archived": old}


class RunIn(BaseModel):
    confirm: bool = False


@router.post("/run")
async def trial_run(body: RunIn, request: Request) -> dict:
    """Today's run now (it also runs by itself after 15:45 IST): only after the close of a trading day, once a day."""
    tr = _trial(request) or T.Trial(request.app.state.runtime.s.market, store.Cache())  # the scheduler off: a run on request only
    if not T.due(time.time()):
        raise HTTPException(409, "The trial runs on the day's finished bars: after 15:45 IST on a trading day.")
    return await tr.run(time.time())


@router.post("/{sid}/reset")
async def trial_reset(sid: str, body: RunIn) -> dict:
    """Starts this strategy's book again from Rs 10 lakh at the next run; the book so far is archived (kept with its
    trades, shown under the book), never dropped. Only on the owner's confirmed request: nothing resets a book by itself."""
    if sid not in T.IDS:
        raise HTTPException(404, "That is not one of the strategy trial's strategies.")
    if not body.confirm:
        raise HTTPException(409, "Confirm to archive this book (its trades are kept) and start a new one from Rs 10 lakh.")
    key = await T.reset(store.Cache(), sid)
    return {"reset": sid, "archived": key}
