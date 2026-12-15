"""
Fundamental health and news sentiment for one instrument (rules in code; no LLM). Every route needs X-API-Key.

  GET /v1/fundamentals/{symbol}     0-100 score, grade and its five parts (app/analysis/fundamentals.py)
  GET /v1/news/sentiment?symbol=    FinBERT-scored headlines, counts and the news-shock flag; no symbol = the whole
                                    Indian market (app/market/sentiment.py). Never an error for the ML server being down.
"""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from ..market.data import MarketDataError
from ..security import require_api_key

router = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)], tags=["insights"])


@router.get("/fundamentals/{symbol}")
async def fundamentals(symbol: str, request: Request) -> dict:
    eng = getattr(request.app.state.runtime.s, "fundamentals", None)
    if eng is None:
        raise HTTPException(503, "Fundamental health is not running. Restart the backend; if it repeats, check its log.")
    try:
        return await eng.health(symbol)
    except MarketDataError as exc:
        raise HTTPException(404, f"{str(exc)[:1].upper()}{str(exc)[1:]}. Check the symbol (NSE shares end in .NS).") from exc


@router.get("/news/sentiment")
async def news_sentiment(request: Request, symbol: Optional[str] = Query(default=None, max_length=40)) -> dict:
    eng = getattr(request.app.state.runtime.s, "sentiment", None)
    if eng is None:
        raise HTTPException(503, "News sentiment is not running. Restart the backend; if it repeats, check its log.")
    return await eng.sentiment(symbol or None)
