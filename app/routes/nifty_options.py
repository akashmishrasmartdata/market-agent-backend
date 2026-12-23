"""
NIFTY Options 5-Layer (app/trading/nifty_options.py): what it sees now, layer by layer, on NIFTY's live futures bars
and option chain; its shadow record on the option premiums and how far it is from validation; and its owner's approval
to paper-trade once (and only once) that record passed every gate. Every route needs X-API-Key.

Nothing here switches the strategy on (the Strategies page does) or places a trade. Real orders stay off
(config.LIVE_TRADING_ENABLED and the Safety page's permissions); an approval is for paper trading only.
"""

from __future__ import annotations

import time
from typing import List, Optional

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .. import config, db
from ..intraday import finished, in_session
from ..market.data import MarketDataError
from ..market.options import OptionsError
from ..security import require_api_key
from ..trading import discovery, nifty_options as N, store
from ..trading import strategy as strategies
from ..trading.indicators import Frame
from ..trading.views import HISTORY_DAYS, quote_from_upstox

router = APIRouter(prefix="/v1/trading/nifty-options", dependencies=[Depends(require_api_key)], tags=["nifty-options"])
APPROVE_PHRASE = "APPROVE PAPER TRADING"
_LIVE: dict = {}  # (bar time) -> readout: the five layers are read once a finished minute


def _rules() -> dict:
    return {"setups": N.SETUPS, "engine_roles": N.ENGINE_ROLES, "contract": {k: list(v) if isinstance(v, tuple) else v for k, v in N.CONTRACT.items()},
            "max_cost_r": N.MAX_COST_R, "max_hold_minutes": N.MAX_HOLD, "risk_pct": N.RISK_PCT, "charts": {"layer1": N.L1_TF, "layer2": N.L2_TF, "layer3": N.L3_TF},
            "validation": N.VALIDATION}


async def _row():
    await store.ensure_builtins()
    async with db.sessions()() as s:
        return await s.get(db.TradingStrategy, N.SID)


async def _live(request: Request) -> dict:
    """Layers 1-3 on NIFTY's front-month futures 1-minute bars (finished bars only), Layer 4 on the live chain."""
    rt = request.app.state.runtime.s
    market, options = rt.market, rt.options
    if not hasattr(market, "key_bars") or not hasattr(market, "index_future"):
        return {"available": False, "why": "The five layers read Upstox's live bars: set UPSTOX_ACCESS_TOKEN in Backend/.env and restart the backend."}
    try:
        fut = await market.index_future(N.UNDERLYING)
        if not fut:
            return {"available": False, "why": "NIFTY's futures contract could not be found in the instrument list."}
        bars = in_session(finished(await market.key_bars(fut["key"], "1m", HISTORY_DAYS, name=fut["contract"]), "1m"), "NSE")
    except MarketDataError as exc:
        return {"available": False, "why": f"NIFTY's futures bars could not be read ({exc})."}
    if len(bars) < 200:
        return {"available": False, "why": f"Only {len(bars)} finished 1-minute bars of {fut['contract']}: too few to read the layers."}
    arr = np.asarray(bars, float)[-4000:]
    lt = float(arr[-1, 0])
    hit = _LIVE.get("ro")
    if hit and hit[0] == (fut["key"], lt):
        out = dict(hit[1])
    else:
        out = N.readout(Frame(arr, 1, fut["contract"]))
        _LIVE["ro"] = ((fut["key"], lt), out)
        out = dict(out)
    out.update({"available": True, "future": fut["contract"], "bar_time": lt, "bars": int(len(arr)), "age_s": round(time.time() - (lt + 60), 1)})
    side = out["layer2"].get("side")
    sides = [side] if side else ["long", "short"]
    l4 = {}
    for sd_ in sides:
        try:
            cands = await N.legs(options, N.UNDERLYING, sd_)
            quotes = {}
            if cands and hasattr(market, "full_quotes"):
                try:
                    raw = await market.full_quotes([c["key"] for c in cands])
                    q = {k: quote_from_upstox(k, e) for k, e in (raw or {}).items()}
                    quotes = {k: {"bid": v.bid, "ask": v.ask, "ltp": v.ltp, "time": v.time} for k, v in q.items() if v is not None}
                except Exception:  # noqa: BLE001 - the chain's own prices are used
                    quotes = {}
            pick = N.pick_contract(cands, quotes, time.time())
            l4[sd_] = {k: v for k, v in pick.items() if k != "chosen"} | {"chosen": (pick["chosen"] or {}).get("symbol")}
        except (OptionsError, MarketDataError, KeyError, TypeError, ValueError) as exc:
            l4[sd_] = {"verdict": "NO TRADE", "why": f"the option chain could not be read ({exc})", "considered": []}
    out["layer4"] = l4
    ready = out["layer3"]["verdict"] == "ENTRY READY" and side and l4.get(side, {}).get("verdict") == "ELIGIBLE OPTION CONTRACT"
    out["layer5"] = {"verdict": "CHECKED AT THE TRADE" if ready else "NO TRADE",
                     "why": ("the trader checks the costs' share of the risk, 1:2 on the premium, 0.5% at risk and the 30-minute hold on the "
                             "contract's quote when it decides") if ready else "an earlier layer said no trade"}
    return out


def _decisions(request: Request, limit: int = 30) -> List[dict]:
    m = request.app.state.trading
    rows = []
    for tr in getattr(m, "live", {}).values():
        for d in list(getattr(tr, "decisions", []) or []):
            if d.get("strategy_id") == N.SID:
                rows.append({k: d.get(k) for k in ("at", "symbol", "side", "result", "stage", "reason", "traded", "entry_est", "stop", "target", "rr",
                                                   "setups", "layers", "option", "option_check", "option_economics", "charges_per_unit")})
    rows.sort(key=lambda r: -(r.get("at") or 0))
    return rows[:limit]


@router.get("")
async def overview(request: Request, live: bool = True) -> dict:
    """The strategy's switch and permission, its rules, the five layers now, its recent decisions and its shadow record
    on the option premiums with the validation's verdict."""
    row = await _row()
    if row is None:
        raise HTTPException(404, "The NIFTY Options 5-Layer strategy is missing: restart the backend to add the built-ins.")
    approved = await store.Cache().get(discovery.APPROVED_KEY) or {}
    gov = discovery.permission(row, approved, bool(config.REQUIRE_VALIDATED_STRATEGY))
    shadow = await store.Cache().get(store.SHADOW_KEY + N.SID) or []
    out = {"id": N.SID, "name": row.name, "version": row.version, "trading": store.is_on(row), "governance": gov,
           "approved": (approved.get(N.SID) or None), "validated_gate": bool(config.REQUIRE_VALIDATED_STRATEGY),
           "real_orders": bool(config.LIVE_TRADING_ENABLED), "rules": _rules(), "description": strategies.builtin(N.SID).description,
           "validation": N.validation(shadow, row.version), "validation_all_versions": N.validation(shadow, None),
           "shadow_trades": shadow[-50:][::-1], "decisions": _decisions(request)}
    out["live"] = await _live(request) if live else None
    return out


class ApproveIn(BaseModel):
    phrase: str = Field(description=f'Type "{APPROVE_PHRASE}" to confirm')
    note: str = Field(default="", max_length=300)


@router.post("/approve")
async def approve(body: ApproveIn, request: Request) -> dict:
    """The owner's approval to paper-trade this version: only after its own shadow record on option premiums passed
    every gate (nifty_options.VALIDATION). Paper only; real orders keep their own switches."""
    if body.phrase.strip() != APPROVE_PHRASE:
        raise HTTPException(400, f'Type "{APPROVE_PHRASE}" to approve paper trading.')
    row = await _row()
    if row is None:
        raise HTTPException(404, "The NIFTY Options 5-Layer strategy is missing.")
    shadow = await store.Cache().get(store.SHADOW_KEY + N.SID) or []
    v = N.validation(shadow, row.version)
    if v["state"] != "passed":
        raise HTTPException(409, f"Version {row.version} has not passed validation yet ({v['state']}: {v['why']}). It stays in shadow only.")
    cache = store.Cache()
    approved = await cache.get(discovery.APPROVED_KEY) or {}
    approved[N.SID] = {"version": row.version, "label": "NIFTY options shadow validation", "at": time.time(), "by": "the owner", "note": body.note,
                       "record": v["option_premiums"]}
    await cache.put(discovery.APPROVED_KEY, approved)
    m = request.app.state.trading
    await m.gov.audit("strategy_approved", N.SID, f"{row.name} version {row.version} approved for paper trading on its shadow record", data=v["option_premiums"])
    for tr in getattr(m, "live", {}).values():
        if hasattr(tr, "_approved"):
            tr._approved = approved
        tr._strats_at = 0.0
    return {"approved": approved[N.SID], "governance": discovery.permission(row, approved, bool(config.REQUIRE_VALIDATED_STRATEGY))}


@router.post("/revoke")
async def revoke(request: Request) -> dict:
    """Back to shadow only."""
    row = await _row()
    cache = store.Cache()
    approved = await cache.get(discovery.APPROVED_KEY) or {}
    had = approved.pop(N.SID, None)
    await cache.put(discovery.APPROVED_KEY, approved)
    m = request.app.state.trading
    if had:
        await m.gov.audit("strategy_approval_revoked", N.SID, f"{row.name if row else N.SID}: approval revoked, shadow only")
    for tr in getattr(m, "live", {}).values():
        if hasattr(tr, "_approved"):
            tr._approved = approved
        tr._strats_at = 0.0
    return {"approved": None, "governance": discovery.permission(row, approved, bool(config.REQUIRE_VALIDATED_STRATEGY)) if row else None}
