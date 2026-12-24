"""
The NIFTY options trial (app/trading/opt_trial.py): sixteen NIFTY options configurations, each in its own paper book,
side by side. Every route needs X-API-Key.

Paper only: nothing here places an order, and the auto trader (its validated-strategy gate included) never reads these
books. Every strategy starts switched off; switching one on starts its isolated research book.
"""

from __future__ import annotations

import time
from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from ..security import require_api_key
from ..trading import opt_strats, opt_trial as O, store

router = APIRouter(prefix="/v1/trading/options-trial", dependencies=[Depends(require_api_key)], tags=["options-trial"])


async def _trial(request: Request) -> O.OptionsTrial:
    """The running trial (with the scheduler), or one that only reads and switches the books (it never trades)."""
    t = getattr(request.app.state, "opt_trial", None)
    if t is None:
        t = getattr(request.app.state, "opt_trial_passive", None)
        if t is None:
            t = O.OptionsTrial(None, store.Cache())
            request.app.state.opt_trial_passive = t
        t.loaded = False  # nothing here trades: read the books as they are now
        await t.load()
        await t.daily_inputs(time.time())  # the IV history's days (the ORB's block)
    await t.load()
    return t


def _running(request: Request) -> bool:
    return getattr(request.app.state, "opt_trial", None) is not None


async def _shadow(request: Request) -> O.ShadowTrial:
    """The running shadow trial, or one that only reads and switches its books."""
    t = getattr(request.app.state, "opt_shadow", None)
    if t is None:
        t = getattr(request.app.state, "opt_shadow_passive", None)
        if t is None:
            t = O.ShadowTrial(None, store.Cache())
            request.app.state.opt_shadow_passive = t
        t.loaded = False
    await t.load()
    return t


SHADOW_NOTE = ("SHADOW mode: the strategy's own rules on the live quotes, with the paper trial's simulated fills and charges, in "
               "a book of its own. HYPOTHETICAL outcomes: no paper trade was made; never in a paper book's, the trial's or any "
               "portfolio's P&L.")


def _row(t: O.OptionsTrial, sid: str, now: float) -> dict:
    s = t.strats[sid]
    b = t.books.get(sid)
    stale = t.stale(b, s) if b is not None else None
    summ = O.summary(b, t.quotes) if b is not None and not stale else None
    return {**s.describe(), "on": t.is_on(sid), "switched_at": (t.switch.get(sid) or {}).get("at"), "status": O.status_of(t, sid, now),
            "book": summ, "book_stale": stale, "position": O.position_out((b or {}).get("position"), t.quotes) if b is not None else None,
            "today": ((b or {}).get("state") or {}).get(O.day_of(now)) if b is not None else None}


def _compare(rows: list) -> list:
    out = []
    for r in rows:
        bk = r["book"] or {}
        out.append({"id": r["id"], "strategy": r["name"], "short": r["short"], "verified": r["verified"], "source_status": r["source_status"],
                    "lots": O.LOTS, "trades": bk.get("trades", 0), "wins": bk.get("wins", 0), "losses": bk.get("losses", 0),
                    "win_rate": bk.get("win_rate"), "net": bk.get("net", 0.0), "realized": bk.get("realized", 0.0), "unrealized": bk.get("unrealized"),
                    "charges": bk.get("charges", 0.0), "status": r["status"]["label"], "on": r["on"]})
    return out


@router.get("")
async def overview(request: Request) -> dict:
    """Every configuration: its rules, source and verification, switch, status, open position and book; the comparison
    table; the trial's own state (the exchange calendar, the futures' freshness)."""
    t = await _trial(request)
    now = time.time()
    rows = [_row(t, sid, now) for sid in opt_strats.IDS]
    sh = await _shadow(request)
    for r in rows:
        r["mode"] = O.mode_of(t, sh, r["id"])
    return {"engine": O.VERSION, "running": _running(request), "can_exit": _running(request), "paper_only": True, "real_orders": False, "note": O.PAPER,
            "capital": O.CAPITAL, "lots_per_leg": O.LOTS, "status": t.status, "strategies": rows, "comparison": _compare(rows),
            "on": sum(1 for r in rows if r["on"]), "as_of": now,
            "warning": "No strategy's profitability is validated: a day's or a week's result does not pick the best one."}


@router.get("/daily")
async def daily(request: Request, day: Optional[str] = None) -> dict:
    """The day's summary of every configuration (day: YYYY-MM-DD, IST; today by default): each trade's entry, exit,
    stop loss, target, gross P&L, charges, net P&L and holding time; the day's win rate and drawdown; the book's
    drawdown to that day; and the reasons entries were refused, skipped or blocked."""
    now = time.time()
    d = day or O.day_of(now)
    try:
        date.fromisoformat(d)
    except ValueError as exc:
        raise HTTPException(400, "day must be a date like 2026-12-24.") from exc
    t = await _trial(request)
    rows = []
    for sid in opt_strats.IDS:
        s = t.strats[sid]
        b = t.books.get(sid)
        if b is not None and t.stale(b, s):
            b = None
        rows.append({**O.day_report(b, s, d, t.quotes), "on": t.is_on(sid), "status": O.status_of(t, sid, now)})
    days = sorted({tr["day"] for b in t.books.values() for tr in b.get("trades") or []} | {k for b in t.books.values() for k in (b.get("state") or {})})
    tot = {k: round(sum(r[k] for r in rows), 2) for k in ("count", "wins", "losses", "gross", "charges", "net")}
    tot["win_rate"] = round(100 * tot["wins"] / tot["count"], 1) if tot["count"] else None
    return {"day": d, "days": days, "strategies": rows, "total": tot, "paper_only": True, "real_orders": False, "capital_each": O.CAPITAL,
            "note": "Paper results of unvalidated strategies: one day's result never picks the best strategy."}


@router.get("/margin-check")
async def margin_check(request: Request) -> dict:
    """Asks Upstox's margin calculator once for a sample (an at-the-money NIFTY iron fly, wings 5 strikes out, one lot,
    the nearest expiry): whether this server's token reads it and its answer next to the trial's estimate. Nothing is
    placed or saved. Only the server instance running the trial asks (it holds the market feed)."""
    t = getattr(request.app.state, "opt_trial", None)
    if t is None or t.feed is None:
        raise HTTPException(409, "This server is not running the options trial, so it has no market feed to ask.")
    try:
        return await t.margin_check()
    except Exception as exc:  # noqa: BLE001 - the chain or the expiries could not be read: said as it is
        raise HTTPException(502, f"The sample could not be built: {type(exc).__name__}: {exc}"[:300]) from exc


@router.get("/modes")
async def modes(request: Request) -> dict:
    """Each strategy's mode: off (nothing evaluated, nothing traded), shadow (signals evaluated, hypothetical outcomes
    recorded apart, no paper trade) or paper (the paper trial's live paper trades). One mode at a time; all start off."""
    t, sh = await _trial(request), await _shadow(request)
    return {"modes": {sid: O.mode_of(t, sh, sid) for sid in opt_strats.IDS}, "choices": list(O.MODES),
            "shadow_runs": getattr(request.app.state, "opt_shadow", None) is not None, "paper_runs": _running(request),
            "note": "Every strategy starts off. Shadow outcomes are hypothetical and kept apart from the paper books."}


@router.get("/shadow")
async def shadow_overview(request: Request) -> dict:
    """The shadow books: each strategy's hypothetical trades and open hypothetical position (never a paper trade)."""
    sh = await _shadow(request)
    now = time.time()
    rows = []
    for sid in opt_strats.IDS:
        r = _row(sh, sid, now)
        b = sh.books.get(sid)
        live = b is not None and not r["book_stale"]
        rows.append({**r, "mode": "shadow" if sh.is_on(sid) else None, "hypothetical": True,
                     "trades": (b.get("trades") or [])[::-1][:100] if live else []})
    return {"engine": O.VERSION, "running": getattr(request.app.state, "opt_shadow", None) is not None, "hypothetical": True,
            "paper_only": True, "real_orders": False, "note": SHADOW_NOTE, "capital": O.CAPITAL, "lots_per_leg": O.LOTS,
            "status": sh.status, "strategies": rows, "on": sum(1 for r in rows if r["on"]), "as_of": now,
            "warning": "Hypothetical outcomes of unvalidated strategies: they prove nothing about profitability."}


@router.get("/{sid}")
async def detail(sid: str, request: Request) -> dict:
    """One book in full: its rules, open position, every closed trade, its days, its events and its archived books."""
    if sid not in opt_strats.ALL:
        raise HTTPException(404, "That is not one of the NIFTY options trial's strategies.")
    t = await _trial(request)
    now = time.time()
    r = _row(t, sid, now)
    b = t.books.get(sid)
    live = b is not None and not r["book_stale"]
    old = await t.archived(sid)
    if b is not None and r["book_stale"]:  # another engine's or other rules' book: archived when it is next switched on
        old = [{"key": None, "waiting": True, "why": r["book_stale"], **O.summary(b)}] + old
    return {**r, "trades": (b.get("trades") or [])[::-1] if live else [], "events": (b.get("events") or [])[::-1] if live else [],
            "daily": (r["book"] or {}).get("daily", []), "archived": old, "running": _running(request)}


class SwitchIn(BaseModel):
    on: bool


@router.post("/{sid}/switch")
async def switch(sid: str, body: SwitchIn, request: Request) -> dict:
    """Switch one configuration on (its isolated paper book starts) or off (no new entries; an open position still
    leaves on its own rules)."""
    if sid not in opt_strats.ALL:
        raise HTTPException(404, "That is not one of the NIFTY options trial's strategies.")
    t = await _trial(request)
    if body.on:  # one mode at a time: paper on takes the strategy out of shadow mode
        sh = await _shadow(request)
        if sh.is_on(sid):
            await sh.set_on(sid, False)
    out = await t.set_on(sid, body.on)
    return {**out, "running": _running(request)}


class ModeIn(BaseModel):
    mode: str


@router.post("/{sid}/mode")
async def set_mode(sid: str, body: ModeIn, request: Request) -> dict:
    """One strategy into one mode (off / shadow / paper). The mode it leaves is switched off first: an open position
    there still leaves on its own rules, as at any switch-off."""
    if sid not in opt_strats.ALL:
        raise HTTPException(404, "That is not one of the NIFTY options trial's strategies.")
    t, sh = await _trial(request), await _shadow(request)
    try:
        mode = await O.set_mode(t, sh, sid, body.mode)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"id": sid, "mode": mode, "running": _running(request), "hypothetical": mode == "shadow",
            "note": SHADOW_NOTE if mode == "shadow" else None}


class AllIn(BaseModel):
    on: bool
    confirm: bool = False


@router.post("/switch-all")
async def switch_all(body: AllIn, request: Request) -> dict:
    """Every configuration on or off at once (confirm: true)."""
    if not body.confirm:
        raise HTTPException(400, "Switching every strategy needs confirm: true.")
    t = await _trial(request)
    if body.on:  # one mode at a time
        sh = await _shadow(request)
        for sid in opt_strats.IDS:
            if sh.is_on(sid):
                await sh.set_on(sid, False)
    out = [await t.set_on(sid, body.on) for sid in opt_strats.IDS]
    return {"switched": out, "on": body.on, "running": _running(request)}


class ExitIn(BaseModel):
    confirm: bool = False


@router.post("/{sid}/exit")
async def manual_exit(sid: str, body: ExitIn, request: Request) -> dict:
    """The owner's manual exit of a configuration's open position (confirm: true). Paper only: no order is sent. Every
    open leg closes at the next look (within about 5 s, in market hours) at its book's bid / offer, as any exit; the
    trade is marked manual. Only the server instance running the trial can do it (it holds the books)."""
    if sid not in opt_strats.ALL:
        raise HTTPException(404, "That is not one of the NIFTY options trial's strategies.")
    if not body.confirm:
        raise HTTPException(400, "A manual exit needs confirm: true.")
    t = getattr(request.app.state, "opt_trial", None)
    if t is None:
        raise HTTPException(409, "This server is not running the options trial, so it cannot close a position here.")
    try:
        out = await t.request_exit(sid)
    except ValueError as exc:
        raise HTTPException(409, f"Nothing to exit: {exc}.") from exc
    return {**out, "paper_only": True, "real_orders": False,
            "note": "Closes at the next market look, at each leg's bid / offer (a leg with no bid / offer waits); marked as a manual exit."}


class ResetIn(BaseModel):
    confirm: bool = False


@router.post("/{sid}/reset")
async def reset(sid: str, body: ResetIn, request: Request) -> dict:
    """A new book from the starting capital; the old one is archived (kept). Refused while it holds a position."""
    if sid not in opt_strats.ALL:
        raise HTTPException(404, "That is not one of the NIFTY options trial's strategies.")
    if not body.confirm:
        raise HTTPException(400, "A reset needs confirm: true.")
    t = await _trial(request)
    try:
        key: Optional[str] = await t.reset(sid)
    except ValueError as exc:
        raise HTTPException(409, f"{exc}") from exc
    return {"id": sid, "archived": key}
