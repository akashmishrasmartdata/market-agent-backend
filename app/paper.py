"""
Paper portfolios: virtual cash, NSE/BSE shares and ETFs bought and sold at live prices, with Indian delivery charges.

- A market order fills at the latest traded price while its exchange is open; outside the session it waits (pending)
  and fills at the first price after the next open, like an after-market order. Pending orders can be cancelled.
- Cash is checked when the order fills (charges included); no short selling (cash segment).
- A "signals" portfolio follows the agents' actionable signals by itself: a BULLISH signal buys a fixed share of the
  starting cash and holds until the signal's target date; a BEARISH signal sells what it holds. Signals below its
  minimum confidence, "No signal" and "No clear edge" are counted, not traded. Indices and MCX gold / silver are
  traded through their ETFs (NIFTYBEES, BANKBEES, GOLDBEES, SILVERBEES). So the signals' real record shows in rupees,
  next to the Nifty 50 over the same time.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime
from typing import Dict, Optional
from zoneinfo import ZoneInfo

from sqlalchemy import select

from . import config, db
from .market.data import LiveQuote, MarketDataError

logger = logging.getLogger("paper")
IST = ZoneInfo("Asia/Kolkata")

DEFAULT_CASH = 1_000_000.0
TRADE_INSTEAD = {
    "^NSEI": "NIFTYBEES.NS", "^NSEBANK": "BANKBEES.NS", "GOLD.MCX": "GOLDBEES.NS", "GOLDM.MCX": "GOLDBEES.NS",
    "SILVER.MCX": "SILVERBEES.NS", "SILVERM.MCX": "SILVERBEES.NS",
}
CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}
LOG_KEEP = 100

# Delivery (CNC) charges as a discount broker bills them (late 2026): no brokerage; STT 0.1% on both sides; exchange
# charges (NSE 0.00297%, BSE 0.00375%); SEBI Rs 10 a crore; stamp duty 0.015% on buys; GST 18% on exchange + SEBI;
# DP charge Rs 15.93 per sell. Close to, not exactly, any broker's contract note.
CHARGES = {"stt": 0.001, "exchange": {"NSE": 0.0000297, "BSE": 0.0000375}, "sebi": 0.000001, "stamp_buy": 0.00015, "gst": 0.18, "dp_sell": 15.93}


class PaperError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def charges(side: str, value: float, symbol: str = "") -> dict:
    exchange = "BSE" if symbol.endswith(".BO") else "NSE"
    stt = CHARGES["stt"] * value
    exch = CHARGES["exchange"][exchange] * value
    sebi = CHARGES["sebi"] * value
    stamp = CHARGES["stamp_buy"] * value if side == "buy" else 0.0
    gst = CHARGES["gst"] * (exch + sebi)
    dp = CHARGES["dp_sell"] if side == "sell" else 0.0
    parts = {"stt": stt, "exchange": exch, "sebi": sebi, "stamp_duty": stamp, "gst": gst, "dp": dp}
    return {"total": round(sum(parts.values()), 2), **{k: round(v, 2) for k, v in parts.items()}}


def not_tradable(symbol: str) -> Optional[str]:
    """Why this cannot be paper-traded here, or None. Cash segment only: NSE/BSE shares and ETFs."""
    if symbol.startswith("^"):
        etf = TRADE_INSTEAD.get(symbol)
        return f"an index cannot be bought; use an index ETF{f' such as {etf}' if etf else ' (e.g. NIFTYBEES.NS)'}"
    if symbol.endswith((".MCX", ".CDS")):
        etf = TRADE_INSTEAD.get(symbol)
        return f"paper trading covers NSE/BSE shares and ETFs, not futures{f'; use {etf}, the ETF that follows it' if etf else ''}"
    if not re.search(r"\.(NS|BO)$", symbol):
        return f"{symbol} is not an NSE/BSE share or ETF"
    return None


def ist_today(now: Optional[datetime] = None) -> date:
    return (now or db.now()).astimezone(IST).date()


def _iso(dt) -> Optional[str]:
    dt = db.aware(dt)
    return dt.isoformat() if dt else None


def order_out(o: db.PaperOrder) -> dict:
    return {
        "id": o.id, "symbol": o.symbol, "side": o.side, "quantity": o.quantity, "status": o.status, "price": o.price, "charges": o.charges,
        "value": round(o.price * o.quantity, 2) if o.price is not None else None, "realized_pnl": o.realized_pnl, "source": o.source,
        "signal": o.signal, "note": o.note, "created_at": _iso(o.created_at), "filled_at": _iso(o.filled_at),
    }


async def _quote(market, symbol: str) -> LiveQuote:
    try:
        q = (await market.live([symbol])).get(symbol)
    except MarketDataError as exc:
        raise PaperError(f"no live price for {symbol} right now ({exc}); try again in a minute", 503) from exc
    if q is None or q.price <= 0:
        raise PaperError(f"no live price for {symbol} right now; check the symbol (NSE shares end in .NS) or try again in a minute", 503)
    return q


async def _locked(s, portfolio_id: str) -> db.Portfolio:
    p = (await s.execute(select(db.Portfolio).where(db.Portfolio.id == portfolio_id).with_for_update())).scalars().first()
    if p is None:
        raise PaperError("that paper portfolio does not exist (deleted?)", 404)
    return p


async def _position(s, portfolio_id: str, symbol: str) -> Optional[db.Position]:
    return (await s.execute(select(db.Position).where(db.Position.portfolio_id == portfolio_id, db.Position.symbol == symbol))).scalars().first()


# --- portfolios -----------------------------------------------------------------------------------------------------


SIGNALS_OFF = ("On this server only the strategies switched on on the Strategies page trade, so no portfolio may trade the "
               "prediction signals by itself. Make a manual portfolio instead; the strategies' trades are on the Auto trader page")


async def create(market, name: str, starting_cash: float, kind: str = "manual", settings: Optional[dict] = None) -> db.Portfolio:
    if kind == "signals" and config.SINGLE_STRATEGY:
        raise PaperError(SIGNALS_OFF, 409)
    bench = None
    try:
        q = (await market.live(["^NSEI"])).get("^NSEI")
        bench = q.price if q else None
    except MarketDataError:
        pass
    st = dict(settings or {})
    if kind == "signals":
        st.setdefault("min_confidence", "medium")
        st.setdefault("allocation_pct", 10.0)
        st.setdefault("since", db.now().isoformat())
        st.setdefault("counts", {})
        st.setdefault("log", [])
    async with db.sessions()() as s:
        p = db.Portfolio(name=name.strip() or "Paper portfolio", kind=kind, starting_cash=starting_cash, cash=starting_cash, settings=st, benchmark_start=bench)
        s.add(p)
        await s.commit()
        return p


async def preview(market, portfolio_id: str, symbol: str, side: str, quantity: int) -> dict:
    why = not_tradable(symbol)
    if why:
        raise PaperError(why)
    q = await _quote(market, symbol)
    value = q.price * quantity
    ch = charges(side, value, symbol)
    async with db.sessions()() as s:
        p = await s.get(db.Portfolio, portfolio_id)
        if p is None:
            raise PaperError("that paper portfolio does not exist (deleted?)", 404)
        pos = await _position(s, portfolio_id, symbol)
    held = pos.quantity if pos else 0
    cash_after = p.cash - value - ch["total"] if side == "buy" else p.cash + value - ch["total"]
    problem = None
    if side == "buy" and cash_after < 0:
        problem = f"not enough cash: this buy needs {_rs(value + ch['total'])} with charges; cash is {_rs(p.cash)}"
    if side == "sell" and quantity > held:
        problem = f"you hold {held} {symbol}; sell at most {held} (no short selling)"
    return {
        "symbol": symbol, "side": side, "quantity": quantity, "price": round(q.price, 2), "value": round(value, 2), "charges": ch,
        "cash": round(p.cash, 2), "cash_after": round(cash_after, 2), "held": held, "market_open": q.market_open,
        "fills": "now, at the live price" if q.market_open else "at the next open (the exchange is closed now)", "problem": problem,
        "max_quantity": int(max(0, p.cash) // (q.price * (1 + 0.0013))) if side == "buy" else held,
    }


def _rs(x: float) -> str:
    from .analysis.report import price_text

    return price_text(x)


async def place(
    market, portfolio_id: str, symbol: str, side: str, quantity: int, source: str = "manual", signal: Optional[dict] = None, note: str = "",
    now: Optional[datetime] = None,
) -> dict:
    """A market order: filled now when the exchange is open, else pending until the next open."""
    if side not in ("buy", "sell"):
        raise PaperError("side is buy or sell")
    if quantity < 1:
        raise PaperError("quantity is a whole number of shares, at least 1")
    why = not_tradable(symbol)
    if why:
        raise PaperError(why)
    q = await _quote(market, symbol)
    now = now or db.now()
    async with db.sessions()() as s:
        p = await _locked(s, portfolio_id)
        pos = await _position(s, portfolio_id, symbol)
        held = pos.quantity if pos else 0
        if side == "sell":
            pending = (
                await s.execute(select(db.PaperOrder).where(db.PaperOrder.portfolio_id == portfolio_id, db.PaperOrder.symbol == symbol, db.PaperOrder.side == "sell", db.PaperOrder.status == "pending"))
            ).scalars().all()
            free = held - sum(o.quantity for o in pending)
            if quantity > free:
                raise PaperError(f"you hold {held} {symbol}" + (f" ({held - free} already in pending sells)" if free != held else "") + f"; sell at most {max(0, free)} (no short selling)")
        elif q.price * quantity + charges("buy", q.price * quantity, symbol)["total"] > p.cash:
            need = q.price * quantity + charges("buy", q.price * quantity, symbol)["total"]
            raise PaperError(f"not enough cash: this buy needs about {_rs(need)} with charges; cash is {_rs(p.cash)}")
        o = db.PaperOrder(portfolio_id=portfolio_id, symbol=symbol, side=side, quantity=quantity, status="pending", source=source, signal=signal, note=note[:500])
        s.add(o)
        await s.flush()
        if q.market_open:
            await _fill(p, pos, o, q.price, now, s)
        else:
            o.note = (o.note + " " if o.note else "") + "Exchange closed: fills at the next open."
        await s.commit()
        return order_out(o)


async def _fill(p: db.Portfolio, pos: Optional[db.Position], o: db.PaperOrder, price: float, now: datetime, s) -> None:
    value = price * o.quantity
    ch = charges(o.side, value, o.symbol)["total"]
    if o.side == "buy":
        if value + ch > p.cash + 1e-6:
            o.status, o.note = "rejected", (o.note + " " if o.note else "") + f"Not enough cash at the fill ({_rs(value + ch)} needed, {_rs(p.cash)} left)."
            return
        if pos is None:
            pos = db.Position(portfolio_id=p.id, symbol=o.symbol, quantity=0, avg_price=0.0, opened_at=now)
            s.add(pos)
        pos.avg_price = (pos.quantity * pos.avg_price + value) / (pos.quantity + o.quantity)
        pos.quantity += o.quantity
        sig = o.signal or {}
        if sig.get("exit_on"):
            ex = date.fromisoformat(sig["exit_on"])
            pos.exit_on = max(pos.exit_on, ex) if pos.exit_on else ex
            pos.signal_id = sig.get("prediction_id")
        p.cash -= value + ch
        o.realized_pnl = None
    else:
        if pos is None or pos.quantity < o.quantity:
            o.status, o.note = "rejected", (o.note + " " if o.note else "") + f"Only {pos.quantity if pos else 0} held at the fill."
            return
        o.realized_pnl = round((price - pos.avg_price) * o.quantity - ch, 2)
        pos.quantity -= o.quantity
        p.cash += value - ch
        if pos.quantity == 0:
            await s.delete(pos)
    o.status, o.price, o.charges, o.filled_at = "filled", round(price, 4), ch, now


async def cancel(portfolio_id: str, order_id: str) -> dict:
    async with db.sessions()() as s:
        o = await s.get(db.PaperOrder, order_id)
        if o is None or o.portfolio_id != portfolio_id:
            raise PaperError("that order does not exist", 404)
        if o.status != "pending":
            raise PaperError(f"only a pending order can be cancelled; this one is {o.status}", 409)
        o.status = "cancelled"
        await s.commit()
        return order_out(o)


# --- the worker: pending orders, signal exits, signals portfolios ----------------------------------------------------


async def work_pending(market, now: Optional[datetime] = None) -> int:
    """Fills every pending order whose exchange is open now, oldest first."""
    now = now or db.now()
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.PaperOrder).where(db.PaperOrder.status == "pending").order_by(db.PaperOrder.created_at))).scalars().all()
        wanted = sorted({o.symbol for o in rows})
    if not wanted:
        return 0
    try:
        live = await market.live(wanted)
    except MarketDataError:
        return 0
    filled = 0
    for o in rows:
        q = live.get(o.symbol)
        if q is None or not q.market_open or q.price <= 0:
            continue
        async with db.sessions()() as s:
            p = await _locked(s, o.portfolio_id)
            row = await s.get(db.PaperOrder, o.id)
            if row is None or row.status != "pending":
                continue
            pos = await _position(s, o.portfolio_id, o.symbol)
            await _fill(p, pos, row, q.price, now, s)
            await s.commit()
            filled += row.status == "filled"
    return filled


async def work_exits(market, now: Optional[datetime] = None) -> int:
    """Sells a signal's position on its target day (at the market; pending if the exchange is closed)."""
    today = ist_today(now)
    async with db.sessions()() as s:
        due = (await s.execute(select(db.Position).where(db.Position.exit_on.is_not(None), db.Position.exit_on <= today))).scalars().all()
        pending = {
            (o.portfolio_id, o.symbol)
            for o in (await s.execute(select(db.PaperOrder).where(db.PaperOrder.status == "pending", db.PaperOrder.side == "sell"))).scalars().all()
        }
    placed = 0
    for pos in due:
        if (pos.portfolio_id, pos.symbol) in pending:
            continue
        try:
            await place(market, pos.portfolio_id, pos.symbol, "sell", pos.quantity, source="exit", note=f"Signal's target date {pos.exit_on.isoformat()} reached.", now=now)
            placed += 1
        except PaperError as exc:
            logger.info("exit of %s not placed: %s", pos.symbol, exc)
    return placed


def _log(st: dict, when: datetime, symbol: str, decision: str, why: str) -> None:
    st.setdefault("log", []).insert(0, {"time": when.isoformat(), "symbol": symbol, "decision": decision, "why": why})
    del st["log"][LOG_KEEP:]
    counts = st.setdefault("counts", {})
    counts[decision] = counts.get(decision, 0) + 1


async def follow_signals(market, now: Optional[datetime] = None) -> int:
    """Each signals portfolio takes the predictions made since it last looked, in order. Not on a single-strategy server
    (config.SINGLE_STRATEGY): every trade there comes from a strategy switched on on the Strategies page, so a signals
    portfolio buys nothing new (what it holds still closes at its signal's horizon, work_exits)."""
    if config.SINGLE_STRATEGY:
        return 0
    now = now or db.now()
    async with db.sessions()() as s:
        ports = (await s.execute(select(db.Portfolio).where(db.Portfolio.kind == "signals"))).scalars().all()
    acted = 0
    for port in ports:
        st = dict(port.settings or {})
        since = datetime.fromisoformat(st.get("last_seen") or st.get("since") or now.isoformat())
        async with db.sessions()() as s:
            q = select(db.Prediction).where(db.Prediction.made_at > since).order_by(db.Prediction.made_at).limit(200)
            if st.get("agent_id"):
                q = q.where(db.Prediction.agent_id == st["agent_id"])
            preds = (await s.execute(q)).scalars().all()
        if not preds:
            continue
        for pr in preds:
            made = db.aware(pr.made_at)
            acted += await _take_signal(market, port, st, pr, made, now)
            st["last_seen"] = made.isoformat()
        async with db.sessions()() as s:
            row = await _locked(s, port.id)
            fresh = dict(row.settings or {})
            fresh.update({k: st[k] for k in ("last_seen", "counts", "log") if k in st})
            row.settings = fresh
            await s.commit()
    return acted


async def _take_signal(market, port: db.Portfolio, st: dict, pr: db.Prediction, made: datetime, now: datetime) -> int:
    sig = (pr.signal or "").upper()
    label = f"{pr.symbol} {pr.horizon_days}d: {pr.signal}"
    if not (sig.startswith("BULLISH") or sig.startswith("BEARISH")):
        _log(st, made, pr.symbol, "no_signal", f"{label} (not a buy or sell signal)")
        return 0
    if CONFIDENCE_RANK.get(pr.confidence, 0) < CONFIDENCE_RANK.get(st.get("min_confidence", "medium"), 2):
        _log(st, made, pr.symbol, "low_confidence", f"{label}: confidence {pr.confidence} is below this portfolio's minimum ({st.get('min_confidence')})")
        return 0
    target = TRADE_INSTEAD.get(pr.symbol, pr.symbol)
    why = not_tradable(target)
    if why:
        _log(st, made, pr.symbol, "not_tradable", f"{label}: {why}")
        return 0
    info = {
        "prediction_id": pr.id, "symbol": pr.symbol, "direction": pr.direction, "confidence": pr.confidence, "horizon_days": pr.horizon_days,
        "target_date": pr.target_date.isoformat(), "signal": pr.signal, "made_at": made.isoformat(), "exit_on": pr.target_date.isoformat(),
    }
    async with db.sessions()() as s:
        pos = await _position(s, port.id, target)
        pend = (
            await s.execute(select(db.PaperOrder).where(db.PaperOrder.portfolio_id == port.id, db.PaperOrder.symbol == target, db.PaperOrder.status == "pending"))
        ).scalars().all()
        if sig.startswith("BULLISH") and (pos is not None or any(o.side == "buy" for o in pend)):
            if pos is not None:
                pos.exit_on = max(pos.exit_on or pr.target_date, pr.target_date)
            for o in pend:
                if o.side == "buy":
                    o.signal = {**(o.signal or {}), "exit_on": max(date.fromisoformat((o.signal or {}).get("exit_on") or info["exit_on"]), pr.target_date).isoformat()}
            await s.commit()
            _log(st, made, target, "held_longer", f"{label}: already held; now held until {pr.target_date.isoformat()}")
            return 0
    try:
        if sig.startswith("BULLISH"):
            q = await _quote(market, target)
            budget = float(st.get("allocation_pct", 10.0)) / 100 * port.starting_cash
            qty = int(budget // (q.price * (1 + 0.0013)))
            if qty < 1:
                _log(st, made, target, "skipped", f"{label}: one share of {target} costs more than the {st.get('allocation_pct')}% allocation")
                return 0
            o = await place(market, port.id, target, "buy", qty, source="signal", signal=info, note=f"Signal: {pr.signal} ({pr.confidence}), hold until {pr.target_date.isoformat()}.", now=now)
            _log(st, made, target, "bought", f"{label}: buy {qty} {target} ({o['status']})")
            return 1
        if pos is None or pos.quantity < 1:
            _log(st, made, target, "bearish_not_held", f"{label}: nothing held to sell (no short selling)")
            return 0
        o = await place(market, port.id, target, "sell", pos.quantity, source="signal", signal=info, note=f"Signal: {pr.signal} ({pr.confidence}).", now=now)
        _log(st, made, target, "sold", f"{label}: sell {pos.quantity} {target} ({o['status']})")
        return 1
    except PaperError as exc:
        _log(st, made, target, "skipped", f"{label}: {exc}")
        return 0


class PaperWorker:
    def __init__(self, market, tick_seconds: Optional[int] = None) -> None:
        self.market = market
        self.tick_seconds = max(5, tick_seconds or config.PAPER_TICK_SECONDS)
        self._task: Optional[asyncio.Task] = None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="paper")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def tick(self, now: Optional[datetime] = None) -> dict:
        return {
            "signals": await follow_signals(self.market, now),
            "exits": await work_exits(self.market, now),
            "filled": await work_pending(self.market, now),
        }

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a database or network blip must not end the worker
                logger.exception("paper worker tick failed")
            await asyncio.sleep(self.tick_seconds)


# --- what a portfolio is worth --------------------------------------------------------------------------------------


async def snapshot(market, portfolio_id: str, orders: int = 200) -> dict:
    async with db.sessions()() as s:
        p = await s.get(db.Portfolio, portfolio_id)
        if p is None:
            raise PaperError("that paper portfolio does not exist (deleted?)", 404)
        pos = (await s.execute(select(db.Position).where(db.Position.portfolio_id == portfolio_id).order_by(db.Position.opened_at))).scalars().all()
        rows = (
            await s.execute(select(db.PaperOrder).where(db.PaperOrder.portfolio_id == portfolio_id).order_by(db.PaperOrder.created_at.desc()).limit(orders))
        ).scalars().all()
        filled = (await s.execute(select(db.PaperOrder).where(db.PaperOrder.portfolio_id == portfolio_id, db.PaperOrder.status == "filled"))).scalars().all()
    wanted = [x.symbol for x in pos] + ["^NSEI"]
    try:
        live: Dict[str, LiveQuote] = await market.live(wanted)
    except MarketDataError:
        live = {}
    today = ist_today()
    holdings, value, invested, day_pnl = [], 0.0, 0.0, 0.0
    for x in pos:
        q = live.get(x.symbol)
        price = q.price if q else x.avg_price
        mv = price * x.quantity
        cost = x.avg_price * x.quantity
        bought_today = db.aware(x.opened_at).astimezone(IST).date() == today
        d = (price - (x.avg_price if bought_today or not q else q.previous_close)) * x.quantity
        value, invested, day_pnl = value + mv, invested + cost, day_pnl + d
        holdings.append(
            {
                "symbol": x.symbol, "quantity": x.quantity, "avg_price": round(x.avg_price, 2), "price": round(price, 2),
                "previous_close": round(q.previous_close, 2) if q else None, "price_time": q.time.isoformat() if q else None,
                "market_open": q.market_open if q else False, "value": round(mv, 2), "invested": round(cost, 2),
                "pnl": round(mv - cost, 2), "pnl_pct": round(100 * (price / x.avg_price - 1), 2) if x.avg_price else None,
                "day_pnl": round(d, 2), "exit_on": x.exit_on.isoformat() if x.exit_on else None, "opened_at": _iso(x.opened_at),
                "live": q is not None,
            }
        )
    realized = sum(o.realized_pnl or 0 for o in filled)
    paid = sum(o.charges or 0 for o in filled)
    total = p.cash + value
    sells = [o for o in filled if o.side == "sell" and o.realized_pnl is not None]
    nifty = live.get("^NSEI")
    out = {
        "id": p.id, "name": p.name, "kind": p.kind, "created_at": _iso(p.created_at), "settings": {k: v for k, v in (p.settings or {}).items() if k != "log"},
        "starting_cash": p.starting_cash, "cash": round(p.cash, 2), "holdings_value": round(value, 2), "invested": round(invested, 2),
        "total_value": round(total, 2), "total_pnl": round(total - p.starting_cash, 2), "total_return_pct": round(100 * (total / p.starting_cash - 1), 3),
        "unrealized_pnl": round(value - invested, 2), "realized_pnl": round(realized, 2), "charges_paid": round(paid, 2), "day_pnl": round(day_pnl, 2),
        "closed_trades": len(sells), "win_rate": round(sum(1 for o in sells if o.realized_pnl > 0) / len(sells), 3) if sells else None,
        "benchmark": {
            "symbol": "^NSEI", "start": p.benchmark_start, "now": nifty.price if nifty else None,
            "return_pct": round(100 * (nifty.price / p.benchmark_start - 1), 3) if nifty and p.benchmark_start else None,
        },
        "holdings": holdings, "orders": [order_out(o) for o in rows],
        "pending": sum(1 for o in rows if o.status == "pending"),
    }
    if p.kind == "signals":
        out["signal_log"] = (p.settings or {}).get("log", [])[:50]
    return out

