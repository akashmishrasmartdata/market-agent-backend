"""
Swing and positional trading: the strategies whose holding is "swing" (daily bars, held for days). They run inside each
live trader beside its intraday book, never squared off at 15:20.

  - Each evening, 10 minutes after the close, every chosen swing strategy is checked on the daily bars of the most
    traded stocks (by the 20-day turnover). A signal on the day's finished bar becomes an order for the next session.
  - Two minutes after the next open the order is filled at the live price plus slippage (paper), unless the price
    opened past the stop or the target, or the reward-to-risk fell below the strategy's least.
  - In the session, every minute, open positions are checked against their stop and target at the live price.
  - Each evening the trailing stop moves on the day's bar, and the strategy's exit rule or the holding limit
    (max_hold_days trading days) closes the position at the next open.

Delivery trades: shares bought and held (long only; India does not allow holding a short overnight in cash), with
delivery charges (STT on both sides, the depository charge on the sale, no brokerage). Paper only: real delivery orders
are not sent, whatever the execution setting. Positions are trading_trades rows with timeframe 1d, so the trade list,
the learner and the portfolio view see them; a closed one is reviewed and filed for the learner like an intraday trade.
"""

from __future__ import annotations

import asyncio
import logging
import math
from datetime import date, datetime, timezone
from typing import Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import select

from .. import db
from . import costs, learning, regime as regimes, store
from . import strategy as strategies
from .indicators import Frame, snapshot
from .views import IST, ist_date, ist_minute

logger = logging.getLogger("trading.swing")

EVAL_AFTER_CLOSE = 10 * 60  # seconds after the close: the day's bar is final
ENTER_AFTER_OPEN = 2 * 60  # seconds after the open: the opening auction has settled
WATCH_SECONDS = 60
MIN_BARS = 120


class SwingSettings(BaseModel):
    enabled: bool = Field(default=False, description="Run the swing strategies (daily bars, held for days, delivery charges; paper only)")
    strategies: List[str] = Field(default_factory=lambda: list(strategies.SWING_BUILTINS), max_length=50)
    capital_pct: float = Field(default=30.0, ge=5, le=100, description="Most of the capital held in swing positions, %")
    max_positions: int = Field(default=5, ge=1, le=30)
    universe: int = Field(default=80, ge=10, le=300, description="The most traded stocks checked each evening")


def _f(x, d: int = 2) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, d) if math.isfinite(x) else None


def daily_bars(c) -> List[list]:
    """A Candles object (daily) as [[midnight IST epoch, o, h, l, c, v]]."""
    out = []
    for k, d in enumerate(c.dates):
        t = int(datetime(d.year, d.month, d.day, tzinfo=IST).timestamp())
        out.append([t, float(c.open[k]), float(c.high[k]), float(c.low[k]), float(c.close[k]), float(c.volume[k] or 0)])
    return out


class SwingDesk:
    """One trader's swing positions and next-open orders. Its state lives in the trader's state (state['swing']) and in
    the trading_trades rows of its positions."""

    def __init__(self, trader) -> None:
        self.tr = trader
        self.positions: Dict[str, dict] = {}  # trade id -> position
        self.orders: List[dict] = []  # entries and exits for the next open
        self.last: dict = {}  # the last evening check: when, what was checked, signals, problems
        self._task: Optional[asyncio.Task] = None
        self._watched = 0.0

    @property
    def cfg(self) -> SwingSettings:
        return self.tr.cfg.swing

    # --- state ---------------------------------------------------------------------------------------------------

    async def load(self) -> None:
        st = self.tr.state.get("swing") or {}
        self.orders = list(st.get("orders") or [])
        self.last = dict(st.get("last") or {})
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingTrade).where(
                db.TradingTrade.agent_id == self.tr.agent_id, db.TradingTrade.mode == self.tr.mode, db.TradingTrade.status == "open", db.TradingTrade.timeframe == "1d",
            ))).scalars().all()
        for t in rows:
            self.positions[t.id] = {
                "id": t.id, "strategy_id": t.strategy_id, "strategy_name": t.strategy_name, "symbol": t.symbol, "key": t.trade_key, "sector": t.sector,
                "qty": t.qty, "entry": t.entry_price, "stop": t.stop, "target": t.target, "cur_stop": t.cur_stop, "risk_rupees": t.risk_rupees,
                "entry_charges": t.entry_charges, "entry_ts": db.aware(t.entry_time).timestamp(), "track": dict(t.track or {}), "decision": dict(t.decision or {}),
            }

    def _persist(self) -> None:
        self.tr.state["swing"] = {"orders": self.orders, "last": self.last}
        self.tr._save()

    def notional(self) -> float:
        return sum(p["entry"] * p["qty"] for p in self.positions.values())

    def mtm(self) -> float:
        return sum(((p["track"].get("last") or p["entry"]) - p["entry"]) * p["qty"] for p in self.positions.values())

    # --- the loop ------------------------------------------------------------------------------------------------

    async def step(self, now: float, open_ts: float, close_ts: float) -> None:
        """Called by the trader's step. Quick: the evening check runs in the background."""
        if self.tr.replay:
            return
        if not self.cfg.enabled and not self.positions and not self.orders:
            return
        if self.orders and open_ts + ENTER_AFTER_OPEN <= now < close_ts:
            await self._fill_orders(now)
        if self.positions and open_ts <= now < close_ts and now - self._watched >= WATCH_SECONDS:
            self._watched = now
            await self._watch(now)
        day = ist_date(now).isoformat()
        if now >= close_ts + EVAL_AFTER_CLOSE and self.last.get("day") != day and (self._task is None or self._task.done()):
            self.last = {"day": day, "running": True}
            self._task = asyncio.create_task(self._evening_safe(now, day))

    async def _evening_safe(self, now: float, day: str) -> None:
        try:
            await self.evening(now, day)
        except Exception as exc:  # noqa: BLE001 - tomorrow's check runs again
            logger.exception("swing evening check failed")
            self.last = {"day": day, "error": str(exc)[:300], "at": now}
            await self.tr.event("error", f"The swing check could not run ({exc}); it runs again after tomorrow's close.")
        self._persist()

    # --- the evening check ---------------------------------------------------------------------------------------

    async def _strategies(self) -> Dict[str, tuple]:
        rows = await store.load_strategies(self.cfg.strategies)
        out = {}
        for sid, r in rows.items():
            try:
                sd = strategies.parse(r.definition)
            except strategies.StrategyError:
                continue
            if sd.swing and not sd.own_book:  # own_book: the strategy trial's paper book (trial.py), not this desk
                out[sid] = (r, sd)
        return out

    async def _frame(self, market, sym: str, today: date) -> Optional[Frame]:
        c = await market.candles(f"{sym}.NS")
        bars = daily_bars(c)
        if hasattr(market, "today_bar"):
            tb = await market.today_bar(f"{sym}.NS")
            if tb and bars and tb[0] > bars[-1][0]:
                bars.append(tb)
        if len(bars) < MIN_BARS:
            return None
        if datetime.fromtimestamp(bars[-1][0], IST).date() != today:
            return None  # today's bar is missing: a signal on yesterday's bar would be a day late
        return Frame(bars, strategies.DAY_MINUTES, sym)

    async def evening(self, now: float, day: str) -> None:
        tr = self.tr
        today = date.fromisoformat(day)
        market = tr.view.market
        strats = await self._strategies() if self.cfg.enabled else {}
        held = {p["symbol"] for p in self.positions.values()}
        members = await tr.view.members()
        stats = tr._stats or {}
        ranked = sorted(members, key=lambda m: -float((stats.get(m.key) or {}).get("turnover_cr") or 0))
        pick = [m for m in ranked[: self.cfg.universe]]
        by_sym = {m.symbol: m for m in members}
        for s in held:
            if s in by_sym and by_sym[s] not in pick:
                pick.append(by_sym[s])
        frames: Dict[str, Frame] = {}
        problems: List[str] = []
        sem = asyncio.Semaphore(4)

        async def one(m) -> None:
            async with sem:
                try:
                    f = await self._frame(market, m.symbol, today)
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"{m.symbol}: {str(exc)[:80]}")
                    return
                if f is not None:
                    frames[m.symbol] = f

        await asyncio.gather(*(one(m) for m in pick))

        # The market's tags on the Nifty's daily bars (strong, momentum, quiet) and today's live ones.
        tags: List[str] = []
        try:
            c = await market.candles("^NSEI")
            nb = daily_bars(c)
            if len(nb) >= MIN_BARS:
                nf = Frame(nb, strategies.DAY_MINUTES, "^NSEI")
                tags = list(regimes.tag_series(nf)[-1])
        except Exception as exc:  # noqa: BLE001
            problems.append(f"Nifty 50: {str(exc)[:80]}")
        tags = sorted(set(tags) | {t for t in (tr.regime.get("tags") or []) if t in regimes.LIVE_TAGS})

        # Open positions: trail the stop on today's bar; the exit rule or the holding limit closes at the next open.
        exits = []
        for p in list(self.positions.values()):
            f = frames.get(p["symbol"])
            sd = (strats.get(p["strategy_id"]) or (None, None))[1] or await self._sd_of(p["strategy_id"])
            if f is None or sd is None:
                continue
            i = f.n - 1
            risk = max(p["entry"] - p["stop"], 1e-9)
            best = max(float(p["track"].get("best") or p["entry"]), float(f.high[i]))
            p["track"]["best"] = best
            atr = f.get("atr", {"period": 14})
            new_stop = sd.trail(f, i, "long", p["entry"], p["cur_stop"], risk, best, float(atr[i]) if np.isfinite(atr[i]) else risk)
            if new_stop > p["cur_stop"]:
                p["cur_stop"] = round(new_stop, 2)
                await self._save_row(p)
            days = int(np.sum(f.t >= int(datetime.fromtimestamp(p["entry_ts"], IST).replace(hour=0, minute=0, second=0, microsecond=0).timestamp())))
            p["days"] = days
            ex = sd.exit_signal(f, "long")
            why = "exit rule" if ex is not None and ex[i] else ("time" if days >= sd.max_hold_days else None)
            if why and not any(o["kind"] == "exit" and o["trade_id"] == p["id"] for o in self.orders):
                self.orders.append({"kind": "exit", "trade_id": p["id"], "symbol": p["symbol"], "why": why, "day": day})
                exits.append(f"{p['symbol']} ({why})")

        # New signals on today's bar.
        signals = []
        blocked = tr.gov.block(tr.agent_id, now)
        if strats and not tr.killed and not tr.paused and not blocked:
            for sid, (r, sd) in strats.items():
                if r.status != "active":
                    continue
                why_tags = sd.tags_block(tags)
                for sym, f in frames.items():
                    if sym in held or any(o["kind"] == "entry" and o["symbol"] == sym for o in self.orders):
                        continue
                    sig = sd.signals(f)
                    if not sig["long"][f.n - 1]:
                        continue
                    i = f.n - 1
                    entry = float(f.close[i])
                    stop, target, lv = sd.levels(f, i, "long", entry)
                    row = {"strategy_id": sid, "strategy_name": r.name, "symbol": sym, "close": _f(entry), "stop": _f(stop), "target": _f(target)}
                    if why_tags:
                        row["skipped"] = why_tags
                    elif stop is None or stop >= entry:
                        row["skipped"] = lv or "no stop"
                    elif (target - entry) < sd.min_rr * (entry - stop) * 0.999:
                        row["skipped"] = "reward-to-risk below the strategy's least"
                    else:
                        verdict = (r.backtest or {}).get("verdict")
                        row.update({"validated": verdict == "validated", "verdict": verdict, "rules": sd.rules_text(), "snapshot": snapshot(f, i),
                                    "atr_pct": _f(f.get("natr", {"period": 14})[i])})
                    signals.append(row)
            ranked_sig = [s for s in signals if "skipped" not in s]
            ranked_sig.sort(key=lambda s: (not s["validated"], -((s["target"] - s["close"]) / max(s["close"] - s["stop"], 1e-9))))
            room = self.cfg.max_positions - len(self.positions) - sum(1 for o in self.orders if o["kind"] == "entry")
            for s in ranked_sig:
                if room <= 0:
                    s["skipped"] = "no room: the most swing positions are held or ordered"
                    continue
                if not s["validated"] and tr.cfg.unvalidated == "off":
                    s["skipped"] = f"not validated ({s['verdict'] or 'never backtested'}); unvalidated strategies are off"
                    continue
                self.orders.append({"kind": "entry", "day": day, **{k: s[k] for k in ("strategy_id", "strategy_name", "symbol", "close", "stop", "target", "validated", "rules", "snapshot")},
                                    "key": by_sym[s["symbol"]].key if s["symbol"] in by_sym else None, "sector": by_sym[s["symbol"]].industry if s["symbol"] in by_sym else "", "tags": tags})
                s["ordered"] = True
                room -= 1
        self.last = {"day": day, "at": now, "checked": len(frames), "strategies": sorted(strats), "tags": tags, "blocked": blocked,
                     "signals": [{k: v for k, v in s.items() if k not in ("rules", "snapshot")} for s in signals][:60], "exits": exits, "problems": problems[:10]}
        ordered = [s["symbol"] for s in signals if s.get("ordered")]
        if ordered or exits:
            await tr.event("info", f"Swing check: {len(frames)} stocks on daily bars; next open buys {', '.join(ordered) or 'nothing'}"
                           + (f" and sells {', '.join(exits)}" if exits else "") + ".")

    async def _sd_of(self, sid: str) -> Optional[strategies.StrategyDef]:
        rows = await store.load_strategies([sid])
        r = rows.get(sid)
        try:
            return strategies.parse(r.definition) if r else None
        except strategies.StrategyError:
            return None

    # --- orders at the open ----------------------------------------------------------------------------------------

    async def _fill_orders(self, now: float) -> None:
        tr = self.tr
        keys = [o["key"] for o in self.orders if o["kind"] == "entry" and o.get("key")] + [self.positions[o["trade_id"]]["key"] for o in self.orders if o["kind"] == "exit" and o["trade_id"] in self.positions]
        try:
            quotes = await tr.view.quotes(list(dict.fromkeys(keys))) if keys else {}
        except Exception as exc:  # noqa: BLE001 - tried again next step
            tr.last_error = f"swing quotes: {exc}"
            return
        slip = tr.cfg.risk.slippage_bps / 10000
        keep = []
        for o in self.orders:
            if o["kind"] == "exit":
                p = self.positions.get(o["trade_id"])
                q = quotes.get(p["key"]) if p else None
                if p is None:
                    continue
                if q is None or not q.ltp:
                    keep.append(o)
                    continue
                await self.close(p, o["why"], now, float(q.ltp) * (1 - slip))
                continue
            q = quotes.get(o.get("key") or "")
            if q is None or not q.ltp:
                o["tries"] = int(o.get("tries") or 0) + 1
                if o["tries"] < 30:
                    keep.append(o)
                else:
                    await tr.event("info", f"Swing buy of {o['symbol']} dropped: no live price this morning.", o["symbol"])
                continue
            await self._enter(o, float(q.ltp) * (1 + slip), now)
        self.orders = keep
        self._persist()

    async def _enter(self, o: dict, price: float, now: float) -> None:
        tr = self.tr
        stop, target = float(o["stop"]), float(o["target"])
        sd = await self._sd_of(o["strategy_id"])
        min_rr = sd.min_rr if sd else 1.5
        if price <= stop or price >= target:
            await tr.event("info", f"Swing buy of {o['symbol']} skipped: it opened at ₹{price:,.2f}, past the {'stop' if price <= stop else 'target'}.", o["symbol"])
            return
        risk = price - stop
        if (target - price) < min_rr * risk * 0.9:
            await tr.event("info", f"Swing buy of {o['symbol']} skipped: the open (₹{price:,.2f}) left too little reward for the risk.", o["symbol"])
            return
        stopped = ("the kill switch is on" if tr.killed else "the trader is paused" if tr.paused
                   else (tr.state.get("suspended") or {}).get("reason") or tr.gov.block(tr.agent_id, now))
        if stopped:
            await tr.event("info", f"Swing buy of {o['symbol']} skipped: new trades are stopped ({stopped}).", o["symbol"])
            return
        cap = tr.capital()
        budget = cap * self.cfg.capital_pct / 100 - self.notional()
        size = (0.5 if not o.get("validated") else 1.0)
        qty = int(cap * tr.cfg.risk.risk_per_trade_pct / 100 * size / risk)
        qty = min(qty, int(cap * tr.cfg.risk.max_position_pct / 100 / price), int(max(budget, 0) / price))
        if qty < 1:
            await tr.event("info", f"Swing buy of {o['symbol']} skipped: no room in the swing budget ({self.cfg.capital_pct:g}% of capital).", o["symbol"])
            return
        # The portfolio limits across all traders, on the books as they are now; the buy holds its room until it is on the book.
        idem = f"swing:{o['strategy_id']}:{o['symbol']}:{o['day']}"
        if getattr(tr, "portfolio", None) is not None:
            try:
                full = tr.gov.portfolio_room(tr.portfolio(), extra=price * qty)
            except Exception as exc:  # noqa: BLE001 - fail closed: no new swing buy while the portfolio limits cannot be checked
                failed = getattr(tr, "_portfolio_failed", None)
                full = failed(exc) if failed is not None else f"the portfolio limits could not be checked ({type(exc).__name__}: {exc})"
            if full:
                await tr.event("info", f"Swing buy of {o['symbol']} skipped: no room in the portfolio limits ({full}).", o["symbol"])
                return
        entering = getattr(tr, "entering", None)
        if entering is not None:
            entering[idem] = price * qty
        try:
            entry_fees = costs.charges("equity_delivery", "buy", price * qty)["total"]
            decision = {"holding": "swing", "rules": o.get("rules"), "snapshot": o.get("snapshot"), "tags": o.get("tags"), "signal_day": o["day"], "signal_close": o["close"],
                        "validated": o.get("validated"), "size_factor": size, "regime": tr.regime.get("regime")}
            row = db.TradingTrade(
                agent_id=tr.agent_id, mode=tr.mode, idem_key=idem, status="open", strategy_id=o["strategy_id"],
                strategy_name=o["strategy_name"], timeframe="1d", symbol=o["symbol"], underlying=o["symbol"], sector=o.get("sector") or "", instrument="equity",
                trade_key=o["key"], watch_key=o["key"], side="long", qty=qty, lot=1, entry_price=round(price, 4), watch_entry=round(price, 4), stop=stop, target=target,
                cur_stop=stop, margin=round(price * qty, 2), risk_rupees=round(risk * qty, 2), entry_charges=round(entry_fees, 2),
                entry_time=datetime.fromtimestamp(now, timezone.utc), track={"best": price, "last": price}, decision=decision,
            )
            async with db.sessions()() as s:
                s.add(row)
                try:
                    await s.commit()
                except Exception:  # noqa: BLE001 - the same signal was already taken (a restart)
                    await s.rollback()
                    return
                tid = row.id
            self.positions[tid] = {"id": tid, "strategy_id": o["strategy_id"], "strategy_name": o["strategy_name"], "symbol": o["symbol"], "key": o["key"], "sector": o.get("sector") or "",
                                   "qty": qty, "entry": price, "stop": stop, "target": target, "cur_stop": stop, "risk_rupees": risk * qty, "entry_charges": entry_fees,
                                   "entry_ts": now, "track": {"best": price, "last": price}, "decision": decision}
            await tr.event("trade", f"Swing buy: {qty} {o['symbol']} at ₹{price:,.2f} (stop ₹{stop:,.2f}, target ₹{target:,.2f}; {o['strategy_name']}).", o["symbol"])
        finally:
            if entering is not None:
                entering.pop(idem, None)

    # --- watching and closing ---------------------------------------------------------------------------------------

    async def _watch(self, now: float) -> None:
        tr = self.tr
        try:
            quotes = await tr.view.quotes([p["key"] for p in self.positions.values()])
        except Exception as exc:  # noqa: BLE001
            tr.last_error = f"swing quotes: {exc}"
            return
        slip = tr.cfg.risk.slippage_bps / 10000
        for p in list(self.positions.values()):
            q = quotes.get(p["key"])
            if q is None or not q.ltp:
                continue
            px = float(q.ltp)
            tk = p["track"]
            tk["last"] = px
            risk = max(p["entry"] - p["stop"], 1e-9)
            tk["mfe_r"] = round(max(float(tk.get("mfe_r") or 0), (px - p["entry"]) / risk), 3)
            tk["mae_r"] = round(min(float(tk.get("mae_r") or 0), (px - p["entry"]) / risk), 3)
            tk["best"] = max(float(tk.get("best") or p["entry"]), px)
            if px <= p["cur_stop"]:
                await self.close(p, "trailing stop" if p["cur_stop"] > p["stop"] else "stop", now, px * (1 - slip))
            elif px >= p["target"]:
                await self.close(p, "target", now, px * (1 - slip))

    async def _save_row(self, p: dict) -> None:
        async with db.sessions()() as s:
            t = await s.get(db.TradingTrade, p["id"])
            if t is not None:
                t.cur_stop, t.track = p["cur_stop"], dict(p["track"])
                await s.commit()

    async def close(self, p: dict, reason: str, now: float, price: float) -> None:
        tr = self.tr
        qty = p["qty"]
        gross = (price - p["entry"]) * qty
        fees = costs.round_trip("equity_delivery", "long", p["entry"] * qty, price * qty)
        net = gross - fees
        r = net / p["risk_rupees"] if p["risk_rupees"] else 0.0
        days = max(1, (ist_date(now) - ist_date(p["entry_ts"])).days)
        sample = {
            "trade_id": p["id"], "strategy": p["strategy_id"], "side": "long", "regime": p["decision"].get("regime"), "snapshot": p["decision"].get("snapshot"),
            "symbol": p["symbol"], "sector": p["sector"], "r": round(r, 4), "timeframe": "1d", "entry_minute": ist_minute(p["entry_ts"]),
            "mfe_r": p["track"].get("mfe_r"), "mae_r": p["track"].get("mae_r"), "exit_reason": reason, "charges": round(fees, 2), "risk_rupees": round(p["risk_rupees"], 2),
            "minutes": None, "days": days, "cost_r": round(fees / p["risk_rupees"], 4) if p["risk_rupees"] else None, "net": round(net, 2), "instrument": "equity",
            "holding": "swing", "day": ist_date(p["entry_ts"]).isoformat(),
        }
        rv = learning.review(sample, tr.learner)
        async with db.sessions()() as s:
            t = await s.get(db.TradingTrade, p["id"])
            if t is not None:
                t.status, t.exit_price, t.exit_time, t.exit_reason = "closed", round(price, 4), datetime.fromtimestamp(now, timezone.utc), reason
                t.gross, t.charges, t.net, t.r, t.track, t.review, t.cur_stop = round(gross, 2), round(fees, 2), round(net, 2), round(r, 4), dict(p["track"]), rv, p["cur_stop"]
                await s.commit()
        self.positions.pop(p["id"], None)
        tr.realized += net
        await store.add_samples([sample], "live", p["strategy_id"], tr.agent_id)
        await tr.event("trade", f"Swing sell: {qty} {p['symbol']} at ₹{price:,.2f} ({reason}, {days} day{'s' if days != 1 else ''}): ₹{net:,.2f} after charges ({r:+.2f}R).", p["symbol"])

    async def close_all(self, reason: str, now: float) -> int:
        """The kill switch and Stop: every swing holding sold now (at the latest price; the last one seen when there
        is none) and every waiting swing order dropped."""
        self.orders = []
        n = len(self.positions)
        if self.positions:
            try:
                quotes = await self.tr.view.quotes([p["key"] for p in self.positions.values()])
            except Exception:  # noqa: BLE001 - sold at the last prices seen
                quotes = {}
            slip = self.tr.cfg.risk.slippage_bps / 10000
            for p in list(self.positions.values()):
                q = quotes.get(p["key"])
                px = float(q.ltp) if q is not None and q.ltp else float(p["track"].get("last") or p["entry"])
                await self.close(p, reason, now, px * (1 - slip))
        self._persist()
        return n

    async def exit_now(self, trade_id: str) -> dict:
        """A manual exit at the live price (in session)."""
        p = self.positions.get(trade_id)
        if p is None:
            raise KeyError(trade_id)
        quotes = await self.tr.view.quotes([p["key"]])
        q = quotes.get(p["key"])
        if q is None or not q.ltp:
            raise ValueError(f"no live price for {p['symbol']}: try again in the session")
        await self.close(p, "manual", self.tr.view.now(), float(q.ltp) * (1 - self.tr.cfg.risk.slippage_bps / 10000))
        return {"closed": trade_id}

    def cancel_order(self, symbol: str) -> bool:
        before = len(self.orders)
        self.orders = [o for o in self.orders if o["symbol"] != symbol]
        self._persist()
        return len(self.orders) < before

    def snapshot(self) -> dict:
        return {
            "enabled": self.cfg.enabled, "settings": self.cfg.model_dump(), "notional": round(self.notional(), 2), "mtm": round(self.mtm(), 2),
            "positions": [{"id": p["id"], "symbol": p["symbol"], "strategy": p["strategy_name"], "qty": p["qty"], "entry": _f(p["entry"]), "stop": _f(p["stop"]),
                           "cur_stop": _f(p["cur_stop"]), "target": _f(p["target"]), "last": _f(p["track"].get("last")),
                           "pnl": _f(((p["track"].get("last") or p["entry"]) - p["entry"]) * p["qty"]), "days": p.get("days"),
                           "entry_time": p["entry_ts"], "mfe_r": p["track"].get("mfe_r"), "mae_r": p["track"].get("mae_r")} for p in self.positions.values()],
            "orders": [{k: v for k, v in o.items() if k not in ("rules", "snapshot")} for o in self.orders],
            "last_check": self.last,
        }
