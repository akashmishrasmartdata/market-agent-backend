"""
Runs the trading agents: one live loop per running agent (started again after a restart, with its open positions),
the controls (start, pause, resume, stop, kill switch) and the replays of past days.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select

from .. import db
from ..market import symbols as symbols_mod
from . import store
from .engine import Trader, TraderConfig
from .governance import Governance
from .meta import MetaModel
from .views import IST, LiveView, ReplayView

logger = logging.getLogger("trading.manager")


class TradingError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class ReplayParams(BaseModel):
    day: date
    symbols: List[str] = Field(default_factory=list, max_length=500, description="NSE symbols (RELIANCE); empty = the Nifty 50")
    index: bool = Field(default=True, description="Also trade Nifty / Bank Nifty (their futures, in a replay)")
    models: bool = Field(default=False, description="Ask LightGBM / XGBoost about every signal (slower: a few seconds a signal)")

    @field_validator("day")
    @classmethod
    def past(cls, v: date) -> date:
        today = datetime.now(IST).date()
        if v >= today:
            raise ValueError("a replay is of a past session (today's is traded live)")
        if v < today - timedelta(days=330):
            raise ValueError("Upstox serves 1-minute bars of about the last year")
        if v.weekday() >= 5:
            raise ValueError(f"{v.isoformat()} is a weekend")
        return v


class TradingManager:
    def __init__(self, services) -> None:
        self.services = services
        self.cache = store.Cache()
        self.meta = MetaModel(services.ml, self.cache)
        self.live: Dict[str, Trader] = {}
        self.tasks: Dict[str, asyncio.Task] = {}
        self.replays: Dict[str, dict] = {}
        self.replay_tasks: Dict[str, asyncio.Task] = {}
        self.gov = Governance(self.cache)
        self._gov_ready = False

    async def ready(self) -> None:
        """The safety settings (global kill switch, limits, breakers, live permissions) loaded once."""
        if not self._gov_ready:
            await self.gov.load()
            self._gov_ready = True

    def books(self) -> List[dict]:
        """Every live trader's book, for the portfolio limits and the portfolio view."""
        out = []
        for tr in self.live.values():
            b = tr.book()
            out.append({"agent_id": tr.agent_id, "name": tr.name, "capital": b.capital, "equity": b.equity, "day_pnl": b.equity - b.day_start_equity,
                        "open": len(tr.positions) + len(tr.swing.positions), "exposure": sum(p.entry_price * p.qty for p in tr.positions.values()) + tr.swing.notional()})
        return out

    # --- what is possible ----------------------------------------------------------------------------------------------

    def live_problem(self) -> Optional[str]:
        m = self.services.market
        if not hasattr(m, "full_quotes"):
            return "live paper trading needs Upstox's live quotes: put UPSTOX_ACCESS_TOKEN in Backend/.env and restart the backend"
        return None

    async def _agent(self, agent_id: str) -> db.TradingAgent:
        async with db.sessions()() as s:
            a = await s.get(db.TradingAgent, agent_id)
        if a is None:
            raise TradingError("no such trading agent", 404)
        return a

    async def _set(self, agent_id: str, **fields) -> None:
        async with db.sessions()() as s:
            a = await s.get(db.TradingAgent, agent_id)
            if a is not None:
                for k, v in fields.items():
                    setattr(a, k, v)
                await s.commit()

    def _saver(self, agent_id: str):
        async def save(state: dict) -> None:
            try:
                await self._set(agent_id, state=store.clean(state))
            except Exception:  # noqa: BLE001 - retried at the next save
                logger.exception("could not save the trading state")

        return save

    # --- the live loops --------------------------------------------------------------------------------------------------

    async def start_all(self) -> None:
        await self.ready()
        if self.live_problem() or self.gov.s.kill_all:
            return
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingAgent).where(db.TradingAgent.status.in_(["running", "paused"])))).scalars().all()
        for a in rows:
            try:
                await self._launch(a)
            except Exception:  # noqa: BLE001 - one agent's problem must not stop the others
                logger.exception("could not restart trading agent %s", a.id)

    async def _launch(self, a: db.TradingAgent) -> Trader:
        if a.id in self.live:
            return self.live[a.id]
        cfg = TraderConfig.model_validate(a.settings)
        view = LiveView(self.services.market, getattr(self.services, "options", None), self.cache)
        tr = Trader(a.id, a.name, cfg, view, self.services, self.cache, self.meta, state=dict(a.state or {}), on_state=self._saver(a.id),
                    governance=self.gov, portfolio=self.books)
        tr.paused = a.status == "paused"
        await tr.load()
        self.live[a.id] = tr
        self.tasks[a.id] = asyncio.create_task(self._loop(tr), name=f"trader-{a.id[:8]}")
        return tr

    async def _loop(self, tr: Trader) -> None:
        try:
            async with tr.lock:
                await tr.recover()
        except Exception:  # noqa: BLE001
            logger.exception("recovery failed")
        last_err = None
        while True:
            try:
                async with tr.lock:
                    await tr.step()
                last_err = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a network or database blip must not end the agent
                logger.exception("trading step failed")
                msg = f"{type(exc).__name__}: {exc}"[:300]
                tr.last_error = msg
                if msg != last_err:
                    last_err = msg
                    await tr.event("error", f"A step failed ({msg}); the agent keeps running and retries.")
            now = tr.view.now()
            sess = tr._session.get(datetime.fromtimestamp(now, IST).date())
            in_session = bool(sess and sess[0] - 3600 <= now <= sess[1] + 1800)
            await asyncio.sleep(tr.cfg.monitor_seconds if tr.positions else (5 if in_session else 30))

    async def _stop_loop(self, agent_id: str) -> None:
        t = self.tasks.pop(agent_id, None)
        if t:
            t.cancel()
            await asyncio.gather(t, return_exceptions=True)
        tr = self.live.pop(agent_id, None)
        if tr:
            await asyncio.gather(*tr._tasks, return_exceptions=True)

    async def shutdown(self) -> None:
        for aid in list(self.tasks):
            await self._stop_loop(aid)
        for t in self.replay_tasks.values():
            t.cancel()
        await asyncio.gather(*self.replay_tasks.values(), return_exceptions=True)

    # --- controls --------------------------------------------------------------------------------------------------------

    async def start(self, agent_id: str) -> dict:
        problem = self.live_problem()
        if problem:
            raise TradingError(problem, 409)
        await self.ready()
        if self.gov.s.kill_all:
            raise TradingError(f"the global kill switch is on ({self.gov.s.kill_reason}): release it on the Safety page first", 409)
        a = await self._agent(agent_id)
        if a.status == "killed":
            raise TradingError("the kill switch is on: resume the agent first (it starts with no open positions)", 409)
        await self._set(agent_id, status="running")
        a.status = "running"
        tr = self.live.get(agent_id) or await self._launch(a)
        tr.paused = False
        await tr.event("system", "Started: scanning the market and paper trading by its rules")
        await self.gov.audit("start", agent_id, f"{a.name} started")
        return {"status": "running"}

    async def pause(self, agent_id: str) -> dict:
        await self._agent(agent_id)
        await self._set(agent_id, status="paused")
        tr = self.live.get(agent_id)
        if tr:
            tr.paused = True
            await tr.event("system", "Paused: no new trades; open positions are still managed to their exits")
        await self.gov.audit("pause", agent_id, "paused")
        return {"status": "paused"}

    async def resume(self, agent_id: str) -> dict:
        a = await self._agent(agent_id)
        tr = self.live.get(agent_id)
        if tr:
            async with tr.lock:
                tr.killed = False
                tr.paused = False
                tr.state["killed"] = False
                tr.state["suspended"] = None
                tr._save(force=True)
            await tr.event("system", "Resumed: the kill switch and any suspension are cleared")
        else:
            st = dict(a.state or {})
            st.update({"killed": False, "suspended": None})
            await self._set(agent_id, state=st)
        await self._set(agent_id, status="running" if tr else "stopped")
        await self.gov.audit("resume", agent_id, "kill switch and suspension cleared")
        return {"status": "running" if tr else "stopped"}

    async def stop(self, agent_id: str) -> dict:
        """Closes every open position at the market and stops the agent."""
        await self._agent(agent_id)
        tr = self.live.get(agent_id)
        closed = 0
        if tr:
            async with tr.lock:
                closed = await tr.kill()
                tr.killed = False
                tr.state["killed"] = False
                tr._save(force=True)
            await tr.event("system", f"Stopped{f': {closed} open position(s) closed at the market' if closed else ''}")
            await self._stop_loop(agent_id)
        await self._set(agent_id, status="stopped")
        await self.gov.audit("stop", agent_id, f"stopped; {closed} position(s) closed")
        return {"status": "stopped", "closed": closed}

    async def kill(self, agent_id: str) -> dict:
        """The kill switch: every position closed now, no new trade until resumed."""
        await self._agent(agent_id)
        tr = self.live.get(agent_id)
        closed = 0
        if tr:
            async with tr.lock:
                closed = await tr.kill()
            await tr.event("risk", f"KILL SWITCH: {closed} position(s) closed at the market; no new trades until resumed")
        await self._set(agent_id, status="killed")
        await self.gov.audit("kill", agent_id, f"kill switch: {closed} position(s) closed")
        return {"status": "killed", "closed": closed}

    async def apply_settings(self, agent_id: str, cfg: TraderConfig, name: Optional[str] = None) -> None:
        tr = self.live.get(agent_id)
        if tr:
            async with tr.lock:
                tr.cfg = cfg
                if name:
                    tr.name = name
                tr._strats_at = 0
                tr._futs_day = None
            await tr.event("system", "Settings changed (they apply from the next scan)")
        await self.gov.audit("settings", agent_id, "settings changed" + (f" (name: {name})" if name else ""), {"risk": cfg.risk.model_dump(), "execution": cfg.execution.model_dump()})

    # --- the global kill switch and hand-made changes ------------------------------------------------------------------

    async def kill_all(self, reason: str) -> dict:
        await self.ready()
        await self.gov.kill_all(reason)
        closed = 0
        for aid, tr in list(self.live.items()):
            async with tr.lock:
                closed += await tr.kill()
            await tr.event("risk", f"GLOBAL KILL SWITCH ({reason or 'no reason given'}): positions closed at the market; no new trades")
            await self._set(aid, status="killed")
        return {"kill_all": True, "closed": closed, "traders": len(self.live)}

    async def release_all(self) -> dict:
        await self.ready()
        await self.gov.release_all()
        return {"kill_all": False, "note": "each trader stays stopped or killed until you resume / start it"}

    def _live_trader(self, agent_id: str) -> Trader:
        tr = self.live.get(agent_id)
        if tr is None:
            raise TradingError("that trader is not running", 409)
        return tr

    async def manual_exit(self, agent_id: str, trade_id: str, fraction: float) -> dict:
        tr = self._live_trader(agent_id)
        async with tr.lock:
            try:
                res = await tr.manual_exit(trade_id, fraction)
            except KeyError as exc:
                raise TradingError(str(exc).strip("'"), 404) from None
            except ValueError as exc:
                raise TradingError(str(exc)) from None
        await self.gov.audit("manual_exit", agent_id, f"trade {trade_id[:8]}: {'closed' if fraction >= 0.999 else f'{fraction:.0%} closed'} by hand", {"trade_id": trade_id})
        return res

    async def modify_position(self, agent_id: str, trade_id: str, stop: Optional[float], target: Optional[float]) -> dict:
        tr = self._live_trader(agent_id)
        async with tr.lock:
            try:
                res = await tr.modify_position(trade_id, stop, target)
            except KeyError as exc:
                raise TradingError(str(exc).strip("'"), 404) from None
            except ValueError as exc:
                raise TradingError(str(exc)) from None
        await self.gov.audit("modify_position", agent_id, f"trade {trade_id[:8]}: stop {res['stop']}, target {res['target']}", {"trade_id": trade_id})
        return res

    async def cancel_order(self, agent_id: str, order_id: str) -> dict:
        tr = self._live_trader(agent_id)
        async with tr.lock:
            ok = await tr.cancel_order(order_id, "cancelled by hand")
        if not ok:
            raise TradingError("that order is not waiting (filled, cancelled or expired already)", 404)
        await self.gov.audit("cancel_order", agent_id, f"order {order_id[:8]} cancelled by hand")
        return {"cancelled": True}

    async def modify_order(self, agent_id: str, order_id: str, limit: float) -> dict:
        tr = self._live_trader(agent_id)
        async with tr.lock:
            try:
                res = await tr.modify_order(order_id, limit)
            except KeyError as exc:
                raise TradingError(str(exc).strip("'"), 404) from None
            except ValueError as exc:
                raise TradingError(str(exc)) from None
        await self.gov.audit("modify_order", agent_id, f"order {order_id[:8]}: limit {limit:,.2f}")
        return res

    def snapshot(self, agent_id: str) -> Optional[dict]:
        tr = self.live.get(agent_id)
        return tr.snapshot() if tr else None

    def decisions(self, agent_id: str, limit: int = 100) -> List[dict]:
        tr = self.live.get(agent_id)
        return list(tr.decisions)[:limit] if tr else []

    def watchlist(self, agent_id: str) -> dict:
        tr = self.live.get(agent_id)
        if not tr:
            return {"rows": [], "scan": {}}
        return {"rows": tr.rows, "scan": tr.scan_info, "regime": tr.regime}

    # --- replays ---------------------------------------------------------------------------------------------------------

    async def replay(self, agent_id: str, p: ReplayParams) -> dict:
        if not hasattr(self.services.market, "_get") or not hasattr(self.services.market, "index_future"):
            raise TradingError("a replay needs Upstox's past 1-minute bars (UPSTOX_ACCESS_TOKEN in Backend/.env)", 409)
        a = await self._agent(agent_id)
        busy = [r for r in self.replays.values() if r["status"] in ("loading", "running")]
        if busy:
            raise TradingError("another replay is running; wait for it to finish", 409)
        run_id = db.new_id()[:8]
        syms = [s.upper().replace(".NS", "") for s in (p.symbols or [s.replace(".NS", "") for s in symbols_mod.NIFTY50])]
        rec = {"id": run_id, "agent_id": agent_id, "agent": a.name, "day": p.day.isoformat(), "status": "loading", "progress": 0.0,
               "note": "loading the 1-minute bars", "symbols": len(syms), "index": p.index, "models": p.models, "started": time.time()}
        self.replays[run_id] = rec
        self.replay_tasks[run_id] = asyncio.create_task(self._replay(run_id, a, p, syms))
        return rec

    async def _replay(self, run_id: str, a: db.TradingAgent, p: ReplayParams, syms: List[str]) -> None:
        rec = self.replays[run_id]
        try:
            cfg = TraderConfig.model_validate(a.settings)
            cfg.use_models = p.models
            cfg.llm_mode = "off"
            if not p.index:
                cfg.index.enabled = False
            view = ReplayView(self.services.market, self.cache, p.day, syms, cfg.index.underlyings if cfg.index.enabled else [], run_id)

            def loading(done: int, total: int) -> None:
                rec["progress"] = round(0.3 * done / max(total, 1), 3)
                rec["note"] = f"loading 1-minute bars: {done} of {total}"

            info = await view.load(loading)
            rec["load"] = info
            if not info["members"] and not info["futures"]:
                raise TradingError(f"no bars for {p.day.isoformat()} (a holiday?)")
            tr = Trader(a.id, a.name, cfg, view, self.services, self.cache, self.meta, state={}, use_llm=False)
            await tr.load()
            await tr.event("system", f"Replay of {p.day.isoformat()} started: {info['members']} stocks, index futures {', '.join(info['futures']) or 'none'}")
            o, c = view.session()
            rec["status"] = "running"
            t = o + 60
            total = (c + 60 - o) / 60
            while t <= c + 60:
                view.advance(t)
                await tr.step()
                rec["progress"] = round(0.3 + 0.7 * (t - o) / 60 / total, 3)
                rec["note"] = f"at {datetime.fromtimestamp(t, IST).strftime('%H:%M')}: {tr.counts.get('trades', 0)} trades, {tr.counts.get('signals', 0)} signals"
                rec["clock"] = t
                t += 60
                await asyncio.sleep(0)
            rec["summary"] = {k: v for k, v in tr.snapshot().items() if k not in ("positions",)}
            rec["counts"] = dict(tr.counts)
            rec["errors"] = {"last": tr.last_error, "load": info.get("errors")}
            rec["status"], rec["progress"], rec["note"] = "done", 1.0, "finished"
        except asyncio.CancelledError:
            rec["status"], rec["note"] = "cancelled", "cancelled"
            raise
        except Exception as exc:  # noqa: BLE001 - the run ends with its reason
            logger.exception("replay failed")
            rec["status"], rec["note"] = "failed", str(exc)[:400]
        finally:
            rec["finished"] = time.time()
            await self.cache.put(f"replay:{run_id}", rec)
            self.replay_tasks.pop(run_id, None)

    async def replay_runs(self, agent_id: Optional[str] = None) -> List[dict]:
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingCache).where(db.TradingCache.key.like("replay:%")))).scalars().all()
        out = {r.value["id"]: r.value for r in rows if isinstance(r.value, dict) and r.value.get("id")}
        out.update(self.replays)
        runs = [r for r in out.values() if agent_id is None or r.get("agent_id") == agent_id]
        return sorted(runs, key=lambda r: -(r.get("started") or 0))
