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
from sqlalchemy import delete, select

from .. import config, db
from ..market import symbols as symbols_mod
from . import store
from .engine import NotDone, Trader, TraderConfig
from .governance import Governance
from .meta import MetaModel
from .paperrun import PaperRuns
from .optimize import Optimizer
from .discovery import Discovery
from .pipelines import RUN_FROM
from .versus import Comparisons
from ..intelligence.research import Studies
from .pipelines import Pipelines
from .views import IST, LiveView, ReplayView

MIN_STEP_SECONDS = 0.5  # a trade on a position wakes the trader at once, but it looks at most this often
LIVE_FIRST_SECONDS = 1.5  # a replay minute waits while a live trader is stepping or its next scan is this close
REPLAY_YIELD_MAX = 3.0  # ... but at most this long a minute, so a replay always finishes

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
        # Each model's own retraining pipeline (pipelines.py); a promotion or retirement reaches the live traders at once.
        self.pipelines = Pipelines(services, self.cache, self.meta, on_change=self.refresh_models)
        self._pipeline_task: Optional[asyncio.Task] = None
        # Extended paper runs: each session's health, alerts while it runs, the replay checks, the scorecard (paperrun.py).
        self.runs = PaperRuns(self, self.cache, getattr(services, "notifier", None), channels=config.TRADING_ALERT_CHANNELS)
        # AI-enhanced vs traditional: each AI layer against the plain rules on the same bars (versus.py).
        self.versus = Comparisons(services, self.cache)
        # Continuous optimisation: each strategy in use tried with a small menu of changes, chosen on older sessions and
        # checked on the newest, applied as its next version and undone if its live trades do worse (optimize.py).
        self.optimizer = Optimizer(services, self.cache, in_use=self.strategies_in_use, busy=self.paper_run_using, plan=self.live_plan)
        # Strategy research (ATPS v1.1): research runs, each candidate's shadow paper test after the close, the owner's
        # approval and rollback; a trader trades only a validated version (discovery.py).
        self.discovery = Discovery(services, self.cache, shadow_day=self.shadow_day)
        # Market intelligence studies: each engine's contribution to a strategy, each pattern's performance (studies only).
        self.intel_studies = Studies(services, self.cache)

    def strategies_in_use(self) -> List[str]:
        """The strategies the live traders use (the optimizer works through these)."""
        out: List[str] = []
        for tr in self.live.values():
            out += [s for s in tr.cfg.strategies if s not in out]
        return out

    async def paper_run_using(self, sid: str) -> Optional[str]:
        """Why a strategy must not change now: a paper run of a trader that uses it is going on (its result would mix rules)."""
        for aid, tr in self.live.items():
            if sid in tr.cfg.strategies:
                run = await self.runs.current(aid)
                if run and run.get("status") == "running":
                    return f"a paper run of {tr.name or aid} uses it"  # the page says why (one set of rules a run)
        return None

    def pipelines_running(self) -> bool:
        return bool(self.pipelines.running)

    def live_plan(self) -> Optional[dict]:
        """The running trader's trade plan settings, for the optimizer's backtests (none running: the defaults)."""
        from . import lab

        tr = next(iter(self.live.values()), None)
        return lab.plan_of(tr.cfg) if tr is not None else None

    async def refresh_models(self) -> dict:
        """The pipelines' champions in use, given to every live trader (replays never use them)."""
        champs = await self.pipelines.in_use()
        for tr in self.live.values():
            tr.champions = champs
        return champs

    def start_pipelines(self, every: float = 300.0) -> None:
        """Runs the retraining pipelines when they are due (after the close), checking every `every` seconds."""
        async def loop() -> None:
            while True:
                try:
                    await self.pipelines.tick()
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 - a failed run is recorded; the loop goes on
                    logger.exception("model pipelines tick failed")
                try:
                    if not self.pipelines_running() and not self.versus.running():
                        # one strategy at a time, after the pipelines are done for the evening and with no comparison
                        # backtesting at the same time (one CPU on the hosted server)
                        await self.optimizer.tick()
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    logger.exception("optimizer tick failed")
                try:
                    now = datetime.fromtimestamp(time.time(), IST)
                    if (now.weekday() < 5 and now.hour * 60 + now.minute >= RUN_FROM and not self.pipelines_running() and not self.versus.running()
                            and not self.optimizer.running() and not self.discovery.running()):
                        await self.discovery.tick(now.date().isoformat())  # the day's shadow paper test, once
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    logger.exception("shadow paper tick failed")
                await asyncio.sleep(every)

        if self._pipeline_task is None or self._pipeline_task.done():
            self._pipeline_task = asyncio.create_task(loop(), name="model-pipelines")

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
                        "open": len(tr.positions) + len(tr.swing.positions), "exposure": sum(p.entry_price * p.qty for p in tr.positions.values()) + tr.swing.notional(),
                        # resting limit entries and entries whose order is on its way: they take room in the portfolio limits too
                        "pending": len(tr.pending) + len(tr.entering),
                        "pending_exposure": sum(float(x.get("notional") or 0) for x in tr.pending.values()) + sum(tr.entering.values()),
                        "real": tr.real_net()})  # real positions per instrument: Upstox's account is shared by every trader
        return out

    # --- what is possible ----------------------------------------------------------------------------------------------

    def real_order_traders(self) -> List[str]:
        """Running traders whose every live gate is open now: their orders go to the broker, not to paper."""
        return [aid for aid, tr in self.live.items() if self.gov.live_status(aid, tr.cfg.execution.broker)["live"]]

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
        view = LiveView(self.services.market, getattr(self.services, "options", None), self.cache, getattr(self.services, "feed", None))
        tr = Trader(a.id, a.name, cfg, view, self.services, self.cache, self.meta, state=dict(a.state or {}), on_state=self._saver(a.id),
                    governance=self.gov, portfolio=self.books)
        tr.paused = a.status == "paused"
        tr.beat = time.time()  # starting: watched as stepping until its first step is due
        await tr.load()
        try:
            tr.champions = await self.pipelines.in_use()
        except Exception:  # noqa: BLE001 - without them the trader fits per call, as before
            logger.exception("could not read the pipelines' models")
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
            started = time.monotonic()
            try:
                async with tr.lock:
                    await tr.step()
                    await tr.sync_feed()
                tr.beat = time.time()  # the paper-run watch: the loop finished a step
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
            delay = tr.cfg.monitor_seconds if tr.positions else (5 if in_session else 30)
            nxt = tr.next_wake(now) if hasattr(tr, "next_wake") else None
            if nxt is not None:
                delay = min(delay, nxt)  # the next scan starts right after a minute ends, not a few seconds later
            wait = getattr(tr.view, "wait", None)
            if wait is None:
                await asyncio.sleep(delay)
            elif await wait(delay):  # a trade on an open position or a resting order: look now, not every few seconds
                spare = MIN_STEP_SECONDS - (time.monotonic() - started)
                if spare > 0:
                    await asyncio.sleep(spare)

    async def _stop_loop(self, agent_id: str) -> None:
        t = self.tasks.pop(agent_id, None)
        if t:
            t.cancel()
            await asyncio.gather(t, return_exceptions=True)
        tr = self.live.pop(agent_id, None)
        if tr:
            await asyncio.gather(*tr._tasks, return_exceptions=True)
            close = getattr(tr.view, "close", None)
            if close is not None:
                try:
                    await close()  # the feed lets go of its instruments
                except Exception:  # noqa: BLE001
                    logger.exception("closing the trader's feed failed")

    def start_watch(self) -> None:
        """The paper-run watch: each running trader's session health, the alerts, the replay checks."""
        self.runs.start()

    async def shutdown(self) -> None:
        await self.runs.stop()
        await self.versus.stop()
        await self.optimizer.stop()
        await self.discovery.stop()
        await self.intel_studies.stop()
        if self._pipeline_task is not None:
            self._pipeline_task.cancel()
            await asyncio.gather(self._pipeline_task, return_exceptions=True)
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
                tr.resume()
            await tr.event("system", "Resumed: the kill switch and any suspension are cleared; a limit that was reached counts again from now")
        else:
            st = dict(a.state or {})
            st.update({"killed": False, "suspended": None, "rebase_limits": True})
            await self._set(agent_id, state=st)
        await self._set(agent_id, status="running" if tr else "stopped")
        await self.gov.audit("resume", agent_id, "kill switch and suspension cleared")
        return {"status": "running" if tr else "stopped"}

    async def stop(self, agent_id: str) -> dict:
        """Closes every open position at the market and stops the agent. When a real position (or a real resting
        order) could not be closed at Upstox, the trader is not stopped: it stays on with its kill switch, trying again."""
        await self._agent(agent_id)
        tr = self.live.get(agent_id)
        closed = 0
        if tr:
            async with tr.lock:
                closed = await tr.kill()
                left = tr.stuck()
                if not left:
                    tr.killed = False
                    tr.state["killed"] = False
                tr._save(force=True)
            if left:
                await self._set(agent_id, status="killed")
                await self.gov.audit("stop", agent_id, f"not stopped: {len(left)} still open at Upstox; kill switch on", {"left": left})
                raise TradingError(f"Not stopped: {len(left)} position(s) or order(s) are still open at Upstox ({left[0]['symbol']}: {left[0]['why']}). "
                                   "The trader stays on with its kill switch and keeps trying to close them; close them in Upstox if it keeps failing.", 409)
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
        left: List[dict] = []
        if tr:
            async with tr.lock:
                closed = await tr.kill()
                left = tr.stuck()
            await tr.event("risk", f"KILL SWITCH: {closed} position(s) closed at the market; no new trades until resumed"
                           + (f"; {len(left)} still open at Upstox, tried again" if left else ""))
        await self._set(agent_id, status="killed")
        await self.gov.audit("kill", agent_id, f"kill switch: {closed} position(s) closed" + (f", {len(left)} still open at Upstox" if left else ""))
        return {"status": "killed", "closed": closed, "still_open": left}

    async def apply_settings(self, agent_id: str, cfg: TraderConfig, name: Optional[str] = None) -> None:
        tr = self.live.get(agent_id)
        if tr:
            async with tr.lock:
                tr.apply_config(cfg)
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
        left: List[dict] = []
        for aid, tr in list(self.live.items()):
            async with tr.lock:
                closed += await tr.kill()  # real positions go to Upstox though the switch shuts the gates for new real entries
                stuck = tr.stuck()
            left += [{**x, "agent_id": aid} for x in stuck]
            await tr.event("risk", f"GLOBAL KILL SWITCH ({reason or 'no reason given'}): positions closed at the market; no new trades"
                           + (f"; {len(stuck)} still open at Upstox, tried again" if stuck else ""))
            await self._set(aid, status="killed")
        return {"kill_all": True, "closed": closed, "traders": len(self.live), "still_open": left}

    async def release_all(self) -> dict:
        await self.ready()
        await self.gov.release_all()
        return {"kill_all": False, "note": "each trader stays stopped or killed until you resume / start it"}

    def _live_trader(self, agent_id: str) -> Trader:
        tr = self.live.get(agent_id)
        if tr is None:
            raise TradingError("that trader is not running", 409)
        return tr

    async def manual_exit(self, agent_id: str, trade_id: str, fraction: float, closed_in_upstox_at: Optional[float] = None) -> dict:
        tr = self._live_trader(agent_id)
        async with tr.lock:
            try:
                res = await tr.manual_exit(trade_id, fraction, closed_in_upstox_at)
            except KeyError as exc:
                raise TradingError(str(exc).strip("'"), 404) from None
            except NotDone as exc:  # a real exit Upstox did not fill: the position is still open (said so)
                await self.gov.audit("manual_exit", agent_id, f"trade {trade_id[:8]}: exit by hand did not go through ({exc})", {"trade_id": trade_id})
                raise TradingError(str(exc), exc.status) from None
            except ValueError as exc:
                raise TradingError(str(exc)) from None
        what = (f"marked closed in Upstox at {closed_in_upstox_at:,.2f}" if closed_in_upstox_at is not None
                else "closed" if fraction >= 0.999 else f"{fraction:.0%} closed")
        await self.gov.audit("manual_exit", agent_id, f"trade {trade_id[:8]}: {what} by hand", {"trade_id": trade_id})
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
            still = tr.pending.get(order_id)
        if not ok:
            raise TradingError("that order is not waiting (filled, cancelled or expired already)", 404)
        if still is not None:  # a real order Upstox did not cancel: it may still fill there
            raise TradingError(f"{still['label']}: the limit order {still.get('cancel_error') or 'was not cancelled at Upstox'}. It is still waiting there "
                               "and cancelling it is tried again; check it in Upstox.", 502)
        await self.gov.audit("cancel_order", agent_id, f"order {order_id[:8]} cancelled by hand")
        return {"cancelled": True}

    async def modify_order(self, agent_id: str, order_id: str, limit: float) -> dict:
        tr = self._live_trader(agent_id)
        async with tr.lock:
            try:
                res = await tr.modify_order(order_id, limit)
            except KeyError as exc:
                raise TradingError(str(exc).strip("'"), 404) from None
            except NotDone as exc:  # Upstox refused: the order is unchanged there and here
                raise TradingError(str(exc), exc.status) from None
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
                raise TradingError(f"nothing to trade on {p.day.isoformat()}: " + ("; ".join(info.get("notes") or []) or "no bars that day (a holiday?)"))
            tr = Trader(a.id, a.name, cfg, view, self.services, self.cache, self.meta, state={}, use_llm=False)
            await tr.load()
            await tr.event("system", f"Replay of {p.day.isoformat()} started: {info['members']} stocks, index futures {', '.join(info['futures']) or 'none'}"
                           + "".join(f". {n}" for n in info.get("notes") or []))
            o, c = view.session()
            rec["status"] = "running"
            t = o + 60
            total = (c + 60 - o) / 60
            waited = 0.0
            while t <= c + 60:
                waited += await self._live_first()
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
            rec["waited_for_live_s"] = round(waited, 1)
            rec["replaced_samples"] = await self._drop_earlier_replays(a.id, p.day.isoformat(), run_id)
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

    async def shadow_day(self, sid: str, defs: Dict[str, dict], day: str) -> Optional[Dict[str, List[dict]]]:
        """The shadow paper test of one session: the day replayed through the trader once per set of rules (the active ones
        and the candidate's), on paper, with the models as live, learning nothing; the trades are read and every row the
        replays wrote is removed (nothing stays in any agent's record). None when there was no session (a holiday) or the
        bars cannot be read."""
        if not hasattr(self.services.market, "_get") or not hasattr(self.services.market, "index_future"):
            return None
        async with db.sessions()() as s:
            a = (await s.execute(select(db.TradingAgent).order_by(db.TradingAgent.created_at))).scalars().first()
        cfg = TraderConfig.model_validate(a.settings if a is not None else {})
        cfg.llm_mode = "off"
        index = sid == "atps-index"
        cfg.strategies = [sid]
        cfg.index.enabled = index
        aid = f"shadow-{sid}"[:36]
        syms = [] if index else [x.replace(".NS", "") for x in symbols_mod.NIFTY50]
        out: Dict[str, List[dict]] = {}
        for label, rules in defs.items():
            run_id = f"sh{db.new_id()[:6]}"
            view = ReplayView(self.services.market, self.cache, date.fromisoformat(day), syms, cfg.index.underlyings if index else [], run_id)
            info = await view.load(lambda done, total: None)
            if not info["members"] and not info["futures"]:
                return None
            tr = Trader(aid, f"shadow paper ({label})", cfg, view, self.services, self.cache, self.meta, state={}, use_llm=False)
            tr.rules_override = {sid: rules}
            tr.learn = False
            try:
                await tr.load()
                o, c = view.session()
                t = o + 60
                while t <= c + 60:
                    await self._live_first()
                    view.advance(t)
                    await tr.step()
                    t += 60
                    await asyncio.sleep(0)
                async with db.sessions()() as s:
                    rows = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == aid, db.TradingTrade.mode == view.mode))).scalars().all()
                    out[label] = [{"symbol": r.symbol, "side": r.side, "r": r.r, "net": r.net, "reason": r.exit_reason,
                                   "entry_time": db.aware(r.entry_time).timestamp() if r.entry_time else None,
                                   "exit_time": db.aware(r.exit_time).timestamp() if r.exit_time else None} for r in rows if r.status == "closed"]
            finally:
                async with db.sessions()() as s:
                    for tbl in (db.TradingTrade, db.TradingEvent, db.TradingDay, db.TradingOrder):
                        await s.execute(delete(tbl).where(tbl.agent_id == aid, tbl.mode == view.mode))
                    await s.commit()
        return out

    async def _live_first(self) -> float:
        """Live trading comes first: a replay minute waits while a live trader is stepping or about to scan (its next
        scan within LIVE_FIRST_SECONDS), at most REPLAY_YIELD_MAX seconds. Returns the seconds waited."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < REPLAY_YIELD_MAX:
            busy = False
            for tr in list(self.live.values()):
                nxt = tr.next_wake(tr.view.now()) if hasattr(tr, "next_wake") else None
                if tr.lock.locked() or (nxt is not None and nxt < LIVE_FIRST_SECONDS):
                    busy = True
                    break
            if not busy:
                break
            await asyncio.sleep(0.1)
        return time.monotonic() - t0

    async def _drop_earlier_replays(self, agent_id: str, day: str, run_id: str) -> int:
        """A day replayed again teaches the learner once: the learning samples of this agent's earlier replays of the same
        day (their trades', and the signals they did not take followed to their outcome) are removed; their trades stay in
        the replay's record. Returns how many were removed."""
        runs = [r for r in await self.replay_runs(agent_id) if r.get("day") == day and r.get("id") != run_id and r.get("status") == "done"]
        if not runs:
            return 0
        modes = {f"replay:{r['id']}" for r in runs}
        async with db.sessions()() as s:
            ids = (await s.execute(select(db.TradingTrade.id).where(db.TradingTrade.agent_id == agent_id, db.TradingTrade.mode.in_(sorted(modes))))).scalars().all()
            old = list((await s.execute(select(db.TradingSample.id).where(db.TradingSample.source == "replay", db.TradingSample.trade_id.in_(list(ids))))).scalars().all()) if ids else []
            shadows = (await s.execute(select(db.TradingSample).where(db.TradingSample.source == "shadow", db.TradingSample.agent_id == agent_id))).scalars().all()
            old += [x.id for x in shadows if (x.data or {}).get("mode") in modes]
            if old:
                await s.execute(delete(db.TradingSample).where(db.TradingSample.id.in_(old)))
                await s.commit()
        return len(old)

    async def replay_runs(self, agent_id: Optional[str] = None) -> List[dict]:
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingCache).where(db.TradingCache.key.like("replay:%")))).scalars().all()
        out = {r.value["id"]: r.value for r in rows if isinstance(r.value, dict) and r.value.get("id")}
        out.update(self.replays)
        runs = [r for r in out.values() if agent_id is None or r.get("agent_id") == agent_id]
        return sorted(runs, key=lambda r: -(r.get("started") or 0))
