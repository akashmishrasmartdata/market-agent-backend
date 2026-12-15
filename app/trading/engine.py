"""
The autonomous intraday paper trader. Every decision is made in code; the LLM is never in the trading loop.

Each minute (scan): one batch of live quotes scores all of the Nifty 500 (scanner.py); the best few, the index futures
and the open positions get their 1-minute bars, turned into each strategy's bar size, and every enabled strategy's rules
are checked at the last finished bar. A signal then goes through, in order (each step can stop it, none can enlarge it):

  the strategy's status (paused; not yet validated = a half-size paper test or off) -> the market regime -> the stop
  and target and their reward-to-risk -> the models (LightGBM / XGBoost, weighted by how right each has been on these
  trades; a strategy set to "confirm" needs them not to disagree) -> what the record says about these conditions (the
  learner: reliably losing setups are skipped, weak ones made smaller) -> the trade-outcome model, once validated ->
  the LLM's caution for the day (hybrid mode: it can only halve sizes) -> the risk engine (risk.py) -> a fill from the
  live order book (execution.py).

Every few seconds (monitor): open positions are checked against their stop, target, trailing stop, the strategy's exit
rule, the holding limit, the 15:20 square-off and the kill switch. A closed trade is reviewed (what went right or
wrong), filed for the learner, scores the models' calls, and can pause a strategy that keeps losing.

Index trades: the signal is on the front-month futures (they have volume); the position is the at-the-money option
(a call for a rise, a put for a fall; bought, never sold) with its stop and target on the futures price, or the futures
contract itself when set (it needs leverage switched on to be affordable). A replay trades the futures.

Live and replay run this same code (views.py gives the market): a replay of a past day checks the whole engine when
the market is closed.

Orders go through the trade execution engine (broker.py): the paper broker unless every live gate is open (the Safety
page). Entries are market orders or resting limit orders (the strategy's entry setting); part of a position can be
booked early (scale-out); every order is recorded (trading_orders). Above every trader sits the safety and governance
engine (governance.py): the global kill switch, portfolio limits and circuit breakers, which block new trades here.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from .. import config, db
from ..intraday import body_of
from ..llm import LlmError
from ..llm.pricing import cost_usd
from ..ml_server import MlServerError
from . import allocation, costs, execution, learning, regime as regimes, scanner, store
from . import strategy as strategies
from .broker import BrokerError, OrderRequest, OrderResult, PaperBroker, UpstoxBroker
from .governance import Governance
from .indicators import Frame, snapshot
from .meta import MetaModel
from .risk import Book, Candidate, RiskConfig, check as risk_check, suspension
from .swing import SwingDesk, SwingSettings
from .views import IST, ist_date, ist_minute, resample

logger = logging.getLogger("trading.engine")

KEEP_BARS = 600  # bars per frame for the strategies (enough for a 200-bar average to settle)
MODEL_BARS = 1500  # bars sent to the direction models
MODEL_MIN_BARS = 330
LIVE_LAG = 20.0  # seconds after a bar's end before it counts as finished live (its last minute must arrive)
SECTOR_INDEX = "Index"
MODEL_CTX = {"model_prob_up", "model_expected_return_pct", "models_agree"}
MARKET_ML_SECONDS = 300  # the hidden Markov model, Isolation Forest and GARCH on the Nifty, in the background
CORR_BARS = 120  # 5-minute returns compared for the correlation check
VIX_KEY = "NSE_INDEX|India VIX"


def _hm(s: str) -> int:
    return int(s[:2]) * 60 + int(s[3:5])


def _r(x: Optional[float], d: int = 2) -> Optional[float]:
    return None if x is None or not math.isfinite(x) else round(float(x), d)


class IndexSettings(BaseModel):
    enabled: bool = True
    underlyings: List[Literal["NIFTY", "BANKNIFTY"]] = Field(default_factory=lambda: ["NIFTY", "BANKNIFTY"])
    instrument: Literal["options", "futures"] = Field(default="options", description="options: buy the at-the-money call/put; futures: needs leverage on")


class ExecutionSettings(BaseModel):
    broker: Literal["paper", "upstox"] = Field(default="paper", description="paper: fills against the live order book; upstox: REAL orders, only once every gate on the Safety page is open")
    max_order_value: float = Field(default=50_000, ge=1_000, le=10_000_000, description="Real orders: most ₹ value of one order")
    protective_stop: bool = Field(default=True, description="Real orders: a stop-loss order rests at the broker for each equity / futures position")


class TraderConfig(BaseModel):
    trade_stocks: bool = True
    index: IndexSettings = Field(default_factory=IndexSettings)
    direction: Literal["long", "short", "both"] = "both"
    strategies: List[str] = Field(default_factory=lambda: list(strategies.INTRADAY_BUILTINS), max_length=100)
    unvalidated: Literal["paper_test", "off"] = Field(default="paper_test", description="Strategies without a validated backtest: paper-test them at half size, or skip them")
    use_models: bool = Field(default=True, description="Ask LightGBM / XGBoost about every signal (recorded, and used by strategies set to confirm)")
    llm_mode: Literal["off", "hybrid", "enhanced"] = Field(default="hybrid", description="off: no LLM; hybrid: a morning outlook and an evening review; enhanced: also a note on each closed trade")
    llm_daily_calls: int = Field(default=8, ge=0, le=100)
    scan_seconds: int = Field(default=60, ge=30, le=600)
    monitor_seconds: int = Field(default=3, ge=1, le=30)
    min_price: float = Field(default=50, ge=1, le=100_000)
    min_turnover_cr: float = Field(default=10, ge=0, le=10_000, description="Least average daily turnover, ₹ crore")
    shortlist: int = Field(default=15, ge=3, le=50)
    stock_hold_max: int = Field(default=120, ge=10, le=375, description="Longest a stock position is held, minutes (extend up to the session)")
    index_hold_max: int = Field(default=30, ge=1, le=120, description="Longest an index position is held, minutes")
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionSettings = Field(default_factory=ExecutionSettings)
    swing: SwingSettings = Field(default_factory=SwingSettings)

    @field_validator("strategies")
    @classmethod
    def unique(cls, v: List[str]) -> List[str]:
        return list(dict.fromkeys(v))


@dataclass
class Pos:
    id: str
    strategy_id: str
    strategy_name: str
    timeframe: str
    symbol: str
    underlying: str
    sector: str
    instrument: str
    segment: str
    trade_key: str
    watch_key: str
    side: str  # the signal's direction (long = expects a rise)
    exec_side: str  # what was done: long (bought) or short (sold)
    qty: int
    lot: int
    entry_price: float
    watch_entry: float
    stop: float
    target: float
    cur_stop: float
    margin: float
    risk_rupees: float
    entry_charges: float
    entry_ts: float
    sd: Optional[strategies.StrategyDef]
    decision: dict
    track: dict = field(default_factory=dict)

    @property
    def sgn(self) -> int:
        return 1 if self.side == "long" else -1

    @property
    def risk_w(self) -> float:
        return abs(self.watch_entry - self.stop) or 1e-9

    def r_of(self, watch_price: float) -> float:
        return self.sgn * (watch_price - self.watch_entry) / self.risk_w

    def mtm(self) -> float:
        px = self.track.get("trade_price") or self.entry_price
        e = 1 if self.exec_side == "long" else -1
        booked = sum(x.get("gross", 0.0) for x in self.track.get("partials") or [])
        return e * (px - self.entry_price) * self.qty + booked - self.entry_charges


def pos_from_row(t: db.TradingTrade, sd: Optional[strategies.StrategyDef]) -> Pos:
    seg = {"equity": "equity_intraday", "future": "futures", "option": "options"}[t.instrument]
    return Pos(
        id=t.id, strategy_id=t.strategy_id, strategy_name=t.strategy_name, timeframe=t.timeframe, symbol=t.symbol, underlying=t.underlying,
        sector=t.sector, instrument=t.instrument, segment=seg, trade_key=t.trade_key, watch_key=t.watch_key, side=t.side,
        exec_side="long" if t.instrument == "option" else t.side, qty=t.qty, lot=t.lot, entry_price=t.entry_price, watch_entry=t.watch_entry,
        stop=t.stop, target=t.target, cur_stop=t.cur_stop, margin=t.margin, risk_rupees=t.risk_rupees, entry_charges=t.entry_charges,
        entry_ts=db.aware(t.entry_time).timestamp(), sd=sd, decision=t.decision or {}, track=dict(t.track or {}),
    )


def shadow_outcome(sh: dict, bars) -> Optional[Tuple[float, int, str, int]]:
    """(r after estimated costs, target first 0/1, exit reason, price moved +1/-1) of a signal not taken."""
    if bars is None or not len(bars):
        return None
    sgn = 1 if sh["side"] == "long" else -1
    entry, stop, target = sh["entry"], sh["stop"], sh["target"]
    risk = sgn * (entry - stop)
    if risk <= 0:
        return None
    end = sh["entry_ts"] + sh["max_hold"] * 60
    day = ist_date(sh["entry_ts"])
    after = [b for b in bars if sh["entry_ts"] <= b[0] < end and ist_date(b[0]) == day and ist_minute(b[0]) < 15 * 60 + 20]
    if not after:
        return None
    exit_px, reason, label = after[-1][4], "time", 0
    for b in after:
        hi, lo = b[2], b[3]
        if (lo <= stop) if sgn > 0 else (hi >= stop):
            exit_px, reason, label = stop, "stop", 0
            break
        if (hi >= target) if sgn > 0 else (lo <= target):
            exit_px, reason, label = target, "target", 1
            break
    r = sgn * (exit_px - entry) / risk - float(sh.get("cost_r") or 0.05)
    moved = 0 if exit_px == entry else (1 if exit_px > entry else -1)
    return r, label, reason, moved


def book_imbalance(q) -> Optional[float]:
    """(bid quantity − ask quantity) / both over the best 5 levels; None without a book (replays have none)."""
    if q is None:
        return None
    b = sum(x[1] for x in (getattr(q, "bids", None) or [])[:5])
    a = sum(x[1] for x in (getattr(q, "asks", None) or [])[:5])
    return round((b - a) / (a + b), 4) if a + b > 0 else None


def keep_bars(sd: strategies.StrategyDef) -> int:
    """Bars of its own size a strategy's frame keeps: more when a rule reads a longer chart, so that chart has enough
    finished bars for its indicators (a daily rule gets every day there is)."""
    tfs = sd.higher_tfs
    if not tfs:
        return KEEP_BARS
    if "1d" in tfs:
        return 0
    return max(KEEP_BARS, strategies.OPERAND_TFS[tfs[-1]] // sd.minutes * 150)


def ctx_names(c: Any) -> set:
    out: set = set()
    if isinstance(c, dict):
        if "ctx" in c and isinstance(c["ctx"], str):
            out.add(c["ctx"])
        for v in c.values():
            out |= ctx_names(v)
    elif isinstance(c, list):
        for v in c:
            out |= ctx_names(v)
    return out


class Trader:
    """One trading agent's engine on one view (live or a replay)."""

    def __init__(self, agent_id: str, name: str, cfg: TraderConfig, view, services, cache: store.Cache, meta: MetaModel, state: Optional[dict] = None,
                 use_llm: bool = True, on_state=None, governance: Optional[Governance] = None, portfolio=None) -> None:
        self.agent_id, self.name, self.cfg, self.view = agent_id, name, cfg, view
        self.services, self.cache, self.meta = services, cache, meta
        self.mode = view.mode
        self.replay = view.replay
        self.state: dict = state or {}
        self.use_llm = use_llm and not self.replay
        self.on_state = on_state  # live: saves the state to the agent's row
        self.positions: Dict[str, Pos] = {}
        self.realized = 0.0
        self.paused = False  # watching and managing positions, no new trades
        self.killed = bool(self.state.get("killed"))
        self.decisions: deque = deque(maxlen=300)
        self.scan_info: dict = {}
        self.rows: List[dict] = []
        self.regime: dict = {"regime": "uncertain", "why": "no scan yet", "metrics": {}}
        self.learner = learning.Learner([])
        self._alloc: Dict[str, dict] = {}
        self._samples: List[dict] = []
        self._strats: Dict[str, Tuple[db.TradingStrategy, Optional[strategies.StrategyDef]]] = {}
        self._strats_at = 0.0
        self._frames: Dict[Tuple[str, int], Tuple[int, Frame]] = {}
        self._bars: Dict[str, Any] = {}
        self._seen: Dict[Tuple[str, str], int] = {}
        self._models: Dict[tuple, dict] = {}
        self._news: Dict[str, Tuple[float, Optional[float]]] = {}
        self._session: Dict[date, Optional[Tuple[float, float]]] = {}
        self._futs: Dict[str, dict] = {}
        self._futs_day: Optional[date] = None
        self._stats: Dict[str, dict] = {}
        self._stats_task: Optional[asyncio.Task] = None
        self._last_scan = 0.0
        self._last_save = 0.0
        self._tasks: set = set()
        self._ml_gate = asyncio.Semaphore(2)
        self._quotes: dict = {}
        self._inflight: Dict[tuple, asyncio.Task] = {}
        self._shadows: List[dict] = []
        self._opts: Dict[tuple, Tuple[float, Optional[dict]]] = {}
        self._last_persist = 0.0
        self.lock = asyncio.Lock()  # one step, kill or close at a time
        self.last_error: Optional[str] = None
        self.counts = Counter()
        self.gov = governance or Governance(persist=False)
        self.portfolio = portfolio  # live: () -> every live trader's book (the portfolio limits)
        self.pending: Dict[str, dict] = {}  # resting limit entries: order id -> what to open when it fills
        self._broker = None
        self._nifty: deque = deque(maxlen=240)
        self._last_reconcile = 0.0
        self._market_ml: dict = {}
        self._market_ml_at = 0.0
        self._ext: Dict[tuple, Tuple[float, Any]] = {}  # events, fundamentals, news shocks, option chains: cached a few minutes
        self._blocked_note: Optional[str] = None
        self.swing = SwingDesk(self)  # the swing / positional strategies: daily bars, held for days (swing.py)

    # --- setup ---------------------------------------------------------------------------------------------------------

    async def load(self) -> None:
        async with db.sessions()() as s:
            self.realized = float((await s.execute(
                select(func.coalesce(func.sum(db.TradingTrade.net), 0.0)).where(db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.status == "closed")
            )).scalar_one())
            open_rows = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.status == "open"))).scalars().all()
        await self._load_strategies(force=True)
        for t in open_rows:
            if t.timeframe == "1d":
                continue  # a swing position: the swing desk holds it
            self.positions[t.id] = pos_from_row(t, self._strats.get(t.strategy_id, (None, None))[1])
        if not self.replay:
            await self.swing.load()
        await self.relearn()

    async def relearn(self) -> None:
        self._samples = await store.samples()
        self.learner = learning.Learner(self._samples)
        self._alloc = allocation.compute(self._samples)

    async def _load_strategies(self, force: bool = False) -> None:
        if not force and time.time() - self._strats_at < 30:
            return
        rows = await store.load_strategies(self.cfg.strategies)
        out = {}
        for sid, r in rows.items():
            try:
                out[sid] = (r, strategies.parse(r.definition))
            except strategies.StrategyError as exc:
                out[sid] = (r, None)
                self.counts[f"bad strategy {sid}"] += 1
                logger.warning("strategy %s does not parse: %s", sid, exc)
        # Strategies of open positions that were since removed from the list still manage their positions.
        self._strats = out
        self._strats_at = time.time()

    async def event(self, kind: str, message: str, symbol: Optional[str] = None, data: Optional[dict] = None) -> None:
        await store.event(self.agent_id, self.mode, kind, message, symbol, data, at=self.view.now())

    def _save(self, force: bool = False) -> None:
        if self.on_state and (force or time.time() - self._last_save > 10):
            self._last_save = time.time()
            self.state["killed"] = self.killed
            t = asyncio.create_task(self.on_state(dict(self.state)))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)

    # --- the book ------------------------------------------------------------------------------------------------------

    def capital(self) -> float:
        return self.cfg.risk.capital + self.realized

    def equity(self) -> float:
        return self.capital() + sum(p.mtm() for p in self.positions.values()) + self.swing.mtm()

    def book(self) -> Book:
        eq = self.equity()
        self.state["peak_equity"] = max(self.state.get("peak_equity") or eq, eq)
        return Book(
            capital=self.capital(), equity=eq, day_start_equity=self.state.get("day_start_equity") or eq, peak_equity=self.state["peak_equity"],
            blocked=sum(p.margin for p in self.positions.values()) + sum(x["margin"] for x in self.pending.values()) + self.swing.notional(),
            open=[{"symbol": p.symbol, "underlying": p.underlying, "sector": p.sector, "margin": p.margin, "side": p.side, "notional": p.entry_price * p.qty}
                  for p in self.positions.values()]
            + [{"symbol": x["label"], "underlying": x["sym"], "sector": x["tg"]["sector"], "margin": x["margin"], "side": x["side"], "notional": x["notional"], "pending": True}
               for x in self.pending.values()],
            trades_today=int(self.state.get("trades_today") or 0), consecutive_losses=int(self.state.get("consecutive_losses") or 0),
            last_loss_at={k: float(v) for k, v in (self.state.get("last_loss_at") or {}).items()}, killed=self.killed,
            suspended=(self.state.get("suspended") or {}).get("reason"),
        )

    # --- the clock -----------------------------------------------------------------------------------------------------

    async def session(self, day: date) -> Optional[Tuple[float, float]]:
        if day not in self._session:
            self._session[day] = await self.view.timings(day)
        return self._session[day]

    async def _roll_day(self, day: date) -> None:
        if self.state.get("day") == day.isoformat():
            return
        eq = self.equity()
        sticky = (self.state.get("suspended") or {}).get("sticky")
        self.state.update({
            "day": day.isoformat(), "day_start_equity": eq, "trades_today": 0, "consecutive_losses": 0, "last_loss_at": {},
            "suspended": self.state.get("suspended") if sticky else None, "outlook": None, "done": {}, "llm": {"day": day.isoformat(), "calls": 0},
            "in_session": False,
        })
        self.state.setdefault("peak_equity", eq)
        self._seen.clear()
        self._models.clear()
        self._frames.clear()
        self._stats = {}
        async with db.sessions()() as s:
            have = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == self.agent_id, db.TradingDay.mode == self.mode, db.TradingDay.day == day))).scalar_one_or_none()
            if have is None:
                s.add(db.TradingDay(agent_id=self.agent_id, mode=self.mode, day=day, start_equity=eq))
                await s.commit()
        self._save(force=True)

    async def _futures(self, day: date) -> Dict[str, dict]:
        if self._futs_day != day:
            futs = {}
            wanted = set(self.cfg.index.underlyings if self.cfg.index.enabled else []) | {"NIFTY"}  # NIFTY futures also give the regime
            for u in sorted(wanted):
                try:
                    f = await self.view.index_future(u)
                except Exception as exc:  # noqa: BLE001
                    f = None
                    self.last_error = f"{u} futures: {exc}"
                if f:
                    futs[u] = f
            self._futs, self._futs_day = futs, day
        return self._futs

    async def step(self) -> None:
        """One pass: called every few seconds live, every minute of a replay."""
        now = self.view.now()
        day = ist_date(now)
        await self._roll_day(day)
        sess = await self.session(day)
        if not sess:
            return
        open_ts, close_ts = sess
        if not self.replay:
            await self._before_open(now, open_ts, day)
            await self.swing.step(now, open_ts, close_ts)
        if open_ts <= now < close_ts + 60:
            await self._futures(day)
            if self.positions or self.pending:
                await self.monitor(now, close_ts)
            if now - self._last_scan >= self.cfg.scan_seconds - 1 and now < close_ts:
                self._last_scan = now
                self.state["in_session"] = True
                await self.scan(now, open_ts, close_ts)
        elif now >= close_ts + 60:
            if self.positions or self.pending:
                await self.monitor(now, close_ts, force="session over")
            done = self.state.setdefault("done", {})
            if not done.get("report") and self.state.get("in_session"):
                done["report"] = True
                await self.end_of_day(day)
                self._save(force=True)

    # --- before the open -------------------------------------------------------------------------------------------------

    async def _before_open(self, now: float, open_ts: float, day: date) -> None:
        done = self.state.setdefault("done", {})
        if open_ts - 40 * 60 <= now and self._stats_task is None and not self._stats:
            self._stats_task = asyncio.create_task(self._load_stats(day))
        if self.cfg.llm_mode != "off" and open_ts - 30 * 60 <= now < open_ts + 30 * 60 and not done.get("outlook"):
            done["outlook"] = True
            t = asyncio.create_task(self.outlook(day))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)

    async def _load_stats(self, day: date) -> None:
        try:
            self._stats = await self.view.stats(day)
        except Exception as exc:  # noqa: BLE001 - the scan works without them (fewer filters)
            self.last_error = f"daily liquidity figures: {exc}"
            await self.event("error", f"Could not load the daily liquidity figures ({exc}); the scan runs without the turnover filter.")
        finally:
            self._stats_task = None

    # --- stage one and two ---------------------------------------------------------------------------------------------

    async def scan(self, now: float, open_ts: float, close_ts: float) -> None:
        members = await self.view.members()
        if self.replay and not self._stats:
            self._stats = await self.view.stats(ist_date(now))
        elif not self._stats and self._stats_task is None:
            self._stats_task = asyncio.create_task(self._load_stats(ist_date(now)))
        futs = self._futs
        keys = [m.key for m in members] + [f["key"] for f in futs.values()] + ([] if self.replay else [VIX_KEY])
        try:
            quotes = await self.view.quotes(keys)
        except Exception as exc:  # noqa: BLE001 - a failed scan is retried at the next one
            self.last_error = f"quotes: {exc}"
            await self.event("error", f"The live quotes could not be read ({exc}); retrying at the next scan.")
            return
        self._quotes = quotes
        nq = quotes.get(futs["NIFTY"]["key"]) if "NIFTY" in futs else None
        nifty_change = nq.change_pct if nq else None
        if not self.replay:
            fresh = max((q.time for q in quotes.values() if getattr(q, "time", None)), default=None)
            await self.gov.check_data(fresh, now, True)
        if nq is not None and nq.ltp:
            self._nifty.append((now, float(nq.ltp)))
            halt = await self.gov.check_market(list(self._nifty), now)
            if halt:
                await self.event("risk", f"Market halt: {halt}; no new trades for {self.gov.s.breakers.halt_minutes} minutes")
        cfg = SimpleNamespace(min_price=self.cfg.min_price, min_turnover_cr=self.cfg.min_turnover_cr, max_spread_bps=self.cfg.risk.max_spread_bps, shortlist=self.cfg.shortlist)
        res = scanner.scan(members, quotes, self._stats, (now - open_ts) / 60, now, cfg, nifty_change)
        self.rows = res["rows"]
        by_sym = {r["symbol"]: r for r in res["rows"]}

        # Bars: the shortlist, the index futures, the open positions' instruments.
        targets: Dict[str, dict] = {}
        member_by_sym = {m.symbol: m for m in members}
        if self.cfg.trade_stocks:
            for sym in res["shortlist"]:
                m = member_by_sym[sym]
                targets[m.key] = {"kind": "stock", "symbol": sym, "underlying": sym, "sector": m.industry, "row": by_sym.get(sym), "member": m}
        for u, f in futs.items():
            targets.setdefault(f["key"], {"kind": "index", "symbol": f["contract"], "underlying": u, "sector": SECTOR_INDEX, "row": None, "future": f})
        for p in self.positions.values():
            targets.setdefault(p.watch_key, {"kind": "position", "symbol": p.underlying, "underlying": p.underlying, "sector": p.sector, "row": by_sym.get(p.underlying)})
        sem = asyncio.Semaphore(4)

        async def fetch(key: str, name: str) -> None:
            async with sem:
                try:
                    self._bars[key] = await self.view.bars(key, name)
                except Exception as exc:  # noqa: BLE001
                    self._bars[key] = None
                    self.counts["bars failed"] += 1
                    self.last_error = f"bars of {name}: {exc}"

        await asyncio.gather(*(fetch(k, t["symbol"]) for k, t in targets.items()))

        # The regime, from the Nifty futures' 5-minute bars and the breadth.
        nkey = futs.get("NIFTY", {}).get("key")
        nf = self._frame(nkey, 5, now) if nkey else None
        vq = quotes.get(VIX_KEY)
        self.regime = regimes.now(nf, res["breadth"], vq.change_pct if vq else None)
        if vq:
            self.regime["vix"] = {"value": vq.ltp, "change_pct": _r(vq.change_pct)}
        tags = list(self.regime.get("tags") or [])
        if not self.replay and nkey:
            self._market_ml_due(nkey)
        mm = self._market_ml
        if mm.get("turbulent"):
            tags.append("turbulent")
        if mm.get("anomaly"):
            tags.append("anomaly")
        market_event = await self._restriction(None, "index", now)
        if market_event:
            tags.append("event")
            self.regime["event"] = market_event
        self.regime["tags"] = sorted(set(tags))
        if mm:
            self.regime["ml"] = {k: mm.get(k) for k in ("turbulent_prob", "state", "anomaly_score", "expected_volatility_pct", "at", "errors")}
        if not self.replay and self.cfg.index.enabled and self.cfg.index.instrument == "options":
            for u in self.cfg.index.underlyings:
                for sd_side in ("long", "short"):
                    hit = self._opts.get((u, sd_side))
                    if not hit or time.time() - hit[0] > 45:
                        self._spawn(self._safe(self.option(u, sd_side, fresh=True)))
        minute = ist_minute(now)
        self.scan_info = {
            "at": now, "members": res["members"], "priced": res["priced"], "rejected": res["rejected"], "breadth": res["breadth"],
            "shortlist": res["shortlist"], "sectors": dict(list(res["sectors"].items())[:6]) | dict(list(res["sectors"].items())[-6:]),
            "nifty_change_pct": _r(nifty_change), "minutes_open": round((now - open_ts) / 60, 1), "stats_ready": bool(self._stats),
        }
        # Suspension (daily loss, drawdown, losses in a row) is checked at every scan.
        book = self.book()
        why = suspension(self.cfg.risk, book)
        cur = self.state.get("suspended") or {}
        if why and why != "kill switch" and cur.get("reason") != why:
            self.state["suspended"] = {"reason": why, "sticky": "drawdown" in why, "at": now}
            await self.event("risk", f"New trades stopped: {why}.")
            self._save(force=True)

        await self._load_strategies()
        await self._exit_rules(now)
        if self.paused or self.killed:
            return
        if not (_hm(self.cfg.risk.start_trading) <= minute < _hm(self.cfg.risk.no_new_after)):
            return
        if self.state.get("suspended"):
            return
        blocked = self.gov.block(self.agent_id, now)
        if not blocked and self.portfolio is not None:
            try:
                books = self.portfolio()
                await self.gov.check_portfolio(books, now)
                blocked = self.gov.block(self.agent_id, now) or self.gov.portfolio_room(books)
            except Exception:  # noqa: BLE001 - the portfolio view failing must not stop the checks above
                blocked = None
        self.scan_info["blocked"] = blocked
        if blocked:
            if self._blocked_note != blocked:
                self._blocked_note = blocked
                await self.event("risk", f"No new trades: {blocked}")
            return
        self._blocked_note = None
        cands = []
        for sid, (row, sd) in self._strats.items():
            if sd is None or row.status != "active" or sd.swing:
                continue
            for key, tg in targets.items():
                if tg["kind"] == "position":
                    continue
                if tg["kind"] == "stock" and sd.instruments == "index":
                    continue
                if tg["kind"] == "index" and (sd.instruments == "stocks" or not self.cfg.index.enabled or tg["underlying"] not in self.cfg.index.underlyings):
                    continue
                f = self._frame(key, sd.minutes, now, keep_bars(sd))
                if f is None or f.n < 60:
                    continue
                lt = int(f.t[-1])
                if self._seen.get((sid, key)) == lt:
                    continue
                self._seen[(sid, key)] = lt
                if now - (lt + sd.minutes * 60) > max(180, sd.minutes * 60 + 60):
                    continue  # the last finished bar is old (data stopped): no signal from it
                if not self.replay and self.wants_models(sd):
                    await self.prefetch(key, tg["symbol"], sd, f)  # in the background: ready for the next bar's decision
                ctx = None
                if sd.live_only:
                    if self.replay:
                        continue
                    ctx = await self._context(sd, key, tg, f, nifty_change, res["breadth"])
                try:
                    sig = sd.signals(f, ctx)
                except Exception as exc:  # noqa: BLE001 - one broken rule must not stop the others
                    self.counts[f"rule error {sid}"] += 1
                    self.last_error = f"{row.name}: {exc}"
                    continue
                for side in sd.sides():
                    if bool(sig[side][-1]):
                        cands.append((row, sd, key, tg, f, side, ctx, lt))
        self.counts["signals"] += len(cands)
        for c in cands:
            try:
                await self.decide(*c, now=now, minute=minute)
            except Exception as exc:  # noqa: BLE001 - recorded; the next signal is still handled
                logger.exception("decision failed")
                self.last_error = f"decision: {exc}"
                await self.event("error", f"A {c[0].name} signal on {c[3]['symbol']} could not be handled: {exc}", c[3]["symbol"])
        self._save()

    def _frame(self, key: Optional[str], minutes: int, now: float, keep: int = KEEP_BARS) -> Optional[Frame]:
        bars = self._bars.get(key) if key else None
        if not bars:
            return None
        lag = 0.0 if self.replay else LIVE_LAG
        out = resample(bars, minutes, now, keep=keep, lag=lag)
        if not len(out):
            return None
        lt = int(out[-1][0])
        hit = self._frames.get((key, minutes, keep))
        if hit and hit[0] == lt and hit[1].n == len(out):
            return hit[1]
        f = Frame(out, minutes, key)
        self._frames[(key, minutes, keep)] = (lt, f)
        return f

    async def _exit_rules(self, now: float) -> None:
        """At a new bar of a position's strategy: its exit rule and an indicator trailing stop."""
        for p in list(self.positions.values()):
            sd = p.sd
            if sd is None:
                continue
            f = self._frame(p.watch_key, sd.minutes, now, keep_bars(sd))
            if f is None or f.n < 2:
                continue
            lt = int(f.t[-1])
            if p.track.get("bar") == lt or lt < p.entry_ts:
                continue
            p.track["bar"] = lt
            ex = sd.exit_signal(f, p.side)
            if ex is not None and bool(ex[-1]):
                q = self._quotes.get(p.trade_key)
                await self.close(p, "exit rule", now, quotes={p.trade_key: q} if q else None)
                continue
            if sd.trailing.type != "none":
                atr_entry = float(p.decision.get("atr") or 0) or float(f.get("atr", {"period": 14})[-1])
                best = p.track.get("best", p.watch_entry)
                new = sd.trail(f, f.n - 1, p.side, p.watch_entry, p.cur_stop, p.risk_w, best, atr_entry)
                if (new - p.cur_stop) * p.sgn > 1e-9:
                    old, p.cur_stop = p.cur_stop, float(new)
                    await self._persist(p, cur_stop=p.cur_stop)
                    await self._move_live_stop(p)
                    await self.event("system", f"{p.symbol}: trailing stop moved {old:,.2f} → {p.cur_stop:,.2f}", p.underlying)

    # --- context for live-only strategies --------------------------------------------------------------------------------

    async def _context(self, sd: strategies.StrategyDef, key: str, tg: dict, f: Frame, nifty_change: Optional[float], breadth: Optional[float]) -> dict:
        names = set()
        for k in ("long_entry", "short_entry", "long_exit", "short_exit"):
            names |= ctx_names(getattr(sd, k))
        row = tg.get("row") or {}
        ctx: Dict[str, Optional[float]] = {"nifty_change_pct": nifty_change, "breadth": breadth, "sector_change_pct": row.get("sector_change_pct"), "scanner_score": row.get("score")}
        if row.get("change_pct") is not None and nifty_change is not None:
            ctx["relative_strength_pct"] = round(row["change_pct"] - nifty_change, 3)
        if "book_imbalance" in names:
            ctx["book_imbalance"] = book_imbalance(self._quotes.get(key))
        if names & MODEL_CTX:
            m = self.latest_models(key, sd.minutes, int(f.t[-1])) or {}
            ctx.update({"model_prob_up": m.get("prob_up"), "model_expected_return_pct": m.get("expected_return_pct"), "models_agree": m.get("agree")})
        if "news_sentiment" in names and tg["kind"] == "stock":
            ctx["news_sentiment"] = await self._news_score(tg["member"])
        mm = self._market_ml
        if "regime_turbulent_prob" in names:
            ctx["regime_turbulent_prob"] = mm.get("turbulent_prob")
        if "anomaly_score" in names:
            ctx["anomaly_score"] = mm.get("anomaly_score")
        if "expected_volatility_pct" in names:
            m = self.latest_models(key, sd.minutes, int(f.t[-1])) or {}
            ctx["expected_volatility_pct"] = m.get("expected_volatility_pct")
        sym = tg["underlying"]
        if "fundamental_score" in names and tg["kind"] == "stock":
            fund = getattr(self.services, "fundamentals", None)
            ctx["fundamental_score"] = await self._ext_get(("fundamentals", sym), 6 * 3600, lambda: fund.score(sym)) if fund is not None else None
        if "news_shock" in names and tg["kind"] == "stock":
            sent = getattr(self.services, "sentiment", None)
            if sent is not None:
                sh = await self._ext_get(("news shock", sym), 300, lambda: sent.shock(sym))
                ctx["news_shock"] = 1.0 if sh else 0.0
        if names & {"pcr", "max_pain_gap_pct", "atm_iv"} and tg["kind"] == "index" and getattr(self.services, "options", None) is not None:
            ch = await self._ext_get(("options", sym), 180, lambda: self.services.options.chain(sym))
            sm = (ch or {}).get("summary") or {}
            ctx["pcr"] = sm.get("pcr_oi")
            ctx["atm_iv"] = sm.get("atm_iv")
            mp = sm.get("max_pain")
            ctx["max_pain_gap_pct"] = round((float(f.close[-1]) / mp - 1) * 100, 3) if mp else None
        return ctx

    async def _news_score(self, m) -> Optional[float]:
        hit = self._news.get(m.symbol)
        if hit and time.time() - hit[0] < 1800:
            return hit[1]
        score = None
        try:
            items = await self.services.news.headlines(m.name, 1, 10)
            if items:
                res = await self.services.ml.sentiment([i["title"] for i in items][:10])
                s = res.get("summary") or {}
                score = s.get("score")
        except Exception as exc:  # noqa: BLE001 - no news = unknown
            self.counts["news failed"] += 1
            self.last_error = f"news of {m.symbol}: {exc}"
        self._news[m.symbol] = (time.time(), score)
        return score

    # --- the models (in the background: a decision reads the latest valid answer and never waits) -------------------

    @staticmethod
    def ahead_for(minutes: int) -> int:
        """Bars ahead the models are asked about: about half an hour (1m: 12 bars, 5m: 6, 15m: 2, 1h: 1)."""
        return max(1, min(12, round(30 / minutes)))

    def wants_models(self, sd: strategies.StrategyDef) -> bool:
        return self.cfg.use_models or sd.models == "confirm" or bool(sd.live_only and self._ctx_of(sd) & (MODEL_CTX | {"expected_volatility_pct"}))

    def _ctx_of(self, sd: strategies.StrategyDef) -> set:
        names: set = set()
        for k in ("long_entry", "short_entry", "long_exit", "short_exit"):
            names |= ctx_names(getattr(sd, k))
        return names

    async def prefetch(self, key: str, name: str, sd: strategies.StrategyDef, f: Frame, wait: bool = False) -> None:
        """Starts the models on this instrument's newest finished bar of this size (once per bar)."""
        lt = int(f.t[-1])
        ck = (key, sd.minutes)
        have = self._models.get(ck)
        if have and have.get("bar", 0) >= lt:
            return
        t = self._inflight.get(ck)
        if t is None or t.done():
            forecast = bool(self._ctx_of(sd) & {"model_expected_return_pct", "models_agree"})
            vol = "expected_volatility_pct" in self._ctx_of(sd)
            t = asyncio.create_task(self._run_models(key, name, sd.minutes, sd.timeframe, lt, forecast, vol))
            self._inflight[ck] = t
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)
        if wait:
            await asyncio.shield(t)

    async def _run_models(self, key: str, name: str, minutes: int, tf: str, lt: int, forecast: bool, vol: bool = False) -> None:
        t0 = time.perf_counter()
        bars = resample(self._bars.get(key) or [], minutes, self.view.now(), keep=MODEL_BARS, lag=0.0 if self.replay else LIVE_LAG)
        bars = bars[bars[:, 0] <= lt] if len(bars) else bars
        out: dict = {"calls": {}, "prob_up": None, "bar": lt}
        ahead = self.ahead_for(minutes)
        if len(bars) < MODEL_MIN_BARS:
            out["error"] = f"too few {tf} bars for the models ({len(bars)} of {MODEL_MIN_BARS})"
        else:
            body = body_of(name, bars.tolist())
            async with self._ml_gate:
                try:
                    d = await self.services.ml.direction(body, ahead)
                    out["calls"] = {m["model"]: m.get("prob_up") for m in d.get("models", []) if m.get("prob_up") is not None}
                    out["edge"] = {m["model"]: (m.get("backtest") or {}).get("edge") for m in d.get("models", [])}
                    if forecast:
                        fc = await self.services.ml.forecast(body_of(name, bars[-512:].tolist()), ahead, ["kronos-mini"], None, 2)
                        fin = (fc.get("ensemble") or {}).get("final") or {}
                        if fin.get("expected_return") is not None:
                            out["expected_return_pct"] = round(fin["expected_return"] * 100, 3)
                            out["calls"]["kronos-mini"] = fin.get("prob_up")
                    if vol:
                        vo = await self.services.ml.volatility(body, ahead, int(252 * 375 / minutes))
                        out["expected_volatility_pct"] = vo.get("total_pct", vo.get("horizon_volatility_pct"))
                except MlServerError as exc:
                    out["error"] = str(exc)
                    self.counts["models failed"] += 1
                except Exception as exc:  # noqa: BLE001 - a model problem never stops trading
                    out["error"] = f"{type(exc).__name__}: {exc}"
                    self.counts["models failed"] += 1
        reg = self.regime.get("regime")
        out["prob_up"] = _r(learning.combine_models(out["calls"], self.learner, tf, reg), 4)
        out["choice"] = learning.model_choice(out["calls"], self.learner, tf, reg)
        if out.get("expected_return_pct") is not None and out["prob_up"] is not None:
            out["agree"] = 1.0 if (out["expected_return_pct"] > 0) == (out["prob_up"] > 0.5) else 0.0
        out["ahead_bars"] = ahead
        out["ms"] = int((time.perf_counter() - t0) * 1000)
        self.counts["model runs"] += 1
        self._models[(key, minutes)] = out

    def latest_models(self, key: str, minutes: int, lt: int) -> Optional[dict]:
        """The newest answer, if it is for this bar or the one before (older = stale: not used)."""
        out = self._models.get((key, minutes))
        if not out or out.get("bar", 0) < lt - minutes * 60:
            return None
        return {**out, "age_bars": int((lt - out["bar"]) // (minutes * 60))}

    # --- one signal ----------------------------------------------------------------------------------------------------

    def _note(self, d: dict) -> None:
        self.decisions.appendleft(d)

    async def _reject(self, d: dict, reason: str, stage: str) -> None:
        d.update({"result": "rejected", "reason": reason, "stage": stage, "latency_ms": round((time.perf_counter() - d.pop("_t0", time.perf_counter())) * 1000, 1)})
        d["scorecard"] = self._scorecard(d, "rejected")
        self._note(d)
        self.counts[f"rejected: {stage}"] += 1
        if d.get("stop") is not None and d.get("_shadow"):
            self._shadows.append({**d.pop("_shadow"), "stage": stage, "reason": reason})
        d.pop("_shadow", None)
        await self.event("reject", f"{d['strategy_name']} {d['side']} on {d['symbol']}: {reason}", d["symbol"], {"stage": stage, "checks": d.get("checks")})

    async def decide(self, row: db.TradingStrategy, sd: strategies.StrategyDef, key: str, tg: dict, f: Frame, side: str, ctx: Optional[dict], lt: int,
                     now: float, minute: int) -> Optional[str]:
        """One signal through every check, fast: everything slow (models, the option chain, the record) was prepared in
        the background; what is not ready is not waited for."""
        t0 = time.perf_counter()
        sym = tg["underlying"]
        idem = f"{row.id}:{sym}:{lt}:{side}"
        d: dict = {"at": now, "strategy_id": row.id, "strategy_name": row.name, "strategy_version": row.version or (row.updated_at.isoformat() if row.updated_at else None),
                   "symbol": sym, "side": side, "timeframe": sd.timeframe, "signal_bar": lt, "idem": idem, "notes": [], "checks": [], "_t0": t0,
                   "signal_delay_s": round(max(0.0, now - (lt + sd.minutes * 60)), 1)}
        notes: List[str] = d["notes"]
        factor, size_notes = 1.0, []
        if self.cfg.direction != "both" and side != self.cfg.direction:
            return await self._reject(d, f"the agent trades {self.cfg.direction} only", "settings")

        # What is traded, and its live quote (read again live when the scan's is more than a few seconds old).
        if not self.replay and self.view.now() - (self.scan_info.get("at") or 0) > 5:
            try:
                self._quotes.update(await self.view.quotes([key]))
            except Exception:  # noqa: BLE001 - the scan's quote is used; its age is checked by the risk engine
                pass
        wq = self._quotes.get(key)
        if wq is None:
            return await self._reject(d, "no live quote", "data")

        # Stop and target on the watched price (what every later check, and the shadow outcome, works from).
        sgn = 1 if side == "long" else -1
        w_entry = (wq.ask if side == "long" else wq.bid) or wq.ltp
        stop, target, why = sd.levels(f, f.n - 1, side, w_entry)
        if stop is None:
            return await self._reject(d, why, "levels")
        risk_w, reward_w = sgn * (w_entry - stop), sgn * (target - w_entry)
        rr = reward_w / risk_w if risk_w > 0 else 0
        reg = self.regime.get("regime", "uncertain")
        snap = snapshot(f, f.n - 1)
        hold = min(sd.max_hold_minutes, self.cfg.index_hold_max if tg["kind"] == "index" else self.cfg.stock_hold_max)
        d.update({"entry_est": _r(w_entry, 4), "stop": _r(stop, 4), "target": _r(target, 4), "rr": _r(rr, 2), "regime": reg, "max_hold": hold})
        d["_shadow"] = {"key": key, "strategy": row.id, "side": side, "entry_ts": now, "entry": w_entry, "stop": stop, "target": target, "max_hold": hold,
                        "regime": reg, "snapshot": snap, "symbol": sym, "sector": tg["sector"], "entry_minute": minute, "timeframe": sd.timeframe, "rr": rr}
        if hold < sd.max_hold_minutes:
            notes.append(f"held at most {hold} minutes ({'index' if tg['kind'] == 'index' else 'stock'} limit), not the strategy's {sd.max_hold_minutes}")

        verdict = (row.backtest or {}).get("verdict")
        if verdict != "validated":
            if self.cfg.unvalidated == "off":
                return await self._reject(d, f"not validated yet ({verdict or 'never backtested'}); unvalidated strategies are switched off", "strategy")
            factor *= 0.5
            size_notes.append("paper test of an unvalidated strategy: half size")
        d["snapshot"] = snap
        d["tags"] = list(self.regime.get("tags") or [])
        why = regimes.allows(reg, side, list(sd.regimes), sd.counter_trend)
        if why:
            return await self._reject(d, why, "regime")
        why = sd.tags_block(d["tags"])
        if why:
            return await self._reject(d, why, "regime")
        if rr < sd.min_rr * 0.999:
            return await self._reject(d, f"reward to risk 1:{rr:.2f} is under the strategy's 1:{sd.min_rr:g}", "levels")

        # The models: the latest valid answer (this bar or the one before); never waited for live.
        mv: dict = {}
        if self.wants_models(sd):
            if self.replay:
                await self.prefetch(key, tg["symbol"], sd, f, wait=True)  # a replay's clock stands still: as if it was ready
            mv = self.latest_models(key, sd.minutes, lt) or {}
            p = mv.get("prob_up")
            if p is not None:
                pa = p if side == "long" else 1 - p
                notes.append(f"models: {pa:.0%} for this direction ({', '.join(f'{k} {v:.0%}' for k, v in mv['calls'].items())}; {mv.get('age_bars', 0)} bar(s) old)")
                if sd.models == "confirm" and pa <= 0.45:
                    d["models"] = mv
                    return await self._reject(d, f"the models point the other way ({pa:.0%} for a {'rise' if side == 'long' else 'fall'})", "models")
            elif sd.models == "confirm":
                d["models"] = mv
                return await self._reject(d, "the models' prediction for this bar is not ready or failed"
                                          + (f" ({mv['error']})" if mv.get("error") else "") + ": a strategy that needs their confirmation does not wait", "models")
            else:
                notes.append("models: no valid prediction yet for this bar; decided on the rules")
        d["models"] = mv
        d["_shadow"]["models"] = mv

        # What is held, and its live quote.
        instrument, segment, trade_key, lot, label = "equity", "equity_intraday", key, 1, sym
        opt = None
        tq = wq
        if tg["kind"] == "index":
            fut = tg["future"]
            if self.cfg.index.instrument == "options" and not self.replay:
                try:
                    opt = await self.option(sym, side)
                except Exception as exc:  # noqa: BLE001
                    return await self._reject(d, f"the option chain could not be read ({exc})", "data")
                if not opt:
                    return await self._reject(d, "no at-the-money option with a live price", "data")
                instrument, segment, trade_key, lot, label = "option", "options", opt["key"], opt["lot"], opt["symbol"]
                tq = (await self.view.quotes([trade_key])).get(trade_key)
                if tq is None:
                    return await self._reject(d, f"no live quote for {label}", "data")
            else:
                instrument, segment, trade_key, lot, label = "future", "futures", fut["key"], int(fut["lot_size"]), fut["contract"]
        d["instrument"], d["traded"] = instrument, label

        # Per unit of what is held.
        if instrument == "option":
            delta = max(0.2, min(0.8, float(opt.get("delta") or 0.5)))
            prem = (tq.ask or tq.ltp)
            rpu = min(prem * 0.95, delta * risk_w * 1.1)
            reward_pu = delta * reward_w
            entry_u, exec_side, margin_pu = prem, "long", prem
            d["option"] = {"delta": _r(delta, 3), "premium": _r(prem, 2), "iv": opt.get("iv"), "expiry": opt.get("expiry"), "strike": opt.get("strike")}
            notes.append(f"{label}: delta {delta:.2f}, so a {risk_w:,.1f}-point stop on the futures risks about ₹{rpu:,.1f} of premium a unit")
        else:
            entry_u, rpu, reward_pu, exec_side = w_entry, risk_w, reward_w, side
            if instrument == "future":
                margin_pu = entry_u * (self.cfg.risk.futures_margin_pct / 100 if self.cfg.risk.leverage else 1.0)
            else:
                margin_pu = entry_u * (0.2 if self.cfg.risk.leverage else 1.0)
        q0 = max(lot, int(self.capital() * self.cfg.risk.risk_per_trade_pct / 100 / max(rpu, 1e-9) // lot * lot))
        exit_est = entry_u + (reward_pu if exec_side == "long" else -reward_pu)
        cpu = costs.round_trip(segment, exec_side, entry_u * q0, max(exit_est, 0.05) * q0) / q0
        d["charges_per_unit"] = _r(cpu, 4)
        d["_shadow"]["cost_r"] = cpu / rpu if rpu else None

        # The record: similar setups, and the trade-outcome model once validated (both prepared in the background).
        cand = {"strategy": row.id, "side": side, "regime": reg, "snapshot": snap, "models": mv, "symbol": sym, "sector": tg["sector"],
                "entry_minute": minute, "timeframe": sd.timeframe, "rr": rr, "cost_r": cpu / rpu if rpu else None,
                "scanner_score": (tg.get("row") or {}).get("score")}
        est = self.learner.estimate(cand)
        d["learner"] = {k: est[k] for k in ("verdict", "estimate_r", "size_factor", "why")} | {"evidence": est["evidence"][:5]}
        if est["verdict"] == "avoid":
            return await self._reject(d, est["why"], "learning")
        if est["size_factor"] < 1:
            factor *= est["size_factor"]
            size_notes.append(est["why"])
        af, an = allocation.factor(self._alloc, row.id, reg)
        d["allocation"] = (self._alloc.get(reg) or {}).get(row.id)
        if an:
            factor *= af
            size_notes.append(an)
        p_win = await self.meta.win_chance(self._samples, cand)
        if p_win is not None:
            be = 1 / (1 + max(rr - (cand["cost_r"] or 0), 0.1))
            d["meta"] = {"p_win": _r(p_win, 3), "break_even": _r(be, 3)}
            if p_win < be:
                return await self._reject(d, f"the trade-outcome model gives it {p_win:.0%}, under the {be:.0%} it needs to break even at this reward to risk", "learning")
            if p_win < be + 0.05:
                factor *= 0.75
                size_notes.append(f"trade-outcome model: {p_win:.0%}, close to break-even ({be:.0%})")
        outlook = self.state.get("outlook") or {}
        if outlook.get("stance") == "cautious":
            factor *= 0.5
            size_notes.append("the morning outlook is cautious: half size")

        # Events, news shocks and the safety engine's caution.
        restriction = await self._restriction(sym, tg["kind"], now, reads_news=bool(self._ctx_of(sd) & {"news_sentiment", "news_shock"}))
        cfac, cnotes = self.gov.caution(self.agent_id, now)
        if cfac < 1:
            factor *= cfac
            size_notes += cnotes
        if restriction:
            d["restriction"] = restriction

        # The risk engine.
        rc = Candidate(
            symbol=label, underlying=sym, sector=tg["sector"], side=exec_side, entry=entry_u,
            stop=entry_u - rpu if exec_side == "long" else entry_u + rpu, target=entry_u + reward_pu if exec_side == "long" else entry_u - reward_pu,
            margin_per_unit=margin_pu, risk_per_unit=rpu, reward_per_unit=reward_pu, lot=lot, charges_per_unit=cpu,
            spread_bps=tq.spread_bps, quote_age_s=max(0.0, now - tq.time) if tq.time else None, size_factor=factor, size_notes=size_notes,
            notional_per_unit=entry_u, correlations=self._correlations(key), restriction=restriction, direction=side,
        )
        if instrument == "option" and side == "short":
            notes.append("a fall is traded by buying a put: no short selling")
        res = risk_check(self.cfg.risk, self.book(), rc, minute, now)
        d["checks"] = res["checks"]
        d["size_factor"] = round(factor, 3)
        if not res["ok"]:
            return await self._reject(d, res["reason"], "risk")
        qty = res["qty"]
        brk = self.broker()
        if brk.live:
            cap = min(self.cfg.execution.max_order_value, float((self.gov.s.live.get(self.agent_id) or {}).get("max_order_value") or 0))
            most = int(cap // max(entry_u, 1e-9) // lot * lot)
            if most < lot:
                return await self._reject(d, f"one lot (₹{entry_u * lot:,.0f}) is over the real-order limit of ₹{cap:,.0f}", "risk")
            if qty > most:
                notes.append(f"real order capped at ₹{cap:,.0f}: {most} instead of {qty}")
                qty = most

        atr = f.last("atr", {"period": 14})
        d.update({"atr": atr, "context": ctx, "regime_detail": self.regime, "rules": sd.rules_text(),
                  "explain": {"long": strategies.explain(sd.long_entry, f, -1, ctx) if side == "long" and sd.long_entry else None,
                              "short": strategies.explain(sd.short_entry, f, -1, ctx) if side == "short" and sd.short_entry else None},
                  "scanner": {k: (tg.get("row") or {}).get(k) for k in ("score", "parts", "rvol_day", "move_atr", "spread_bps", "change_pct", "bias")},
                  "broker": brk.name})
        plan = {"row": row, "sd": sd, "key": key, "tg": tg, "side": side, "d": d, "notes": notes, "size_notes": size_notes, "factor": factor,
                "sym": sym, "idem": idem, "instrument": instrument, "segment": segment, "trade_key": trade_key, "lot": lot, "label": label,
                "exec_side": exec_side, "margin_pu": margin_pu, "rpu": rpu, "w_entry": w_entry, "stop": stop, "target": target, "qty": qty,
                "margin": margin_pu * qty, "notional": entry_u * qty, "entry_u": entry_u}

        # A resting limit entry (equity and futures; options enter at the market: their premium is not the signal's price).
        if sd.entry.type == "limit" and instrument != "option":
            close = float(f.close[-1])
            off = sd.entry.offset_atr * float(atr or 0)
            limit = round(close - off if side == "long" else close + off, 2)
            if (side == "long" and limit >= w_entry) or (side == "short" and limit <= w_entry):
                notes.append(f"the limit {limit:,.2f} is already reachable: entered at the market")
            else:
                return await self._place_limit(plan, limit, now)
        req = OrderRequest(idem=idem, purpose="entry", symbol=label, instrument_key=trade_key, side="buy" if exec_side == "long" else "sell",
                           qty=qty, lot=lot, product="I", tag=f"sa-{row.id[:12]}")
        try:
            ores = await brk.place(req, tq)
        except BrokerError as exc:
            await self._record_order(req, OrderResult("failed", note=str(exc)), now=now, broker=brk.name)
            await self.gov.note_order_failure(self.agent_id, str(exc), now)
            return await self._reject(d, f"the order failed: {exc}", "execution")
        if ores.status not in ("filled", "partial") or not ores.filled_qty:
            await self._record_order(req, ores, now=now, broker=brk.name)
            return await self._reject(d, ores.note or f"the order was {ores.status}", "execution")
        fill = execution.Fill(ores.filled_qty, float(ores.avg_price), ores.levels, ores.note)
        return await self._open(plan, fill, now, req=req, ores=ores)

    async def _place_limit(self, plan: dict, limit: float, now: float) -> Optional[str]:
        """Rests a limit entry: worked at every monitor tick until it fills, its bars run out, or trading stops."""
        sd, d = plan["sd"], plan["d"]
        brk = self.broker()
        req = OrderRequest(idem=plan["idem"], purpose="entry", symbol=plan["label"], instrument_key=plan["trade_key"],
                           side="buy" if plan["exec_side"] == "long" else "sell", qty=plan["qty"], order_type="limit", limit_price=limit,
                           lot=plan["lot"], product="I", tag=f"sa-{plan['row'].id[:12]}")
        expires = now + sd.entry.expire_bars * sd.minutes * 60
        ores = OrderResult("open", note=f"resting: limit {limit:,.2f}")
        if brk.live:
            try:
                ores = await brk.place(req)
            except BrokerError as exc:
                await self._record_order(req, OrderResult("failed", note=str(exc)), now=now, broker=brk.name)
                await self.gov.note_order_failure(self.agent_id, str(exc), now)
                return await self._reject(d, f"the limit order failed: {exc}", "execution")
        oid = await self._record_order(req, ores, now=now, broker=brk.name, expires=expires, data={"strategy": plan["row"].name})
        if oid is None:
            d.update({"result": "duplicate", "reason": "this signal's order was already sent"})
            self._note(d)
            return None
        plan.update({"order_id": oid, "limit": limit, "expires": expires, "req": req, "broker_order_id": ores.broker_order_id, "placed": now})
        self.pending[oid] = plan
        d.update({"result": "order", "order_id": oid, "limit": limit, "latency_ms": round((time.perf_counter() - d.pop("_t0", time.perf_counter())) * 1000, 1)})
        d["scorecard"] = self._scorecard(d, "order")
        self._note(d)
        await self.event("order", f"Limit {'buy' if req.side == 'buy' else 'sell'} {plan['qty']} {plan['label']} at ₹{limit:,.2f} ({plan['row'].name}); "
                         f"cancelled if not filled within {sd.entry.expire_bars} bar(s)", plan["sym"], {"order_id": oid})
        self._save(force=True)
        return oid

    async def _open(self, plan: dict, fill: execution.Fill, now: float, req: Optional[OrderRequest] = None, ores: Optional[OrderResult] = None) -> Optional[str]:
        """A filled entry becomes a position: its record, its order, its protective stop (real orders), the log."""
        row, sd, d, tg = plan["row"], plan["sd"], plan["d"], plan["tg"]
        side, stop, target, sym = plan["side"], plan["stop"], plan["target"], plan["sym"]
        instrument, segment, lot, label, exec_side = plan["instrument"], plan["segment"], plan["lot"], plan["label"], plan["exec_side"]
        sgn = 1 if side == "long" else -1
        brk = self.broker()
        if instrument == "option":
            fill_risk = plan["rpu"]
            w_fill = plan["w_entry"]
        else:
            w_fill = fill.price
            fill_risk = sgn * (fill.price - stop)
            if fill_risk <= 0:
                if brk.live and req is not None:
                    await self._flatten_live(req, fill.qty, f"filled at {fill.price:,.2f}, beyond the stop {stop:,.2f}")
                return await self._reject(d, f"filled at {fill.price:,.2f}, beyond the stop {stop:,.2f}", "execution")
        entry_charges = costs.charges(segment, "buy" if exec_side == "long" else "sell", fill.value)["total"]
        d.pop("_shadow", None)
        d["latency_ms"] = round((time.perf_counter() - d.pop("_t0", time.perf_counter())) * 1000, 1)
        d["fill"] = {"price": fill.price, "qty": fill.qty, "levels": fill.levels, "note": fill.note}
        tr = db.TradingTrade(
            agent_id=self.agent_id, mode=self.mode, idem_key=plan["idem"], status="open", strategy_id=row.id, strategy_name=row.name, timeframe=sd.timeframe,
            symbol=label, underlying=sym, sector=tg["sector"], instrument=instrument, trade_key=plan["trade_key"], watch_key=plan["key"], side=side,
            qty=fill.qty, lot=lot, entry_price=fill.price, watch_entry=w_fill, stop=stop, target=target, cur_stop=stop, margin=plan["margin_pu"] * fill.qty,
            risk_rupees=fill_risk * fill.qty, entry_charges=entry_charges, entry_time=datetime.fromtimestamp(now, timezone.utc),
            track={"best": w_fill, "mfe_r": 0.0, "mae_r": 0.0, "path": [], "trade_price": fill.price, "watch_price": w_fill, "qty0": fill.qty, "partials": []},
            decision=store.clean(d),
        )
        try:
            async with db.sessions()() as s:
                s.add(tr)
                await s.commit()
        except IntegrityError:
            d.update({"result": "duplicate", "reason": "this signal was already traded (same strategy, instrument, bar and side)"})
            self._note(d)
            return None
        p = pos_from_row(tr, sd)
        self.positions[tr.id] = p
        self.state["trades_today"] = int(self.state.get("trades_today") or 0) + 1
        if plan.get("order_id"):
            await self._update_order(plan["order_id"], status="filled", filled_qty=fill.qty, avg_price=fill.price, trade_id=tr.id, reason=fill.note or "limit reached")
        elif req is not None:
            await self._record_order(req, ores or OrderResult("filled", fill.qty, fill.price), trade_id=tr.id, now=now, broker=brk.name)
        if brk.live and self.cfg.execution.protective_stop and instrument != "option":
            await self._protective_stop(p)
        d.update({"result": "taken", "trade_id": tr.id, "qty": fill.qty, "price": fill.price})
        d["scorecard"] = self._scorecard(d, "taken")
        self._note(d)
        self.counts["trades"] += 1
        await self.gov.note_entry(self.agent_id, now)
        what = "Bought" if exec_side == "long" else "Sold short"
        factor = plan["factor"]
        await self.event("entry", f"{what} {fill.qty} {label} at ₹{fill.price:,.2f} ({row.name}, {side}): stop {stop:,.2f}, target {target:,.2f}"
                         + (" on the futures" if instrument == "option" else "") + (f"; size × {factor:.2f}" if factor < 1 else "")
                         + (" [REAL ORDER]" if brk.live else ""), sym, {"trade_id": tr.id, "notes": plan["notes"], "size_notes": plan["size_notes"]})
        self._save(force=True)
        return tr.id

    # --- open positions ----------------------------------------------------------------------------------------------

    async def _persist(self, p: Pos, **fields) -> None:
        async with db.sessions()() as s:
            t = await s.get(db.TradingTrade, p.id)
            if t is None:
                return
            for k, v in fields.items():
                setattr(t, k, v)
            t.track = store.clean(p.track)
            await s.commit()

    async def monitor(self, now: float, close_ts: float, force: Optional[str] = None) -> None:
        if self.pending:
            await self._work_pending(now, force)
        if not self.positions:
            return
        if not self.replay and time.time() - self._last_reconcile > 60:
            self._last_reconcile = time.time()
            await self._safe(self.reconcile())
        keys = sorted({p.watch_key for p in self.positions.values()} | {p.trade_key for p in self.positions.values()})
        try:
            quotes = await self.view.quotes(keys)
        except Exception as exc:  # noqa: BLE001 - retried at the next tick; stale prices are flagged below
            quotes = {}
            self.last_error = f"position quotes: {exc}"
        ranges = self.view.ranges(keys)
        minute = ist_minute(now)
        square = min(_hm(self.cfg.risk.square_off), ist_minute(close_ts) - 10)
        for p in list(self.positions.values()):
            wq, tq = quotes.get(p.watch_key), quotes.get(p.trade_key)
            if wq is None:
                age = now - (p.track.get("seen") or p.entry_ts)
                if age > self.cfg.risk.stale_quote_seconds * 4 and not p.track.get("stale_warned"):
                    p.track["stale_warned"] = True
                    await self.event("risk", f"{p.symbol}: no price for {int(age)} s; the position is held until one comes", p.underlying)
                if force or self.killed or minute >= square:
                    await self.close(p, force or ("kill switch" if self.killed else "square-off"), now, quotes)
                continue
            p.track["seen"] = now
            px = wq.ltp
            hi, lo, op = ranges.get(p.watch_key, (px, px, None))
            hi, lo = max(hi, px), min(lo, px)
            p.track["watch_price"] = px
            if tq is not None:
                p.track["trade_price"] = tq.ltp
            best = p.track.get("best", p.watch_entry)
            p.track["best"] = max(best, hi) if p.side == "long" else min(best, lo)
            hi_r, lo_r = (p.r_of(hi), p.r_of(lo)) if p.side == "long" else (p.r_of(lo), p.r_of(hi))
            p.track["mfe_r"] = round(max(p.track.get("mfe_r", 0.0), hi_r), 3)
            p.track["mae_r"] = round(min(p.track.get("mae_r", 0.0), lo_r), 3)
            m = p.track.get("m")
            if m is None or m[0] != minute:
                if m is not None and len(p.track.setdefault("path", [])) < 400:
                    p.track["path"].append([round(m[1], 3), round(m[2], 3), round(m[3], 3)])
                p.track["m"] = [minute, hi_r, lo_r, p.r_of(px)]
            else:
                m[1], m[2], m[3] = max(m[1], hi_r), min(m[2], lo_r), p.r_of(px)
            so = p.sd.scale_out if p.sd else None
            if so is not None and so.enabled and not p.track.get("scaled") and not force and not self.killed and hi_r >= so.at_r:
                lvl = p.watch_entry + p.sgn * so.at_r * p.risk_w
                await self.partial_exit(p, so.fraction, f"scale-out at {so.at_r:g}R", now, quotes, level=lvl, move_stop=so.move_stop == "entry")
            reason, level = None, None
            if force:
                reason = force
            elif self.killed:
                reason = "kill switch"
            elif op is not None and p.sgn * (op - p.cur_stop) <= 0:
                reason, level = "stop (gap)", op
            elif op is not None and p.sgn * (op - p.target) >= 0:
                reason, level = "target (gap)", op
            elif (lo <= p.cur_stop) if p.side == "long" else (hi >= p.cur_stop):
                reason, level = ("trailing stop" if abs(p.cur_stop - p.stop) > 1e-9 else "stop"), p.cur_stop
            elif (hi >= p.target) if p.side == "long" else (lo <= p.target):
                reason, level = "target", p.target
            elif minute >= square:
                reason = "square-off 15:20"
            elif now - p.entry_ts >= (p.decision.get("max_hold") or (p.sd.max_hold_minutes if p.sd else 60)) * 60:
                reason = "time"
            if reason:
                await self.close(p, reason, now, quotes, level)
        if self.positions and time.time() - self._last_persist > 30:
            self._last_persist = time.time()
            for p in self.positions.values():
                await self._persist(p)

    async def close(self, p: Pos, reason: str, now: float, quotes: Optional[dict] = None, level: Optional[float] = None) -> None:
        """Closes a position: the fill, the result after charges, the review, the learning."""
        if p.id not in self.positions:
            return
        quotes = quotes or {}
        tq = quotes.get(p.trade_key)
        wq = quotes.get(p.watch_key)
        slip = self.cfg.risk.slippage_bps / 10000
        e = 1 if p.exec_side == "long" else -1
        note = ""
        brk = self.broker()
        req = OrderRequest(idem=f"exit:{p.id}:{int(now)}", purpose="exit", symbol=p.symbol, instrument_key=p.trade_key, side="sell" if p.exec_side == "long" else "buy",
                           qty=p.qty, lot=p.lot, product="I")
        live_price = None
        if brk.live and not self.replay:
            await self._cancel_live_stop(p)
            try:
                ores = await brk.place(req, tq, must_complete=True)
            except BrokerError as exc:
                await self.gov.note_order_failure(self.agent_id, str(exc), now)
                await self.event("error", f"{p.symbol}: the exit order failed ({exc}); the position is still open at the broker and is retried", p.underlying)
                return
            if ores.status != "filled" or not ores.avg_price:
                await self._record_order(req, ores, trade_id=p.id, now=now, broker=brk.name)
                await self.event("error", f"{p.symbol}: the exit order is {ores.status} ({ores.note}); retried at the next check", p.underlying)
                return
            live_price = float(ores.avg_price)
        if live_price is not None:
            price, note = live_price, "real exit order"
        elif self.replay and level is not None and p.instrument != "option":
            price = level * (1 - e * slip)  # a stop or target inside the minute: filled at its level, like the backtest
        elif tq is not None:
            f = execution.fill("sell" if p.exec_side == "long" else "buy", p.qty, tq, self.cfg.risk.slippage_bps, p.lot, must_complete=True)
            price, note = f.price, f.note
        else:
            price = float(p.track.get("trade_price") or p.entry_price) * (1 - e * slip)
            note = "no live price: closed at the last one seen"
        w_exit = (wq.ltp if wq else None) or p.track.get("watch_price") or p.watch_entry
        if level is not None:
            w_exit = level
        parts = p.track.get("partials") or []
        qty0 = int(p.track.get("qty0") or p.qty)
        gross = e * (price - p.entry_price) * p.qty + sum(x.get("gross", 0.0) for x in parts)
        fees = costs.round_trip(p.segment, p.exec_side, p.entry_price * qty0, price * p.qty + sum(x.get("value", 0.0) for x in parts))
        net = gross - fees
        r = net / p.risk_rupees if p.risk_rupees else 0.0
        m = p.track.get("m")
        if m is not None:
            p.track.setdefault("path", []).append([round(m[1], 3), round(m[2], 3), round(m[3], 3)])
            p.track["m"] = None
        minutes = int((now - p.entry_ts) // 60)
        moved = 0 if abs(w_exit - p.watch_entry) < 1e-9 else (1 if w_exit > p.watch_entry else -1)
        sample = {
            "trade_id": p.id, "strategy": p.strategy_id, "side": p.side, "regime": p.decision.get("regime"), "snapshot": p.decision.get("snapshot"),
            "models": p.decision.get("models"), "symbol": p.underlying, "sector": p.sector, "r": round(r, 4), "timeframe": p.timeframe, "moved": moved,
            "entry_minute": ist_minute(p.entry_ts), "path": p.track.get("path"), "mfe_r": p.track.get("mfe_r"), "mae_r": p.track.get("mae_r"),
            "exit_reason": reason, "charges": round(fees, 2), "risk_rupees": round(p.risk_rupees, 2), "minutes": minutes, "rr": p.decision.get("rr"),
            "cost_r": round(fees / p.risk_rupees, 4) if p.risk_rupees else None, "scanner_score": (p.decision.get("scanner") or {}).get("score"),
            "max_hold_minutes": p.sd.max_hold_minutes if p.sd else None, "net": round(net, 2), "instrument": p.instrument,
            "entry_estimate_r": (p.decision.get("learner") or {}).get("estimate_r") if (p.decision.get("learner") or {}).get("verdict") != "learning" else None,
            "slippage_r": round(abs(p.watch_entry - (p.decision.get("entry_est") or p.watch_entry)) / p.risk_w, 3) if p.instrument != "option" else None,
            "strategy_version": p.decision.get("strategy_version"), "label_target_first": self._target_first(p, reason),
            "meta_p": (p.decision.get("meta") or {}).get("p_win"),
            "day": ist_date(p.entry_ts).isoformat(),
        }
        if parts:
            sample["partials"] = [{"qty": x["qty"], "r": x.get("r_level")} for x in parts]
        rv = learning.review(sample, self.learner)
        if note:
            rv.setdefault("notes", []).append(note)
        if parts:
            rv.setdefault("notes", []).append(f"{sum(x['qty'] for x in parts)} of {qty0} booked early ({', '.join(x['why'] for x in parts)})")
        await self._record_order(req, OrderResult("filled", p.qty, round(price, 4), note=note or reason), trade_id=p.id, now=now, broker=brk.name)
        del self.positions[p.id]
        self.realized += net
        self.state["consecutive_losses"] = int(self.state.get("consecutive_losses") or 0) + 1 if net < 0 else 0
        if net < 0:
            self.state.setdefault("last_loss_at", {})[p.underlying] = now
        await self._persist(p, status="closed", exit_price=round(price, 4), exit_time=datetime.fromtimestamp(now, timezone.utc), exit_reason=reason,
                            gross=round(gross, 2), charges=round(fees + 0.0, 2), net=round(net, 2), r=round(r, 4), review=store.clean(rv))
        await store.add_samples([sample], "replay" if self.replay else "live", p.strategy_id, self.agent_id)
        self._samples.append({**sample, "source": "replay" if self.replay else "live"})
        self.learner = learning.Learner(self._samples)
        self._alloc = allocation.compute(self._samples)
        self.counts["closed"] += 1
        verb = "Sold" if p.exec_side == "long" else "Bought back"
        await self.event("exit", f"{verb} {p.qty} {p.symbol} at ₹{price:,.2f} ({reason}): {'+' if net >= 0 else '−'}₹{abs(net):,.0f} after ₹{fees:,.0f} charges ({r:+.2f}R)",
                         p.underlying, {"trade_id": p.id, "review": rv})
        if self.meta.note_closed():
            self.meta.check_later(self._samples)
        if not self.replay:
            await self._maybe_pause(p.strategy_id)
            if self.cfg.llm_mode == "enhanced":
                self._spawn(self._trade_note(p.id, sample, rv))
        self._save(force=True)

    @staticmethod
    def _target_first(p: Pos, reason: str) -> Optional[int]:
        """The trade-success label: 1 when the target was reached before the stop within the holding time."""
        rr = abs(p.target - p.watch_entry) / p.risk_w
        for hi_r, lo_r, _ in p.track.get("path") or []:
            if lo_r <= -1:
                return 0
            if hi_r >= rr:
                return 1
        return 1 if reason.startswith("target") else 0

    async def option(self, underlying: str, side: str, fresh: bool = False) -> Optional[dict]:
        """The at-the-money option to buy, refreshed in the background every scan (a decision uses the cached one)."""
        hit = self._opts.get((underlying, side))
        if hit and not fresh and time.time() - hit[0] < 90:
            return hit[1]
        o = await self.view.option_for(underlying, side)
        self._opts[(underlying, side)] = (time.time(), o)
        return o

    async def _safe(self, coro) -> None:
        try:
            await coro
        except Exception as exc:  # noqa: BLE001 - background work: recorded, never raised into trading
            self.last_error = f"background: {type(exc).__name__}: {exc}"[:300]

    def _spawn(self, coro) -> None:
        t = asyncio.create_task(coro)
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def _maybe_pause(self, sid: str) -> None:
        mine = [t for t in self._samples if t.get("strategy") == sid and t.get("source") == "live"]
        for prop in learning.proposals({sid: mine}):
            if prop["kind"] != "pause":
                continue
            async with db.sessions()() as s:
                row = await s.get(db.TradingStrategy, sid)
                if row is not None and row.status == "active":
                    row.status, row.status_note = "paused", prop["text"]
                    await s.commit()
                    await self.event("learn", f"Paused {row.name}: {prop['text']}")
                    self._strats_at = 0

    # --- the trade execution engine: brokers, orders, limit entries, partial exits, reconciliation ---------------------

    def broker(self):
        """Where orders go: the paper broker, unless every live gate is open (governance.live_status)."""
        want = "paper"
        if not self.replay and self.gov.live_status(self.agent_id, self.cfg.execution.broker)["live"]:
            want = "upstox"
        if self._broker is None or self._broker.name != want:
            if want == "upstox":
                try:
                    self._broker = UpstoxBroker(config.UPSTOX_TRADING_TOKEN)
                except BrokerError as exc:
                    self.last_error = str(exc)
                    self._broker = PaperBroker(self.cfg.risk.slippage_bps)
            else:
                self._broker = PaperBroker(self.cfg.risk.slippage_bps)
        if isinstance(self._broker, PaperBroker):
            self._broker.slippage_bps = self.cfg.risk.slippage_bps
        return self._broker

    async def _record_order(self, req: OrderRequest, res: OrderResult, trade_id: Optional[str] = None, now: Optional[float] = None, broker: str = "paper",
                            expires: Optional[float] = None, data: Optional[dict] = None) -> Optional[str]:
        """Files an order (any outcome). None when the same order (idem key) was filed before."""
        when = datetime.fromtimestamp(now or self.view.now(), timezone.utc)
        try:
            async with db.sessions()() as s:
                o = db.TradingOrder(
                    agent_id=self.agent_id, mode=self.mode, idem_key=req.idem[:200], trade_id=trade_id, purpose=req.purpose, broker=broker,
                    broker_order_id=res.broker_order_id, symbol=req.symbol, instrument_key=req.instrument_key, side=req.side, order_type=req.order_type,
                    qty=req.qty, filled_qty=res.filled_qty, limit_price=req.limit_price, trigger_price=req.trigger_price, avg_price=res.avg_price,
                    status=res.status, reason=(res.note or "")[:500], expires_at=datetime.fromtimestamp(expires, timezone.utc) if expires else None,
                    data=store.clean(data or {}), created_at=when, updated_at=when,
                )
                s.add(o)
                await s.commit()
                return o.id
        except IntegrityError:
            return None
        except Exception:  # noqa: BLE001 - the order record must never stop trading
            logger.exception("could not record an order")
            return None

    async def _update_order(self, order_id: str, **fields) -> None:
        try:
            async with db.sessions()() as s:
                o = await s.get(db.TradingOrder, order_id)
                if o is not None:
                    for k, v in fields.items():
                        setattr(o, k, v)
                    o.updated_at = datetime.fromtimestamp(self.view.now(), timezone.utc)
                    await s.commit()
        except Exception:  # noqa: BLE001
            logger.exception("could not update an order")

    async def _work_pending(self, now: float, force: Optional[str] = None) -> None:
        """Resting limit entries: filled when the market reaches them; cancelled when their bars run out, trading stops
        (pause, kill switch, a breaker, the day's suspension) or the session ends."""
        brk = self.broker()
        keys = sorted({x["trade_key"] for x in self.pending.values()})
        try:
            quotes = await self.view.quotes(keys)
        except Exception:  # noqa: BLE001 - retried at the next tick
            return
        blocked = force or ("kill switch" if self.killed else None) or ("paused" if self.paused else None) or self.gov.block(self.agent_id, now) \
            or ((self.state.get("suspended") or {}).get("reason"))
        for oid, plan in list(self.pending.items()):
            why = blocked or ("not filled in time" if now >= plan["expires"] else None)
            if why:
                await self.cancel_order(oid, why, now)
                continue
            q = quotes.get(plan["trade_key"])
            res: Optional[OrderResult] = None
            if brk.live and plan.get("broker_order_id"):
                try:
                    res = await brk.status(plan["broker_order_id"])
                except BrokerError:
                    res = None
                if res is not None and res.status in ("rejected", "cancelled"):
                    self.pending.pop(oid, None)
                    await self._update_order(oid, status=res.status, reason=res.note)
                    await self.event("order", f"{plan['label']}: the limit order was {res.status} at the broker ({res.note})", plan["sym"])
                    continue
                if res is not None and res.status != "filled":
                    res = None
            elif q is not None:
                res = PaperBroker(self.cfg.risk.slippage_bps).try_limit(plan["req"], q)
            if res is None or not res.filled_qty:
                continue
            self.pending.pop(oid, None)
            fill = execution.Fill(res.filled_qty, float(res.avg_price), 0, res.note)
            d = plan["d"]
            d["_t0"] = time.perf_counter()
            d["notes"].append(f"limit {plan['limit']:,.2f} filled after {int((now - plan['placed']) // 60)} min")
            await self._open(plan, fill, now)

    async def cancel_order(self, order_id: str, why: str, now: Optional[float] = None) -> bool:
        plan = self.pending.pop(order_id, None)
        if plan is None:
            return False
        brk = self.broker()
        if brk.live and plan.get("broker_order_id"):
            try:
                await brk.cancel(plan["broker_order_id"])
            except BrokerError as exc:
                await self.event("error", f"{plan['label']}: cancelling the limit order at the broker failed ({exc}); check it in Upstox", plan["sym"])
        status = "expired" if why == "not filled in time" else "cancelled"
        await self._update_order(order_id, status=status, reason=why)
        d = plan["d"]
        d["result"], d["reason"], d["stage"] = "rejected", f"limit order {status}: {why}", "execution"
        d["scorecard"] = self._scorecard(d, "rejected")
        self.counts["rejected: execution"] += 1
        await self.event("order", f"{plan['label']}: limit order at ₹{plan['limit']:,.2f} {status} ({why})", plan["sym"], {"order_id": order_id})
        return True

    async def partial_exit(self, p: Pos, fraction: float, why: str, now: float, quotes: Optional[dict] = None, level: Optional[float] = None,
                           move_stop: bool = False) -> Optional[dict]:
        """Books part of a position (scale-out or by hand): the part's fill and result are kept on the position."""
        part = int(p.qty * fraction // p.lot * p.lot)
        if part < p.lot or p.qty - part < p.lot:
            p.track["scaled"] = True  # too small to split: kept whole
            return None
        quotes = quotes or {}
        tq = quotes.get(p.trade_key)
        e = 1 if p.exec_side == "long" else -1
        slip = self.cfg.risk.slippage_bps / 10000
        brk = self.broker()
        req = OrderRequest(idem=f"partial:{p.id}:{int(now)}", purpose="partial", symbol=p.symbol, instrument_key=p.trade_key,
                           side="sell" if p.exec_side == "long" else "buy", qty=part, lot=p.lot, product="I")
        if brk.live and not self.replay:
            try:
                ores = await brk.place(req, tq, must_complete=True)
            except BrokerError as exc:
                await self.gov.note_order_failure(self.agent_id, str(exc), now)
                await self.event("error", f"{p.symbol}: the partial exit failed ({exc})", p.underlying)
                return None
            if ores.status != "filled" or not ores.avg_price:
                return None
            price = float(ores.avg_price)
        elif self.replay and level is not None and p.instrument != "option":
            price = level * (1 - e * slip)
        elif tq is not None:
            f = execution.fill(req.side, part, tq, self.cfg.risk.slippage_bps, p.lot, must_complete=True)
            price = f.price
        else:
            return None
        gross = e * (price - p.entry_price) * part
        rec = {"qty": part, "price": round(price, 4), "value": round(price * part, 2), "gross": round(gross, 2), "at": now, "why": why,
               "r_level": round(p.r_of(level if level is not None else (p.track.get("watch_price") or p.watch_entry)), 2)}
        before = p.qty
        p.track.setdefault("partials", []).append(rec)
        p.track["scaled"] = True
        p.qty -= part
        p.margin *= p.qty / before
        moved = ""
        if move_stop and (p.watch_entry - p.cur_stop) * p.sgn > 0:
            p.cur_stop = p.watch_entry
            moved = f"; the rest's stop moved to the entry {p.watch_entry:,.2f}"
            await self._move_live_stop(p)
        elif brk.live:
            await self._move_live_stop(p)
        await self._persist(p, qty=p.qty, margin=p.margin, cur_stop=p.cur_stop)
        await self._record_order(req, OrderResult("filled", part, round(price, 4), note=why), trade_id=p.id, now=now, broker=brk.name)
        await self.event("exit", f"{'Sold' if p.exec_side == 'long' else 'Bought back'} {part} of {before} {p.symbol} at ₹{price:,.2f} ({why}): "
                         f"{'+' if gross >= 0 else '−'}₹{abs(gross):,.0f} before charges{moved}", p.underlying, {"trade_id": p.id, "partial": rec})
        self._save(force=True)
        return rec

    async def manual_exit(self, trade_id: str, fraction: float = 1.0) -> dict:
        p = self.positions.get(trade_id)
        if p is None and trade_id in self.swing.positions:
            return await self.swing.exit_now(trade_id)
        if p is None:
            raise KeyError("no such open position")
        now = self.view.now()
        try:
            quotes = await self.view.quotes(list({p.trade_key, p.watch_key}))
        except Exception:  # noqa: BLE001 - closed at the last price seen
            quotes = {}
        if fraction >= 0.999:
            await self.close(p, "closed by hand", now, quotes)
            return {"closed": True}
        rec = await self.partial_exit(p, fraction, "part closed by hand", now, quotes)
        if rec is None:
            raise ValueError(f"{p.qty} units cannot be split into whole lots of {p.lot}")
        return {"closed": False, "partial": rec}

    async def modify_position(self, trade_id: str, stop: Optional[float] = None, target: Optional[float] = None) -> dict:
        """Changes an open position's stop or target by hand (on the watched price), within sane bounds."""
        p = self.positions.get(trade_id)
        if p is None:
            raise KeyError("no such open position")
        px = p.track.get("watch_price") or p.watch_entry
        if stop is not None:
            if p.sgn * (px - stop) <= 0:
                raise ValueError(f"the stop {stop:,.2f} is on the wrong side of the price {px:,.2f}")
            p.cur_stop = float(stop)
        if target is not None:
            if p.sgn * (target - px) <= 0:
                raise ValueError(f"the target {target:,.2f} is on the wrong side of the price {px:,.2f}")
            p.target = float(target)
        await self._persist(p, cur_stop=p.cur_stop, target=p.target)
        await self._move_live_stop(p)
        await self.event("system", f"{p.symbol}: changed by hand: stop {p.cur_stop:,.2f}, target {p.target:,.2f}", p.underlying)
        return {"stop": p.cur_stop, "target": p.target}

    async def modify_order(self, order_id: str, limit: float) -> dict:
        plan = self.pending.get(order_id)
        if plan is None:
            raise KeyError("no such waiting order")
        side = plan["side"]
        if (side == "long" and limit >= plan["stop"] and limit > 0) or (side == "short" and limit <= plan["stop"]):
            plan["limit"] = round(float(limit), 2)
            plan["req"].limit_price = plan["limit"]
        else:
            raise ValueError("the limit must stay on the right side of the stop")
        brk = self.broker()
        if brk.live and plan.get("broker_order_id"):
            await brk.modify(plan["broker_order_id"], qty=plan["qty"], price=plan["limit"], order_type="limit")
        await self._update_order(order_id, limit_price=plan["limit"], reason=f"limit changed to {plan['limit']:,.2f}")
        await self.event("order", f"{plan['label']}: limit changed to ₹{plan['limit']:,.2f}", plan["sym"], {"order_id": order_id})
        return {"limit": plan["limit"]}

    async def reconcile(self) -> dict:
        """The book against the record (and the broker, with real orders): positions the database holds open but this
        engine does not are taken back; the reverse are dropped; a broker that disagrees stops new trades."""
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode,
                                                                  db.TradingTrade.status == "open"))).scalars().all()
        ids = {r.id for r in rows}
        fixed = []
        for r in rows:
            if r.id not in self.positions:
                row_sd = self._strats.get(r.strategy_id, (None, None))[1]
                self.positions[r.id] = pos_from_row(r, row_sd)
                fixed.append(f"{r.symbol}: open in the record, taken back")
        for pid in [k for k in self.positions if k not in ids]:
            fixed.append(f"{self.positions[pid].symbol}: closed in the record, dropped")
            del self.positions[pid]
        out = {"checked": len(rows), "fixed": fixed}
        brk = self.broker()
        if brk.live:
            try:
                held = await brk.positions() or []
            except BrokerError as exc:
                out["broker"] = f"could not be read: {exc}"
                held = None
            if held is not None:
                at_broker = {h["instrument_key"]: h["qty"] for h in held}
                want: Dict[str, int] = {}
                for p in self.positions.values():
                    want[p.trade_key] = want.get(p.trade_key, 0) + (p.qty if p.exec_side == "long" else -p.qty)
                diff = [f"{k}: broker {at_broker.get(k, 0)}, engine {v}" for k, v in want.items() if at_broker.get(k, 0) != v]
                out["broker_mismatch"] = diff
                if diff:
                    await self.gov.trip(f"reconciliation {self.agent_id[:8]}", "the broker's positions differ from the engine's: " + "; ".join(diff[:3]),
                                        60, scope=self.agent_id)
        if fixed:
            await self.event("system", "Reconciled: " + "; ".join(fixed[:5]))
        self.state["reconciled"] = {"at": time.time(), **{k: v for k, v in out.items() if k != "checked"}}
        return out

    async def _protective_stop(self, p: Pos) -> None:
        brk = self.broker()
        req = OrderRequest(idem=f"stop:{p.id}", purpose="stop", symbol=p.symbol, instrument_key=p.trade_key, side="sell" if p.exec_side == "long" else "buy",
                           qty=p.qty, order_type="stop", trigger_price=round(p.cur_stop, 2), lot=p.lot, product="I")
        try:
            res = await brk.place(req)
        except BrokerError as exc:
            await self.event("error", f"{p.symbol}: the protective stop order failed ({exc}); the engine watches the stop itself", p.underlying)
            return
        p.track["stop_order"] = res.broker_order_id
        await self._record_order(req, res, trade_id=p.id, broker=brk.name)

    async def _move_live_stop(self, p: Pos) -> None:
        oid = p.track.get("stop_order")
        brk = self.broker()
        if not oid or not brk.live:
            return
        try:
            await brk.modify(oid, qty=p.qty, trigger=round(p.cur_stop, 2), order_type="stop")
        except BrokerError as exc:
            await self.event("error", f"{p.symbol}: moving the stop order at the broker failed ({exc})", p.underlying)

    async def _cancel_live_stop(self, p: Pos) -> None:
        oid = p.track.pop("stop_order", None)
        brk = self.broker()
        if oid and brk.live:
            try:
                await brk.cancel(oid)
            except BrokerError as exc:
                await self.event("error", f"{p.symbol}: cancelling the stop order failed ({exc}); check Upstox", p.underlying)

    async def _flatten_live(self, req: OrderRequest, qty: int, why: str) -> None:
        brk = self.broker()
        back = OrderRequest(idem=f"flatten:{req.idem}"[:200], purpose="exit", symbol=req.symbol, instrument_key=req.instrument_key,
                            side="sell" if req.side == "buy" else "buy", qty=qty, lot=req.lot, product=req.product)
        try:
            res = await brk.place(back)
            await self._record_order(back, res, broker=brk.name)
        except BrokerError as exc:
            await self.gov.trip(f"unprotected {self.agent_id[:8]}", f"{req.symbol}: filled beyond its stop and the closing order failed ({exc})", 375, scope=self.agent_id)
        await self.event("risk", f"{req.symbol}: {why}; closed again at once", None)

    # --- events, news shocks, correlation, the market's ML read --------------------------------------------------------

    async def _ext_get(self, key: tuple, ttl: float, fn) -> Any:
        hit = self._ext.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        try:
            v = await fn()
        except Exception as exc:  # noqa: BLE001 - outside information is optional: unknown, never an error
            self.counts[f"{key[0]} failed"] += 1
            self.last_error = f"{key[0]}: {type(exc).__name__}: {exc}"[:300]
            v = None
        self._ext[key] = (time.time(), v)
        return v

    async def _restriction(self, sym: Optional[str], kind: str, now: float, reads_news: bool = False) -> Optional[str]:
        """A market event (results, RBI policy...) or a news shock that blocks a new trade here now, in plain words."""
        events = getattr(self.services, "events", None)
        when = datetime.fromtimestamp(now, IST)
        if events is not None and hasattr(events, "restriction"):
            # A stock trades as equity; an index signal as its option or future (on the underlying: NIFTY, BANKNIFTY);
            # no symbol = the market-wide events (RBI, budget) and the index ones (CPI, GDP).
            if kind == "stock":
                ik, s_ = "equity", sym
            elif sym:
                ik, s_ = ("future" if self.cfg.index.instrument == "futures" or self.replay else "option"), sym
            else:
                ik, s_ = "index", None
            r = await self._ext_get(("events", s_, ik, int(now // 60)), 55, lambda: events.restriction(s_, ik, when))
            if r:
                return str(r.get("why") or r.get("event", {}).get("title") or "a market event") + (f" (until {r['until']})" if r.get("until") else "")
        sent = getattr(self.services, "sentiment", None)
        if sym and kind == "stock" and not reads_news and not self.replay and sent is not None and hasattr(sent, "shock"):
            sh = await self._ext_get(("news shock", sym), 300, lambda: sent.shock(sym))
            if sh:
                return f"news shock: {sh.get('reason') or sh.get('why') or 'an unusual burst of news'}"
        return None

    def _correlations(self, key: str) -> Dict[str, float]:
        """Correlation of 5-minute returns (the last CORR_BARS bars both have) with each open position's instrument."""
        if not self.positions and not self.pending:
            return {}
        now = self.view.now()
        mine = self._frame(key, 5, now)
        if mine is None or mine.n < 30:
            return {}
        out: Dict[str, float] = {}
        others = {p.underlying: p.watch_key for p in self.positions.values()}
        others.update({x["sym"]: x["key"] for x in self.pending.values()})
        for und, wk in others.items():
            f2 = self._frame(wk, 5, now)
            if f2 is None or f2.n < 30:
                continue
            common, ia, ib = np.intersect1d(mine.t, f2.t, return_indices=True)
            if len(common) < 30:
                continue
            ia, ib = ia[-CORR_BARS - 1:], ib[-CORR_BARS - 1:]
            a, b = np.diff(np.log(mine.close[ia])), np.diff(np.log(f2.close[ib]))
            if a.std() == 0 or b.std() == 0:
                continue
            out[und] = round(float(np.corrcoef(a, b)[0, 1]), 3)
        return out

    def _market_ml_due(self, nkey: str) -> None:
        if time.time() - self._market_ml_at < MARKET_ML_SECONDS:
            return
        self._market_ml_at = time.time()
        self._spawn(self._safe(self._run_market_ml(nkey)))

    async def _run_market_ml(self, nkey: str) -> None:
        """The hidden Markov model (turbulent state?), Isolation Forest (unusual activity?) and GARCH (expected
        volatility) on the Nifty futures' 5-minute bars. Each can only add a tag or make trades smaller."""
        bars = resample(self._bars.get(nkey) or [], 5, self.view.now(), keep=MODEL_BARS, lag=LIVE_LAG)
        if len(bars) < 200:
            return
        body = body_of("NIFTY", bars.tolist())
        out: dict = {"at": time.time(), "errors": {}}
        async with self._ml_gate:
            try:
                rg = await self.services.ml.regime(body, 2)
                states = rg.get("states") or []
                if states:
                    worst = max(states, key=lambda x: x.get("volatility_pct") or x.get("volatility") or 0)
                    tp = worst.get("probability_now", worst.get("prob_now"))
                    out["turbulent_prob"] = _r(tp, 3) if tp is not None else None
                    out["state"] = (rg.get("current") or {}).get("label") if isinstance(rg.get("current"), dict) else rg.get("current")
                    # "steady" states (volatilities within 1.25x of each other) are never called turbulent by the ML server.
                    label = str(worst.get("label") or "")
                    trusted = (rg.get("validation") or {}).get("status") != "FAILED"
                    out["turbulent"] = bool(tp is not None and tp >= 0.6 and len(states) > 1 and label.startswith("turbulent") and trusted)
            except Exception as exc:  # noqa: BLE001 - an ML server without these routes (not yet deployed) or down
                out["errors"]["regime"] = str(exc)[:160]
            try:
                an = await self.services.ml.anomaly(body, 20)
                out["anomaly_score"] = an.get("latest_score")
                out["anomaly"] = bool(an.get("is_anomaly"))
            except Exception as exc:  # noqa: BLE001
                out["errors"]["anomaly"] = str(exc)[:160]
            try:
                vo = await self.services.ml.volatility(body, 6, 252 * 75)
                out["expected_volatility_pct"] = vo.get("total_pct", vo.get("horizon_volatility_pct"))
                out["volatility_check"] = (vo.get("validation") or {}).get("status")
            except Exception as exc:  # noqa: BLE001
                out["errors"]["volatility"] = str(exc)[:160]
        self._market_ml = out
        if out.get("anomaly"):
            await self.gov.trip("unusual activity", f"Isolation Forest flags the Nifty's latest bars (score {out.get('anomaly_score')})", 15, kind="caution")
        if out.get("turbulent"):
            await self.gov.trip("turbulent market", f"the hidden Markov model puts the Nifty in its turbulent state ({out['turbulent_prob']:.0%})", 15, kind="caution")

    # --- the decision scorecard ------------------------------------------------------------------------------------------

    def _scorecard(self, d: dict, outcome: str) -> List[dict]:
        """Every engine's view of one signal, in one table: what it said and whether it passed."""
        snap = d.get("snapshot") or {}
        side = d.get("side", "long")
        sgn = 1 if side == "long" else -1
        stage = d.get("stage")
        rows: List[dict] = [{"analysis": "Technical analysis (strategy rules)", "result": f"{d.get('strategy_name')}: rules met", "ok": True}]

        def num(k):
            v = snap.get(k)
            return None if v is None else float(v)

        e20, e50, rib = num("ema20_dist_atr"), num("ema50_dist_atr"), num("ribbon_aligned")
        if e20 is not None or rib is not None:
            ok = (e20 is not None and sgn * e20 > 0) and (e50 is None or sgn * e50 > 0)
            txt = f"price {'above' if (e20 or 0) > 0 else 'below'} EMA 20 ({e20:+.2f} ATR)" if e20 is not None else ""
            if rib is not None:
                txt += f"{'; ' if txt else ''}ribbon {'aligned up' if rib > 0 else 'aligned down' if rib < 0 else 'tangled'}"
            rows.append({"analysis": "EMA confirmation", "result": txt, "ok": bool(ok)})
        rv = num("rvol") if num("rvol") is not None else num("rvol_tod")
        if rv is not None:
            rows.append({"analysis": "Volume confirmation", "result": f"relative volume {rv:.2f}× ({'strong' if rv >= 1.5 else 'normal' if rv >= 1 else 'weak'})", "ok": rv >= 1.0})
        mv = d.get("models") or {}
        if mv.get("prob_up") is not None:
            pa = mv["prob_up"] if side == "long" else 1 - mv["prob_up"]
            rows.append({"analysis": "AI model prediction", "result": f"{pa:.0%} for this direction", "ok": pa > 0.5})
        elif "models" in d:
            rows.append({"analysis": "AI model prediction", "result": "no valid prediction for this bar", "ok": None})
        reg = d.get("regime")
        if reg:
            rows.append({"analysis": "Market regime", "result": reg + (f" ({', '.join(d.get('tags') or [])})" if d.get("tags") else ""), "ok": stage != "regime"})
        ctx = d.get("context") or {}
        if ctx.get("news_sentiment") is not None:
            ns = float(ctx["news_sentiment"])
            rows.append({"analysis": "News sentiment", "result": f"{ns:+.2f}", "ok": sgn * ns >= -0.1})
        if d.get("restriction") or stage == "risk":
            rows.append({"analysis": "Events and news shocks", "result": d.get("restriction") or "nothing blocks it", "ok": not d.get("restriction")})
        lr = d.get("learner") or {}
        if lr:
            rows.append({"analysis": "Strategy match and record", "result": lr.get("why") or lr.get("verdict"), "ok": lr.get("verdict") != "avoid" and stage != "learning"})
        checks = {c["check"]: c for c in d.get("checks") or []}
        if "Spread" in checks:
            rows.append({"analysis": "Liquidity", "result": checks["Spread"]["detail"], "ok": checks["Spread"]["ok"]})
        if checks:
            bad = [c["check"] for c in checks.values() if not c["ok"]]
            rows.append({"analysis": "Risk management", "result": "passed" if not bad else "failed: " + ", ".join(bad), "ok": not bad})
        est = lr.get("estimate_r")
        if est is not None:
            rows.append({"analysis": "Expected return after costs", "result": f"{est:+.2f}R from similar trades", "ok": est > 0})
        elif d.get("rr") is not None:
            net = (d.get("rr") or 0) - float(((d.get("_shadow") or {}).get("cost_r")) or 0)
            rows.append({"analysis": "Reward to risk after costs", "result": f"1:{net:.2f}", "ok": net > 1})
        if outcome in ("taken", "order"):
            final = ("BUY" if side == "long" else "SELL") + (" (limit order)" if outcome == "order" else "")
        elif d.get("reason") and "already holding" in str(d.get("reason")):
            final = "HOLD (already in a position)"
        else:
            final = "NO TRADE"
        rows.append({"analysis": "Final decision", "result": final, "ok": outcome in ("taken", "order")})
        return rows

    # --- kill switch, pause, recovery ----------------------------------------------------------------------------------

    async def kill(self) -> int:
        self.killed = True
        for oid in list(self.pending):
            await self.cancel_order(oid, "kill switch")
        n = len(self.positions)
        if self.positions:
            keys = list({p.trade_key for p in self.positions.values()} | {p.watch_key for p in self.positions.values()})
            try:
                quotes = await self.view.quotes(keys)
            except Exception:  # noqa: BLE001 - closed at the last prices seen
                quotes = {}
            for p in list(self.positions.values()):
                await self.close(p, "kill switch", self.view.now(), quotes)
        self._save(force=True)
        return n

    async def recover(self) -> None:
        """After a restart: positions of an earlier day (the backend was down at 15:20) are closed at the latest price
        and flagged; today's are managed again."""
        today = ist_date(self.view.now())
        try:
            async with db.sessions()() as s:
                left = (await s.execute(select(db.TradingOrder).where(db.TradingOrder.agent_id == self.agent_id, db.TradingOrder.mode == self.mode,
                                                                      db.TradingOrder.status.in_(["open", "pending", "partial"])))).scalars().all()
                for o in left:
                    if o.broker_order_id and o.broker != "paper":
                        try:
                            await self.broker().cancel(o.broker_order_id)
                        except BrokerError:
                            pass
                    o.status, o.reason = "expired", "the backend restarted while it waited"
                await s.commit()
        except Exception:  # noqa: BLE001
            logger.exception("could not expire waiting orders")
        late = [p for p in self.positions.values() if ist_date(p.entry_ts) < today]
        if late:
            keys = list({p.trade_key for p in late} | {p.watch_key for p in late})
            try:
                quotes = await self.view.quotes(keys)
            except Exception:  # noqa: BLE001
                quotes = {}
            for p in late:
                await self.close(p, "closed late: the backend was down at the square-off", self.view.now(), quotes)
                await self.event("risk", f"{p.symbol} was still open from {ist_date(p.entry_ts).isoformat()} (the backend was down at 15:20): closed at the latest price", p.underlying)
        if self.positions:
            await self.event("system", f"Resumed after a restart: managing {len(self.positions)} open position(s)")

    # --- the end of the day ----------------------------------------------------------------------------------------------

    async def end_of_day(self, day: date) -> dict:
        shadows = await self.resolve_shadows()  # first: what the signals not taken would have done
        start = datetime(day.year, day.month, day.day, tzinfo=IST).astimezone(timezone.utc)
        async with db.sessions()() as s:
            trades = (await s.execute(select(db.TradingTrade).where(
                db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.entry_time >= start,
                db.TradingTrade.entry_time < start + timedelta(days=1)))).scalars().all()
        closed = [t for t in trades if t.status == "closed"]
        rs = [t.r for t in closed if t.r is not None]
        nets = [t.net or 0 for t in closed]
        by_s: Dict[str, List[db.TradingTrade]] = {}
        for t in closed:
            by_s.setdefault(t.strategy_name, []).append(t)
        rej = Counter(d.get("stage") for d in self.decisions if d.get("result") == "rejected" and ist_date(d["at"]) == day)
        reasons = Counter(d.get("reason") for d in self.decisions if d.get("result") == "rejected" and ist_date(d["at"]) == day)
        wrong = Counter(w for t in closed for w in ((t.review or {}).get("wrong") or []))
        right = Counter(w for t in closed for w in ((t.review or {}).get("right") or []))
        start_eq = float(self.state.get("day_start_equity") or self.cfg.risk.capital)
        end_eq = self.equity()
        rep = {
            "day": day.isoformat(), "trades": len(closed), "still_open": len(trades) - len(closed), "wins": sum(1 for x in nets if x > 0),
            "losses": sum(1 for x in nets if x < 0), "win_rate": _r(sum(1 for x in nets if x > 0) / len(nets), 3) if nets else None,
            "net": _r(sum(nets)), "gross": _r(sum(t.gross or 0 for t in closed)), "charges": _r(sum(t.charges or 0 for t in closed)),
            "avg_r": _r(float(np.mean(rs)), 3) if rs else None,
            "best": max(({"symbol": t.symbol, "net": t.net, "r": t.r, "strategy": t.strategy_name} for t in closed), key=lambda x: x["net"] or 0, default=None),
            "worst": min(({"symbol": t.symbol, "net": t.net, "r": t.r, "strategy": t.strategy_name} for t in closed), key=lambda x: x["net"] or 0, default=None),
            "by_strategy": {k: {"trades": len(v), "net": _r(sum(t.net or 0 for t in v)), "avg_r": _r(float(np.mean([t.r or 0 for t in v])), 3),
                                "win_rate": _r(sum(1 for t in v if (t.net or 0) > 0) / len(v), 3)} for k, v in sorted(by_s.items())},
            "by_exit": dict(Counter(t.exit_reason for t in closed)), "signals": sum(1 for d in self.decisions if ist_date(d["at"]) == day),
            "rejected_by_stage": dict(rej), "top_rejections": [{"reason": k, "count": v} for k, v in reasons.most_common(6)],
            "went_wrong": [{"text": k, "count": v} for k, v in wrong.most_common(6)], "went_right": [{"text": k, "count": v} for k, v in right.most_common(6)],
            "regime": self.regime.get("regime"), "outlook": self.state.get("outlook"), "suspended": (self.state.get("suspended") or {}).get("reason"),
            "equity": {"start": _r(start_eq), "end": _r(end_eq), "change_pct": _r((end_eq / start_eq - 1) * 100, 3) if start_eq else None},
            "llm_calls": (self.state.get("llm") or {}).get("calls", 0), "shadow_outcomes": shadows,
            "latency_ms": _r(float(np.median([d["latency_ms"] for d in self.decisions if d.get("latency_ms") is not None and ist_date(d["at"]) == day])), 1)
            if any(d.get("latency_ms") is not None for d in self.decisions) else None,
        }
        async with db.sessions()() as s:
            row = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == self.agent_id, db.TradingDay.mode == self.mode, db.TradingDay.day == day))).scalar_one_or_none()
            if row is None:
                row = db.TradingDay(agent_id=self.agent_id, mode=self.mode, day=day, start_equity=start_eq)
                s.add(row)
            row.end_equity, row.report = round(end_eq, 2), store.clean(rep)
            await s.commit()
        await self.event("system", f"Day closed: {rep['trades']} trades, net {'+' if (rep['net'] or 0) >= 0 else '−'}₹{abs(rep['net'] or 0):,.0f}"
                         + (f", win rate {rep['win_rate']:.0%}" if rep["win_rate"] is not None else ""), data={"report": rep})
        # Learning pass: proposals and the trade-outcome model's check.
        await self.relearn()
        await self.learning_pass()
        if self.use_llm and self.cfg.llm_mode != "off":
            await self.daily_review(day, rep)
        return rep

    async def resolve_shadows(self) -> dict:
        """Every signal the agent did not take (rejected after its stop and target were known) is followed through the
        1-minute bars after it, with the same stop, target and holding limit: did it reach the target first? These
        shadow outcomes go into the learning record with less weight, so the agent does not learn only from the trades
        it chose (and can see what its filters cost or saved)."""
        todo, self._shadows = self._shadows, []
        if not todo:
            return {"signals": 0}
        bars_by: Dict[str, Any] = {}
        for key in {sh["key"] for sh in todo}:
            try:
                bars_by[key] = await self.view.bars(key)
            except Exception:  # noqa: BLE001 - those signals stay unresolved
                bars_by[key] = None
        out: Dict[str, List[dict]] = {}
        stats = Counter()
        for sh in todo:
            res = shadow_outcome(sh, bars_by.get(sh["key"]))
            if res is None:
                stats["unresolved"] += 1
                continue
            r, label, reason, moved = res
            stats["target first" if label else "not target first"] += 1
            stats[f"saved by {sh['stage']}" if r < 0 else f"missed by {sh['stage']}"] += 1
            out.setdefault(sh["strategy"], []).append({
                "strategy": sh["strategy"], "side": sh["side"], "regime": sh.get("regime"), "snapshot": sh.get("snapshot"), "models": sh.get("models"),
                "symbol": sh["symbol"], "sector": sh.get("sector"), "r": round(r, 4), "label_target_first": label, "exit_reason": reason,
                "day": ist_date(sh["entry_ts"]).isoformat(),
                "timeframe": sh.get("timeframe"), "entry_minute": sh.get("entry_minute"), "rr": sh.get("rr"), "cost_r": sh.get("cost_r"),
                "moved": moved, "rejected_at": sh["stage"], "rejected_why": str(sh.get("reason"))[:200],
            })
        for sid, rows in out.items():
            await store.add_samples(rows, "shadow", sid, self.agent_id)
        n = sum(len(v) for v in out.values())
        if n:
            await self.event("learn", f"Followed {n} signal(s) it did not take to their outcome: {stats['target first']} reached the target first, "
                             f"{stats['not target first']} did not", data=dict(stats))
        return {"signals": len(todo), **dict(stats)}

    async def learning_pass(self) -> dict:
        by: Dict[str, List[dict]] = {}
        for t in self._samples:
            if t.get("source") in ("live", "replay"):
                by.setdefault(t.get("strategy") or "?", []).append(t)
        props = learning.proposals(by)
        await self.cache.put("learning:proposals", {"at": time.time(), "items": props})
        status = await self.meta.check(self._samples)
        await self.event("learn", f"Learning pass: {len(self._samples)} trades on record, {len(props)} proposal(s); trade-outcome model: {status.get('state')}",
                         data={"proposals": len(props), "meta": status.get("state")})
        return {"proposals": props, "meta": status}

    # --- the LLM (never in the trading loop) -------------------------------------------------------------------------

    async def _llm(self, purpose: str, system: str, prompt: str, schema: dict) -> Optional[dict]:
        llm_state = self.state.setdefault("llm", {"day": self.state.get("day"), "calls": 0})
        if llm_state.get("calls", 0) >= self.cfg.llm_daily_calls:
            await self.event("llm", f"Daily LLM limit ({self.cfg.llm_daily_calls} calls) reached: the {purpose} is skipped; trading is not affected.")
            return None
        llm_state["calls"] = llm_state.get("calls", 0) + 1
        try:
            llm = self.services.llm_factory()
            res = await llm.complete_json(system, prompt, schema, max_tokens=4000)
        except LlmError as exc:
            await self.event("llm", f"The LLM is unavailable ({exc}): the {purpose} is skipped; trading goes on without it.")
            return None
        except Exception as exc:  # noqa: BLE001
            await self.event("llm", f"The {purpose} failed ({type(exc).__name__}); trading goes on without it.")
            return None
        try:
            desc = self.services.llm_factory.describe() if hasattr(self.services.llm_factory, "describe") else {"provider": "anthropic"}
            async with db.sessions()() as s:
                s.add(db.Spend(agent_id=self.agent_id, purpose=f"trading {purpose}"[:40], provider=desc.get("provider", "?"), model=res.model,
                               input_tokens=res.usage.input_tokens, output_tokens=res.usage.output_tokens, cache_read_tokens=res.usage.cache_read_tokens,
                               cache_write_tokens=res.usage.cache_write_tokens, cost_usd=cost_usd(desc.get("provider", "anthropic"), res.model, res.usage)))
                await s.commit()
        except Exception:  # noqa: BLE001 - the spend record is not worth failing for
            logger.exception("could not record the LLM spend")
        self._save(force=True)
        return res.data

    async def outlook(self, day: date) -> None:
        heads = []
        try:
            heads = await self.services.news.headlines("Nifty OR Sensex OR \"stock market\" India", 1, 12)
        except Exception:  # noqa: BLE001 - the outlook works without headlines
            pass
        async with db.sessions()() as s:
            last = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == self.agent_id, db.TradingDay.mode == self.mode, db.TradingDay.day < day)
                                    .order_by(db.TradingDay.day.desc()).limit(1))).scalar_one_or_none()
        prompt = (
            f"Today is {day.isoformat()} (NSE, India). Yesterday's paper-trading report:\n{(last.report if last and last.report else 'none')}\n\n"
            "Latest market headlines:\n" + "\n".join(f"- {h.get('title')}" for h in heads[:12]) +
            "\n\nSay whether today calls for normal or cautious intraday trading (cautious halves every position size; you cannot increase "
            "sizes, pick stocks or place trades), with short reasons and what to watch."
        )
        schema = {"type": "object", "additionalProperties": False, "required": ["stance", "summary", "reasons", "watch"], "properties": {
            "stance": {"type": "string", "enum": ["normal", "cautious"]}, "summary": {"type": "string"},
            "reasons": {"type": "array", "items": {"type": "string"}}, "watch": {"type": "array", "items": {"type": "string"}}}}
        data = await self._llm("morning outlook", "You are a cautious risk officer for an intraday paper-trading desk on NSE. Plain English, no hype.", prompt, schema)
        if data:
            stance = "cautious" if data.get("stance") == "cautious" else "normal"
            self.state["outlook"] = {"stance": stance, "summary": str(data.get("summary", ""))[:600], "reasons": [str(x)[:200] for x in data.get("reasons", [])][:5],
                                     "watch": [str(x)[:200] for x in data.get("watch", [])][:5], "at": time.time()}
            await self.event("llm", f"Morning outlook: {stance}. {self.state['outlook']['summary']}", data=self.state["outlook"])
            self._save(force=True)

    async def daily_review(self, day: date, rep: dict) -> None:
        schema = {"type": "object", "additionalProperties": False, "required": ["summary", "went_well", "went_wrong", "for_tomorrow"], "properties": {
            "summary": {"type": "string"}, "went_well": {"type": "array", "items": {"type": "string"}},
            "went_wrong": {"type": "array", "items": {"type": "string"}}, "for_tomorrow": {"type": "array", "items": {"type": "string"}}}}
        prompt = (f"The intraday paper-trading report of {day.isoformat()} (numbers computed in code; ₹, after charges):\n{rep}\n\n"
                  "Review the day for the trader in plain English: what went well, what went wrong and what to look at tomorrow. "
                  "Use only these numbers; do not invent any. Changes to strategies are tested in backtests before they are applied.")
        data = await self._llm("evening review", "You review an automated intraday paper-trading day on NSE. Honest, specific, brief.", prompt, schema)
        if data:
            async with db.sessions()() as s:
                row = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == self.agent_id, db.TradingDay.mode == self.mode, db.TradingDay.day == day))).scalar_one_or_none()
                if row is not None:
                    row.llm_review = store.clean(data)
                    await s.commit()
            await self.event("llm", f"Evening review: {str(data.get('summary', ''))[:400]}", data=data)

    async def _trade_note(self, trade_id: str, sample: dict, rv: dict) -> None:
        schema = {"type": "object", "additionalProperties": False, "required": ["note"], "properties": {"note": {"type": "string"}}}
        prompt = f"A closed intraday paper trade and its review (computed in code):\n{ {k: sample.get(k) for k in ('side', 'r', 'exit_reason', 'mfe_r', 'mae_r', 'minutes', 'regime')} }\n{rv}\n\nIn two or three plain sentences, explain to the trader what this trade teaches. Use only these facts."
        data = await self._llm("trade note", "You explain trades to an intraday trader. Brief and factual.", prompt, schema)
        if data and data.get("note"):
            async with db.sessions()() as s:
                t = await s.get(db.TradingTrade, trade_id)
                if t is not None:
                    t.review = {**(t.review or {}), "llm_note": str(data["note"])[:800]}
                    await s.commit()

    # --- for the dashboard ---------------------------------------------------------------------------------------------

    def snapshot(self) -> dict:
        b = self.book()
        r = self.cfg.risk
        day_pnl = b.equity - b.day_start_equity
        positions = []
        for p in self.positions.values():
            positions.append({
                "id": p.id, "symbol": p.symbol, "underlying": p.underlying, "strategy": p.strategy_name, "side": p.side, "instrument": p.instrument,
                "qty": p.qty, "entry": p.entry_price, "price": p.track.get("trade_price"), "watch_price": p.track.get("watch_price"), "stop": p.cur_stop,
                "target": p.target, "pnl": _r(p.mtm()), "r_now": _r(p.r_of(p.track.get("watch_price") or p.watch_entry), 2),
                "mfe_r": p.track.get("mfe_r"), "mae_r": p.track.get("mae_r"), "minutes": int((self.view.now() - p.entry_ts) // 60),
                "max_hold": p.sd.max_hold_minutes if p.sd else None, "margin": _r(p.margin), "qty0": p.track.get("qty0") or p.qty,
                "partials": p.track.get("partials") or [], "scale_out": p.sd.scale_out.model_dump() if p.sd and p.sd.scale_out.enabled else None,
                "stop_order": bool(p.track.get("stop_order")),
            })
        pending = [{"order_id": oid, "symbol": x["label"], "underlying": x["sym"], "strategy": x["row"].name, "side": x["side"], "qty": x["qty"],
                    "limit": x["limit"], "stop": x["stop"], "target": x["target"], "placed": x["placed"], "expires": x["expires"]}
                   for oid, x in self.pending.items()]
        brk = self.broker()
        return {
            "mode": self.mode, "paused": self.paused, "killed": self.killed, "now": self.view.now(),
            "equity": _r(b.equity), "capital": _r(b.capital), "realized": _r(self.realized), "unrealized": _r(b.equity - b.capital),
            "day_pnl": _r(day_pnl), "day_start_equity": _r(b.day_start_equity), "peak_equity": _r(b.peak_equity), "blocked": _r(b.blocked),
            "meters": {
                "daily_loss": {"used": _r(max(0.0, -day_pnl)), "limit": _r(r.max_daily_loss_pct / 100 * b.day_start_equity)},
                "drawdown": {"pct": _r((b.equity / b.peak_equity - 1) * 100 if b.peak_equity else 0, 3), "limit_pct": r.max_drawdown_pct},
                "open_positions": {"used": len(self.positions), "limit": r.max_open_positions},
                "trades_today": {"used": b.trades_today, "limit": r.max_trades_per_day},
                "losses_in_a_row": {"used": b.consecutive_losses, "limit": r.max_consecutive_losses},
                "capital_in_use": {"used": _r(b.blocked), "limit": _r(b.capital)},
            },
            "suspended": self.state.get("suspended"), "outlook": self.state.get("outlook"), "llm": self.state.get("llm"),
            "regime": self.regime, "scan": self.scan_info, "positions": positions, "counts": dict(self.counts), "last_error": self.last_error,
            "pending": pending, "broker": {**brk.describe(), **self.gov.live_status(self.agent_id, self.cfg.execution.broker)},
            "trading_blocked": self.gov.block(self.agent_id, self.view.now()), "caution": self.gov.caution(self.agent_id)[1],
            "reconciled": self.state.get("reconciled"), "swing": self.swing.snapshot(),
        }
