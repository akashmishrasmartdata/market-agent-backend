"""
The autonomous intraday paper trader. Every decision is made in code; the LLM is never in the trading loop.

Each minute (scan): one batch of live quotes scores all of the Nifty 500 (scanner.py); the best few, the index futures
and the open positions get their 1-minute bars, turned into each strategy's bar size, and every enabled strategy's rules
are checked at the last finished bar. A signal then goes through, in order (each step can stop it, none can enlarge it):

  the strategy's status (paused) -> the market regime -> the stop
  and target and their reward-to-risk -> the models (LightGBM / XGBoost, weighted by how right each has been on these
  trades; a strategy set to "confirm" needs them not to disagree) -> what the record says about these conditions (the
  learner: reliably losing setups are skipped, weak ones made smaller) -> the trade-outcome model, once validated ->
  the LLM's caution for the day (hybrid mode: it can only halve sizes) -> the risk engine (risk.py) -> the execution
  governance (only an approved version of the master strategy paper-trades on its own; every other switched-on
  strategy is watched in shadow only: checked through all of the above, its would-be outcome recorded, no trade)
  -> a fill from the live order book (execution.py).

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
import dataclasses
import logging
import math
import time
import uuid
import weakref
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Deque, Dict, List, Literal, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from .. import config, db
from ..intraday import body_of, stand_in_dates
from ..llm import LlmError
from ..llm.pricing import cost_usd
from ..ml_server import MlServerError
from . import allocation, atps, costs, discovery, execution, gaps, learning, regime as regimes, scanner, store
from . import markets as markets_mod
from . import nifty_options
from . import plan as planner
from . import strategy as strategies
from ..intelligence import options_intelligence as opt_intel
from ..intelligence import registry as intel
from ..intelligence import candles, incremental, stop_check, warmup
from ..intelligence import workers as intel_workers
from .broker import BrokerError, OrderRequest, OrderResult, PaperBroker, ShutBroker, UpstoxBroker
from .governance import Governance
from .indicators import Frame, snapshot
from .meta import MetaModel
from .pipelines import TRACK_DAYS, TRACK_PREFIX, future_times, score_calls, series_body
from .risk import Book, Candidate, RiskConfig, check as risk_check, minute_of, suspension
from .swing import SwingDesk, SwingSettings
from .views import IST, TF_OF, VIX_KEY, days_for, history_bars, ist_date, ist_minute, resample

logger = logging.getLogger("trading.engine")

KEEP_BARS = 600  # bars per frame for the strategies (enough for a 200-bar average to settle)
SESSION_BARS = 375  # 1-minute bars in a session (09:15-15:30): the most a frame grows by in a day
INTEL_TIMEOUT = 3.0  # seconds the market intelligence engines may take at one signal
MAX_KEEP_BARS = 4000  # most bars a frame keeps for indicators that need more (an hourly 200-bar average read by a 15-minute strategy)
MODEL_BARS = 1500  # bars sent to the direction models
MODEL_MIN_BARS = 330
# Live, a bar counts as finished as soon as its last minute is in the data: from the feed about a second after the
# minute ends, over REST 20-25 s after (measured 16 Dec). LIVE_LAG is the latest: a last minute without trades never comes.
LIVE_LAG = 45.0
FEED_WAIT = (0.5, 5.0)  # live with the feed: a scan starts this long after a minute ends, once every instrument it reads sent that minute (at most the second)
REST_WAIT = 30.0  # without the feed: a scan starts this long after a minute ends (REST's candles have it after 20-25 s)
MODEL_WAIT = 3.0  # live: a signal whose strategy reads the models waits at most this long for their answer on its own bar
SCORE_BARS = 130  # bars sent to score kept direction models (their slowest feature needs 60 before the newest bar)
KEPT_FIT_BARS = 400  # Nifty bars sent to the retraining pipelines' kept HMM / GARCH / Isolation Forest (no fitting there)
KRONOS_CLOCK = True  # Kronos reads each bar's clock time (minute, hour) instead of stand-in daily dates (pipelines.py measured it)
STRONG_SCORE = 70  # a member scoring this (of 100) joins the shortlist past `shortlist`, up to `shortlist_max`
FUTS_RETRY = 300  # seconds before an index future that failed to look up is tried again
EXT_RETRY = 600  # seconds an unknown answer from outside (fundamentals, events...) is kept before it is asked again
EXIT_RETRY = 15  # seconds before a real exit (or cancel) that did not go through at Upstox is tried again
SHUT_RETRY = 300  # the same while real orders are switched off here (nothing can reach Upstox until they are on again)
OUTSIDE_RETRY = 60  # the same when Upstox holds less of a position than the engine (closed outside it) and no trade there matched yet
REAL_SHUT = ("real orders are switched off on this server (LIVE_TRADING_ENABLED), so nothing held at Upstox can be reached from here: "
             "close it in Upstox and mark it closed here, or switch real orders on again")
SECTOR_INDEX = "Index"
MODEL_CTX = {"model_prob_up", "model_expected_return_pct", "models_agree"}
MARKET_ML_SECONDS = 300  # the hidden Markov model, Isolation Forest and GARCH on the Nifty, in the background
CORR_BARS = 120  # 5-minute returns compared for the correlation check


def _r(x: Optional[float], d: int = 2) -> Optional[float]:
    return None if x is None or not math.isfinite(x) else round(float(x), d)


class IndexSettings(BaseModel):
    enabled: bool = True
    # On a single-strategy server the strategies' own choices (Strategies page) set these (Trader._load_strategies).
    underlyings: List[Literal["NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "SENSEX", "BANKEX"]] = Field(default_factory=lambda: ["NIFTY", "BANKNIFTY"])
    instrument: Literal["options", "futures"] = Field(default="options", description="options: buy the at-the-money call/put; futures: needs leverage on")


class ExecutionSettings(BaseModel):
    broker: Literal["paper", "upstox"] = Field(default="paper", description="paper: fills against the live order book; upstox: REAL orders, only once every gate on the Safety page is open")
    max_order_value: float = Field(default=50_000, ge=1_000, le=10_000_000, description="Real orders: most ₹ value of one order")
    protective_stop: bool = Field(default=True, description="Real orders: a stop-loss order rests at the broker for each equity / futures position")


class TraderConfig(BaseModel):
    trade_stocks: bool = True
    index: IndexSettings = Field(default_factory=IndexSettings)
    direction: Literal["long", "short", "both"] = "both"
    strategies: List[str] = Field(default_factory=lambda: list(strategies.DEFAULT_INTRADAY), max_length=100)
    unvalidated: Literal["paper_test", "off"] = Field(default="paper_test", description="Only with the validated-strategy gate off (REQUIRE_VALIDATED_STRATEGY=off, a test or research server): strategies without a validated backtest are paper-tested at half size, or skipped. With the gate on (the default) an unapproved strategy is watched in shadow only")
    use_models: bool = Field(default=True, description="Ask LightGBM / XGBoost about every signal (recorded, and used by strategies set to confirm)")
    llm_mode: Literal["off", "hybrid", "enhanced"] = Field(default="hybrid", description="off: no LLM; hybrid: a morning outlook and an evening review; enhanced: also a note on each closed trade")
    llm_daily_calls: int = Field(default=8, ge=0, le=100)
    scan_seconds: int = Field(default=60, ge=30, le=600)
    monitor_seconds: int = Field(default=3, ge=1, le=30)
    min_price: float = Field(default=50, ge=1, le=100_000)
    min_turnover_cr: float = Field(default=10, ge=0, le=10_000, description="Least average daily turnover, ₹ crore")
    shortlist: int = Field(default=15, ge=3, le=50)
    shortlist_max: int = Field(default=25, ge=3, le=60, description="More members join the shortlist past `shortlist` when they score 70 or more, up to this many")
    stock_hold_max: int = Field(default=120, ge=10, le=375, description="Longest a stock position is planned to be held, minutes (a working trade's plan may extend it, never past the square-off)")
    index_hold_max: int = Field(default=30, ge=1, le=120, description="Longest an index position is held, minutes")
    risk: RiskConfig = Field(default_factory=RiskConfig)
    execution: ExecutionSettings = Field(default_factory=ExecutionSettings)
    swing: SwingSettings = Field(default_factory=SwingSettings)
    plan: planner.PlanSettings = Field(default_factory=planner.PlanSettings)

    @field_validator("strategies")
    @classmethod
    def unique(cls, v: List[str]) -> List[str]:
        return list(dict.fromkeys(v))

    @model_validator(mode="after")
    def shortlist_range(self) -> "TraderConfig":
        if self.shortlist_max < self.shortlist:
            self.shortlist_max = self.shortlist  # no strong extras: the fixed shortlist only
        return self

    @model_validator(mode="after")
    def single_strategy(self) -> "TraderConfig":
        """A single-strategy server (config.SINGLE_STRATEGY): every trader runs only the strategies the owner switched on
        (Strategies page; Trader._load_strategies), within ATPS's risk rules, on paper (atps.enforce). Whatever was saved
        or sent, these settings are what runs."""
        if config.SINGLE_STRATEGY:
            atps.enforce(self)
        return self


class NotDone(Exception):
    """A hand-made action on a real order or position that did not go through at the broker; nothing was changed here.
    status: the HTTP code the API answers with (502 = the broker refused or did not answer, 409 = not possible now)."""

    def __init__(self, message: str, status: int = 502) -> None:
        super().__init__(message)
        self.status = status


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


def trade_figures(trades: List[db.TradingTrade]) -> dict:
    """A day's report: its trades' figures (the closed ones; price_pending = closed with no price yet, gaps.py;
    data_gaps = held through a data gap)."""
    closed = [t for t in trades if t.status == "closed"]
    rs = [t.r for t in closed if t.r is not None]
    nets = [t.net or 0 for t in closed]
    by_s: Dict[str, List[db.TradingTrade]] = {}
    for t in closed:
        by_s.setdefault(t.strategy_name, []).append(t)
    return {
        "trades": len(closed), "still_open": len(trades) - len(closed), "wins": sum(1 for x in nets if x > 0),
        "losses": sum(1 for x in nets if x < 0), "win_rate": _r(sum(1 for x in nets if x > 0) / len(nets), 3) if nets else None,
        "net": _r(sum(nets)), "gross": _r(sum(t.gross or 0 for t in closed)), "charges": _r(sum(t.charges or 0 for t in closed)),
        "avg_r": _r(float(np.mean(rs)), 3) if rs else None,
        "best": max(({"symbol": t.symbol, "net": t.net, "r": t.r, "strategy": t.strategy_name} for t in closed), key=lambda x: x["net"] or 0, default=None),
        "worst": min(({"symbol": t.symbol, "net": t.net, "r": t.r, "strategy": t.strategy_name} for t in closed), key=lambda x: x["net"] or 0, default=None),
        "by_strategy": {k: {"trades": len(v), "net": _r(sum(t.net or 0 for t in v)), "avg_r": _r(float(np.mean([t.r or 0 for t in v])), 3),
                            "win_rate": _r(sum(1 for t in v if (t.net or 0) > 0) / len(v), 3)} for k, v in sorted(by_s.items())},
        "by_exit": dict(Counter(t.exit_reason for t in closed)),
        "price_pending": sum(1 for t in closed if (t.track or {}).get("price_pending")),
        "data_gaps": sum(1 for t in closed if (t.track or {}).get("gaps")),
    }


def pos_from_row(t: db.TradingTrade, sd: Optional[strategies.StrategyDef]) -> Pos:
    seg = {"equity": "equity_intraday", "future": "futures", "option": "options"}[t.instrument]
    return Pos(
        id=t.id, strategy_id=t.strategy_id, strategy_name=t.strategy_name, timeframe=t.timeframe, symbol=t.symbol, underlying=t.underlying,
        sector=t.sector, instrument=t.instrument, segment=seg, trade_key=t.trade_key, watch_key=t.watch_key, side=t.side,
        exec_side="long" if t.instrument == "option" else t.side, qty=t.qty, lot=t.lot, entry_price=t.entry_price, watch_entry=t.watch_entry,
        stop=t.stop, target=t.target, cur_stop=t.cur_stop, margin=t.margin, risk_rupees=t.risk_rupees, entry_charges=t.entry_charges,
        entry_ts=db.aware(t.entry_time).timestamp(), sd=sd, decision=t.decision or {}, track=dict(t.track or {}),
    )


def option_units(prem: float, delta: float, risk_w: float, reward_w: float) -> Tuple[float, float, float]:
    """A bought option's risk and reward a unit, from the stop and target on the futures: (risk, reward, room).
    The risk gets room (×1.1: the premium moves a little more than the delta says), capped by the premium itself; the
    reward gets the same room, so the reward to risk is the plan's. A premium under the stop's move caps the risk and
    leaves the reward: then the reward to risk is better than the plan's."""
    rpu = min(prem * 0.95, delta * risk_w * 1.1)
    room = max(1.0, min(1.1, rpu / (delta * risk_w))) if risk_w > 0 and delta > 0 else 1.0
    return rpu, delta * reward_w * room, room


def after_exit_r(t, bars) -> Optional[float]:
    """How far (in R, on the watched price) the price went on in the trade's direction after its exit, to the end of
    that day's session: the best high (long) or low (short) after the exit minute, past the exit level."""
    if bars is None or not len(bars) or t.exit_time is None:
        return None
    sgn = 1 if t.side == "long" else -1
    risk = sgn * (t.watch_entry - t.stop)
    if risk <= 0:
        return None
    ex = db.aware(t.exit_time).timestamp()
    day = ist_date(ex)
    later = [b for b in bars if b[0] >= ex - 59 and ist_date(b[0]) == day and ist_minute(b[0]) < 15 * 60 + 30]
    if not later:
        return None
    best = max(b[2] for b in later) if sgn > 0 else min(b[3] for b in later)
    return round(max(0.0, sgn * (best - t.target) / risk), 3)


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


def option_shadow_outcome(sh: dict, bars) -> Optional[Tuple[float, str, float]]:
    """(gross R, exit reason, exit premium) of a would-be option trade on the contract's own 1-minute bars: bought at
    the ask quoted then, out at its stop or target on the premium (the stop first when one bar touches both), else at
    the last close within the holding time. The costs (charges and half the spread) are in sh["option"]["cost_r"]."""
    o = sh.get("option") or {}
    if bars is None or not len(bars) or not o.get("risk"):
        return None
    end = sh["entry_ts"] + sh["max_hold"] * 60
    day = ist_date(sh["entry_ts"])
    after = [b for b in bars if sh["entry_ts"] <= b[0] < end and ist_date(b[0]) == day and ist_minute(b[0]) < 15 * 60 + 20]  # as shadow_outcome
    if not after:
        return None
    px, reason = after[-1][4], "time"
    for b in after:
        if b[3] <= o["stop"]:
            px, reason = o["stop"], "stop"
            break
        if b[2] >= o["target"]:
            px, reason = o["target"], "target"
            break
    return (px - o["entry"]) / o["risk"], reason, px


def book_imbalance(q) -> Optional[float]:
    """(bid quantity − ask quantity) / both over the best 5 levels; None without a book (replays have none)."""
    if q is None:
        return None
    b = sum(x[1] for x in (getattr(q, "bids", None) or [])[:5])
    a = sum(x[1] for x in (getattr(q, "asks", None) or [])[:5])
    return round((b - a) / (a + b), 4) if a + b > 0 else None


def intel_key(sd: strategies.StrategyDef, f: Frame, side: str) -> tuple:
    """The same market intelligence work (this frame's bars, side, engine modes and chart): asked twice, it runs once."""
    if not f.n:
        return (f.symbol, f.interval, 0, side)
    sums = tuple(round(float(np.nansum(a)), 6) for a in (f.high, f.low, f.close, f.volume))
    return (f.symbol, f.interval, f.n, int(f.t[0]), int(f.t[-1]), sums, side, tuple(sorted((sd.intelligence or {}).items())), sd.intelligence_tf)


def keep_bars(sd: strategies.StrategyDef) -> int:
    """Bars of its own size a strategy's frame keeps: more when a rule reads a longer chart, so that chart has enough
    finished bars for its indicators (a daily rule gets every day there is)."""
    tfs = sd.higher_tfs
    need = min(MAX_KEEP_BARS, max(sd.bars_needed(), warmup.own_bars(sd)))
    if not tfs:
        return max(KEEP_BARS, need)
    if "1d" in tfs:
        return 0
    return max(KEEP_BARS, strategies.OPERAND_TFS[tfs[-1]] // sd.minutes * 150, need)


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
        # The shadow paper test (discovery.py) replays a day with other rules for a strategy, and keeps nothing it learns.
        self.rules_override: Dict[str, dict] = {}
        self.learn = True
        self._approved: dict = {}  # the validated strategy versions (discovery.APPROVED_KEY), read with the strategies
        self.positions: Dict[str, Pos] = {}
        self.realized = 0.0
        self.paused = False  # watching and managing positions, no new trades
        # Live health (read by the paper-run watch, paperrun.py): the loop's last finished step, the last time quotes
        # were read, the last failure to read them, and the day's shortlisted symbols (the evening replay checks them).
        self.beat = 0.0
        self.data_ok_at = 0.0
        self.data_error: Optional[str] = None
        self.day_symbols: Dict[str, set] = {}
        self._unpriced: set = set()  # closed trades whose exit price waits for the 1-minute bars (gaps.py)
        self._stale_saves: set = set()  # positions whose save found their record no longer open (logged once each: _persist)
        self._reprice_at = 0.0
        self.killed = bool(self.state.get("killed"))
        self.decisions: deque = deque(maxlen=300)
        self.scan_info: dict = {}
        self.rows: List[dict] = []
        self.regime: dict = {"regime": "uncertain", "why": "no scan yet", "metrics": {}}
        self.learner = learning.Learner([])
        self.record = planner.RecordBook([])  # win chances for the trade plan
        self._waiting: Dict[str, dict] = {}  # good signals without a free slot (or waiting one scan for better), by signal key
        self._alloc: Dict[str, dict] = {}
        self._samples: List[dict] = []
        self._strats: Dict[str, Tuple[db.TradingStrategy, Optional[strategies.StrategyDef]]] = {}
        self._mk: Dict[str, dict] = {}  # where each strategy trades (markets.py), a live trader only
        self._strats_at = 0.0
        self._frames: Dict[Tuple[str, int], Tuple[int, Frame]] = {}
        # Each frame's first bar for the day (key, minutes, keep) -> (IST day, first bar time): the frame grows through the
        # session instead of sliding, so the engines continue their walks bar by bar (intelligence/incremental.py).
        self._anchors: Dict[Tuple[str, int, int], Tuple[date, float]] = {}
        self._monitored_at = 0.0  # time.monotonic() of the last look at the open positions (monitor)
        self._monitor_ms: Deque[float] = deque(maxlen=500)  # how long those looks took
        self._walks = f"{agent_id}:{id(self)}:{time.time_ns()}"  # this trader's walks in intelligence/incremental.py, dropped with it
        weakref.finalize(self, incremental.drop, None, self._walks)
        self._bars: Dict[str, Any] = {}
        self._arrays: Dict[str, Tuple[Any, int, np.ndarray]] = {}  # key -> (its bars list, length, the same as one array)
        # (key, minutes) -> (IST day, fetched at, earlier days' bars of that size straight from the broker): for strategies
        # whose indicators need more bars than the 1-minute history gives (_fetch_earlier).
        self._earlier: Dict[Tuple[str, int], Tuple[str, float, np.ndarray]] = {}
        self._seen: Dict[Tuple[str, str], int] = {}
        self._models: Dict[tuple, dict] = {}
        self._news: Dict[str, Tuple[float, Optional[float]]] = {}
        self._session: Dict[date, Optional[Tuple[float, float]]] = {}
        self._futs: Dict[str, dict] = {}
        self._watch_targets: List[str] = []  # the last scan's shortlist and index futures (live: kept fresh by the feed)
        self._futs_day: Optional[date] = None
        self._futs_failed: List[str] = []
        self._futs_tried = 0.0
        self._stats: Dict[str, dict] = {}
        self._stats_task: Optional[asyncio.Task] = None
        self._last_scan = 0.0
        self._next_minute = 0.0  # live: the next minute's end a scan waits for (scans start right after a minute ends)
        self._speed: deque = deque(maxlen=60)  # the last scans' timings (speed())
        self._model_runs: deque = deque(maxlen=200)  # (how: scored / trained, ms, waited)
        # (key, minutes) -> the direction models kept on the ML server: {id, day, n bars trained on, their newest bar, edge}
        self._kept: Dict[Tuple[str, int], dict] = {}
        # The retraining pipelines' champions in use (pipelines.py, live only; replays keep the per-call fits, which
        # never saw the replayed day): direction {bar size: pooled model}, kronos {"5m": fine-tuned variant},
        # hmm / garch / isolation_forest {"nifty": kept fit}. Set by the manager after each promotion.
        self.champions: Dict[str, dict] = {}
        self._champion_off: Dict[str, str] = {}  # champion id -> why it is set aside for today (not kept there, other features)
        self._calls_log: Dict[tuple, dict] = {}  # (key, minutes, bar) -> the models' calls, scored at their horizon after the close
        self._last_save = 0.0
        self._tasks: set = set()
        self._ml_gate = asyncio.Semaphore(2)
        self._quotes: dict = {}
        self._inflight: Dict[tuple, asyncio.Task] = {}
        self._shadows: List[dict] = []
        self._opts: Dict[tuple, Tuple[float, Optional[dict]]] = {}
        self._legs: Dict[tuple, Tuple[float, List[dict]]] = {}  # NIFTY Options 5-Layer: Layer 4's candidate contracts
        self._last_persist = 0.0
        self.lock = asyncio.Lock()  # one step, kill or close at a time
        self.last_error: Optional[str] = None
        self.counts = Counter()
        self.gov = governance or Governance(persist=False)
        self.portfolio = portfolio  # live: () -> every live trader's book (the portfolio limits)
        self.pending: Dict[str, dict] = {}  # resting limit entries: order id -> what to open when it fills
        # Entries whose order is being sent (idem key -> value): counted in the portfolio limits until the position or
        # the resting limit is on the book, so two traders cannot both take the last room in the same moment.
        self.entering: Dict[str, float] = {}
        self._broker = None  # the paper broker
        self._real_brk: Optional[UpstoxBroker] = None  # the real one, made on first use (real orders on only)
        self._mismatch: set = set()  # instruments whose Upstox quantity differed at the last reconcile (a difference counts when seen twice)
        self._nifty: deque = deque(maxlen=240)
        self._last_reconcile = 0.0
        self._market_ml: dict = {}
        self._market_ml_at = 0.0
        self._ext: Dict[tuple, Tuple[float, Any]] = {}  # events, fundamentals, news shocks, option chains: cached a few minutes
        self._blocked_note: Optional[str] = None
        # Settings read at trade time that could not be used as saved (a bad HH:MM): name -> why (the default is used instead).
        self.settings_problems: Dict[str, str] = {}
        self._portfolio_error: Optional[str] = None  # the last failure to read the portfolio limits (new entries refused meanwhile)
        self.swing = SwingDesk(self)  # the swing / positional strategies: daily bars, held for days (swing.py)

    # --- setup ---------------------------------------------------------------------------------------------------------

    async def load(self) -> None:
        async with db.sessions()() as s:
            self.realized = float((await s.execute(
                select(func.coalesce(func.sum(db.TradingTrade.net), 0.0)).where(db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.status == "closed")
            )).scalar_one())
            open_rows = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.status == "open"))).scalars().all()
            if not self.replay:  # closed with no price (gaps.py): priced when the 1-minute bars can be read
                recent = (await s.execute(select(db.TradingTrade).where(
                    db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.status == "closed",
                    db.TradingTrade.exit_time >= datetime.fromtimestamp(self.view.now(), timezone.utc) - timedelta(days=20)))).scalars().all()
                self._unpriced = {t.id for t in recent if (t.track or {}).get("price_pending")}
        await self._load_strategies(force=True)
        defs = await self._defs_of([t.strategy_id for t in open_rows if t.timeframe != "1d"])
        for t in open_rows:
            if t.timeframe == "1d":
                continue  # a swing position: the swing desk holds it
            self.positions[t.id] = pos_from_row(t, defs.get(t.strategy_id))
        if not self.replay:
            await self.swing.load()
        await self._restore_risk()  # before a rebase: the owner's resume applies to the day's full count
        if self.state.pop("rebase_limits", False):  # resumed while it was stopped
            self._rebase_limits()
        await self.relearn()

    async def _restore_risk(self) -> None:
        """After a restart: the day's risk state checked against the trade records, never looser than the state saved.
        The state is saved a moment after each change (_save, a background write); a process that died in between (a
        closed trade or a new entry written to the database, the state with it not saved yet) would otherwise start
        again with a loss in a row, a stock's cool-down or one of the day's trades missing. Each becomes the stricter of
        the saved value and the records': losses in a row (today's closed intraday trades in exit order, since the
        owner's last resume reset the count: state['streak_from']), each stock's last losing exit, today's entries.
        Realized P&L is summed from the records already (load). No limit or rule changes. A state saved on another day
        is left alone: _roll_day starts the new day from nothing."""
        today = ist_date(self.view.now())
        if self.state.get("day") != today.isoformat():
            return
        start = datetime(today.year, today.month, today.day, tzinfo=IST).astimezone(timezone.utc)
        end = start + timedelta(days=1)
        T = db.TradingTrade
        mine = (T.agent_id == self.agent_id, T.mode == self.mode, T.timeframe != "1d")  # the intraday book (swing has its own)
        async with db.sessions()() as s:
            closed = (await s.execute(select(T).where(*mine, T.status == "closed", T.exit_time >= start, T.exit_time < end)
                                      .order_by(T.exit_time))).scalars().all()
            entries = int((await s.execute(select(func.count()).select_from(T).where(*mine, T.entry_time >= start, T.entry_time < end))).scalar_one() or 0)
        # A state saved before this check existed (no 'streak_from' until its next day starts) may hide an owner's resume
        # earlier today: its losses in a row stand as saved; the cool-downs and the day's trades are still checked.
        known = "streak_from" in self.state
        since = self.state.get("streak_from")
        run, last = 0, {}
        for t in closed:
            at = db.aware(t.exit_time).timestamp()
            loss = float(t.net or 0.0) < 0
            if known and (since is None or at > float(since)):
                run = run + 1 if loss else 0  # as _book_close counts them: a loss adds one, anything else starts again
            if loss:
                last[t.underlying] = max(last.get(t.underlying, 0.0), at)
        old_run, old_n = int(self.state.get("consecutive_losses") or 0), int(self.state.get("trades_today") or 0)
        old_last = {k: float(v) for k, v in (self.state.get("last_loss_at") or {}).items()}
        new_last = dict(old_last)
        for u, at in last.items():
            new_last[u] = max(at, old_last.get(u, 0.0))
        changes = []
        if run > old_run:
            changes.append(f"losses in a row {old_run} → {run}")
        for u in sorted(u for u in new_last if new_last[u] != old_last.get(u)):
            changes.append(f"last loss in {u} at {datetime.fromtimestamp(new_last[u], IST).strftime('%H:%M')}")
        if entries > old_n:
            changes.append(f"trades today {old_n} → {entries}")
        if not changes:
            return
        self.state["consecutive_losses"] = max(old_run, run)
        self.state["last_loss_at"] = new_last
        self.state["trades_today"] = max(old_n, entries)
        logger.warning("trader %s: risk state restored from the trade records after a restart: %s", self.agent_id[:8], "; ".join(changes))
        self.counts["risk state restored"] += 1
        await self.event("risk", "After the restart the day's risk state was put right from the trade records (the state saved last had missed "
                         "them): " + "; ".join(changes) + ". The limits apply to these counts.")
        self._save(force=True)

    async def relearn(self) -> None:
        self._samples = await store.samples()
        self.learner = learning.Learner(self._samples)
        self.record = planner.RecordBook(self._samples)
        self._alloc = allocation.compute(self._samples)

    async def _load_strategies(self, force: bool = False) -> None:
        if not force and time.time() - self._strats_at < 30:
            return
        if config.SINGLE_STRATEGY and not self.replay:
            # The owner's switches (Strategies page) say what trades: one strategy or several, none = no new trades.
            self.cfg.strategies = await store.switched_on()
        rows = await store.load_strategies(self.cfg.strategies)
        if config.REQUIRE_VALIDATED_STRATEGY and not self.replay:
            self._approved = await self.cache.get(discovery.APPROVED_KEY) or {}
        out = {}
        for sid, r in rows.items():
            try:
                out[sid] = (r, strategies.parse(self.rules_override.get(sid, r.definition)))
            except strategies.StrategyError as exc:
                out[sid] = (r, None)
                self.counts[f"bad strategy {sid}"] += 1
                logger.warning("strategy %s does not parse: %s", sid, exc)
        # The strategy trial's (own_book, app/trading/trial.py) trade in their own paper books, never here, even when a
        # saved list names one.
        out = {sid: v for sid, v in out.items() if v[1] is None or not v[1].own_book}
        rows = {sid: r for sid, r in rows.items() if sid in out}
        # Where each one trades (Strategies page): a live trader only; replays and backtests keep their own instruments.
        self._mk = {} if self.replay else {sid: markets_mod.of(r) for sid, r in rows.items()}
        if config.SINGLE_STRATEGY and not self.replay:
            on = [(markets_mod.of(r), sd) for r, sd in out.values() if sd is not None and not sd.swing]
            idx = {u for m, sd in on if sd.instruments != "stocks" for u in markets_mod.indices(m)}
            self.cfg.index.underlyings = [u for u in markets_mod.INDEX_IDS if u in idx]
            self.cfg.index.enabled = bool(idx)
            self.cfg.trade_stocks = any(sd.instruments != "index" for _, sd in on)
        # Strategies of open positions that were since removed from the list still manage their positions.
        self._strats = out
        self._strats_at = time.time()

    def _may_trade(self, sid: str, tg: dict) -> bool:
        """Whether a strategy may trade this stock or index: its owner's choice (Strategies page; live traders only)."""
        m = self._mk.get(sid)
        if m is None:
            return True
        if tg["kind"] == "stock":
            return m["stocks"] == "all" or tg["symbol"] in m["stocks"]
        if tg["kind"] == "index":
            return tg["underlying"] in markets_mod.indices(m)
        return True

    def _stock_choice(self) -> Tuple[bool, List[str]]:
        """What the scan reads for the active stock strategies: the shortlist (some trade every Nifty 500 stock) and the
        stocks picked by the others."""
        every, picked = not self._mk, []
        for sid, (row, sd) in self._strats.items():
            if sd is None or sd.swing or row.status != "active" or sd.instruments == "index":
                continue
            m = self._mk.get(sid)
            if m is None or m["stocks"] == "all":
                every = True
            else:
                picked += [x for x in m["stocks"] if x not in picked]
        return every, picked

    async def _defs_of(self, ids: List[str]) -> Dict[str, strategies.StrategyDef]:
        """The rules of these strategies, also of one taken off this trader's list since its position opened: the
        position keeps its exit rule, trailing stop and plan after a restart."""
        out = {sid: sd for sid, (_, sd) in self._strats.items() if sd is not None}
        missing = sorted({i for i in ids if i not in out})
        if missing:
            for sid, r in (await store.load_strategies(missing)).items():
                try:
                    out[sid] = strategies.parse(r.definition)
                except strategies.StrategyError:
                    pass
        return out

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
               for x in self.pending.values()]
            # Swing holdings count toward the exposure, sector and correlation limits and "no averaging"; not toward the
            # open-positions limit, which is for the intraday book (the swing desk has its own).
            + [{"symbol": x["symbol"], "underlying": x["symbol"], "sector": x.get("sector") or "", "margin": x["entry"] * x["qty"], "side": "long",
                "notional": x["entry"] * x["qty"], "swing": True} for x in self.swing.positions.values()],
            trades_today=int(self.state.get("trades_today") or 0), consecutive_losses=int(self.state.get("consecutive_losses") or 0),
            last_loss_at={k: float(v) for k, v in (self.state.get("last_loss_at") or {}).items()}, killed=self.killed,
            suspended=(self.state.get("suspended") or {}).get("reason"),
            loss_from=self.state.get("loss_from"),
        )

    async def _check_suspension(self, now: float) -> Optional[str]:
        """Stops new trades the moment a limit is reached (daily loss, drawdown, losses in a row), not only at the next
        scan: a waiting entry is then cancelled at the next look (_work_pending) instead of filling."""
        why = suspension(self.cfg.risk, self.book())
        cur = self.state.get("suspended") or {}
        if why and why != "kill switch" and cur.get("reason") != why:
            self.state["suspended"] = {"reason": why, "sticky": "drawdown" in why, "at": now}
            await self.event("risk", f"New trades stopped: {why}.")
            self._save(force=True)
        return (self.state.get("suspended") or {}).get("reason")

    def resume(self) -> None:
        """Clears the kill switch and any suspension. A limit that is still past its line counts again from now,
        or the next scan would only set the suspension again."""
        self.killed = self.paused = False
        self.state["killed"] = False
        self.state["suspended"] = None
        self._rebase_limits()
        self._save(force=True)

    def _rebase_limits(self) -> None:
        r, b = self.cfg.risk, self.book()
        if b.equity - b.day_loss_base() <= -r.max_daily_loss_pct / 100 * b.day_start_equity:
            self.state["loss_from"] = b.equity
        if b.peak_equity and b.equity / b.peak_equity - 1 <= -r.max_drawdown_pct / 100:
            self.state["peak_equity"] = b.equity
        if b.consecutive_losses >= r.max_consecutive_losses:
            self.state["consecutive_losses"] = 0
            self.state["streak_from"] = self.view.now()  # a restart's check against the records counts losses in a row from here (_restore_risk)

    def apply_config(self, cfg: TraderConfig) -> None:
        """New settings on a running trader. A different capital moves the day's start and the peak with it,
        as a deposit or a withdrawal would, so that it is not counted as a profit or a loss."""
        delta = cfg.risk.capital - self.cfg.risk.capital
        if config.SINGLE_STRATEGY and not self.replay:
            # The switches and the strategies' own choices decide what trades, not the saved settings (_load_strategies).
            cfg.strategies = list(self.cfg.strategies)
            cfg.index.underlyings, cfg.index.enabled, cfg.trade_stocks = list(self.cfg.index.underlyings), self.cfg.index.enabled, self.cfg.trade_stocks
        self.cfg = cfg
        if delta:
            for k in ("day_start_equity", "peak_equity", "loss_from"):
                if self.state.get(k) is not None:
                    self.state[k] = float(self.state[k]) + delta
            self._save(force=True)

    def _hours(self, name: str) -> int:
        """A trading-hours setting (start_trading, no_new_after, square_off) as the IST minute of the day. A stored value
        that is not a valid HH:MM in the session (the API refuses one now; older saves may hold one) is not used: the
        code's default is, and that is reported once (the log, the activity log, the status, the audit trail). Never
        raises, so a bad setting can never stop the monitor's exits."""
        m, why = minute_of(self.cfg.risk, name)
        if why is None:
            self.settings_problems.pop(name, None)
        elif self.settings_problems.get(name) != why:
            self.settings_problems[name] = why
            self.last_error = why[:300]
            logger.warning("trader %s: %s", self.agent_id[:8], why)
            try:
                asyncio.get_running_loop()
            except RuntimeError:  # no running event loop (a synchronous caller): the log and the status still say it
                return m
            self._spawn(self.event("error", f"Settings: {why}. Save a valid time (HH:MM, 09:15–15:30) in the trader's risk settings."))
            self._spawn(self.gov.audit("settings_invalid", self.agent_id, why, {"setting": name, "value": str(getattr(self.cfg.risk, name, None))[:50]},
                                       actor="engine"))
        return m

    def _portfolio_failed(self, exc: Exception) -> str:
        """The portfolio limits across traders could not be read or checked: no new entry until they can be (fail closed),
        recorded once per distinct failure. Exits never depend on this."""
        msg = f"{type(exc).__name__}: {exc}"[:200]
        if self._portfolio_error != msg:
            self._portfolio_error = msg
            logger.error("trader %s: the portfolio limits could not be checked (%s): new entries refused", self.agent_id[:8], msg)
        self.last_error = f"portfolio limits: {msg}"
        self.counts["portfolio check failed"] += 1
        return f"the portfolio limits could not be checked ({msg}): no new entries until they can be"

    def _stale_entry_quote(self, q, now: float) -> Optional[str]:
        """Why this instrument's own quote is too old to enter on (None: fresh enough), by the entry check's own limit
        (risk.stale_quote_seconds): older than that, or with no trade time at all. For new entries only (a stop entry
        when it fires, a resting limit when it would fill); exits never wait for it."""
        t = getattr(q, "time", None)
        if not t:
            return "the quote has no trade time"
        age = now - float(t)
        if age > self.cfg.risk.stale_quote_seconds:
            return f"the quote is {age:.0f} s old (most {self.cfg.risk.stale_quote_seconds} s)"
        return None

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
            "in_session": False, "loss_from": None, "streak_from": None,
        })
        self.state.setdefault("peak_equity", eq)
        self._seen.clear()
        self._models.clear()
        self._kept.clear()
        self._champion_off.clear()
        self._calls_log.clear()
        self._frames.clear()
        self._ext.clear()
        self._stats = {}
        async with db.sessions()() as s:
            have = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == self.agent_id, db.TradingDay.mode == self.mode, db.TradingDay.day == day))).scalar_one_or_none()
            if have is None:
                s.add(db.TradingDay(agent_id=self.agent_id, mode=self.mode, day=day, start_equity=eq))
                await s.commit()
        self._save(force=True)

    async def _futures(self, day: date) -> Dict[str, dict]:
        """The index futures of the day, looked up once a day. One that failed to look up (the instrument file not
        downloaded yet, say) is tried again after FUTS_RETRY seconds, not left out for the rest of the day."""
        retry = bool(self._futs_failed) and time.time() - self._futs_tried >= FUTS_RETRY
        wanted = set(self.cfg.index.underlyings if self.cfg.index.enabled else []) | {"NIFTY"}  # NIFTY futures also give the regime
        new = self._futs_day == day and bool(wanted - set(self._futs) - set(self._futs_failed))  # an index chosen today
        if self._futs_day != day or retry or new:
            futs = dict(self._futs) if self._futs_day == day else {}
            failed = []
            for u in sorted(wanted - set(futs)):
                try:
                    f = await self.view.index_future(u)
                except Exception as exc:  # noqa: BLE001
                    f = None
                    failed.append(u)
                    self.last_error = f"{u} futures: {exc}"
                if f:
                    futs[u] = f
            if failed and not self._futs_failed:
                await self.event("error", f"The {', '.join(failed)} futures could not be looked up; trying again in {FUTS_RETRY // 60} minutes.")
            elif self._futs_failed and not failed:
                await self.event("system", f"The {', '.join(self._futs_failed)} futures are back.")
            self._futs, self._futs_day, self._futs_failed, self._futs_tried = futs, day, failed, time.time()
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
            if self._unpriced and time.time() - self._reprice_at >= 60:
                self._reprice_at = time.time()
                await self._safe(self.reprice())
        if open_ts <= now < close_ts + 60:
            await self._futures(day)
            if self.positions or self.pending:
                t0 = time.perf_counter()
                await self.monitor(now, close_ts)
                self._monitor_ms.append(round((time.perf_counter() - t0) * 1000, 2))
            if now < close_ts and self._scan_due(now):
                self._last_scan = now
                if not self.replay:
                    self._next_minute = now // 60 * 60 + max(1, -(-self.cfg.scan_seconds // 60)) * 60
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

    def _feed_live(self) -> bool:
        live = getattr(self.view, "feed_live", None)
        return bool(live and live())

    def _scan_due(self, now: float) -> bool:
        """Replay: every scan_seconds. Live: right after a minute ends (every scan_seconds rounded up to whole minutes),
        as soon as its bars are in: with the feed when every instrument the scan reads has sent that minute (FEED_WAIT),
        without it REST_WAIT seconds after."""
        if self.replay:
            return now - self._last_scan >= self.cfg.scan_seconds - 1
        b = now // 60 * 60
        if b < self._next_minute:
            return False
        waited = now - b
        if not self._feed_live():
            return waited >= REST_WAIT
        if waited >= FEED_WAIT[1]:
            return True
        keys = list(self._watch_targets) + [f["key"] for f in self._futs.values()]
        return waited >= FEED_WAIT[0] and self.view.minutes_ready(keys, b - 60)

    def next_wake(self, now: float) -> Optional[float]:
        """Live, in the session: seconds until the next scan may be due, so the loop wakes for it instead of at its
        usual few seconds (None: no change)."""
        if self.replay:
            return None
        sess = self._session.get(ist_date(now))
        if not sess or now >= sess[1]:
            return None
        first = FEED_WAIT[0] if self._feed_live() else REST_WAIT
        if now < sess[0]:
            return max(0.05, sess[0] + first - now)
        b = now // 60 * 60
        if b >= self._next_minute:  # this minute's scan has not run yet
            return max(0.05, b + first - now) if now < b + first else 0.25
        return max(0.05, self._next_minute + first - now)

    async def sync_feed(self) -> None:
        """Live: the instruments the WebSocket feed pushes to this trader (LiveView.watch). Hot: its open positions'
        and resting orders' (every trade wakes it, and the highest and lowest trade between two looks reach the stop and
        target checks). In the session also the last scan's shortlist and the index futures, so entries read fresh
        quotes. Nothing after the session, so the feed can close."""
        if self.replay or not hasattr(self.view, "watch"):
            return
        hot = {k for p in self.positions.values() for k in (p.watch_key, p.trade_key)} | {x["trade_key"] for x in self.pending.values()}
        now = self.view.now()
        sess = self._session.get(ist_date(now))
        warm: set = set()
        if sess and sess[0] - 300 <= now < sess[1]:
            warm = set(self._watch_targets) | {f["key"] for f in self._futs.values()}
        try:
            await self.view.watch(warm | hot, hot)
        except Exception as exc:  # noqa: BLE001 - the quotes then come over REST
            self.last_error = f"live feed: {exc}"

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
        clock = time.perf_counter()
        speed: dict = {"at": now, "late_s": None if self.replay else round(now - now // 60 * 60, 2)}
        try:
            await self._scan(now, open_ts, close_ts, speed)
        finally:
            speed.pop("_t", None)
            speed.pop("_t0", None)
            speed["total_ms"] = round((time.perf_counter() - clock) * 1000, 1)
            self._speed.append(speed)

    def _lap(self, speed: dict, name: str) -> None:
        t = time.perf_counter()
        speed[name] = round((t - speed.get("_t", t)) * 1000, 1)
        speed["_t"] = t

    async def _scan(self, now: float, open_ts: float, close_ts: float, speed: dict) -> None:
        speed["_t"] = speed["_t0"] = time.perf_counter()
        members = await self.view.members()
        if self.replay and not self._stats:
            self._stats = await self.view.stats(ist_date(now))
        elif not self._stats and self._stats_task is None:
            self._stats_task = asyncio.create_task(self._load_stats(ist_date(now)))
        futs = self._futs
        keys = [m.key for m in members] + [f["key"] for f in futs.values()] + ([VIX_KEY] if not self.replay or getattr(self.view, "has_vix", False) else [])
        try:
            quotes = await self.view.quotes(keys)
        except Exception as exc:  # noqa: BLE001 - a failed scan is retried at the next one
            self.last_error = f"quotes: {exc}"
            self.data_error = str(exc)[:200]
            await self.event("error", f"The live quotes could not be read ({exc}); retrying at the next scan.")
            return
        self._quotes = quotes
        if not self.replay and quotes:
            self.data_ok_at, self.data_error = time.time(), None
        self._lap(speed, "quotes_ms")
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
        cfg = SimpleNamespace(min_price=self.cfg.min_price, min_turnover_cr=self.cfg.min_turnover_cr, max_spread_bps=self.cfg.risk.max_spread_bps, shortlist=self.cfg.shortlist,
                              shortlist_max=self.cfg.shortlist_max, strong_score=STRONG_SCORE)
        res = scanner.scan(members, quotes, self._stats, (now - open_ts) / 60, now, cfg, nifty_change)
        self.rows = res["rows"]
        if not self.replay:
            seen = self.day_symbols.setdefault(ist_date(now).isoformat(), set())
            if len(seen) < 300:
                seen.update(res["shortlist"])
            for d in [d for d in self.day_symbols if d < (ist_date(now) - timedelta(days=7)).isoformat()]:
                del self.day_symbols[d]
        by_sym = {r["symbol"]: r for r in res["rows"]}

        # Bars: the index futures and the open positions' instruments first, then the shortlist. Live, the index's
        # signals are decided (and get their slots) before the stocks' bars are read (the owner's review of 22 Dec 2026:
        # index trading never waits for the stock scan); a replay keeps one pass, as its backtest does.
        targets: Dict[str, dict] = {}
        member_by_sym = {m.symbol: m for m in members}
        if self.cfg.trade_stocks:
            every, picked = self._stock_choice()
            for sym in (list(res["shortlist"]) if every else []) + [x for x in picked if not every or x not in res["shortlist"]]:
                m = member_by_sym.get(sym)
                if m is None:
                    continue  # a picked stock no longer in the Nifty 500
                targets[m.key] = {"kind": "stock", "symbol": sym, "underlying": sym, "sector": m.industry, "row": by_sym.get(sym), "member": m}
        for u, f in futs.items():
            if u != "NIFTY" and u not in self.cfg.index.underlyings:
                continue  # looked up earlier today, no longer chosen
            targets.setdefault(f["key"], {"kind": "index", "symbol": f["contract"], "underlying": u, "sector": SECTOR_INDEX, "row": None, "future": f})
        for p in self.positions.values():
            targets.setdefault(p.watch_key, {"kind": "position", "symbol": p.underlying, "underlying": p.underlying, "sector": p.sector, "row": by_sym.get(p.underlying)})
        priority = not self.replay
        first = {k: t for k, t in targets.items() if t["kind"] != "stock"} if priority else dict(targets)
        later = {k: t for k, t in targets.items() if k not in first}
        sem = asyncio.Semaphore(4)

        async def fetch(key: str, name: str) -> None:
            async with sem:
                try:
                    self._bars[key] = await self.view.bars(key, name)
                except Exception as exc:  # noqa: BLE001
                    self._bars[key] = None
                    self.counts["bars failed"] += 1
                    self.last_error = f"bars of {name}: {exc}"

        await asyncio.gather(*(fetch(k, t["symbol"]) for k, t in first.items()))
        self._watch_targets = [k for k, t in targets.items() if t["kind"] != "position"]
        for k in [k for k in self._bars if k not in targets]:  # off the shortlist, closed or rolled: not kept all day
            del self._bars[k]
            incremental.drop(k, self._walks)
        for k in [k for k in self._anchors if k[0] not in self._bars and k[0] not in targets]:
            del self._anchors[k]
        await self._fetch_earlier(first, now)
        self._lap(speed, "bars_ms")
        speed["instruments"] = len(targets)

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
                    if u == nifty_options.UNDERLYING and nifty_options.SID in self._strats:
                        lh = self._legs.get((u, sd_side))
                        if not lh or time.time() - lh[0] > 45:
                            self._spawn(self._safe(self.option_legs(u, sd_side, fresh=True)))
        minute = ist_minute(now)
        self.scan_info = {
            "at": now, "members": res["members"], "priced": res["priced"], "rejected": res["rejected"], "breadth": res["breadth"],
            "shortlist": res["shortlist"], "sectors": dict(list(res["sectors"].items())[:6]) | dict(list(res["sectors"].items())[-6:]),
            "nifty_change_pct": _r(nifty_change), "minutes_open": round((now - open_ts) / 60, 1), "stats_ready": bool(self._stats),
        }
        # Suspension (daily loss, drawdown, losses in a row) is checked at every scan, at every look at the waiting
        # entries and at every losing exit.
        await self._check_suspension(now)

        await self._load_strategies()
        await self._exit_rules(now, (nifty_change, res["breadth"], by_sym, member_by_sym))
        await self._monitor_due(close_ts)
        hours_ok = self._hours("start_trading") <= minute < self._hours("no_new_after")
        if self._waiting and (self.paused or self.killed or self.state.get("suspended") or not hours_ok):
            await self._drop_waiting("new trades stopped (paused, suspended, kill switch or the trading hours)")
        if self.paused or self.killed:
            return
        if not hours_ok:
            return
        if self.state.get("suspended"):
            return
        blocked = self.gov.block(self.agent_id, now)
        if not blocked and self.portfolio is not None:
            try:
                books = self.portfolio()
                await self.gov.check_portfolio(books, now)
                blocked = self.gov.block(self.agent_id, now) or self.gov.portfolio_room(books)
                self._portfolio_error = None
            except Exception as exc:  # noqa: BLE001 - fail closed for new entries only: the exits above already ran
                blocked = self._portfolio_failed(exc)
        self.scan_info["blocked"] = blocked
        if blocked and self._waiting:
            await self._drop_waiting(f"new trades are blocked: {blocked}")
        if blocked:
            if self._blocked_note != blocked:
                self._blocked_note = blocked
                await self.event("risk", f"No new trades: {blocked}")
            return
        self._blocked_note = None
        ctx_in = (nifty_change, res["breadth"])
        # The index first (live): its signals decided and given their slots before the stocks are looked at.
        cands = await self._signals_of(first, now, ctx_in, speed)
        speed["signals"] = len(cands)
        carry = await self._decide_all(cands, now, minute, priority and self.cfg.plan.select_best, speed)
        if priority:
            speed["index_ms"] = round((time.perf_counter() - speed["_t0"]) * 1000, 1)  # from the scan's start
            await self._monitor_due(close_ts)
            tb = time.perf_counter()
            await asyncio.gather(*(fetch(k, t["symbol"]) for k, t in later.items()))
            await self._fetch_earlier(later, now)
            speed["bars_ms"] = round(speed.get("bars_ms", 0.0) + (time.perf_counter() - tb) * 1000, 1)
            more = await self._signals_of(later, now, ctx_in, speed)
            speed["signals"] += len(more)
            carry += await self._decide_all(more, now, minute, False, speed)
            await self._monitor_due(close_ts)
        self.counts["signals"] += speed["signals"]
        if self.cfg.plan.select_best and (carry or self._waiting):
            try:
                await self._select(carry, now)
            except Exception as exc:  # noqa: BLE001 - recorded; the next scan tries again
                logger.exception("selection failed")
                self.last_error = f"choosing the best signals: {exc}"
                self._waiting = {}
        elif self._waiting:
            await self._drop_waiting("choosing the best signals was switched off")
        self._save()

    async def _monitor_due(self, close_ts: float) -> None:
        """Live, during a long scan: the open positions and resting orders are checked again once monitor_seconds
        have passed since the last look (stops and targets never wait for the stock scan). Between whole decisions only,
        so no decision sees a half-changed book."""
        if self.replay or not (self.positions or self.pending):
            return
        if time.monotonic() - self._monitored_at < max(1.0, float(self.cfg.monitor_seconds)):
            return
        t0 = time.perf_counter()
        await self.monitor(self.view.now(), close_ts)
        self.counts["monitor during scan"] += 1
        self._monitor_ms.append(round((time.perf_counter() - t0) * 1000, 2))

    async def _signals_of(self, targets: Dict[str, dict], now: float, ctx_in: tuple, speed: dict) -> list:
        """Every switched-on strategy's rules on these instruments at their last finished bar: the signals."""
        t0 = time.perf_counter()
        try:
            return await self._signals_in(targets, now, ctx_in)
        finally:
            speed["rules_ms"] = round(speed.get("rules_ms", 0.0) + (time.perf_counter() - t0) * 1000, 1)

    async def _signals_in(self, targets: Dict[str, dict], now: float, ctx_in: tuple) -> list:
        nifty_change, breadth = ctx_in
        cands = []
        missing = self.scan_info.setdefault("history_missing", {})  # strategy name -> instruments read without the earlier days' bars
        for sid, (row, sd) in self._strats.items():
            if sd is None or row.status != "active" or sd.swing:
                continue
            # Needs more of its own bars than the 1-minute history gives (an hourly EMA of 200): without the earlier
            # days' bars (_fetch_earlier, refused or not yet in) its longer charts cannot be read and it cannot signal.
            needs_early = sd.minutes in TF_OF and min(MAX_KEEP_BARS, max(sd.bars_needed(), warmup.own_bars(sd))) > history_bars(sd.minutes)
            for key, tg in targets.items():
                if tg["kind"] == "position":
                    continue
                if tg["kind"] == "stock" and sd.instruments == "index":
                    continue
                if tg["kind"] == "index" and (sd.instruments == "stocks" or not self.cfg.index.enabled or tg["underlying"] not in self.cfg.index.underlyings
                                              or (tg.get("future") or {}).get("regime_only")):
                    continue  # a replay reading the market from a later month's contract does not trade it
                if not self._may_trade(sid, tg):
                    continue  # not where its owner chose (Strategies page)
                f = self._frame(key, sd.minutes, now, keep_bars(sd))
                if f is None or f.n < 60:
                    continue
                lt = int(f.t[-1])
                if self._seen.get((sid, key)) == lt:
                    continue
                self._seen[(sid, key)] = lt
                if now - (lt + sd.minutes * 60) > max(180, sd.minutes * 60 + 60):
                    continue  # the last finished bar is old (data stopped): no signal from it
                if needs_early and not self.replay:
                    early = self._earlier.get((key, sd.minutes))
                    if early is None or not len(early[2]):
                        missing[row.name] = missing.get(row.name, 0) + 1
                        self.counts["rules read without the earlier days' bars"] += 1
                if not self.replay and self.wants_models(sd):
                    await self.prefetch(key, tg["symbol"], sd, f)  # in the background: ready for the next bar's decision
                ctx = None
                if sd.live_only:
                    if self.replay:
                        continue
                    ctx = await self._context(sd, key, tg, f, nifty_change, breadth)
                try:
                    # With mandatory intelligence engines: the rules alone here, so decide() records what an engine
                    # rejected (a backtest leaves those signals out, the same trades).
                    sig = sd.signals(f, ctx, mandatory=False)
                except Exception as exc:  # noqa: BLE001 - one broken rule must not stop the others
                    self.counts[f"rule error {sid}"] += 1
                    self.last_error = f"{row.name}: {exc}"
                    continue
                for side in sd.sides():
                    if bool(sig[side][-1]):
                        cands.append((row, sd, key, tg, f, side, ctx, lt))
        return cands

    async def _decide_all(self, cands: list, now: float, minute: int, first_pass: bool, speed: dict) -> List[dict]:
        """Each signal through decide(); with the best-signal choice, the plans waiting for a slot. first_pass (live,
        the index): those plans get the free slots now, and the ones without a slot join the final choice."""
        if not cands:
            return []
        t0 = time.perf_counter()
        if not self.replay and await self._await_models(cands):
            speed["models_wait_ms"] = round(speed.get("models_wait_ms", 0.0) + (time.perf_counter() - t0) * 1000, 1)
        t1 = time.perf_counter()
        try:
            return await self._decide_pool(cands, now, minute, first_pass)
        finally:
            speed["decide_ms"] = round(speed.get("decide_ms", 0.0) + (time.perf_counter() - t1) * 1000, 1)

    async def _decide_pool(self, cands: list, now: float, minute: int, first_pass: bool) -> List[dict]:
        pool: List[dict] = []
        for c in cands:
            try:
                out = await self.decide(*c, now=now, minute=minute)
                if isinstance(out, dict):
                    pool.append(out)
            except Exception as exc:  # noqa: BLE001 - recorded; the next signal is still handled
                logger.exception("decision failed")
                self.last_error = f"decision: {exc}"
                await self.event("error", f"A {c[0].name} signal on {c[3]['symbol']} could not be handled: {exc}", c[3]["symbol"])
        if first_pass and pool:
            try:
                return await self._select(pool, now, first_pass=True)
            except Exception as exc:  # noqa: BLE001 - the final choice gets them
                logger.exception("index selection failed")
                self.last_error = f"choosing the best index signals: {exc}"
        return pool

    async def _fetch_earlier(self, targets: Dict[str, dict], now: float) -> None:
        """Earlier days' bars of a strategy's own size straight from the broker, when its indicators need more of them
        than the 1-minute history gives (an EMA of 200 on hourly bars needs about 600 hours; 21 days of 1-minute bars
        make about 100). Fetched once a day per instrument (a failure is tried again after FUTS_RETRY seconds), and put
        before the bars built from the 1-minute history (_frame)."""
        want: Dict[int, int] = {}
        for row, sd in self._strats.values():
            if sd is None or sd.swing or row.status != "active" or sd.minutes not in TF_OF:
                continue
            need = min(MAX_KEEP_BARS, max(sd.bars_needed(), warmup.own_bars(sd)))  # its indicators', engines' and charts' sessions
            if self.wants_models(sd):
                need = max(need, 2 * MODEL_MIN_BARS)  # the models answer only from MODEL_MIN_BARS bars of the strategy's size
            if need > history_bars(sd.minutes):  # only when its indicators (or the models) need more than there is
                want[sd.minutes] = max(want.get(sd.minutes, 0), keep_bars(sd), need)
        for k in [k for k in self._earlier if k[0] not in targets or k[1] not in want]:
            del self._earlier[k]
        if not want or not hasattr(self.view, "earlier_bars"):
            return
        day = ist_date(now).isoformat()
        jobs = []
        for key, t in targets.items():
            for m, n in want.items():
                hit = self._earlier.get((key, m))
                if hit is None or hit[0] != day or (not len(hit[2]) and now - hit[1] >= FUTS_RETRY):
                    jobs.append((key, t["symbol"], m, n))
        sem = asyncio.Semaphore(4)

        async def fetch(key: str, name: str, m: int, n: int) -> None:
            async with sem:
                try:
                    got = await self.view.earlier_bars(key, name, m, days_for(m, n))
                except Exception as exc:  # noqa: BLE001 - the bars from the 1-minute history are used alone
                    got = np.zeros((0, 6))
                    self.counts["earlier bars failed"] += 1
                    self.last_error = f"earlier {TF_OF[m]} bars of {name}: {exc}"
                self._earlier[(key, m)] = (day, now, got)

        await asyncio.gather(*(fetch(*j) for j in jobs))

    def _with_earlier(self, key: str, minutes: int, out: np.ndarray, keep: int) -> np.ndarray:
        """Bars built from the 1-minute history, with the broker's earlier bars of that size before them when they
        were fetched (_fetch_earlier), at most `keep` (0 = all)."""
        early = self._earlier.get((key, minutes))
        if early is None or not len(early[2]) or not len(out) or (keep and len(out) >= keep):
            return out
        older = early[2][early[2][:, 0] < out[0][0]]
        if not len(older):
            return out
        both = np.vstack([older, out])
        return both[-keep:] if keep else both

    def _array(self, key: Optional[str]) -> np.ndarray:
        """An instrument's 1-minute bars as one array, made once per fetch, not once per frame (each strategy size and
        the models resample them; turning thousands of rows into an array each time cost more than the resampling)."""
        bars = self._bars.get(key) if key else None
        if bars is None or not len(bars):
            return np.zeros((0, 6))
        if isinstance(bars, np.ndarray):
            return bars
        hit = self._arrays.get(key)
        if hit is not None and hit[0] is bars and hit[1] == len(bars):
            return hit[2]
        a = np.asarray(bars, dtype=float).reshape(-1, 6)
        self._arrays[key] = (bars, len(bars), a)
        if len(self._arrays) > 2 * max(1, len(self._bars)):
            for k in [k for k in self._arrays if k not in self._bars]:
                del self._arrays[k]
        return a

    def _frame(self, key: Optional[str], minutes: int, now: float, keep: int = KEEP_BARS) -> Optional[Frame]:
        """The finished bars of one instrument at one size: at least `keep` (0 = all there are). The first bar stays the
        same through the day (the frame grows by at most one session, then starts again from `keep` bars the next day),
        so the intelligence engines continue from the last bar instead of walking every bar again."""
        bars = self._array(key)
        if not len(bars):
            return None
        lag, done = (0.0, None) if self.replay else (LIVE_LAG, float(bars[-1][0]))
        kk = keep + SESSION_BARS // max(1, minutes) + 2 if keep else 0
        out = self._with_earlier(key, minutes, resample(bars, minutes, now, keep=kk, lag=lag, done=done), kk)
        if not len(out):
            return None
        if keep:
            day = ist_date(now)
            anc = self._anchors.get((key, minutes, keep))
            pos = None
            if anc is not None and anc[0] == day:
                pos = int(np.searchsorted(out[:, 0], anc[1]))
                if pos >= len(out) or out[pos, 0] != anc[1] or (pos > 0 and len(out) - pos < keep):
                    pos = None  # the first bar is gone, or more history came in: start again
            if pos is None:
                pos = max(0, len(out) - keep)
                self._anchors[(key, minutes, keep)] = (day, float(out[pos, 0]))
            out = out[pos:]
        lt = int(out[-1][0])
        hit = self._frames.get((key, minutes, keep))
        if hit and hit[0] == lt and hit[1].n == len(out):
            return hit[1]
        f = Frame(out, minutes, key)
        f.incremental = self._walks  # its engines' walks are kept for the next, longer frame (intelligence/incremental.py)
        self._frames[(key, minutes, keep)] = (lt, f)
        return f

    async def _exit_rules(self, now: float, live: Optional[tuple] = None) -> None:
        """At a new bar of a position's strategy: its exit rule and an indicator trailing stop; at every scan, the
        trade checked against its plan. live = (Nifty change, breadth, scanner rows, members) of this scan: the live
        facts an exit rule may read."""
        for p in list(self.positions.values()):
            sd = p.sd
            if sd is None:
                continue
            f = self._frame(p.watch_key, sd.minutes, now, keep_bars(sd))
            if f is None or f.n < 2:
                continue
            lt = int(f.t[-1])
            # A bar counts once it ends after the entry: live, the bar in progress at the entry (which started a little
            # before it) is the first one, as the minute bar after the entry is in a replay.
            if p.track.get("bar") == lt or lt + sd.minutes * 60 <= p.entry_ts:
                if self.cfg.plan.manage and p.track.get("bar_view"):
                    await self._manage(p, now)
                continue
            p.track["bar"] = lt
            if self.cfg.plan.manage:
                p.track["bar_view"] = planner.bar_view(f, p.side, float(p.decision.get("atr") or 0), self._opposite(sd, f, p.side))
            ctx = None
            rule = sd.long_exit if p.side == "long" else sd.short_exit
            if rule and live is not None and not self.replay and strategies.uses_context(rule):
                nc, breadth, rows, members = live
                kind = "stock" if p.instrument == "equity" else "index"
                tg = {"kind": kind, "symbol": p.underlying, "underlying": p.underlying, "sector": p.sector, "row": rows.get(p.underlying), "member": members.get(p.underlying)}
                try:
                    ctx = await self._context(sd, p.watch_key, tg, f, nc, breadth)
                except Exception as exc:  # noqa: BLE001 - unknown facts: the rule reads them as not true
                    self.last_error = f"live facts of {p.symbol}: {exc}"
            ex = sd.exit_signal(f, p.side, ctx)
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
            if self.cfg.plan.manage and p.id in self.positions:
                await self._manage(p, now)

    # --- the trade plan while a trade is open ----------------------------------------------------------------------------

    @staticmethod
    def _opposite(sd: strategies.StrategyDef, f: Frame, side: str) -> Optional[bool]:
        """Whether the strategy's own entry for the other direction fired on the last bar (None = it cannot tell)."""
        other = "short" if side == "long" else "long"
        rule = sd.short_entry if other == "short" else sd.long_entry
        if rule is None or strategies.uses_context(rule):
            return None
        try:
            return bool(strategies.evaluate(rule, f, None)[-1])
        except Exception:  # noqa: BLE001 - a rule that cannot be read here simply does not count
            return None

    def _plan_state(self, p: Pos, now: float) -> dict:
        pl = p.track.setdefault("plan", {})
        hold0 = pl.get("hold0") or p.decision.get("max_hold") or (p.sd.max_hold_minutes if p.sd else 60)
        cpu = float(p.decision.get("charges_per_unit") or 0)
        risk_pu = p.risk_rupees / max(1, int(p.track.get("qty0") or p.qty))
        return {
            "side": p.side, "r": p.r_of(p.track.get("watch_price") or p.watch_entry), "mfe": float(p.track.get("mfe_r") or 0), "mae": float(p.track.get("mae_r") or 0),
            "elapsed": (now - p.entry_ts) / 60, "hold": float(pl.get("hold") or hold0), "hold0": float(hold0),
            "target_r": abs(p.target - p.watch_entry) / p.risk_w, "stop_r": p.sgn * (p.cur_stop - p.watch_entry) / p.risk_w,
            "ext": pl.get("ext", 0), "hold_ext": pl.get("hold_ext", 0), "cut": pl.get("cut", False), "tf": p.sd.minutes if p.sd else 5,
            "minutes_left": self._square_minute() - ist_minute(now), "cost_r": cpu / risk_pu if risk_pu > 0 else 0.0,
            "bar": p.track.get("bar_view") or {}, "market_entry": p.decision.get("regime"), "market_now": self.regime.get("regime"),
        }

    def _square_minute(self) -> int:
        return self._hours("square_off")

    async def _manage(self, p: Pos, now: float, quotes: Optional[dict] = None) -> None:
        """The trade checked against its plan: an early exit, a tighter stop or a shorter time, each recorded with why."""
        if p.id not in self.positions or self.killed:
            return
        st = self._plan_state(p, now)
        p.track["health"] = planner.health(st)
        for a in planner.review(st, self.cfg.plan):
            if a["do"] == "exit":
                await self._plan_note(p, now, "exit", a["why"])
                q = (quotes or {}).get(p.trade_key) or self._quotes.get(p.trade_key)
                await self.close(p, f"early exit: {a['code']}", now, quotes={p.trade_key: q} if q else quotes)
                return
            await self._apply_plan(p, a, now)

    async def _plan_note(self, p: Pos, now: float, what: str, why: str, **extra) -> None:
        log = p.track.setdefault("manage", [])
        if len(log) < 60:
            log.append({"at": now, "do": what, "why": why, "r": round(p.r_of(p.track.get("watch_price") or p.watch_entry), 3), **extra})
        await self.event("manage", f"{p.symbol}: {why}", p.underlying, {"trade_id": p.id, "do": what, **extra})

    async def _apply_plan(self, p: Pos, a: dict, now: float) -> bool:
        """A stop, target or time change from the plan. The stop only ever tightens and stays behind the price."""
        pl = p.track.setdefault("plan", {})
        fields: dict = {}
        extra: dict = {}
        px = p.track.get("watch_price") or p.watch_entry
        if a.get("stop_r") is not None:
            new = p.watch_entry + p.sgn * float(a["stop_r"]) * p.risk_w
            room = p.sgn * (px - new)
            if p.sgn * (new - p.cur_stop) > 1e-9 and room > 0.05 * p.risk_w:
                extra["stop"] = {"from": _r(p.cur_stop, 2), "to": _r(new, 2)}
                p.cur_stop = float(new)
                fields["cur_stop"] = p.cur_stop
        if a.get("target_r") is not None:
            new_t = p.watch_entry + p.sgn * float(a["target_r"]) * p.risk_w
            extra["target"] = {"from": _r(p.target, 2), "to": _r(new_t, 2)}
            p.target = float(new_t)
            fields["target"] = p.target
            pl["target_r"] = float(a["target_r"])
            pl["ext"] = int(pl.get("ext") or 0) + 1
        if a.get("minutes") is not None:
            old_h = pl.get("hold") or pl.get("hold0")
            if int(a["minutes"]) != int(old_h or 0):
                extra["hold"] = {"from": old_h, "to": int(a["minutes"])}
                pl["hold"] = int(a["minutes"])
                if a.get("cut"):
                    pl["cut"] = True
                elif a["do"] == "extend" and a.get("target_r") is None:
                    pl["hold_ext"] = int(pl.get("hold_ext") or 0) + 1
        if not extra:
            return False
        await self._persist(p, **fields)
        if "cur_stop" in fields:
            await self._move_live_stop(p)
        await self._plan_note(p, now, a["do"], a["why"], **extra)
        return True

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
        if "news_sentiment" in names and tg["kind"] == "stock" and tg.get("member") is not None:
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
            # One answer per (instrument, bar size) serves every strategy of that size: ask for what any of them reads,
            # not only what the first one to ask reads.
            names = self._ctx_of(sd)
            scored = sd.quality is not None
            for row, other in self._strats.values():
                if other is not None and row.status == "active" and other.minutes == sd.minutes and not other.swing:
                    names |= self._ctx_of(other)
                    scored = scored or other.quality is not None
            # The quality score's AI part asks whether the price forecast agrees with the direction models.
            forecast = bool(names & {"model_expected_return_pct", "models_agree"}) or scored
            vol = "expected_volatility_pct" in names
            t = asyncio.create_task(self._run_models(key, name, sd.minutes, sd.timeframe, lt, forecast, vol))
            self._inflight[ck] = t
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)
        if wait:
            await asyncio.shield(t)

    async def _run_models(self, key: str, name: str, minutes: int, tf: str, lt: int, forecast: bool, vol: bool = False) -> None:
        t0 = time.perf_counter()
        raw = self._array(key)
        bars = resample(raw, minutes, self.view.now(), keep=MODEL_BARS, lag=0.0 if self.replay else LIVE_LAG,
                        done=None if self.replay or not len(raw) else float(raw[-1][0]))
        bars = self._with_earlier(key, minutes, bars, MODEL_BARS)
        bars = bars[bars[:, 0] <= lt] if len(bars) else bars
        out: dict = {"calls": {}, "prob_up": None, "bar": lt}
        ahead = self.ahead_for(minutes)
        if len(bars) < MODEL_MIN_BARS:
            out["error"] = f"too few {tf} bars for the models ({len(bars)} of {MODEL_MIN_BARS})"
        else:
            body = body_of(name, bars.tolist())
            try:
                d, out["how"] = await self._direction(key, name, minutes, bars, ahead, lt)
                out["calls"] = {m["model"]: m.get("prob_up") for m in d.get("models", []) if m.get("prob_up") is not None}
                out["edge"] = {m["model"]: (m.get("backtest") or {}).get("edge") for m in d.get("models", [])}
                if forecast or vol:
                    async with self._ml_gate:  # the slow ones, two at a time
                        if forecast:
                            fc, out["kronos"] = await self._kronos(name, minutes, bars[-512:], ahead)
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
        if not self.replay and out["calls"]:
            how = {m: ("pooled" if out.get("how") == "pooled" else "own") for m in out["calls"]}
            if "kronos-mini" in how:
                how["kronos-mini"] = "fine-tuned" if out.get("kronos") == "fine-tuned" else "pretrained"
            self._calls_log[(key, minutes, lt)] = {"key": key, "minutes": minutes, "tf": tf, "bar": lt, "ahead": ahead, "how": how, "calls": dict(out["calls"])}
        self.counts["model runs"] += 1
        if out.get("how"):
            self.counts[f"model runs {out['how']}"] += 1
            self._model_runs.append((out["how"], out["ms"]))
        self._models[(key, minutes)] = out

    async def _direction(self, key: str, name: str, minutes: int, bars: np.ndarray, ahead: int, lt: int) -> Tuple[dict, str]:
        """LightGBM / XGBoost on this instrument's bars of this size. The first answer of the day trains them on the ML
        server (about 2 s) and keeps them there; every later bar is scored with the kept models (milliseconds, no
        training: the walk-forward check of that morning still stands). Trained again when the server no longer has
        them (it restarted) or cannot keep them (an older server: then every bar trains, as before)."""
        ml = self.services.ml
        ch = None if self.replay else (self.champions.get("direction") or {}).get(f"{minutes}m")
        if ch and ch.get("ahead") == ahead and ch.get("id") not in self._champion_off and hasattr(ml, "direction_pooled_score"):
            # The pipelines' pooled intraday model (validated on the latest sessions against these per-instrument models).
            try:
                d = await ml.direction_pooled_score(ch["id"], series_body(name, bars[-SCORE_BARS:].tolist()))
                edge = ch.get("edge") or {}
                return {**d, "models": [{**m, "backtest": {"edge": edge.get(m["model"])}} for m in d.get("models", [])]}, "pooled"
            except MlServerError as exc:
                if exc.status not in (400, 404, 405):
                    raise
                self._champion_off[ch["id"]] = str(exc)[:160]  # the per-instrument models below, for the rest of the day
        day = ist_date(lt).isoformat()
        ck = (key, minutes)
        km = self._kept.get(ck)
        if km and km["day"] == day and hasattr(ml, "direction_score"):
            tail = bars[-SCORE_BARS:]
            since = int(np.sum(bars[:, 0] > km["bar"]))  # bars after the ones trained on: their stand-in dates go on from there
            dates = stand_in_dates(km["n"] + since)[-len(tail):]
            try:
                d = await ml.direction_score(km["id"], body_of(name, tail.tolist(), dates))
                return {**d, "models": [{**m, "backtest": {"edge": km["edge"].get(m["model"])}} for m in d.get("models", [])]}, "scored"
            except MlServerError as exc:
                if exc.status not in (400, 404, 405):
                    raise
                self._kept.pop(ck, None)  # not kept there any more: trained again below
        async with self._ml_gate:  # training: two at a time; scoring above is not held up behind it
            d = await ml.direction(body_of(name, bars.tolist()), ahead, keep=True)
        if d.get("model_id"):
            self._kept[ck] = {"id": d["model_id"], "day": day, "n": len(bars), "bar": int(bars[-1][0]),
                              "edge": {m["model"]: (m.get("backtest") or {}).get("edge") for m in d.get("models", [])}}
        return d, "trained"

    async def _kronos(self, name: str, minutes: int, bars: np.ndarray, ahead: int) -> Tuple[dict, str]:
        """Kronos-mini's paths for the next bars: with each bar's clock time (KRONOS_CLOCK), and the pipelines'
        fine-tuned weights when they are the champion for this bar size (else the pre-trained ones)."""
        ml = self.services.ml
        body = body_of(name, bars.tolist())
        ch = None if self.replay else (self.champions.get("kronos") or {}).get(f"{minutes}m")
        variant = ch["id"] if ch and ch.get("id") not in self._champion_off else None
        times = fut = None
        if KRONOS_CLOCK or variant:
            times = [datetime.fromtimestamp(float(b[0]), IST).isoformat() for b in bars]
            fut = [datetime.fromtimestamp(t, IST).isoformat() for t in future_times(float(bars[-1][0]), minutes, ahead)]
        if variant:
            try:
                return await ml.forecast(body, ahead, ["kronos-mini"], None, 2, times=times, future_times=fut, variant=variant), "fine-tuned"
            except MlServerError as exc:
                if exc.status not in (400, 404, 405):
                    raise
                self._champion_off[variant] = str(exc)[:160]  # the pre-trained weights for the rest of the day
        return await ml.forecast(body, ahead, ["kronos-mini"], None, 2, times=times, future_times=fut), "pretrained"

    async def _kept_or_fit(self, out: dict, kind: str, kept_call, fit_call) -> dict:
        """A market model from its kept champion (no fitting), else fitted on this call as before."""
        cid = ((self.champions.get(kind) or {}).get("nifty") or {}).get("id") if not self.replay else None
        if cid and cid not in self._champion_off:
            try:
                res = await kept_call(cid)
                out.setdefault("kept", {})[kind] = cid
                return res
            except MlServerError as exc:
                if exc.status not in (400, 404, 405):
                    raise
                self._champion_off[cid] = str(exc)[:160]
        return await fit_call()

    async def _track_models(self, day: date) -> int:
        """Today's model calls scored at their own horizon (the close `ahead` bars later, same session) and kept for
        the pipelines' live check (drift): one row per model, bar size and how its answer was made."""
        if self.replay or not self._calls_log:
            return 0
        now = self.view.now()
        log = list(self._calls_log.values())
        self._calls_log.clear()
        rows = score_calls(log, lambda key, minutes: resample(self._array(key), minutes, now))
        if not rows:
            return 0
        k = f"{TRACK_PREFIX}{self.agent_id}"
        old = [r for r in (await self.cache.get(k) or []) if r.get("day") != day.isoformat()]
        days = sorted({r["day"] for r in old})[-(TRACK_DAYS - 1):]
        await self.cache.put(k, [r for r in old if r["day"] in days] + [{"day": day.isoformat(), **r} for r in rows])
        return len(rows)

    async def _await_models(self, cands: list) -> bool:
        """Live: the models were started on each new bar during the scan; the signals of strategies that read them wait
        together, at most MODEL_WAIT s, for the answers on their own bars (kept models answer in milliseconds, a first
        training of the day in about 2 s). True when something was waited for."""
        busy = {self._inflight.get((c[2], c[1].minutes)) for c in cands if self.wants_models(c[1])}
        busy = [t for t in busy if t is not None and not t.done()]
        if busy:
            await asyncio.wait(busy, timeout=MODEL_WAIT)
        return bool(busy)

    def speed(self) -> dict:
        """How fast the trader is: the last scans' parts (late_s: how long after a minute's end it started), how long
        after its bar's end each signal of today was decided, the models' answers (scored with kept models or trained)
        and where the newest bars came from (the feed or REST, and the feed's minutes checked against REST's)."""
        scans = list(self._speed)

        def med(xs: list) -> Optional[float]:
            return _r(float(np.median(xs)), 1) if xs else None

        def p95(xs: list) -> Optional[float]:
            return _r(float(np.percentile(xs, 95)), 1) if xs else None

        day = ist_date(self.view.now())
        delay = [d["signal_delay_s"] for d in self.decisions if d.get("signal_delay_s") is not None and ist_date(d["at"]) == day]
        took = [d["latency_ms"] for d in self.decisions if d.get("latency_ms") is not None and ist_date(d["at"]) == day]
        scored = [ms for how, ms in self._model_runs if how == "scored"]
        trained = [ms for how, ms in self._model_runs if how == "trained"]
        feed = self.view.feed_state() if hasattr(self.view, "feed_state") else None
        return {
            "scans": len(scans),
            "scan": {k: med([x[k] for x in scans if x.get(k) is not None])
                     for k in ("late_s", "quotes_ms", "bars_ms", "rules_ms", "models_wait_ms", "decide_ms", "index_ms", "total_ms")},
            "monitor_ms": {"median": med(list(self._monitor_ms)), "p95": p95(list(self._monitor_ms)), "n": len(self._monitor_ms),
                           "during_scans": self.counts.get("monitor during scan", 0)},
            "last_scan": scans[-1] if scans else None,
            "signal_delay_s": {"median": med(delay), "p95": p95(delay), "n": len(delay)},
            "decision_ms": {"median": med(took), "p95": p95(took)},
            "models": {"scored": len(scored), "trained": len(trained), "scored_ms": med(scored), "trained_ms": med(trained)},
            "bars": (feed or {}).get("bars"),
        }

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
        took = round((time.perf_counter() - d.pop("_t0", time.perf_counter())) * 1000, 1)
        d.update({"result": "rejected", "reason": reason, "stage": stage, "latency_ms": d.pop("decide_ms", None) or took})
        d["scorecard"] = self._scorecard(d, "rejected")
        self._note(d)
        self.counts[f"rejected: {stage}"] += 1
        if d.get("stop") is not None and d.get("_shadow"):
            self._shadows.append({**d.pop("_shadow"), "stage": stage, "reason": reason})
        d.pop("_shadow", None)
        await self.event("reject", f"{d['strategy_name']} {d['side']} on {d['symbol']}: {reason}", d["symbol"], {"stage": stage, "checks": d.get("checks")})

    async def _quality(self, sd: strategies.StrategyDef, f: Frame, tg: dict, side: str, entry: float, stop: float, target: float, mv: dict,
                       now: float) -> dict:
        """The setup's quality score (atps.assess) with the AI's view: the direction models' chance for this side, the
        price forecast agreeing or not, and the stock's news sentiment (FinBERT; at most 3 s, else left out)."""
        p = mv.get("prob_up")
        ai = {"p": None if p is None else (float(p) if side == "long" else 1 - float(p)), "agree": mv.get("agree"), "news": None}
        if tg["kind"] == "stock" and tg.get("member") is not None and not self.replay:
            try:
                ai["news"] = await asyncio.wait_for(self._news_score(tg["member"]), 3.0)
            except Exception:  # noqa: BLE001 - no news in time: not counted for or against
                ai["news"] = None
        return atps.assess(sd, f, f.n - 1, side, entry, stop, target, ai, now)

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
        if config.SINGLE_STRATEGY and not self.replay and not store.is_on(row):
            return await self._reject(d, f"{row.name} is switched off on the Strategies page: only switched-on strategies trade", "settings")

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
        if sd.entry.type == "stop":
            # Entered only once the price crosses the confirmation candle: the levels, the size and the reward to risk
            # are worked out from there (or from the price now, when it has crossed already).
            trigger = sd.entry_trigger(f, f.n - 1, side)
            if trigger is not None:
                w_entry = max(w_entry, trigger) if side == "long" else min(w_entry, trigger)
                d["trigger"] = trigger
        stop, target, why = sd.levels(f, f.n - 1, side, w_entry)
        if stop is None:
            return await self._reject(d, why, "levels")
        risk_w, reward_w = sgn * (w_entry - stop), sgn * (target - w_entry)
        rr = reward_w / risk_w if risk_w > 0 else 0
        reg = self.regime.get("regime", "uncertain")
        snap = snapshot(f, f.n - 1)
        hold = min(sd.max_hold_minutes, self.cfg.index_hold_max if tg["kind"] == "index" else self.cfg.stock_hold_max)
        d.update({"entry_est": _r(w_entry, 4), "stop": _r(stop, 4), "target": _r(target, 4), "rr": _r(rr, 2), "regime": reg, "max_hold": hold})
        d["_shadow"] = {"key": key, "strategy": row.id, "version": row.version, "side": side, "entry_ts": now, "entry": w_entry, "stop": stop, "target": target, "max_hold": hold,
                        "regime": reg, "snapshot": snap, "symbol": sym, "sector": tg["sector"], "entry_minute": minute, "timeframe": sd.timeframe, "rr": rr}
        if hold < sd.max_hold_minutes:
            notes.append(f"held at most {hold} minutes ({'index' if tg['kind'] == 'index' else 'stock'} limit), not the strategy's {sd.max_hold_minutes}")
        # The stop against the market structure (its invalidation level): recorded, never acted on (the stop is not moved).
        try:
            d["stop_check"] = stop_check.check(f, f.n - 1, side, w_entry, stop)
        except Exception as exc:  # noqa: BLE001 - a report only
            d["stop_check"] = {"verdict": "unknown", "why": f"could not be read ({exc})"}
        d["_shadow"]["stop_check"] = {k: d["stop_check"].get(k) for k in ("verdict", "inside_atr")}
        if d["stop_check"].get("verdict") == "inside_structure":
            notes.append(f"stop placement: {d['stop_check']['why']} (recorded only; the stop is the strategy's)")
        # The bars it read (candles.of_frame: duplicates, gaps, off-grid, stale) and the sessions each chart holds
        # against what it needs (warmup): recorded, never filled; a short chart's indicators are still warming up.
        try:
            d["data_check"] = candles.of_frame(f, None if self.replay else now)
            d["history"] = warmup.history_of(sd, f)
        except Exception as exc:  # noqa: BLE001 - a report only
            d["data_check"] = {"status": "UNKNOWN", "problems": [f"could not be checked ({exc})"]}
        if (d.get("data_check") or {}).get("problems"):
            notes.append("bars: " + "; ".join(d["data_check"]["problems"][:3]))
        if d.get("history") and not d["history"]["ok"]:
            notes.append("history: " + d["history"]["why"])

        # Market intelligence: every engine's numbers are recorded with the decision (and the shadow outcome of a
        # rejected one) for research. Only a mandatory engine can reject; context engines add notes; confirmation
        # engines' numbers go to the trade-outcome model, which counts only once validated (meta.win_chance).
        try:
            # In a worker thread (about 0.1-0.2 s on a new frame, under 1 ms once computed): the event loop keeps
            # serving the feed and the open positions meanwhile. Too slow = unknown (a mandatory engine fails closed).
            if self.replay:
                mi = intel.evaluate_signal(sd, f, side)
            else:  # the bounded pool (intelligence/workers.py): index signals first, a full queue refused at once
                mi = await intel_workers.POOL.run(intel.evaluate_signal, sd, f, side, key=intel_key(sd, f, side),
                                                  kind="index" if tg["kind"] == "index" else "stock", timeout=INTEL_TIMEOUT)
        except Exception as exc:  # noqa: BLE001 - unreadable: a mandatory engine fails closed, the rest is unknown
            logger.warning("market intelligence failed: strategy=%s symbol=%s error=%s", row.id, sym, exc)
            mi = {"record": {"error": str(exc)[:200]}, "features": {}, "context": [], "confirmation": {},
                  "failed": ([f"market intelligence could not be read ({exc})"] if sd.mandatory else [])}
        d["intelligence"] = mi["record"]
        d["_shadow"]["intel"] = mi["features"]
        if mi["failed"]:
            more = len(mi["failed"]) - 2
            return await self._reject(d, "; ".join(mi["failed"][:2]) + (f" (and {more} more)" if more > 0 else ""), "intelligence")
        lb = sd.level_block(f, f.n - 1, side, w_entry, stop, target) if sd.mandatory else []
        if lb:
            return await self._reject(d, "; ".join(lb), "intelligence")
        notes.extend(mi["context"])
        snap.update(mi["confirmation"])  # model inputs only (the learner's buckets do not read them)
        if nifty_options.handles(row.id):
            # Layers 1-3 as read at this bar (the rules already passed; recorded so every decision says why), and the
            # 5m setups complete now: the results are split by setup.
            try:
                lay = nifty_options.readout(f)
                d["layers"] = {k: lay[k] for k in ("layer1", "layer2", "layer3")}
                d["_shadow"]["setups"] = d["setups"] = nifty_options.setups_now(f, side)
            except Exception as exc:  # noqa: BLE001 - a record only
                d["layers"] = {"error": str(exc)[:200]}

        verdict = (row.backtest or {}).get("verdict")
        gated = bool(config.REQUIRE_VALIDATED_STRATEGY and not self.replay)
        d["governance"] = self.governance(row)
        if verdict != "validated" and not gated:  # gated: an approved version trades at full size, the rest in shadow only
            if self.cfg.unvalidated == "off":
                return await self._reject(d, f"not validated yet ({verdict or 'never backtested'}); unvalidated strategies are switched off", "strategy")
            factor *= 0.5
            size_notes.append("paper test of an unvalidated strategy: half size")
        d["snapshot"] = snap
        d["tags"] = list(self.regime.get("tags") or [])
        why = regimes.allows(reg, side, list(sd.regimes), sd.counter_trend)
        rs = self._rel_strength(tg, side)
        against = planner.counter_market(reg, side)
        with_market = -1 if against and not sd.counter_trend else (1 if (side == "long" and reg == "bullish") or (side == "short" and reg == "bearish") else 0)
        if why and against and not sd.counter_trend and tg["kind"] == "stock" and self.cfg.plan.with_stock_trend and not (sd.regimes and reg not in sd.regimes):
            own = regimes.series(f)[-1] if f.n else "uncertain"
            if planner.stock_trend_ok(own, side, rs):
                why = None
                factor *= 0.6
                size_notes.append(f"against the {reg} market on the stock's own {own} trend: 0.6× size")
                notes.append(f"the market is {reg} but {sym} is in its own {'downtrend' if side == 'short' else 'uptrend'} and {abs(rs):.1f}% "
                             f"{'weaker' if side == 'short' else 'stronger'} than the Nifty: traded on that, at smaller size")
                d["stock_trend"] = {"own": own, "rs": _r(rs)}
            else:
                why += f" ({sym} itself: {own}" + (f", {rs:+.1f}% against the Nifty in the trade's direction" if rs is not None else "") + ")"
        if why:
            return await self._reject(d, why, "regime")
        why = sd.tags_block(d["tags"])
        if why:
            return await self._reject(d, why, "regime")
        if not self.cfg.plan.adaptive and rr < sd.min_rr * 0.999:
            return await self._reject(d, f"reward to risk 1:{rr:.2f} is under the strategy's 1:{sd.min_rr:g}", "levels")

        # The models: the latest valid answer (this bar or the one before). Live, the scan waited up to MODEL_WAIT s for
        # this bar's (_scan); a replay waits for it.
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
                five = nifty_options.handles(row.id)
                try:
                    if five:
                        # Layer 4 (NIFTY Options 5-Layer): at the money or one strike in the money, by delta, spread,
                        # open interest and premium on their live quotes; the nearest expiry after today.
                        cands = await self.option_legs(sym, side)
                        lq = await self.view.quotes([c["key"] for c in cands]) if cands else {}
                        pick = nifty_options.pick_contract(cands, {k: {"bid": q.bid, "ask": q.ask, "ltp": q.ltp, "time": q.time} for k, q in lq.items() if q is not None},
                                                           self.view.now())
                        d.setdefault("layers", {})["layer4"] = {k: v for k, v in pick.items() if k != "chosen"}
                        opt = pick["chosen"]
                    else:
                        opt = await self.option(sym, side)
                except Exception as exc:  # noqa: BLE001
                    return await self._reject(d, f"the option chain could not be read ({exc})", "data")
                if not opt:
                    if five:
                        return await self._reject(d, f"Layer 4: no eligible option contract ({d['layers']['layer4']['why'][:300]})", "data")
                    return await self._reject(d, "no at-the-money option with a live price", "data")
                instrument, segment, trade_key, lot, label = "option", "options", opt["key"], opt["lot"], opt["symbol"]
                tq = (await self.view.quotes([trade_key])).get(trade_key)
                if tq is None:
                    return await self._reject(d, f"no live quote for {label}", "data")
                # The contract itself, fail-closed: a two-sided quote, its spread, traded today, open interest, the
                # quote's age, the lot size and the expiry (app/intelligence/options_intelligence.py).
                chk = opt_intel.check_contract({"key": trade_key, "ltp": tq.ltp, "bid": tq.bid, "ask": tq.ask, "volume": tq.volume, "time": tq.time,
                                                "oi": opt.get("oi"), "quote_time": getattr(tq, "received", None)}, opt.get("lot"), opt.get("expiry"),
                                               now=self.view.now(), spot=opt.get("spot"), strike=opt.get("strike"), step=opt.get("step"),
                                               kind=opt.get("kind"))
                d["option_check"] = chk
                if not chk["ok"]:
                    return await self._reject(d, f"{label}: " + "; ".join(chk["failed"][:3]), "data")
            else:
                instrument, segment, trade_key, lot, label = "future", "futures", fut["key"], int(fut["lot_size"]), fut["contract"]
        d["instrument"], d["traded"] = instrument, label

        # Per unit of what is held.
        if instrument == "option":
            delta = max(0.2, min(0.8, float(opt.get("delta") or 0.5)))
            prem = (tq.ask or tq.ltp)
            rpu, reward_pu, opt_k = option_units(prem, delta, risk_w, reward_w)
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
        if instrument == "option":
            # The would-be trade on the premium itself (shadow outcomes are read on the contract's own bars): bought
            # at the ask, the spread paid back at the exit, charges per unit; R of the premium at risk.
            half = max(0.0, ((tq.ask or prem) - (tq.bid or prem))) / 2
            d["_shadow"]["option"] = {"key": trade_key, "symbol": label, "entry": prem, "stop": prem - rpu, "target": prem + reward_pu, "risk": rpu,
                                      "cost_r": (cpu + half) / rpu if rpu else None, "lot": lot, "delta": d["option"]["delta"]}
        if nifty_options.handles(row.id) and instrument == "option":
            l5 = nifty_options.layer5(((cpu + max(0.0, (tq.ask or prem) - (tq.bid or prem))) / rpu) if rpu else None, reward_pu / rpu if rpu else None,
                                      hold, float(self.cfg.risk.risk_per_trade_pct), self.governance(row))
            d.setdefault("layers", {})["layer5"] = l5
            bad = [c for c in l5["checks"] if not c["ok"]]
            if bad:
                return await self._reject(d, "Layer 5: " + "; ".join(f"{c['check'].lower()}: {c['text']}" for c in bad), "levels")

        # The trade plan: its own reward to risk and holding time, from the setup, the market and the record.
        tplan = None
        if self.cfg.plan.adaptive:
            pu = mv.get("prob_up")
            px = {"side": side, "tf": sd.minutes, "risk": risk_w, "atr": f.last("atr", {"period": 14}), "base_k": rr, "target_kind": sd.target.type,
                  "min_k": max(sd.min_rr, self.cfg.risk.min_rr), "floor_k": self.cfg.risk.rr_floor, "base_hold": hold,
                  "hold_cap": self.cfg.index_hold_max if tg["kind"] == "index" else self.cfg.stock_hold_max,
                  "minutes_left": self._hours("square_off") - minute, "adx": f.last("adx", {"period": 14}, "adx"),
                  "rvol": f.last("rvol", {"period": 20}) if f.has_volume else None, "counter_trend": sd.counter_trend, "market": reg, "tags": d["tags"],
                  "with_market": with_market, "rs": rs, "p_dir": None if pu is None else (pu if side == "long" else 1 - pu),
                  "record": self.record.edge(row.id, side), "cost_r": cpu / rpu if rpu else 0, "min_edge": self.cfg.risk.min_edge_r}
            tplan = planner.choose(px, self.cfg.plan)
            d["plan"] = tplan
            if tplan["reject"]:
                return await self._reject(d, f"not enough room: {tplan['reject']}", "plan")
            if sd.target.type != "indicator" and abs(tplan["target_r"] - rr) > 1e-6:
                rr = tplan["target_r"]
                reward_w = rr * risk_w
                target = w_entry + sgn * reward_w
                reward_pu = (float(d["option"]["delta"]) * reward_w * opt_k) if instrument == "option" else reward_w
                exit_est = entry_u + (reward_pu if exec_side == "long" else -reward_pu)
                cpu = costs.round_trip(segment, exec_side, entry_u * q0, max(exit_est, 0.05) * q0) / q0
                d["charges_per_unit"] = _r(cpu, 4)
            hold = tplan["hold"]
            d.update({"target": _r(target, 4), "rr": _r(rr, 2), "max_hold": hold})
            d["_shadow"].update({"target": target, "max_hold": hold, "rr": rr, "cost_r": cpu / rpu if rpu else None})
            if d["_shadow"].get("option"):
                d["_shadow"]["option"]["target"] = d["_shadow"]["option"]["entry"] + reward_pu
            notes.append(planner.summary(tplan))
        if rr < sd.min_rr * 0.999:
            pw = (tplan or {}).get("p_win")
            ev = planner.expected_r(pw, rr, cpu / rpu if rpu else 0) if pw is not None else None
            if ev is None or rr < self.cfg.risk.rr_floor * 0.999 or ev < self.cfg.risk.min_edge_r:
                return await self._reject(d, f"reward to risk 1:{rr:.2f} is under the strategy's 1:{sd.min_rr:g}"
                                          + (f" and a {pw:.0%} win chance gives only {ev:+.2f}R after charges" if ev is not None else ""), "levels")

        # The trade quality score (the single strategy): the AI validates, the score ranks. A mandatory condition that
        # fails rejects the trade whatever the score; 70-79 goes on the watchlist only.
        if sd.quality is not None:
            q = await self._quality(sd, f, tg, side, w_entry, stop, target, mv, now)
            d["quality"] = q
            if q["failed"]:
                more = len(q["failed"]) - 3
                return await self._reject(d, "; ".join(q["failed"][:3]) + (f" (and {more} more)" if more > 0 else ""), "quality")
            if q["score"] < q["min_score"]:
                wl = q["band"] == "watchlist"
                return await self._reject(d, f"quality {q['score']}/100 (needs {q['min_score']}): " + ("watchlist only, no trade" if wl else "rejected"),
                                          "watchlist" if wl else "quality")
            notes.append(atps.text(q))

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
        if an and len(self.cfg.strategies) > 1:  # one strategy: nothing to weigh against another
            factor *= af
            size_notes.append(an)
        p_win = await self.meta.win_chance(self._samples, cand)
        if p_win is not None:
            be = planner.break_even(rr, cand["cost_r"] or 0)  # where p·rr − (1 − p) − cost = 0, as the plan counts it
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
            need_spread=not getattr(self.view, "replay", self.replay),  # live quotes carry a book; a replay's bars have none
            win_prob=(tplan or {}).get("p_win") if (tplan or {}).get("p_win") is not None else (d.get("meta") or {}).get("p_win"),
            win_source=(tplan or {}).get("p_source") if (tplan or {}).get("p_win") is not None else ("the trade-outcome model" if d.get("meta") else None),
        )
        if instrument == "option" and side == "short":
            notes.append("a fall is traded by buying a put: no short selling")
        select = self.cfg.plan.select_best
        # Choosing the best signals afterwards: the free slots are handed out then, every other rule is checked now.
        rcfg = self.cfg.risk.model_copy(update={"max_open_positions": 10_000, "max_trades_per_day": 100_000}) if select else self.cfg.risk
        res = risk_check(rcfg, self.book(), rc, minute, now)
        d["checks"] = res["checks"]
        d["size_factor"] = round(factor, 3)
        if not res["ok"]:
            return await self._reject(d, res["reason"], "risk")
        if instrument == "option":
            # The order against the book it takes (the asks: options are bought), and what the premium pays before the
            # market moves (spread both ways, charges, time decay over the longest hold), in R.
            dep = opt_intel.depth_check(getattr(tq, "asks", None) or [], res["qty"], "buy")
            d.setdefault("option_check", {})["depth"] = dep
            d["option_economics"] = opt_intel.premium_economics(prem, tq.bid, tq.ask, cpu, rpu, opt.get("theta"), hold)
            if not dep["ok"]:
                return await self._reject(d, f"{label}: {dep['why']}", "data")
        if self.needs_validation(row):
            # Last, so the decision keeps every check and the signal's outcome is still followed (a shadow): what the
            # rules would have done, without a trade. Its outcome is recorded at the session's end (resolve_shadows).
            self.counts[f"shadow {row.id}"] += 1
            return await self._reject(d, f"shadow monitoring only, no paper trade: {row.name} version {row.version} is not an approved version of the "
                                         f"master strategy ({d['governance']['status'].replace('_', ' ')}). Every check ran; the would-be trade is "
                                         "recorded", "shadow")
        qty = res["qty"]
        brk = self.broker()

        atr = f.last("atr", {"period": 14})
        d.update({"atr": atr, "context": ctx, "regime_detail": self.regime, "rules": sd.rules_text(),
                  "explain": {"long": strategies.explain(sd.long_entry, f, -1, ctx) if side == "long" and sd.long_entry else None,
                              "short": strategies.explain(sd.short_entry, f, -1, ctx) if side == "short" and sd.short_entry else None},
                  "scanner": {k: (tg.get("row") or {}).get(k) for k in ("score", "parts", "rvol_day", "move_atr", "spread_bps", "change_pct", "bias")},
                  "broker": brk.name})
        plan = {"row": row, "sd": sd, "key": key, "tg": tg, "side": side, "d": d, "notes": notes, "size_notes": size_notes, "factor": factor,
                "sym": sym, "idem": idem, "instrument": instrument, "segment": segment, "trade_key": trade_key, "lot": lot, "label": label,
                "exec_side": exec_side, "margin_pu": margin_pu, "rpu": rpu, "w_entry": w_entry, "stop": stop, "target": target, "qty": qty,
                "margin": margin_pu * qty, "notional": entry_u * qty, "entry_u": entry_u, "rc": rc, "tq": tq, "close": float(f.close[-1]), "atr": atr,
                "risk_w": risk_w, "k": rr, "minutes": sd.minutes}
        if select:
            d["decide_ms"] = round((time.perf_counter() - d.pop("_t0", time.perf_counter())) * 1000, 1)
            plan["rank"] = self._rank(plan)
            return plan  # scan() ranks it against the other signals and the ones waiting in line
        return await self._execute(plan, now)

    async def _execute(self, plan: dict, now: float, recheck: bool = False) -> Optional[str]:
        """Places a checked signal's entry. recheck: the risk rules again on the book as it is now (other trades may have
        taken cash, a sector's room or a slot since the signal was checked)."""
        d, notes, sd, side = plan["d"], plan["notes"], plan["sd"], plan["side"]
        lot, trade_key, entry_u = plan["lot"], plan["trade_key"], plan["entry_u"]
        idem, tq, instrument = plan["idem"], plan["tq"], plan["instrument"]
        qty = plan["qty"]
        if recheck:
            q = self._quotes.get(trade_key)
            if q is None and instrument == "option" and now - (getattr(tq, "time", None) or 0) > 5:
                try:
                    q = (await self.view.quotes([trade_key])).get(trade_key)
                except Exception:  # noqa: BLE001 - the earlier quote is used; its age is checked by the risk rules
                    q = None
            q = q or tq
            rc = plan["rc"]
            # It may have waited for a slot: the market, an event or a news shock may have changed since it was checked.
            if now - plan.get("since", now) >= 30:
                why = None if d.get("stock_trend") else regimes.allows(self.regime.get("regime") or "uncertain", side, list(sd.regimes), sd.counter_trend)
                why = why or sd.tags_block(list(self.regime.get("tags") or []))
                if why:
                    await self._reject(d, f"the market changed while it waited: {why}", "regime")
                    return None
            rc.restriction = await self._restriction(plan["sym"], plan["tg"]["kind"], now, reads_news=bool(self._ctx_of(sd) & {"news_sentiment", "news_shock"}))
            if rc.restriction:
                d["restriction"] = rc.restriction
            # A quote with no trade time is stale (no price to trust), not as fresh as the one checked earlier.
            rc.quote_age_s = max(0.0, now - q.time) if getattr(q, "time", None) else None
            rc.spread_bps = getattr(q, "spread_bps", rc.spread_bps)
            res = risk_check(self.cfg.risk, self.book(), rc, ist_minute(now), now)
            d["checks"] = res["checks"]
            if not res["ok"]:
                await self._reject(d, res["reason"], "risk")
                return None
            qty = res["qty"]
            tq = q
        brk = self.broker()
        if brk.live:
            cap = min(self.cfg.execution.max_order_value, float((self.gov.s.live.get(self.agent_id) or {}).get("max_order_value") or 0))
            most = int(cap // max(entry_u, 1e-9) // lot * lot)
            if most < lot:
                await self._reject(d, f"one lot (₹{entry_u * lot:,.0f}) is over the real-order limit of ₹{cap:,.0f}", "risk")
                return None
            if qty > most:
                notes.append(f"real order capped at ₹{cap:,.0f}: {most} instead of {qty}")
                qty = most
        plan.update({"qty": qty, "margin": plan["margin_pu"] * qty, "notional": entry_u * qty})
        # The portfolio limits across all traders, on the books as they are now (the scan's check may be minutes old,
        # and other traders may have opened since). No await between this check and the reservation: in one event loop
        # no other trader can take the same room in between.
        if self.portfolio is not None:
            try:
                full = self.gov.block(self.agent_id, now) or self.gov.portfolio_room(self.portfolio(), extra=plan["notional"])
            except Exception as exc:  # noqa: BLE001 - fail closed: no new entry while the portfolio limits cannot be checked
                full = self._portfolio_failed(exc)
            if full:
                await self._reject(d, f"no new trades now: {full}", "risk")
                return None
        self.entering[idem] = plan["notional"]
        try:
            return await self._send_entry(plan, now, brk, tq)
        finally:
            self.entering.pop(idem, None)

    async def _send_entry(self, plan: dict, now: float, brk, tq) -> Optional[str]:
        """The entry order itself (a resting limit, or at the market), once every check has passed."""
        d, notes, sd, side, qty, lot = plan["d"], plan["notes"], plan["sd"], plan["side"], plan["qty"], plan["lot"]
        label, trade_key, exec_side, idem, row = plan["label"], plan["trade_key"], plan["exec_side"], plan["idem"], plan["row"]
        w_entry, instrument, atr = plan["w_entry"], plan["instrument"], plan["atr"]

        # A resting limit entry (equity and futures; options enter at the market: their premium is not the signal's price).
        if sd.entry.type == "limit" and instrument != "option":
            close = plan["close"]
            off = sd.entry.offset_atr * float(atr or 0)
            limit = round(close - off if side == "long" else close + off, 2)
            if (side == "long" and limit >= w_entry) or (side == "short" and limit <= w_entry):
                notes.append(f"the limit {limit:,.2f} is already reachable: entered at the market")
            else:
                return await self._place_limit(plan, limit, now)
        # A stop entry (the confirmation candle's high / low): waits for the crossing on the signal's own price.
        if sd.entry.type == "stop" and d.get("trigger") is not None:
            trig = float(d["trigger"])
            wq = self._quotes.get(plan["key"])
            wpx = None if wq is None else wq.ltp
            if wpx and (wpx >= trig if side == "long" else wpx <= trig):
                notes.append(f"the price {wpx:,.2f} has already crossed the confirmation candle's {'high' if side == 'long' else 'low'} ({trig:,.2f}): entered at the market")
            else:
                return await self._place_stop(plan, trig, now)
        req = OrderRequest(idem=idem, purpose="entry", symbol=label, instrument_key=trade_key, side="buy" if exec_side == "long" else "sell",
                           qty=qty, lot=lot, product="I", tag=f"sa-{row.id[:12]}")
        try:
            ores = await brk.place(req, tq)
            # Real orders: a market order still working after a few seconds is cancelled for the rest and read again,
            # so what filled becomes the position and nothing keeps working at Upstox unseen.
            ores = await brk.settle(ores)
        except BrokerError as exc:
            await self._record_order(req, OrderResult("failed", note=str(exc)), now=now, broker=brk.name)
            await self.gov.note_order_failure(self.agent_id, str(exc), now)
            return await self._reject(d, f"the order failed: {exc}", "execution")
        if ores.status == "open":  # real: the rest could not be cancelled and may still fill
            await self._record_order(req, ores, now=now, broker=brk.name)
            await self.gov.trip(f"unsettled order {self.agent_id[:8]}", f"{label}: the entry {ores.note}", 375, scope=self.agent_id)
            return await self._reject(d, f"the entry {ores.note}", "execution")
        if ores.status not in ("filled", "partial", "cancelled") or not ores.filled_qty or not ores.avg_price:
            await self._record_order(req, ores, now=now, broker=brk.name)
            return await self._reject(d, ores.note or f"the order was {ores.status}", "execution")
        fill = execution.Fill(ores.filled_qty, float(ores.avg_price), ores.levels, ores.note)
        return await self._open(plan, fill, now, req=req, ores=ores, brk=brk)

    # --- choosing the best signals for the free slots -------------------------------------------------------------------

    @staticmethod
    def _rank(plan: dict) -> dict:
        """A signal's expected result in R after charges: from its win chance (the record, the models or the trade-outcome
        model); without one, a plain estimate from its setup grade, used only to put signals in order."""
        d = plan["d"]
        tp = d.get("plan") or {}
        k = float(d.get("rr") or plan.get("k") or 0)
        cost_r = float(d.get("charges_per_unit") or 0) / plan["rpu"] if plan.get("rpu") else 0.0
        p, src = tp.get("p_win"), tp.get("p_source")
        if p is None and (d.get("meta") or {}).get("p_win") is not None:
            p, src = float(d["meta"]["p_win"]), "the trade-outcome model"
        if p is not None:
            ev = planner.expected_r(float(p), k, cost_r)
            value = ev
        else:
            ev = None
            p1 = min(max(0.5 + 0.025 * float(tp.get("score") or 0), 0.4), 0.6)
            value = planner.expected_r(planner.hit_prob(p1, k), k, cost_r)
            src = "its setup grade (no win chance known yet)"
        return {"value": round(value, 3), "ev": None if ev is None else round(ev, 3), "p": None if p is None else round(float(p), 3), "src": src,
                "grade": tp.get("grade"), "k": round(k, 2), "quality": (d.get("quality") or {}).get("score")}

    def _free_slots(self) -> int:
        r = self.cfg.risk
        return max(0, min(r.max_open_positions - len(self.positions) - len(self.pending),
                          r.max_trades_per_day - int(self.state.get("trades_today") or 0) - len(self.pending)))  # a waiting entry is a trade when it fills

    def _sig_key(self, c: dict) -> str:
        return f"{c['row'].id}:{c['sym']}:{c['side']}"

    async def _refresh(self, c: dict, now: float) -> Optional[str]:
        """A signal that waited: is it still worth entering at today's price? Its entry, risk and target move to the price
        now (the stop stays where the chart put it); None = yes, else why not."""
        wq = self._quotes.get(c["key"])
        if wq is None:
            return "no live price for it any more"
        side, sgn = c["side"], (1 if c["side"] == "long" else -1)
        px = (wq.ask if side == "long" else wq.bid) or wq.ltp
        trig = c["d"].get("trigger")
        if trig is not None:  # a stop entry still goes in only beyond its confirmation candle
            px = max(px, float(trig)) if side == "long" else min(px, float(trig))
        # Measured from where it first waited, not from the last refresh: small moves each scan must not add up to a chase.
        e0, r0 = c.get("entry0") or c["w_entry"], c.get("risk0") or c["risk_w"]
        moved = sgn * (px - e0) / r0 if r0 > 0 else 0.0
        if moved > 0.4:
            return f"the price ran {moved:.1f}R past its entry while it waited for a slot: not chased"
        if moved < -0.6:
            return f"the price moved {abs(moved):.1f}R toward its stop while it waited for a slot"
        if c["instrument"] == "option" or abs(px - c["w_entry"]) < 1e-9:
            return None
        risk_w = sgn * (px - c["stop"])
        if risk_w <= 0:
            return "the price is beyond its stop now"
        d, rc = c["d"], c["rc"]
        if c["sd"].target.type != "indicator":
            target = px + sgn * c["k"] * risk_w
        else:
            target = c["target"]
            if sgn * (target - px) <= 0:
                return "the price is past its target now"
        ratio = px / c["w_entry"]
        c.update({"w_entry": px, "entry_u": px, "rpu": risk_w, "risk_w": risk_w, "target": target, "margin_pu": c["margin_pu"] * ratio})
        reward = sgn * (target - px)
        rc.entry, rc.stop, rc.target = px, c["stop"], target
        rc.risk_per_unit, rc.reward_per_unit, rc.notional_per_unit, rc.margin_per_unit = risk_w, reward, px, c["margin_pu"]
        d.update({"entry_est": _r(px, 4), "target": _r(target, 4), "rr": _r(reward / risk_w, 2)})
        return None

    async def _drop_waiting(self, reason: str) -> None:
        for c in self._waiting.values():
            await self._reject(c["d"], reason, "selection")
        self._waiting = {}

    async def _select(self, pool: List[dict], now: float, first_pass: bool = False) -> List[dict]:
        """The free slots go to the best signals by expected result, not to the first to come. A good signal without a
        slot waits in line a few minutes (and is taken if a slot frees while it is still worth it); with patience on and
        only a slot or two left, a so-so signal waits one scan to see whether something better comes.

        first_pass (live, the index signals before the stocks are read): only these signals, the waiting line left as it
        is; the ones without a slot (or held back by patience) are returned for the final choice, untouched."""
        cfg = self.cfg.plan
        carry: List[dict] = []
        fresh = {self._sig_key(c) for c in pool}
        cands: List[dict] = []
        for c in pool:
            prev = self._waiting.get(self._sig_key(c))
            # The same signal again on a newer bar replaces the waiting one but keeps its place in line: how many scans it
            # has waited (so patience holds it back once, not at every bar) and since when.
            c.setdefault("seen", prev["seen"] if prev else 0)
            c.setdefault("since", prev["since"] if prev else now)
            c["expires"] = now + min(cfg.wait_minutes, 2 * c["minutes"]) * 60
            cands.append(c)
        for key, w in ([] if first_pass else list(self._waiting.items())):
            if key in fresh:
                continue  # the same signal again on a newer bar: the fresh one replaces it
            if now >= w["expires"]:
                await self._reject(w["d"], f"no slot opened for it within {round((now - w['since']) / 60)} min", "selection")
                continue
            why = await self._refresh(w, now)
            if why:
                await self._reject(w["d"], why, "selection")
                continue
            w["rank"] = self._rank(w)
            cands.append(w)
        # The single strategy ranks by its quality score (90 and up first), then by the expected result.
        cands.sort(key=lambda c: (-(c["rank"].get("quality") or 0), -c["rank"]["value"], c["since"]))
        held = {p.underlying for p in self.positions.values()} | {x["sym"] for x in self.pending.values()}
        free = self._free_slots()
        waiting: Dict[str, dict] = {}
        n = len(cands)
        for i, c in enumerate(cands):
            rk, d = c["rank"], c["d"]
            d["selection"] = {"rank": i + 1, "of": n, **rk}
            if c["sym"] in held:
                await self._reject(d, f"a better signal on {c['sym']} was taken (ranked {i + 1} of {n})", "selection")
                continue
            # A win chance from the price models alone puts signals in order but rules none out: a neutral 0.5 says nothing
            # about this strategy's edge (the record and the trade-outcome model do).
            if rk["ev"] is not None and rk["ev"] < 0 and rk["src"] != "the models":
                await self._reject(d, f"expected {rk['ev']:+.2f}R after charges ({rk['src']}): not worth a slot", "selection")
                continue
            if first_pass and (free <= 0 or (cfg.patience and not (rk["value"] >= planner.STRONG_EV or rk.get("grade") == "A")
                                             and c["seen"] == 0 and free <= planner.PATIENT_SLOTS)):
                d.pop("selection", None)
                carry.append(c)  # judged again with the stocks' signals in the final choice
                continue
            if free <= 0:
                c["why_waiting"] = f"no free slot: ranked {i + 1} of {n} ({rk['value']:+.2f}R expected)"
                c["seen"] += 1
                c.setdefault("entry0", c.get("w_entry"))
                c.setdefault("risk0", c.get("risk_w"))
                waiting[self._sig_key(c)] = c
                continue
            strong = rk["value"] >= planner.STRONG_EV or rk.get("grade") == "A"
            if cfg.patience and not strong and c["seen"] == 0 and free <= planner.PATIENT_SLOTS:
                c["why_waiting"] = f"so-so ({rk['value']:+.2f}R expected): waiting a scan for something better"
                c["seen"] += 1
                c.setdefault("entry0", c.get("w_entry"))
                c.setdefault("risk0", c.get("risk_w"))
                waiting[self._sig_key(c)] = c
                continue
            c["notes"].append(f"chosen: ranked {i + 1} of {n} signals by " + (f"quality score ({rk['quality']}/100) and " if rk.get("quality") is not None else "")
                              + f"expected result ({rk['value']:+.2f}R, {rk['src']})"
                              + (f" after waiting {round((now - c['since']) / 60)} min" if now - c["since"] >= 60 else ""))
            done = await self._execute(c, now, recheck=True)
            if done:
                free -= 1
                held.add(c["sym"])
        if first_pass:
            return carry
        self._waiting = waiting
        return []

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
        plan.update({"order_id": oid, "limit": limit, "expires": expires, "req": req, "broker_order_id": ores.broker_order_id, "placed": now,
                     "broker": brk.name})
        self.pending[oid] = plan
        d.update({"result": "order", "order_id": oid, "limit": limit, "latency_ms": round((time.perf_counter() - d.pop("_t0", time.perf_counter())) * 1000, 1)})
        d["scorecard"] = self._scorecard(d, "order")
        self._note(d)
        await self.event("order", f"Limit {'buy' if req.side == 'buy' else 'sell'} {plan['qty']} {plan['label']} at ₹{limit:,.2f} ({plan['row'].name}); "
                         f"cancelled if not filled within {sd.entry.expire_bars} bar(s)", plan["sym"], {"order_id": oid})
        self._save(force=True)
        return oid

    async def _place_stop(self, plan: dict, trigger: float, now: float) -> Optional[str]:
        """A stop entry: waits until the price crosses the confirmation candle's high (a buy) or breaks its low (a sell
        short), watched at every monitor tick on the signal's own price (an index's futures); then the entry goes at
        the market (_fire_stop). Nothing is sent to the broker while it waits. Cancelled when its bars run out or
        trading stops, as a resting limit is."""
        sd, d = plan["sd"], plan["d"]
        brk = self.broker()
        req = OrderRequest(idem=plan["idem"], purpose="entry", symbol=plan["label"], instrument_key=plan["trade_key"],
                           side="buy" if plan["exec_side"] == "long" else "sell", qty=plan["qty"], order_type="stop", trigger_price=trigger,
                           lot=plan["lot"], product="I", tag=f"sa-{plan['row'].id[:12]}")
        expires = now + sd.entry.expire_bars * sd.minutes * 60
        word = "above" if plan["side"] == "long" else "below"
        oid = await self._record_order(req, OrderResult("open", note=f"waiting for {plan['sym']} {word} {trigger:,.2f}"), now=now, broker=brk.name, expires=expires,
                                       data={"strategy": plan["row"].name, "watch": plan["key"], "trigger": trigger})
        if oid is None:
            d.update({"result": "duplicate", "reason": "this signal's order was already sent"})
            self._note(d)
            return None
        plan.update({"order_id": oid, "trigger": trigger, "limit": trigger, "expires": expires, "req": req, "broker_order_id": None, "placed": now,
                     "broker": brk.name})
        self.pending[oid] = plan
        d.update({"result": "order", "order_id": oid, "trigger": trigger, "latency_ms": round((time.perf_counter() - d.pop("_t0", time.perf_counter())) * 1000, 1)})
        d["scorecard"] = self._scorecard(d, "order")
        self._note(d)
        await self.event("order", f"Stop entry: {'buy' if plan['side'] == 'long' else 'sell'} {plan['qty']} {plan['label']} once {plan['sym']} "
                         f"{'crosses above' if plan['side'] == 'long' else 'breaks below'} ₹{trigger:,.2f} ({plan['row'].name}); "
                         f"cancelled if not reached within {sd.entry.expire_bars} bar(s)", plan["sym"], {"order_id": oid})
        self._save(force=True)
        return oid

    def _crossed(self, plan: dict, quotes: dict, ranges: dict) -> Optional[Tuple[float, str]]:
        """Whether a stop entry's price was crossed: (the price it was reached at, how). A replay reads the whole minute,
        as the backtest reads a bar: reached at the trigger, or at the open when the minute opened beyond it."""
        trig, up, key = float(plan["trigger"]), plan["side"] == "long", plan["key"]
        if self.replay and hasattr(self.view, "last_bar"):
            b = self.view.last_bar(key)
            if b is None or b[0] < plan["placed"]:
                return None
            if up and b[2] >= trig:
                return max(trig, float(b[1])), "reached in the minute"
            if not up and b[3] <= trig:
                return min(trig, float(b[1])), "reached in the minute"
            return None
        q = quotes.get(key)
        if q is not None and q.ltp and (q.ltp >= trig if up else q.ltp <= trig):
            return float(q.ltp), "crossed"
        rg = ranges.get(key)
        if rg is not None and (rg[0] >= trig if up else rg[1] <= trig):  # traded through it between two looks (the feed)
            return trig, "crossed between two looks"
        return None

    async def _fire_stop(self, oid: str, plan: dict, hit: Tuple[float, str], now: float) -> Optional[str]:
        """A crossed stop entry goes in at the market: a replay at the price it was reached at (with slippage, as the
        backtest); live on paper against the order book, or at Upstox for a real trader (with settle())."""
        brk = self.broker_of(plan.get("broker"))
        d = plan["d"]
        d["_t0"] = time.perf_counter()
        d["notes"].append(f"{plan['sym']} {'crossed' if plan['side'] == 'long' else 'broke'} {plan['trigger']:,.2f} after {int((now - plan['placed']) // 60)} min ({hit[1]})")
        if self.replay:
            e = 1 if plan["exec_side"] == "long" else -1
            px = round(hit[0] * (1 + e * self._slip_bps() / 10000), 4)
            # Reached inside the minute that just ended: filled in it, so its hold counts from that minute (as the backtest
            # counts a bar's fill from the bar's start; it was one minute longer here).
            at = now - 60 if hit[1] == "reached in the minute" else now
            return await self._open(plan, execution.Fill(plan["qty"], px, 0, f"stop entry {hit[1]}"), now, brk=brk, filled_at=at)
        req = dataclasses.replace(plan["req"], order_type="market", trigger_price=None)
        try:
            tq = (await self.view.quotes([plan["trade_key"]])).get(plan["trade_key"])
        except Exception:  # noqa: BLE001 - a real order goes without it; a paper one cannot fill
            tq = None
        stale = self._stale_entry_quote(tq, now) if tq is not None else None
        if tq is None and not brk.live:
            ores = OrderResult("rejected", note="no live quote when the price was crossed")
        elif stale:  # the same freshness the entry check asks for (risk: stale_quote_seconds), now at the fill
            ores = OrderResult("rejected", note=f"no fresh quote when the price was crossed ({plan['label']}: {stale})")
        else:
            try:
                ores = await brk.settle(await brk.place(req, tq))
            except BrokerError as exc:
                ores = OrderResult("failed", note=str(exc))
                await self.gov.note_order_failure(self.agent_id, str(exc), now)
        if ores.status == "open":  # real: the rest could not be cancelled and may still fill
            await self.gov.trip(f"unsettled order {self.agent_id[:8]}", f"{plan['label']}: the entry {ores.note}", 375, scope=self.agent_id)
        if ores.status == "open" or not ores.filled_qty or not ores.avg_price:
            await self._update_order(oid, status="failed" if ores.status == "failed" else ("open" if ores.status == "open" else "rejected"),
                                     broker_order_id=ores.broker_order_id, reason=ores.note or f"the order was {ores.status}")
            return await self._reject(d, f"the stop entry was crossed but the order {ores.note or ores.status}", "execution")
        if ores.broker_order_id:
            await self._update_order(oid, broker_order_id=ores.broker_order_id)
        return await self._open(plan, execution.Fill(ores.filled_qty, float(ores.avg_price), ores.levels, ores.note or f"stop entry {hit[1]}"), now, brk=brk)

    async def _open(self, plan: dict, fill: execution.Fill, now: float, req: Optional[OrderRequest] = None, ores: Optional[OrderResult] = None,
                    brk=None, filled_at: Optional[float] = None) -> Optional[str]:
        """A filled entry becomes a position: its record, its order, its protective stop (real orders), the log.
        brk: the broker that filled it; the position keeps its name (track['broker']) and every later order of the
        position (exit, part exit, stop) goes there, whatever the trader's setting or the gates say then."""
        row, sd, d, tg = plan["row"], plan["sd"], plan["d"], plan["tg"]
        side, stop, target, sym = plan["side"], plan["stop"], plan["target"], plan["sym"]
        instrument, segment, lot, label, exec_side = plan["instrument"], plan["segment"], plan["lot"], plan["label"], plan["exec_side"]
        sgn = 1 if side == "long" else -1
        brk = brk or self.broker_of(plan.get("broker"))
        if instrument == "option":
            fill_risk = plan["rpu"]
            w_fill = plan["w_entry"]
        else:
            w_fill = fill.price
            fill_risk = sgn * (fill.price - stop)
            if fill_risk <= 0:
                if brk.live and (req or plan.get("req")) is not None:  # a market or a resting limit entry: the shares bought are sold again
                    await self._flatten_live(req or plan["req"], fill.qty, f"filled at {fill.price:,.2f}, beyond the stop {stop:,.2f}", brk)
                if plan.get("order_id"):  # a resting limit reached past the stop (a gap): its record is closed, no position taken
                    await self._update_order(plan["order_id"], status="cancelled", reason=f"reached at {fill.price:,.2f}, beyond the stop {stop:,.2f}: no position taken")
                return await self._reject(d, f"filled at {fill.price:,.2f}, beyond the stop {stop:,.2f}", "execution")
            tp = d.get("plan") or {}
            k_r = tp.get("target_r") or (sd.target.value if sd.target.type == "rr" and plan.get("trigger") is not None else None)
            if k_r and sd.target.type != "indicator" and abs(fill.price - plan["w_entry"]) > 1e-9:
                # The plan's reward to risk is kept on the real fill: 1:2 means twice the risk actually taken.
                target = fill.price + sgn * float(k_r) * fill_risk
                d["target"] = _r(target, 4)
        entry_charges = costs.charges(segment, "buy" if exec_side == "long" else "sell", fill.value)["total"]
        d.pop("_shadow", None)
        took = round((time.perf_counter() - d.pop("_t0", time.perf_counter())) * 1000, 1)
        d["latency_ms"] = d.pop("decide_ms", None) or took
        d["fill"] = {"price": fill.price, "qty": fill.qty, "levels": fill.levels, "note": fill.note}
        tr = db.TradingTrade(
            agent_id=self.agent_id, mode=self.mode, idem_key=plan["idem"], status="open", strategy_id=row.id, strategy_name=row.name, timeframe=sd.timeframe,
            symbol=label, underlying=sym, sector=tg["sector"], instrument=instrument, trade_key=plan["trade_key"], watch_key=plan["key"], side=side,
            qty=fill.qty, lot=lot, entry_price=fill.price, watch_entry=w_fill, stop=stop, target=target, cur_stop=stop, margin=plan["margin_pu"] * fill.qty,
            risk_rupees=fill_risk * fill.qty, entry_charges=entry_charges, entry_time=datetime.fromtimestamp(filled_at or now, timezone.utc),
            track={"best": w_fill, "mfe_r": 0.0, "mae_r": 0.0, "path": [], "trade_price": fill.price, "watch_price": w_fill, "qty0": fill.qty, "partials": [],
                   "seen": now, "broker": brk.name,
                   "plan": {"target_r": round(abs(target - w_fill) / fill_risk, 3) if fill_risk > 0 else d.get("rr"), "hold": d.get("max_hold"), "hold0": d.get("max_hold"),
                            "ext": 0, "hold_ext": 0, "cut": False, "grade": (d.get("plan") or {}).get("grade")}, "manage": []},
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
        tp = d.get("plan")
        await self.event("entry", f"{what} {fill.qty} {label} at ₹{fill.price:,.2f} ({row.name}, {side}): stop {stop:,.2f}, target {target:,.2f}"
                         + (" on the futures" if instrument == "option" else "")
                         + (f" (1:{tp['target_r']:g}, up to {tp['hold']} min, grade {tp['grade']})" if tp else "") + (f"; size × {factor:.2f}" if factor < 1 else "")
                         + (" [REAL ORDER]" if brk.live else ""), sym, {"trade_id": tr.id, "notes": plan["notes"], "size_notes": plan["size_notes"]})
        self._save(force=True)
        return tr.id

    # --- open positions ----------------------------------------------------------------------------------------------

    async def _persist(self, p: Pos, **fields) -> bool:
        """Saves an open position's changed fields and its track, only while its record is still open: one conditional
        update (WHERE id AND status='open', as _write_closed), so a save never writes over a record another process
        closed meanwhile (its close id, exit, figures, quantity, stop, track): no read before it that a close could slip
        past. False when the record is no longer open (or is gone): nothing is written, the log says so once a position,
        it is counted, and nothing raises (monitoring goes on; the reconcile lets the position go, closing() books an
        exit decided here). A database failure still raises, as before (the callers keep the position and retry)."""
        async with db.sessions()() as s:
            res = await s.execute(update(db.TradingTrade).where(db.TradingTrade.id == p.id, db.TradingTrade.status == "open")
                                  .values(**fields, track=store.clean(p.track)))
        if res.rowcount == 1:
            return True
        self.counts["save skipped (record not open)"] += 1
        if p.id not in self._stale_saves:
            self._stale_saves.add(p.id)
            logger.warning("trader %s: %s (%s) not saved: its record is no longer open (closed meanwhile, by another process or an exit whose "
                           "answer was lost); the closed record is left as it is", self.agent_id[:8], p.id, p.symbol)
        return False

    async def monitor(self, now: float, close_ts: float, force: Optional[str] = None) -> None:
        self._monitored_at = time.monotonic()
        if self.pending:
            try:
                await self._work_pending(now, force)
            except Exception as exc:  # noqa: BLE001 - the resting entries must never stop the open positions' exits below
                logger.exception("working the resting entries failed")
                self.last_error = f"resting entries: {type(exc).__name__}: {exc}"[:300]
        if not self.positions:
            return
        if not self.replay and time.time() - self._last_reconcile > 60:
            self._last_reconcile = time.time()
            await self._safe(self.reconcile())
        keys = sorted({p.watch_key for p in self.positions.values()} | {p.trade_key for p in self.positions.values()})
        try:
            quotes = await self.view.quotes(keys)
            if quotes and not self.replay:
                self.data_ok_at, self.data_error = time.time(), None
        except Exception as exc:  # noqa: BLE001 - retried at the next tick; stale prices are flagged below
            quotes = {}
            self.last_error = f"position quotes: {exc}"
            if not self.replay:
                self.data_error = str(exc)[:200]
        try:
            ranges = self.view.ranges(keys)
        except Exception as exc:  # noqa: BLE001 - each look then sees the last price only
            ranges = {}
            self.last_error = f"position ranges: {exc}"[:300]
        minute = ist_minute(now)
        square = min(self._hours("square_off"), ist_minute(close_ts) - 10)  # never raises: a bad setting falls back to the default
        for p in list(self.positions.values()):
            if p.id not in self.positions:
                continue  # closed meanwhile (an earlier position's reconcile or a hand-made exit)
            try:
                if p.track.get("closing"):
                    # Its exit was decided (a real one filled at the broker) but its record could not be saved: saved now,
                    # with the same figures; nothing is sent again.
                    await self.close(p, str(p.track["closing"].get("reason") or "exit"), now, quotes)
                    continue
                await self._watch_position(p, quotes, ranges, minute, square, now, force)
            except Exception as exc:  # noqa: BLE001 - one position's failure must never stop the others' exits
                await self._position_failed(p, exc, now, quotes, minute, square, force)
        if self.positions and time.time() - self._last_persist > 30:
            self._last_persist = time.time()
            for p in list(self.positions.values()):
                try:
                    await self._persist(p)
                except Exception as exc:  # noqa: BLE001 - the track is saved again at the next one
                    self.last_error = f"saving {p.symbol}'s track: {type(exc).__name__}: {exc}"[:300]

    async def _watch_position(self, p: Pos, quotes: dict, ranges: dict, minute: int, square: int, now: float, force: Optional[str]) -> None:
        """One open position at one look (monitor): its price, the scale-out, the stop, target, time and square-off."""
        wq, tq = quotes.get(p.watch_key), quotes.get(p.trade_key)
        if wq is None:
            age = now - (p.track.get("seen") or p.entry_ts)
            if age > self.cfg.risk.stale_quote_seconds * 4 and not p.track.get("stale_warned"):
                p.track["stale_warned"] = True
                await self.event("risk", f"{p.symbol}: no price for {int(age)} s; the position is held until one comes, and what happens "
                                 "meanwhile is checked in Upstox's 1-minute bars when they can be read", p.underlying)
            if force or self.killed or minute >= square:
                await self.close(p, force or ("kill switch" if self.killed else "square-off 15:20"), now, quotes)
            return
        seen = p.track.get("seen") or p.entry_ts
        if not self.replay and now - seen >= gaps.GAP_SECONDS:
            # Prices are back after a gap: did the stop, the target, the time or the square-off come meanwhile?
            span = gaps.note_gap(p.track, seen, now)
            p.track.pop("stale_warned", None)
            hit = await self._blind_exit(p, seen, now)
            if hit is not None:
                p.track["seen"] = now
                await self.close(p, hit["reason"], hit["at"], quotes, fill=hit["price"], gap_note=hit["note"])
                return
            await self.event("risk", f"{p.symbol}: its price is back after {span['minutes']:g} minutes without it; the 1-minute bars of that time "
                             "show no exit (or could not be read yet)", p.underlying)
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
        elif now - p.entry_ts >= self._hold_of(p) * 60:
            reason = "time"
        if reason in ("target", "time") and self.cfg.plan.manage and p.track.get("bar_view"):
            # At the target or the end of the planned time: a trade that is still working may run further.
            st = self._plan_state(p, now)
            ext = (planner.extend_at_target if reason == "target" else planner.extend_at_time)(st, self.cfg.plan)
            if ext and await self._apply_plan(p, ext, now):
                return
        if reason:
            await self.close(p, reason, now, quotes, level)

    async def _position_failed(self, p: Pos, exc: Exception, now: float, quotes: dict, minute: int, square: int, force: Optional[str]) -> None:
        """A position's look raised: logged and recorded (once per distinct failure), the other positions go on, and this
        one is looked at again next time. An exit that is due whatever its price says (the session's end, the kill switch,
        the square-off) is still tried at once, on its own, with the last prices read."""
        msg = f"{type(exc).__name__}: {exc}"[:300]
        logger.error("trader %s: checking position %s (%s) failed: %s", self.agent_id[:8], p.id, p.symbol, msg, exc_info=exc)
        self.last_error = f"position {p.symbol}: {msg}"[:300]
        self.counts["position check failed"] += 1
        if p.track.get("monitor_error") != msg:
            p.track["monitor_error"] = msg
            await self.event("error", f"{p.symbol}: checking this position failed ({msg}); the other positions were checked, and this one is "
                             "checked again at the next look", p.underlying, {"trade_id": p.id})
        due = force or ("kill switch" if self.killed else None) or ("square-off 15:20" if minute >= square else None)
        if due and p.id in self.positions and not p.track.get("closing"):
            try:
                await self.close(p, due, now, quotes)
            except Exception:  # noqa: BLE001 - tried again at the next look
                logger.exception("closing position %s after a failed check failed too", p.id)

    @staticmethod
    def _hold_of(p: Pos) -> float:
        """The planned holding time now, minutes (the plan may have extended or cut it)."""
        return float((p.track.get("plan") or {}).get("hold") or p.decision.get("max_hold") or (p.sd.max_hold_minutes if p.sd else 60))

    def _touched(self, p: Pos, level: Optional[float], wq) -> bool:
        """Live paper: the level (stop, target, scale-out) was reached between two looks (the feed's highest / lowest
        trade) and the price is back on the entry's side of it. A resting stop or target order would have filled
        there, so the fill is at the level, not at the price now (as in a replay)."""
        if self.replay or level is None or wq is None or p.instrument == "option":
            return False
        return (wq.ltp - level) * (p.watch_entry - level) > 0

    def _exit_math(self, p: Pos, price: float) -> Tuple[float, float, float, float]:
        """(gross, charges, net, R) of closing what is left of p at `price` (its early partial exits included)."""
        e = 1 if p.exec_side == "long" else -1
        parts = p.track.get("partials") or []
        qty0 = int(p.track.get("qty0") or p.qty)
        gross = e * (price - p.entry_price) * p.qty + sum(x.get("gross", 0.0) for x in parts)
        fees = costs.round_trip_orders(p.segment, p.exec_side, p.entry_price * qty0, [x.get("value", 0.0) for x in parts] + [price * p.qty])
        net = gross - fees
        return gross, fees, net, (net / p.risk_rupees if p.risk_rupees else 0.0)

    def _square_at(self, day: date) -> Tuple[float, float]:
        """(the square-off minute, the session's end) of a day, epoch seconds."""
        base = datetime(day.year, day.month, day.day, tzinfo=IST).timestamp()
        sess = self._session.get(day)
        close_min = ist_minute(sess[1]) if sess else 15 * 60 + 30
        return base + min(self._hours("square_off"), close_min - 10) * 60, base + close_min * 60

    async def _blind_exit(self, p: Pos, since: float, until: float, due: Optional[str] = None) -> Optional[dict]:
        """What happened to an open position while the trader could not see its price (gaps.py), from Upstox's 1-minute
        bars between `since` (its last price) and `until`: {reason, price (of what is held, before slippage), at, note}.
        due: the exit asked for at `until` (the square-off, the kill switch), booked at that minute's price when the bars
        show no exit before it. None when the bars cannot be read or do not reach `until` yet."""
        try:
            wbars = await self.view.bars(p.watch_key, p.underlying)
            tbars = wbars if p.trade_key == p.watch_key else await self.view.bars(p.trade_key, p.symbol)
        except Exception as exc:  # noqa: BLE001 - tried again later (the price stays pending)
            self.last_error = f"1-minute bars of {p.symbol}: {exc}"[:300]
            return None
        square_at, session_end = self._square_at(ist_date(p.entry_ts))
        if not gaps.covers(wbars, until, session_end) or not gaps.covers(tbars, until, session_end):
            return None
        hit = gaps.walk(p.side, p.cur_stop, p.target, wbars, since, until, time_at=p.entry_ts + self._hold_of(p) * 60, square_at=square_at)
        if hit is not None:
            kind, px, t, at_level = hit
            at = min(max(t + (30 if at_level else 0), since), until)
            reason = {"stop": ("trailing stop" if abs(p.cur_stop - p.stop) > 1e-9 else "stop") + ("" if at_level else " (gap)"),
                      "target": "target" + ("" if at_level else " (gap)"), "time": "time",
                      "square-off": due if due and due.startswith("square-off") else "square-off 15:20"}[kind]
            if p.instrument == "option" or p.trade_key != p.watch_key:
                px = gaps.price_at(tbars, at)
        elif due is not None:
            at = min(until, square_at) if until > square_at else until
            px, reason = gaps.price_at(tbars, at), due
        else:
            return None
        if px is None:
            return None
        mins = round((until - since) / 60, 1)
        when = datetime.fromtimestamp(at, IST).strftime("%H:%M")
        return {"reason": reason, "price": float(px), "at": at,
                "note": f"no price for {mins:g} min (a data gap): this exit at {when} was found in Upstox's 1-minute bars"}

    async def _learn_from(self, sample: dict) -> None:
        """A closed trade's sample into the learning (the stored samples and this trader's learner, record book, allocation)."""
        if not self.learn:
            return
        await store.add_samples([sample], "replay" if self.replay else "live", sample.get("strategy"), self.agent_id)
        self._samples.append({**sample, "source": "replay" if self.replay else "live"})
        self.learner = learning.Learner(self._samples)
        self.record = planner.RecordBook(self._samples)
        self._alloc = allocation.compute(self._samples)

    async def reprice(self) -> int:
        """Live: trades closed with no price (price pending, gaps.py) priced from Upstox's 1-minute bars once they can be
        read: the exit, the result, the equity, the learning sample and the day's report are put right. Returns how many."""
        if self.replay or not self._unpriced:
            return 0
        done = 0
        for tid in sorted(self._unpriced):
            async with db.sessions()() as s:
                row = await s.get(db.TradingTrade, tid)
            pend = (row.track or {}).get("price_pending") if row is not None else None
            if row is None or row.status != "closed" or not pend:
                self._unpriced.discard(tid)
                continue
            defs = await self._defs_of([row.strategy_id])
            p = pos_from_row(row, defs.get(row.strategy_id))
            hit = await self._blind_exit(p, float(pend["since"]), float(pend["until"]), due=pend.get("reason"))
            if hit is None:
                continue
            e = 1 if p.exec_side == "long" else -1
            price = hit["price"] * (1 - e * self.cfg.risk.slippage_bps / 10000)
            gross, fees, net, r = self._exit_math(p, price)
            old_net, old_price = float(row.net or 0.0), float(row.exit_price or 0.0)
            track = dict(row.track or {})
            track.pop("price_pending", None)
            sample = track.pop("sample", None)
            track["repriced"] = {"provisional": old_price, "price": round(price, 4), "at": time.time(), "reason": hit["reason"]}
            rv = dict(row.review or {})
            rv["notes"] = [n for n in (rv.get("notes") or []) if "price pending" not in n] + [hit["note"] + f" (booked at first at ₹{old_price:,.2f}, the last price seen)"]
            async with db.sessions()() as s:
                res = await s.execute(update(db.TradingTrade).where(*self._as_read(row)).values(
                    exit_price=round(price, 4), exit_time=datetime.fromtimestamp(hit["at"], timezone.utc), exit_reason=hit["reason"],
                    gross=round(gross, 2), charges=round(fees, 2), net=round(net, 2), r=round(r, 4), track=store.clean(track), review=store.clean(rv)))
            if res.rowcount != 1:
                # The record changed after it was read (priced by another process of this trader, or another write landed):
                # nothing is written or counted here. It is read again at the next pass, and dropped then if no longer pending.
                self.counts["reprice skipped (record changed)"] += 1
                continue
            self._unpriced.discard(tid)
            self.realized += net - old_net
            if sample:
                w_exit = hit["price"] if p.instrument != "option" else None
                sample.update({"r": round(r, 4), "net": round(net, 2), "charges": round(fees, 2), "exit_reason": hit["reason"],
                               "cost_r": round(fees / p.risk_rupees, 4) if p.risk_rupees else None,
                               "minutes": int((hit["at"] - p.entry_ts) // 60), "label_target_first": self._target_first(p, hit["reason"])})
                if w_exit is not None:
                    sample["moved"] = 0 if abs(w_exit - p.watch_entry) < 1e-9 else (1 if w_exit > p.watch_entry else -1)
                await self._learn_from(sample)
            await self._patch_day(ist_date(p.entry_ts), net - old_net)
            done += 1
            await self.event("system", f"{p.symbol}: priced from Upstox's 1-minute bars after the data gap: exit ₹{price:,.2f} ({hit['reason']}) instead of "
                             f"₹{old_price:,.2f} booked for now; net {'+' if net >= 0 else '−'}₹{abs(net):,.0f} ({r:+.2f}R)", p.underlying, {"trade_id": tid})
        if done:
            self._save(force=True)
        return done

    @staticmethod
    def _as_read(row: db.TradingTrade) -> tuple:
        """The conditions of a closed trade's record exactly as it was read: still closed, the same exit price and
        result, and no write since (updated_at changes with every write, to the millisecond). An update with them is a
        compare-and-swap: it writes only when nothing else wrote the record in between."""
        T = db.TradingTrade
        return (T.id == row.id, T.status == "closed", T.exit_price == row.exit_price, T.net == row.net, T.updated_at == row.updated_at)

    async def _amend_closed(self, row: Optional[db.TradingTrade], change) -> bool:
        """Adds to a closed trade's record (an after-exit measure, a note) without ever writing over a newer write:
        change(record as read) gives the fields to write, written only while the record is as read (_as_read); when
        another write came first the record is read again and the change made again on it (three tries). False when
        the record is gone, not closed, or kept changing: nothing written."""
        for _ in range(3):
            if row is None or row.status != "closed":
                return False
            async with db.sessions()() as s:
                res = await s.execute(update(db.TradingTrade).where(*self._as_read(row)).values(**change(row)))
                if res.rowcount == 1:
                    return True
                row = await s.get(db.TradingTrade, row.id)
        self.counts["closed trade note skipped (record kept changing)"] += 1
        return False

    async def _patch_day(self, day: date, delta: float) -> None:
        """A day's report written before a trade of it was priced again: its trade figures counted again."""
        start = datetime(day.year, day.month, day.day, tzinfo=IST).astimezone(timezone.utc)
        async with db.sessions()() as s:
            row = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == self.agent_id, db.TradingDay.mode == self.mode, db.TradingDay.day == day))).scalar_one_or_none()
            if row is None or not row.report:
                return
            trades = (await s.execute(select(db.TradingTrade).where(
                db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.entry_time >= start,
                db.TradingTrade.entry_time < start + timedelta(days=1)))).scalars().all()
            rep = dict(row.report)
            rep.update(trade_figures(trades))
            if row.end_equity is not None:
                row.end_equity = round(float(row.end_equity) + delta, 2)
                eq = dict(rep.get("equity") or {})
                eq["end"] = _r(row.end_equity)
                if eq.get("start"):
                    eq["change_pct"] = _r((row.end_equity / eq["start"] - 1) * 100, 3)
                rep["equity"] = eq
            row.report = store.clean(rep)
            await s.commit()

    async def close(self, p: Pos, reason: str, now: float, quotes: Optional[dict] = None, level: Optional[float] = None,
                    fill: Optional[float] = None, gap_note: Optional[str] = None, urgent: bool = False,
                    done_at: Optional[Tuple[float, str]] = None, no_order: bool = False) -> bool:
        """Closes a position: the fill, the result after charges, the review, the learning. fill: the price of what is
        held (before slippage) found in the 1-minute bars after a data gap (gaps.py), booked at `now` = that minute.
        A real position (opened at Upstox) is closed there, whatever the gates say now (a kill switch too): booked only
        once Upstox has filled the exit. done_at: already out at the broker at this price (its stop filled there, or
        closed in Upstox by hand); no_order: already out at the broker at a price not known here (Upstox's own
        square-off of an earlier day), priced as a paper exit would be. urgent: a hand-made exit or the kill switch, not
        held back by the wait after a failed try. True when the position is closed.
        Idempotent: the closed trade is written before the position leaves the book, and an exit already decided whose
        record could not be written (track['closing']) is only written again, with the same figures (_book_close)."""
        if p.id not in self.positions:
            return False
        if p.track.get("closing"):
            # Its exit was already decided (a real one filled at the broker): no second order and no second price; only its
            # record is written now, and it is counted once.
            return await self._book_close(p)
        quotes = quotes or {}
        tq = quotes.get(p.trade_key)
        wq = quotes.get(p.watch_key)
        slip = self._slip_bps() / 10000
        e = 1 if p.exec_side == "long" else -1
        note = ""
        brk = self.broker_of(p.track.get("broker"))
        req = OrderRequest(idem=f"exit:{p.id}:{int(now)}", purpose="exit", symbol=p.symbol, instrument_key=p.trade_key, side="sell" if p.exec_side == "long" else "buy",
                           qty=p.qty, lot=p.lot, product="I")
        live_price = None
        touched = self._touched(p, level, wq)
        if brk.live and not self.replay and done_at is None and not no_order:
            out = await self._live_exit(p, brk, req, now, urgent)
            if out is None:
                return False
            live_price, note = out
        pending = None
        if live_price is not None:
            price = live_price
        elif done_at is not None:
            price, note = float(done_at[0]), done_at[1]
        elif fill is not None:
            price, note = fill * (1 - e * slip), gap_note or "the price of that minute in Upstox's 1-minute bars"
        elif (self.replay or touched) and level is not None and p.instrument != "option":
            price = level * (1 - e * slip)  # a stop or target inside the minute (or between two live looks): at its level, like the backtest
        elif tq is not None:
            f = execution.fill("sell" if p.exec_side == "long" else "buy", p.qty, tq, self._slip_bps(), p.lot, must_complete=True, half_spread_bps=self._half_spread())
            price, note = f.price, f.note
        else:
            # No price now (gaps.py): what happened is read from the 1-minute bars; without them the price is pending.
            seen = float(p.track.get("seen") or p.entry_ts)
            hit = None if self.replay else await self._blind_exit(p, seen, now, due=reason)
            if not self.replay:
                gaps.note_gap(p.track, seen, now)
            if hit is not None:
                reason, now, fill = hit["reason"], hit["at"], hit["price"]
                price, note = fill * (1 - e * slip), hit["note"]
            else:
                price = float(p.track.get("trade_price") or p.entry_price) * (1 - e * slip)
                note = "no live price: closed at the last one seen"
                if not self.replay:
                    note = ("no live price: booked at the last price seen for now (price pending); priced again from Upstox's 1-minute bars "
                            "when they can be read, and kept out of the learning until then")
                    pending = {"since": seen, "until": now, "reason": reason, "provisional": round(price, 4)}
                    p.track["price_pending"] = pending
        w_exit = (wq.ltp if wq else None) or p.track.get("watch_price") or p.watch_entry
        if level is not None:
            w_exit = level
        if fill is not None and p.instrument != "option":
            w_exit = fill
        gross, fees, net, r = self._exit_math(p, price)
        parts = p.track.get("partials") or []
        qty0 = int(p.track.get("qty0") or p.qty)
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
            "max_hold_minutes": int(self._hold_of(p)), "net": round(net, 2), "instrument": p.instrument,
            "entry_estimate_r": (p.decision.get("learner") or {}).get("estimate_r") if (p.decision.get("learner") or {}).get("verdict") != "learning" else None,
            "slippage_r": round(abs(p.watch_entry - (p.decision.get("entry_est") or p.watch_entry)) / p.risk_w, 3) if p.instrument != "option" else None,
            "strategy_version": p.decision.get("strategy_version"), "label_target_first": self._target_first(p, reason),
            "meta_p": (p.decision.get("meta") or {}).get("p_win"),
            "day": ist_date(p.entry_ts).isoformat(),
            "plan": {"target_r0": (p.decision.get("plan") or {}).get("target_r") or p.decision.get("rr"), "target_r": round(abs(p.target - p.watch_entry) / p.risk_w, 2),
                     "hold0": (p.track.get("plan") or {}).get("hold0"), "hold": int(self._hold_of(p)), "grade": (p.decision.get("plan") or {}).get("grade"),
                     "changes": len(p.track.get("manage") or [])},
        }
        if parts:
            sample["partials"] = [{"qty": x["qty"], "r": x.get("r_level")} for x in parts]
        rv = learning.review(sample, self.learner)
        if note:
            rv.setdefault("notes", []).append(note)
        if parts:
            rv.setdefault("notes", []).append(f"{sum(x['qty'] for x in parts)} of {qty0} booked early ({', '.join(x['why'] for x in parts)})")
        # A paper exit's order is filed when the close is booked (only by the booking that wins: _book_close); a real exit's
        # orders are filed as they were sent (_live_exit); none is sent when it is out already.
        order = None if brk.live else {"idem": req.idem, "purpose": req.purpose, "symbol": req.symbol, "instrument_key": req.instrument_key, "side": req.side,
                                       "qty": req.qty, "lot": req.lot, "product": req.product, "note": note or reason, "broker": brk.name}
        if pending:
            p.track["sample"] = store.clean(sample)  # learnt from once the price is known (reprice)
        # The exit is decided: kept on the position until its record is written, so a retry (the next look, reconcile, a
        # restart) books these same figures once and never sends or prices it again. id: this exit's own mark on the
        # record, so a lost answer (written by this exit) is told apart from a close by another process.
        p.track["closing"] = store.clean({"id": uuid.uuid4().hex, "reason": reason, "at": now, "price": price, "gross": gross, "fees": fees, "net": net,
                                          "r": r, "pending": bool(pending), "sample": sample, "review": rv, "order": order})
        return await self._book_close(p)

    async def _write_closed(self, p: Pos, **fields) -> Tuple[str, dict]:
        """Writes the closed trade's record, only while the record is still open (one conditional update: a
        compare-and-swap, so of two processes closing the same trade exactly one writes it). Returns (how, record):
        "written"; "ours" when the record is already closed by this same exit (an earlier write whose answer was lost:
        its close id is on the record); "theirs" when another process closed it first (its figures stand); "none" when
        there is no record. Raises when the database fails (the caller keeps the position on the book)."""
        cid = (p.track.get("closing") or {}).get("id")
        track = {k: v for k, v in p.track.items() if k not in ("closing", "close_error")}
        track["close_id"] = cid
        async with db.sessions()() as s:
            res = await s.execute(update(db.TradingTrade).where(db.TradingTrade.id == p.id, db.TradingTrade.status == "open")
                                  .values(**fields, track=store.clean(track)))
            if res.rowcount == 1:
                return "written", {}
            t = await s.get(db.TradingTrade, p.id)
            if t is None:
                return "none", {}
            rec = {"status": t.status, "exit_reason": t.exit_reason, "exit_price": t.exit_price, "net": t.net}
            return ("ours" if cid and (t.track or {}).get("close_id") == cid else "theirs"), rec

    async def _book_close(self, p: Pos) -> bool:
        """A decided exit (track['closing']) booked: the closed trade written FIRST, then the position taken off the book
        and counted (equity, losses in a row, the day's limits, learning, the log) exactly once. When the write fails the
        position stays on the book, marked closing, and the write is tried again at the next look; nothing is counted
        until it is written. True when booked."""
        if p.id not in self.positions:
            return False  # booked already: never counted twice
        c = p.track.get("closing") or {}
        reason, now, price = str(c.get("reason") or "exit"), float(c.get("at") or self.view.now()), float(c.get("price") or 0.0)
        gross, fees, net, r = (float(c.get(k) or 0.0) for k in ("gross", "fees", "net", "r"))
        sample, rv, pending = dict(c.get("sample") or {}), dict(c.get("review") or {}), bool(c.get("pending"))
        if not c.get("id"):  # a decision kept before close ids existed: given one now
            c = p.track["closing"] = {**c, "id": uuid.uuid4().hex}
        try:
            how, rec = await self._write_closed(p, status="closed", exit_price=round(price, 4), exit_time=datetime.fromtimestamp(now, timezone.utc),
                                                exit_reason=reason, gross=round(gross, 2), charges=round(fees + 0.0, 2), net=round(net, 2), r=round(r, 4),
                                                review=store.clean(rv))
        except Exception as exc:  # noqa: BLE001 - kept on the book as closing; written at the next look (monitor), never counted twice
            msg = f"{type(exc).__name__}: {exc}"[:300]
            logger.error("trader %s: the closed trade %s (%s) could not be saved: %s", self.agent_id[:8], p.id, p.symbol, msg, exc_info=exc)
            self.last_error = f"saving the exit of {p.symbol}: {msg}"[:300]
            self.counts["close not saved"] += 1
            if p.track.get("close_error") != msg:
                p.track["close_error"] = msg
                await self.event("error", f"{p.symbol}: out at ₹{price:,.2f} ({reason}) but the closed trade could not be saved ({msg}); it stays on the "
                                 "book as closing and is saved at the next look, counted once", p.underlying, {"trade_id": p.id})
            return False
        if how == "theirs":
            # Another process of this trader (an overlapping deploy or restart) closed this trade first: its record and its
            # accounting stand. Nothing is counted, filed or learnt here; the position only leaves this book.
            if self.positions.pop(p.id, None) is not None:
                self.counts["closed by another process"] += 1
                real = p.track.get("broker") == "upstox"
                logger.warning("trader %s: %s (%s) was already closed by another process (%s); not counted here", self.agent_id[:8], p.id, p.symbol,
                               rec.get("exit_reason"))
                await self.event("system", f"{p.symbol}: already closed by another process of this trader ({rec.get('exit_reason') or 'closed'}"
                                 + (f" at ₹{float(rec['exit_price']):,.2f}" if rec.get("exit_price") else "") + "); not counted again here"
                                 + ("; an exit was sent to Upstox from here too: check the position there" if real else ""), p.underlying, {"trade_id": p.id})
                self._save(force=True)
            return False
        p.track.pop("closing", None)
        p.track.pop("close_error", None)
        if self.positions.pop(p.id, None) is None:
            return False  # booked by another path while the record was written: counted there, once
        o = c.get("order")
        if o:  # the paper exit's order, filed once, by the booking that won
            await self._record_order(OrderRequest(idem=o["idem"], purpose=o.get("purpose") or "exit", symbol=o["symbol"], instrument_key=o["instrument_key"],
                                                  side=o["side"], qty=int(o["qty"]), lot=int(o.get("lot") or 1), product=o.get("product") or "I"),
                                     OrderResult("filled", int(o["qty"]), round(price, 4), note=o.get("note") or reason), trade_id=p.id, now=now,
                                     broker=o.get("broker") or "paper")
        self.realized += net
        self.state["consecutive_losses"] = int(self.state.get("consecutive_losses") or 0) + 1 if net < 0 else 0
        if net < 0:
            self.state.setdefault("last_loss_at", {})[p.underlying] = now
            await self._check_suspension(now)  # the 3rd loss in a row (or the day's loss limit) stops new trades at once
        if pending:
            self._unpriced.add(p.id)
        else:
            try:
                await self._learn_from(sample)
            except Exception:  # noqa: BLE001 - the trade is booked; only its learning sample is missing
                logger.exception("could not file the closed trade %s for learning", p.id)
        self.counts["closed"] += 1
        verb = "Sold" if p.exec_side == "long" else "Bought back"
        await self.event("exit", f"{verb} {p.qty} {p.symbol} at ₹{price:,.2f} ({reason}): {'+' if net >= 0 else '−'}₹{abs(net):,.0f} after ₹{fees:,.0f} charges ({r:+.2f}R)"
                         + (" — price pending: no price could be read; priced again from the 1-minute bars when Upstox answers" if pending else ""),
                         p.underlying, {"trade_id": p.id, "review": rv})
        if pending:
            self._save(force=True)
            return True
        if self.meta.note_closed():
            self.meta.check_later(self._samples)
        if not self.replay:
            await self._maybe_pause(p.strategy_id)
            if self.cfg.llm_mode == "enhanced":
                self._spawn(self._trade_note(p.id, sample, rv))
        self._save(force=True)
        return True

    # --- real exits (Upstox): what is held there is closed there ------------------------------------------------------------

    async def _live_exit(self, p: Pos, brk, req: OrderRequest, now: float, urgent: bool = False) -> Optional[Tuple[float, str]]:
        """A real position's exit at Upstox: (average price, note) once all of it is out there; None when not (yet).
        Its protective stop is retired first: when it has filled there, that is the exit and no second order is sent
        (it would open the opposite position); when it cannot be cancelled, nothing is sent (it still protects the
        position). The rest goes at the market; what fills is booked on the position, and what does not stays open
        with its stop placed again and is tried again after EXIT_RETRY seconds."""
        if not urgent and now < float(p.track.get("exit_retry_at") or 0):
            return None
        if isinstance(brk, ShutBroker):
            return await self._exit_failed(p, now, brk.why, restore=False, shut=True)
        fills: List[Tuple[int, float]] = []
        why = await self._retire_stop(p, brk)
        if why:
            return await self._exit_failed(p, now, why, restore=False)
        stop_fill = p.track.pop("stop_fill", None)
        if stop_fill:
            fills.append((int(stop_fill[0]), float(stop_fill[1])))
        left = p.qty - sum(q for q, _ in fills)
        outside = unheld = 0
        if left > 0:
            # Never more out than Upstox still holds of it: selling (or buying back) shares that are not there would open
            # the opposite position. What is missing was closed outside the engine (Upstox's own square-off, by hand):
            # booked at Upstox's trade price when today's trades show it, else left for "Closed in Upstox".
            avail = await self._available(p, brk, left)
            if avail is not None and avail < left:
                missing = left - avail
                px = await self._outside_today(p, brk, missing, now)
                if px is not None:
                    fills.append((missing, px))
                    outside = missing
                else:
                    unheld = missing
                left = avail
        ores = None
        if left > 0:
            req.qty = left
            try:
                ores = await brk.settle(await brk.place(req, None, must_complete=True))
            except BrokerError as exc:
                ores = OrderResult("failed", note=str(exc))
            await self._record_order(req, ores, trade_id=p.id, now=now, broker=brk.name)
            if ores.filled_qty and ores.avg_price:
                fills.append((int(ores.filled_qty), float(ores.avg_price)))
            if ores.status == "open":  # the rest may still fill there: no new trades until someone looks
                await self.gov.trip(f"unsettled order {self.agent_id[:8]}", f"{p.symbol}: the exit {ores.note}", 375, scope=self.agent_id)
        got = sum(q for q, _ in fills)
        if got < p.qty:
            done = ""
            if fills:  # part of it is out: booked on the position, the rest stays open
                for q, px in fills:
                    await self._book_part(p, q, px, "part of the exit filled at Upstox", now)
                done = f"{got} closed, {p.qty} still open; "
            if unheld:  # no stop is placed again: one for shares Upstox does not hold would open the opposite position
                why = (f"Upstox does not hold {unheld} of it (closed outside the engine?) and none of today's trades there matches, so no order was "
                       "sent for them: close them here with \"Closed in Upstox\" at the price in Upstox's order book")
                return await self._exit_failed(p, now, done + why, restore=False, wait=OUTSIDE_RETRY)
            return await self._exit_failed(p, now, done + ((ores.note if ores else "") or f"the exit order was {ores.status if ores else 'not sent'}"))
        price = sum(q * px for q, px in fills) / got
        p.track.pop("exit_error", None)
        p.track.pop("exit_retry_at", None)
        if outside >= p.qty:
            return price, "closed at Upstox outside the engine (Upstox's own square-off or by hand), at its trade price"
        if stop_fill and not ores:
            return price, "its stop order filled at Upstox" + (" (the rest closed outside the engine, at Upstox's trade price)" if outside else "")
        return price, "real exit order" + (" (with its stop order's fill)" if stop_fill else "") + (" (part closed outside the engine, at Upstox's trade price)" if outside else "")

    def real_net(self) -> Dict[str, int]:
        """This trader's real positions, net quantity per instrument (long +, short −): for the account-wide checks."""
        out: Dict[str, int] = {}
        for p in self.positions.values():
            if p.track.get("broker") == "upstox":
                out[p.trade_key] = out.get(p.trade_key, 0) + (p.qty if p.exec_side == "long" else -p.qty)
        return out

    def _real_net(self, key: str, skip: Optional[str] = None) -> int:
        """What this server's real positions (every live trader's) hold of `key` at Upstox, net; `skip`: leave out
        that position of this trader. The account is shared: Upstox's quantity is theirs together."""
        n = sum((p.qty if p.exec_side == "long" else -p.qty) for p in self.positions.values()
                if p.track.get("broker") == "upstox" and p.trade_key == key and p.id != skip)
        if self.portfolio is not None:
            try:
                n += sum(int((b.get("real") or {}).get(key) or 0) for b in self.portfolio() if b.get("agent_id") != self.agent_id)
            except Exception:  # noqa: BLE001 - the other traders' books are optional here: this trader's own count
                logger.exception("could not read the other traders' real positions")
        return n

    async def _available(self, p: Pos, brk, want: int) -> Optional[int]:
        """How much of position p Upstox still holds (at most `want`): the account's quantity of its instrument less the
        other real positions in it. None when Upstox's positions cannot be read (the order is then sent as it is)."""
        try:
            rows = await brk.positions() or []
        except BrokerError:
            return None
        held = sum(int(r.get("qty") or 0) for r in rows if r.get("instrument_key") == p.trade_key and (r.get("product") or "I") == "I")
        e = 1 if p.exec_side == "long" else -1
        return max(0, min(int(want), e * (held - self._real_net(p.trade_key, skip=p.id))))

    async def _known_orders(self, day: date) -> set:
        """Every Upstox order id this server filed from `day` on (any trader): today's trades with other ids were not
        sent by the engine."""
        start = datetime(day.year, day.month, day.day, tzinfo=IST).astimezone(timezone.utc)
        async with db.sessions()() as s:
            ids = (await s.execute(select(db.TradingOrder.broker_order_id).where(db.TradingOrder.broker == "upstox", db.TradingOrder.created_at >= start,
                                                                                  db.TradingOrder.broker_order_id.is_not(None)))).scalars().all()
        return {str(x) for x in ids}

    @staticmethod
    def _same_instrument(t: dict, p: Pos) -> bool:
        tok = t.get("instrument_token") or ""
        if tok:  # "NSE_EQ|INE…" (or its bare code in older answers): a BSE trade of the same name is another instrument
            return tok == p.trade_key or tok == p.trade_key.split("|")[-1]
        return bool(t.get("symbol")) and t["symbol"] == p.symbol

    async def _outside_today(self, p: Pos, brk, need: int, now: float) -> Optional[float]:
        """The price at which `need` units of position p were closed at Upstox outside the engine today: its
        instrument's trades on the exit side whose order the engine did not send, when they add up to exactly `need`
        (anything else is not taken as this position's). Each such order is filed on the position."""
        try:
            trades = await brk.trades_today()
        except BrokerError:
            return None
        side = "sell" if p.exec_side == "long" else "buy"
        known = await self._known_orders(ist_date(now))
        theirs = [t for t in trades if t.get("side") == side and t.get("order_id") not in known and self._same_instrument(t, p) and t.get("qty")]
        q = sum(int(t["qty"]) for t in theirs)
        if q != need or q <= 0:
            return None
        for oid in sorted({t["order_id"] for t in theirs}):
            part = [t for t in theirs if t["order_id"] == oid]
            qq = sum(int(t["qty"]) for t in part)
            px = sum(int(t["qty"]) * float(t["price"]) for t in part) / qq
            req = OrderRequest(idem=f"outside:{p.id}:{oid}", purpose="exit", symbol=p.symbol, instrument_key=p.trade_key, side=side, qty=qq, product="I")
            await self._record_order(req, OrderResult("filled", qq, round(px, 4), oid, note="filled at Upstox outside the engine (Upstox's own square-off or by hand)"),
                                     trade_id=p.id, now=now, broker="upstox")
        return sum(int(t["qty"]) * float(t["price"]) for t in theirs) / q

    async def _outside_earlier(self, brk, key: str, instrument: str, side: str, day: date, need: int) -> Optional[float]:
        """The price at which `need` units of `key` were closed at Upstox on an earlier `day` outside the engine (its own
        square-off of intraday positions, or by hand), from Upstox's trade history: the day's trades of the instrument on
        that side less the engine's own filled orders, when exactly `need` is left. Equity only: the history names no
        instrument for F&O trades."""
        if instrument != "equity":
            return None
        try:
            rows = await brk.trade_history(day, "EQ")
        except BrokerError:
            return None
        theirs = [r for r in rows if r.get("instrument_token") == key and r.get("side") == side and (r.get("day") or day.isoformat())[:10] == day.isoformat()]
        tq, ta = sum(int(r["qty"]) for r in theirs), sum(int(r["qty"]) * float(r["price"]) for r in theirs)
        start = datetime(day.year, day.month, day.day, tzinfo=IST).astimezone(timezone.utc)
        async with db.sessions()() as s:
            ours = (await s.execute(select(db.TradingOrder).where(db.TradingOrder.broker == "upstox", db.TradingOrder.instrument_key == key,
                                                                   db.TradingOrder.side == side, db.TradingOrder.created_at >= start,
                                                                   db.TradingOrder.created_at < start + timedelta(days=1), db.TradingOrder.filled_qty > 0))).scalars().all()
        oq = sum(int(o.filled_qty or 0) for o in ours)
        oa = sum(int(o.filled_qty or 0) * float(o.avg_price or 0) for o in ours)
        if tq - oq != need or need <= 0:
            return None
        return (ta - oa) / need

    async def _retire_stop(self, p: Pos, brk) -> Optional[str]:
        """Makes sure a real position's protective stop no longer rests at Upstox (cancelled there, or found filled:
        then its fill is kept in track['stop_fill']). The reason when it could not be: it still rests there."""
        oid = p.track.get("stop_order")
        if not oid:
            return None
        try:
            st = await brk.settle(OrderResult("open", broker_order_id=oid))
        except BrokerError as exc:
            return f"its stop order could not be read or cancelled at Upstox ({exc})"
        if st.status == "open":
            return f"its stop order {st.note}"
        p.track.pop("stop_order", None)
        if st.filled_qty and st.avg_price:
            p.track["stop_fill"] = [int(st.filled_qty), float(st.avg_price)]
        if p.track.get("stop_record"):
            await self._update_order(p.track["stop_record"], status="filled" if st.status == "filled" else "cancelled", filled_qty=st.filled_qty or 0,
                                     avg_price=st.avg_price, reason=st.note or ("filled at Upstox" if st.status == "filled" else "cancelled for the exit"))
        return None

    async def _exit_failed(self, p: Pos, now: float, why: str, restore: bool = True, shut: bool = False, wait: Optional[float] = None) -> None:
        """A real exit that did not (all) go through: the position stays open here as it is there, its protective stop is
        placed again (restore), and the exit is tried again after a wait (the reason is on the position)."""
        first = p.track.get("exit_error") != why
        p.track["exit_error"] = why
        p.track["exit_retry_at"] = now + (wait or (SHUT_RETRY if shut else EXIT_RETRY))
        if restore and not p.track.get("stop_order") and self.cfg.execution.protective_stop and p.instrument != "option":
            await self._protective_stop(p)
        if not shut:
            await self.gov.note_order_failure(self.agent_id, why, now)
        if first or not shut:
            await self.event("error", f"{p.symbol}: not closed at Upstox ({why}). The position is still open here; "
                             + ("it is tried again every few minutes" if shut else f"the exit is tried again in {int(wait or EXIT_RETRY)} s"), p.underlying, {"trade_id": p.id})
        await self._persist(p, qty=p.qty, margin=p.margin, cur_stop=p.cur_stop)
        return None

    async def _book_part(self, p: Pos, part: int, price: float, why: str, now: float, level: Optional[float] = None) -> dict:
        """Part of a position out (a scale-out, a part closed by hand, a real exit Upstox filled only in part): the part's
        fill and result kept on the position, its quantity and margin cut."""
        e = 1 if p.exec_side == "long" else -1
        gross = e * (price - p.entry_price) * part
        rec = {"qty": part, "price": round(price, 4), "value": round(price * part, 2), "gross": round(gross, 2), "at": now, "why": why,
               "r_level": round(p.r_of(level if level is not None else (p.track.get("watch_price") or p.watch_entry)), 2)}
        before = p.qty
        p.track.setdefault("partials", []).append(rec)
        p.qty -= part
        p.margin *= p.qty / before if before else 0.0
        await self._persist(p, qty=p.qty, margin=p.margin, cur_stop=p.cur_stop)
        await self.event("exit", f"{'Sold' if p.exec_side == 'long' else 'Bought back'} {part} of {before} {p.symbol} at ₹{price:,.2f} ({why}): "
                         f"{'+' if gross >= 0 else '−'}₹{abs(gross):,.0f} before charges", p.underlying, {"trade_id": p.id, "partial": rec})
        return rec

    @staticmethod
    def _target_first(p: Pos, reason: str) -> Optional[int]:
        """The trade-success label: 1 when the target was reached before the stop within the holding time."""
        rr = abs((p.decision.get("target") or p.target) - p.watch_entry) / p.risk_w  # the target set at entry (the plan may have moved it)
        for hi_r, lo_r, _ in p.track.get("path") or []:
            if lo_r <= -1:
                return 0
            if hi_r >= rr:
                return 1
        return 1 if reason.startswith("target") or (p.track.get("plan") or {}).get("ext") else 0

    @property
    def last_error(self) -> Optional[str]:
        return self.__dict__.get("_last_error")

    @last_error.setter
    def last_error(self, v: Optional[str]) -> None:
        """The newest problem and when it happened (the page shows its time, so an old one does not look current)."""
        self.__dict__["_last_error"] = v
        self.__dict__["last_error_at"] = time.time() if v else None

    async def option_legs(self, underlying: str, side: str, fresh: bool = False) -> List[dict]:
        """Layer 4's candidates (NIFTY Options 5-Layer): at the money and one strike in the money, refreshed in the
        background every scan."""
        hit = self._legs.get((underlying, side))
        if hit and not fresh and time.time() - hit[0] < 90:
            return hit[1]
        fn = getattr(self.view, "option_legs", None)
        got = list(await fn(underlying, side)) if fn is not None else []
        self._legs[(underlying, side)] = (time.time(), got)
        return got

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
        # Only the trades of its current rules: once changed (and turned on again), the old rules' losses do not pause it.
        cur = getattr((self._strats.get(sid) or (None, None))[0], "version", None)
        if cur is not None:
            mine = [t for t in mine if str(t.get("strategy_version")) == str(cur) or (t.get("strategy_version") is None and cur == 1)]
        for prop in learning.proposals({sid: mine}):
            if prop["kind"] != "pause":
                continue
            if config.SINGLE_STRATEGY:  # the learning proposes; switching a strategy off is the owner's decision
                if self.state.get("pause_proposed") != prop["text"]:
                    self.state["pause_proposed"] = prop["text"]
                    name = getattr((self._strats.get(sid) or (None, None))[0], "name", None) or sid
                    await self.event("learn", f"Proposal (not applied): switch off {name}: {prop['text']}. Switch it off on the Strategies page if you agree.")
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
        """Where a NEW entry goes: the paper broker, unless every live gate is open (governance.live_status). What is
        already open or resting goes on with its own broker (broker_of), whatever the gates say now."""
        if not self.replay and self.gov.live_status(self.agent_id, self.cfg.execution.broker)["live"]:
            real = self._real()
            if real is not None:
                return real
        return self._paper()

    def _paper(self) -> PaperBroker:
        if self._broker is None:
            self._broker = PaperBroker(self._slip_bps(), 0.0 if self.replay else None)
        self._broker.slippage_bps = self._slip_bps()
        return self._broker

    def _real(self) -> Optional[UpstoxBroker]:
        """The real broker for what is held or resting there. It needs only the server's switch and the token, not the
        trader's broker setting, its permission or the kill switch: closing a real position must still reach Upstox
        after those are turned off (the global kill switch above all)."""
        if self.replay or not config.LIVE_TRADING_ENABLED:
            return None
        if self._real_brk is None:
            try:
                self._real_brk = UpstoxBroker(config.UPSTOX_TRADING_TOKEN)
            except BrokerError as exc:
                self.last_error = str(exc)
                return None
        return self._real_brk

    def governance(self, row) -> dict:
        """What this strategy version may do here (discovery.permission): paper-trade on its own, or shadow only."""
        return discovery.permission(row, self._approved, bool(config.REQUIRE_VALIDATED_STRATEGY), self.replay)

    def needs_validation(self, row) -> bool:
        """With the validated-strategy gate (config.REQUIRE_VALIDATED_STRATEGY, on by default), a trader (not a replay)
        opens paper trades on its own only with an approved version of the master strategy: one that passed the strategy
        research, the shadow paper test and the owner's approval (discovery.py). Every other switched-on strategy, and
        every unapproved version, is watched in shadow only: its signals go through every check and their would-be
        outcomes are recorded, nothing is traded (the owner's review of 22 Dec 2026; the switch alone is no approval)."""
        if not config.REQUIRE_VALIDATED_STRATEGY or self.replay:
            return False
        return self.governance(row)["status"] != "approved"

    def _slip_bps(self) -> float:
        """The slippage of a simulated fill: the risk settings', plus (a replay, which has no order book) the backtest's
        half spread, so a replayed day prices its fills as the backtest of it does (3 bps a side by default)."""
        return float(self.cfg.risk.slippage_bps) + (execution.REPLAY_HALF_SPREAD_BPS if self.replay else 0.0)

    def _half_spread(self) -> float:
        """The half spread a fill without an order book adds: none in a replay (it is in _slip_bps)."""
        return 0.0 if self.replay else execution.TYPICAL_HALF_SPREAD_BPS

    def broker_of(self, where: Optional[str]):
        """The broker a position or a resting order was sent to (track['broker'] / plan['broker'], 'paper' when not
        kept). A real one this server cannot reach now (real orders switched off) refuses every call: a position held
        at Upstox is never closed on paper instead."""
        if where != "upstox":
            return self._paper()
        return self._real() or ShutBroker(REAL_SHUT)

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
        (pause, kill switch, a breaker, the day's suspension) or the session ends. A real one is read at Upstox (never
        filled on paper), and what filled of it when it ends is kept (cancel_order)."""
        keys = sorted({x["trade_key"] for x in self.pending.values()} | {x["key"] for x in self.pending.values() if x.get("trigger") is not None})
        try:
            quotes = await self.view.quotes(keys)
        except Exception:  # noqa: BLE001 - retried at the next tick
            return
        ranges = {} if self.replay else self.view.ranges(keys)  # live with the feed: the trades since the last look
        if not force:
            await self._check_suspension(now)  # a limit reached since the last scan (a 3rd loss in a row) cancels them now
        blocked = force or ("kill switch" if self.killed else None) or ("paused" if self.paused else None) or self.gov.block(self.agent_id, now) \
            or ((self.state.get("suspended") or {}).get("reason"))
        for oid, plan in list(self.pending.items()):
            try:
                await self._work_order(oid, plan, quotes, ranges, blocked, now)
            except Exception as exc:  # noqa: BLE001 - one order's failure must not stop the others (or the exits after them)
                logger.exception("working resting order %s failed", oid)
                self.last_error = f"resting order {plan.get('label')}: {type(exc).__name__}: {exc}"[:300]
                self.counts["resting order failed"] += 1

    async def _work_order(self, oid: str, plan: dict, quotes: dict, ranges: dict, blocked: Optional[str], now: float) -> None:
        """One resting entry at one look (_work_pending): cancelled, fired, filled or left waiting."""
        # A replay looks at the minute that just ended: at `expires` that is the order's last minute, still checked
        # (as the backtest checks all its bars); live, the price now is already past it.
        why = blocked or ("not filled in time" if now >= plan["expires"] + (60 if self.replay else 0) else None)
        if why:
            if now >= float(plan.get("cancel_retry_at") or 0):
                await self.cancel_order(oid, why, now)
            return
        if plan.get("trigger") is not None:  # a stop entry: in once its price is crossed
            hit = self._crossed(plan, quotes, ranges)
            if hit is not None:
                self.pending.pop(oid, None)
                await self._fire_stop(oid, plan, hit, now)
            return
        q = quotes.get(plan["trade_key"])
        res: Optional[OrderResult] = None
        pb = self.broker_of(plan.get("broker"))
        if pb.live and plan.get("broker_order_id"):
            try:
                res = await pb.status(plan["broker_order_id"])
            except BrokerError:
                res = None
            if res is not None and res.status in ("rejected", "cancelled"):
                self.pending.pop(oid, None)
                if res.filled_qty and res.avg_price:  # part of it filled before Upstox ended it: that part is a position
                    await self._update_order(oid, status="cancelled", filled_qty=res.filled_qty, avg_price=res.avg_price, reason=res.note)
                    await self._part_filled(plan, res, f"the rest was {res.status} at the broker ({res.note})", now, pb)
                    return
                await self._update_order(oid, status=res.status, reason=res.note)
                await self.event("order", f"{plan['label']}: the limit order was {res.status} at the broker ({res.note})", plan["sym"])
                return
            if res is not None and res.status == "partial":
                plan["filled"] = res.filled_qty  # part filled: it waits for the rest; what filled is kept when it ends
            if res is not None and res.status != "filled":
                res = None
        elif self.replay and hasattr(self.view, "last_bar"):
            b = self.view.last_bar(plan["trade_key"])
            if b is not None and b[0] >= plan["placed"]:  # a minute that began after the order was placed
                res = PaperBroker.try_limit_in_bar(plan["req"], b[1], b[2], b[3])
        elif q is not None:
            stale = None if self.replay else self._stale_entry_quote(q, now)  # a replay's quotes are its bars (unchanged)
            if stale:  # not filled on an old price: it keeps resting (until it expires) and fills on a fresh one
                self.counts["limit fill held: stale quote"] += 1
                if not plan.get("stale_noted"):
                    plan["stale_noted"] = True
                    plan["d"]["notes"].append(f"limit not filled on a stale quote ({stale}); it waits for a fresh one")
                return
            res = PaperBroker(self.cfg.risk.slippage_bps).try_limit(plan["req"], q)
            rg = ranges.get(plan["trade_key"])
            if res is None and rg is not None:  # reached between two looks: a resting order fills at its limit
                res = PaperBroker.try_limit_in_bar(plan["req"], float(plan["limit"]), rg[0], rg[1])
        if res is None or not res.filled_qty:
            return
        self.pending.pop(oid, None)
        fill = execution.Fill(res.filled_qty, float(res.avg_price), 0, res.note)
        d = plan["d"]
        d["_t0"] = time.perf_counter()
        d["notes"].append(f"limit {plan['limit']:,.2f} filled after {int((now - plan['placed']) // 60)} min")
        await self._open(plan, fill, now, brk=self.broker_of(plan.get("broker")))

    async def cancel_order(self, order_id: str, why: str, now: Optional[float] = None) -> bool:
        """Cancels a resting limit entry. A real one is cancelled at Upstox first: when that fails it stays on the book
        (it may still fill there) and is tried again; what filled of it is kept as a position when it ran out of time or
        was cancelled by hand, and sold again at once when trading stopped (kill switch, pause, a limit, the session's end)."""
        plan = self.pending.get(order_id)
        if plan is None:
            return False
        now = now or self.view.now()
        pb = self.broker_of(plan.get("broker"))
        got: Optional[OrderResult] = None
        if pb.live and plan.get("broker_order_id"):
            try:
                got = await pb.settle(OrderResult("open", broker_order_id=plan["broker_order_id"]))
            except BrokerError as exc:
                got = OrderResult("open", broker_order_id=plan["broker_order_id"], note=f"could not be cancelled at Upstox ({exc})")
            if got.status == "open":
                plan["cancel_retry_at"] = now + (SHUT_RETRY if isinstance(pb, ShutBroker) else EXIT_RETRY)
                if plan.get("cancel_error") != got.note:
                    plan["cancel_error"] = got.note
                    await self.event("error", f"{plan['label']}: the limit order {got.note}; it may still fill there, so it stays on the book and "
                                     "cancelling it is tried again", plan["sym"], {"order_id": order_id})
                return True
        self.pending.pop(order_id, None)
        status = "expired" if why == "not filled in time" else "cancelled"
        if got is not None and got.filled_qty and got.avg_price:
            await self._update_order(order_id, status=status, filled_qty=got.filled_qty, avg_price=got.avg_price, reason=f"{why}; {got.filled_qty} filled before")
            await self._part_filled(plan, got, why, now, pb, keep=why in ("not filled in time", "cancelled by hand"))
            return True
        await self._update_order(order_id, status=status, reason=why)
        d = plan["d"]
        what = "stop entry" if plan.get("trigger") is not None else "limit order"
        d["result"], d["reason"], d["stage"] = "rejected", f"{what} {status}: {why}", "execution"
        d["scorecard"] = self._scorecard(d, "rejected")
        self.counts["rejected: execution"] += 1
        await self.event("order", f"{plan['label']}: {what} at ₹{plan['limit']:,.2f} {status} ({why})", plan["sym"], {"order_id": order_id})
        return True

    async def _part_filled(self, plan: dict, res: OrderResult, why: str, now: float, brk, keep: bool = True) -> None:
        """A real resting limit that ended with part of it filled: that part becomes the position (keep), or is sold
        again at once when trading stopped meanwhile."""
        qty = int(res.filled_qty)
        if keep:
            plan["d"]["notes"].append(f"limit {plan['limit']:,.2f}: {qty} of {plan['qty']} filled ({why})")
            await self._open(plan, execution.Fill(qty, float(res.avg_price), 0, f"{qty} of {plan['qty']} filled"), now, brk=brk)
            return
        await self._flatten_live(plan["req"], qty, f"{qty} of the limit order filled before it was cancelled ({why})", brk)
        d = plan["d"]
        d["result"], d["reason"], d["stage"] = "rejected", f"limit order cancelled: {why}", "execution"
        d["scorecard"] = self._scorecard(d, "rejected")
        self.counts["rejected: execution"] += 1

    async def partial_exit(self, p: Pos, fraction: float, why: str, now: float, quotes: Optional[dict] = None, level: Optional[float] = None,
                           move_stop: bool = False, by_hand: bool = False) -> Optional[dict]:
        """Books part of a position (scale-out or by hand): the part's fill and result are kept on the position. A real
        position's part goes to Upstox (its own broker) and what Upstox filled of it is what is booked. None when nothing
        was booked; by_hand: the reason is raised instead (NotDone, ValueError) and a position too small to split is not
        marked as scaled out (its strategy's own scale-out still runs later)."""
        part = int(p.qty * fraction // p.lot * p.lot)
        if part < p.lot or p.qty - part < p.lot:
            if by_hand:
                raise ValueError(f"{p.qty} units cannot be split into whole lots of {p.lot}")
            p.track["scaled"] = True  # too small to split: kept whole
            return None
        quotes = quotes or {}
        tq = quotes.get(p.trade_key)
        e = 1 if p.exec_side == "long" else -1
        slip = self._slip_bps() / 10000
        brk = self.broker_of(p.track.get("broker"))
        req = OrderRequest(idem=f"partial:{p.id}:{int(now)}", purpose="partial", symbol=p.symbol, instrument_key=p.trade_key,
                           side="sell" if p.exec_side == "long" else "buy", qty=part, lot=p.lot, product="I")
        sent = False
        if brk.live and not self.replay:
            if not by_hand and now < float(p.track.get("part_retry_at") or 0):
                return None  # a scale-out that failed at Upstox: tried again after the wait, not at every look
            avail = None if isinstance(brk, ShutBroker) else await self._available(p, brk, part)
            if avail is not None and avail < part:  # Upstox holds less than the part: selling it would open the opposite position
                why_not = f"Upstox holds only {avail} of this position (closed outside the engine?), so the part exit was not sent"
                p.track["part_retry_at"] = now + OUTSIDE_RETRY
                await self.event("error", f"{p.symbol}: {why_not}", p.underlying, {"trade_id": p.id})
                if by_hand:
                    raise NotDone(f"{p.symbol}: {why_not}. Close the position with Exit (it books what was closed in Upstox) or \"Closed in Upstox\".", 409)
                return None
            try:
                ores = await brk.settle(await brk.place(req, tq, must_complete=True))
            except BrokerError as exc:
                ores = OrderResult("failed", note=str(exc))
            sent = True
            if not isinstance(brk, ShutBroker):
                await self._record_order(req, ores, trade_id=p.id, now=now, broker=brk.name)
            if ores.status == "open":  # the rest may still fill there
                await self.gov.trip(f"unsettled order {self.agent_id[:8]}", f"{p.symbol}: the part exit {ores.note}", 375, scope=self.agent_id)
            if not ores.filled_qty or not ores.avg_price:
                why_not = f"the part exit did not go through at Upstox ({ores.note or ores.status})"
                p.track["part_retry_at"] = now + (SHUT_RETRY if isinstance(brk, ShutBroker) else EXIT_RETRY)
                if not isinstance(brk, ShutBroker):
                    await self.gov.note_order_failure(self.agent_id, why_not, now)
                await self.event("error", f"{p.symbol}: {why_not}; the whole position is still open", p.underlying, {"trade_id": p.id})
                if by_hand:
                    raise NotDone(f"{p.symbol}: {why_not}. The whole position is still open.")
                return None
            part = int(ores.filled_qty)  # what Upstox filled is what is booked (the rest of the order was cancelled there)
            price = float(ores.avg_price)
        elif (self.replay or self._touched(p, level, quotes.get(p.watch_key))) and level is not None and p.instrument != "option":
            price = level * (1 - e * slip)
        elif tq is not None:
            f = execution.fill(req.side, part, tq, self._slip_bps(), p.lot, must_complete=True, half_spread_bps=self._half_spread())
            price = f.price
        else:
            if by_hand:
                raise NotDone(f"no live price for {p.symbol} right now: try again in a moment", 409)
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
        if not sent:  # a real part's order was filed as it was sent
            await self._record_order(req, OrderResult("filled", part, round(price, 4), note=why), trade_id=p.id, now=now, broker=brk.name)
        await self.event("exit", f"{'Sold' if p.exec_side == 'long' else 'Bought back'} {part} of {before} {p.symbol} at ₹{price:,.2f} ({why}): "
                         f"{'+' if gross >= 0 else '−'}₹{abs(gross):,.0f} before charges{moved}", p.underlying, {"trade_id": p.id, "partial": rec})
        self._save(force=True)
        return rec

    async def manual_exit(self, trade_id: str, fraction: float = 1.0, closed_in_upstox_at: Optional[float] = None) -> dict:
        """Closes a position (or part of it) by hand. The answer says what really happened: a real exit Upstox did not
        fill raises NotDone with the position still open. closed_in_upstox_at: a real position already closed in Upstox
        by hand, marked closed here at that price (no order is sent; its stop order there is cancelled first)."""
        p = self.positions.get(trade_id)
        if p is None and trade_id in self.swing.positions:
            return await self.swing.exit_now(trade_id)
        if p is None:
            raise KeyError("no such open position")
        now = self.view.now()
        if closed_in_upstox_at is not None:
            return await self._closed_outside(p, float(closed_in_upstox_at), now)
        try:
            quotes = await self.view.quotes(list({p.trade_key, p.watch_key}))
        except Exception:  # noqa: BLE001 - closed at the last price seen
            quotes = {}
        if fraction >= 0.999:
            qty = p.qty
            if not await self.close(p, "closed by hand", now, quotes, urgent=True):
                if p.id not in self.positions:  # closed by another process of this trader meanwhile: its record stands
                    return {"closed": True, "qty": qty, "note": "it was already closed by another process of this trader"}
                if p.track.get("closing"):
                    raise NotDone(f"{p.symbol} is out ({p.track['closing'].get('reason')}) but the closed trade could not be saved yet "
                                  f"({p.track.get('close_error') or 'database error'}); it is saved at the next look", 503)
                raise NotDone(f"{p.symbol} is still open: {p.track.get('exit_error') or 'the exit did not go through'}")
            return {"closed": True, "qty": qty}
        rec = await self.partial_exit(p, fraction, "part closed by hand", now, quotes, by_hand=True)
        return {"closed": False, "partial": rec}

    async def _closed_outside(self, p: Pos, price: float, now: float) -> dict:
        """A real position closed in Upstox by hand: booked closed here at the price given, once its protective stop
        no longer rests there (it would open the opposite position when it triggers)."""
        if p.track.get("broker") != "upstox":
            raise ValueError("only a position held at Upstox can be marked as closed there; close a paper position with Exit")
        brk = self.broker_of("upstox")
        warning = None
        if p.track.get("stop_order"):
            why = REAL_SHUT if isinstance(brk, ShutBroker) else await self._retire_stop(p, brk)
            if why:
                warning = f"its stop order at Upstox could not be cancelled from here ({why}): cancel it in Upstox"
                p.track.pop("stop_order", None)
        stop_fill = p.track.pop("stop_fill", None)
        if stop_fill and int(stop_fill[0]) >= p.qty:  # its stop had filled there: that was the exit
            price, note = float(stop_fill[1]), "its stop order had filled at Upstox"
        else:
            note = "closed in Upstox by hand; marked closed here at the price given"
        await self.close(p, "closed in Upstox by hand", now, {}, done_at=(price, note))
        await self.event("system", f"{p.symbol}: marked closed here at ₹{price:,.2f} (closed in Upstox by hand)" + (f"; {warning}" if warning else ""), p.underlying)
        return {"closed": True, "price": price, **({"warning": warning} if warning else {})}

    async def modify_position(self, trade_id: str, stop: Optional[float] = None, target: Optional[float] = None) -> dict:
        """Changes an open position's stop or target by hand (on the watched price), within sane bounds."""
        p = self.positions.get(trade_id)
        if p is None:
            raise KeyError("no such open position")
        px = p.track.get("watch_price") or p.watch_entry
        if stop is not None:
            if p.sgn * (px - stop) <= 0:
                raise ValueError(f"the stop {stop:,.2f} is on the wrong side of the price {px:,.2f}")
            if config.SINGLE_STRATEGY and p.sgn * (p.cur_stop - stop) > 1e-9:
                raise ValueError(f"the stop is never moved further from the price ({atps.NAME}): it is {p.cur_stop:,.2f}; tighten it or exit")
            p.cur_stop = float(stop)
        if target is not None:
            if p.sgn * (target - px) <= 0:
                raise ValueError(f"the target {target:,.2f} is on the wrong side of the price {px:,.2f}")
            p.target = float(target)
        await self._persist(p, cur_stop=p.cur_stop, target=p.target)
        warning = await self._move_live_stop(p)
        await self.event("system", f"{p.symbol}: changed by hand: stop {p.cur_stop:,.2f}, target {p.target:,.2f}", p.underlying)
        out = {"stop": p.cur_stop, "target": p.target}
        if warning:  # the engine watches its own stop; the one resting at Upstox is still the old one
            out["warning"] = f"the stop order at Upstox was not moved ({warning}); this trader still exits at the new stop itself"
        return out

    async def modify_order(self, order_id: str, limit: float) -> dict:
        plan = self.pending.get(order_id)
        if plan is None:
            raise KeyError("no such waiting order")
        if plan.get("trigger") is not None:
            raise ValueError("a stop entry waits for the confirmation candle's high (low for a sale): cancel it rather than move it")
        side = plan["side"]
        if not ((side == "long" and limit >= plan["stop"] and limit > 0) or (side == "short" and limit <= plan["stop"])):
            raise ValueError("the limit must stay on the right side of the stop")
        new = round(float(limit), 2)
        pb = self.broker_of(plan.get("broker"))
        if pb.live and plan.get("broker_order_id"):  # Upstox first: the order here changes only once it changed there
            try:
                await pb.modify(plan["broker_order_id"], qty=plan["qty"], price=new, order_type="limit")
            except BrokerError as exc:
                raise NotDone(f"Upstox did not change the order ({exc}); it still waits at ₹{plan['limit']:,.2f}") from None
        plan["limit"] = new
        plan["req"].limit_price = new
        await self._update_order(order_id, limit_price=plan["limit"], reason=f"limit changed to {plan['limit']:,.2f}")
        await self.event("order", f"{plan['label']}: limit changed to ₹{plan['limit']:,.2f}", plan["sym"], {"order_id": order_id})
        return {"limit": plan["limit"]}

    async def reconcile(self) -> dict:
        """The book against the record (and the broker, with real orders): positions the database holds open but this
        engine does not are taken back; the reverse are dropped; a broker that disagrees stops new trades."""
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode,
                                                                  db.TradingTrade.status == "open"))).scalars().all()
        rows = [r for r in rows if r.timeframe != "1d"]  # swing positions: the swing desk holds them, not this intraday book
        ids = {r.id for r in rows}
        fixed = []
        new_rows = [r for r in rows if r.id not in self.positions]
        defs = await self._defs_of([r.strategy_id for r in new_rows]) if new_rows else {}
        for r in new_rows:
            if r.id not in self.positions:
                self.positions[r.id] = pos_from_row(r, defs.get(r.strategy_id))
                fixed.append(f"{r.symbol}: open in the record, taken back")
        for pid in [k for k in self.positions if k not in ids]:
            p = self.positions[pid]
            if p.track.get("closing"):
                # Its exit was decided here and its record says closed (the write went through, its answer did not):
                # booked now, once, with its own figures, instead of being dropped uncounted.
                if await self._book_close(p):
                    fixed.append(f"{p.symbol}: closed in the record, booked")
                continue
            fixed.append(f"{p.symbol}: closed in the record, dropped")
            del self.positions[pid]
        out = {"checked": len(rows), "fixed": fixed}
        real = [p for p in self.positions.values() if p.track.get("broker") == "upstox"]
        if real or self.broker().live:  # what is held at Upstox, against this trader's real positions only
            brk = self.broker_of("upstox")
            try:
                held = await brk.positions() or []
            except BrokerError as exc:
                out["broker"] = f"could not be read: {exc}"
                held = None
            if held is not None:
                at_broker: Dict[str, int] = {}
                for h in held:
                    if (h.get("product") or "I") == "I":  # the engine's orders are intraday ("I"); delivery holdings are not its
                        at_broker[h["instrument_key"]] = at_broker.get(h["instrument_key"], 0) + int(h["qty"] or 0)
                # The account is shared: its quantity is checked against every live trader's real positions together.
                want = {k: self._real_net(k) for k in {p.trade_key for p in real}}
                now_diff = {k: f"{k}: broker {at_broker.get(k, 0)}, engine (all traders) {v}" for k, v in want.items() if at_broker.get(k, 0) != v}
                # An order on its way (this trader's or another's) shows as a difference for a moment: one counts when it is
                # still there at the next reconcile (60 s later).
                diff = [txt for k, txt in now_diff.items() if k in self._mismatch]
                self._mismatch = set(now_diff)
                out["broker_mismatch"] = diff
                if len(diff) < len(now_diff):
                    out["broker_checking"] = [txt for k, txt in now_diff.items() if txt not in diff]
                if diff:
                    await self.gov.trip(f"reconciliation {self.agent_id[:8]}", "the broker's positions differ from the engine's: " + "; ".join(diff[:3]),
                                        60, scope=self.agent_id)
        if fixed:
            await self.event("system", "Reconciled: " + "; ".join(fixed[:5]))
        self.state["reconciled"] = {"at": time.time(), **{k: v for k, v in out.items() if k != "checked"}}
        return out

    async def _protective_stop(self, p: Pos) -> None:
        """A real position's stop-loss order resting at Upstox (its own broker), in case this backend stops watching."""
        brk = self.broker_of(p.track.get("broker"))
        if not brk.live:
            return
        req = OrderRequest(idem=f"stop:{p.id}:{len(p.track.get('stops') or [])}", purpose="stop", symbol=p.symbol, instrument_key=p.trade_key,
                           side="sell" if p.exec_side == "long" else "buy", qty=p.qty, order_type="stop", trigger_price=round(p.cur_stop, 2), lot=p.lot, product="I")
        try:
            res = await brk.place(req)
        except BrokerError as exc:
            await self.event("error", f"{p.symbol}: the protective stop order failed ({exc}); the engine watches the stop itself", p.underlying)
            return
        rid = await self._record_order(req, res, trade_id=p.id, broker=brk.name)
        if res.broker_order_id and res.status in ("open", "partial"):
            p.track["stop_order"] = res.broker_order_id
            p.track["stop_record"] = rid
            p.track.setdefault("stops", []).append(res.broker_order_id)  # every one placed (a new one after a failed exit)
            await self._persist(p)  # kept for a restart: recover() leaves it resting
        else:
            await self.event("error", f"{p.symbol}: the protective stop order was {res.status} ({res.note}); the engine watches the stop itself", p.underlying)

    async def _move_live_stop(self, p: Pos) -> Optional[str]:
        """The resting stop order moved to the position's stop (and its quantity). The reason when Upstox refused."""
        oid = p.track.get("stop_order")
        brk = self.broker_of(p.track.get("broker"))
        if not oid or not brk.live:
            return None
        try:
            await brk.modify(oid, qty=p.qty, trigger=round(p.cur_stop, 2), order_type="stop")
        except BrokerError as exc:
            await self.event("error", f"{p.symbol}: moving the stop order at the broker failed ({exc})", p.underlying)
            return str(exc)
        return None

    async def _flatten_live(self, req: OrderRequest, qty: int, why: str, brk=None) -> bool:
        """Shares a real entry left that must not be held (filled past the stop, part of a limit cancelled as trading
        stopped, a limit that filled while the backend was down): sold (or bought back) at once at the same broker.
        False, with the trader's new trades stopped, when Upstox did not take all of them back."""
        brk = brk or self.broker_of("upstox")
        back = OrderRequest(idem=f"flatten:{req.idem}"[:200], purpose="exit", symbol=req.symbol, instrument_key=req.instrument_key,
                            side="sell" if req.side == "buy" else "buy", qty=qty, lot=req.lot, product=req.product)
        try:
            res = await brk.settle(await brk.place(back))
        except BrokerError as exc:
            res = OrderResult("failed", note=str(exc))
        await self._record_order(back, res, broker=brk.name)
        if int(res.filled_qty or 0) < qty:
            left = qty - int(res.filled_qty or 0)
            await self.gov.trip(f"unprotected {self.agent_id[:8]}", f"{req.symbol}: {why}; {left} of {qty} could not be closed again ({res.note or res.status}): "
                                "close them in Upstox", 375, scope=self.agent_id)
            await self.event("risk", f"{req.symbol}: {why}; {left} of {qty} could NOT be closed again at Upstox ({res.note or res.status}): close them in Upstox. "
                             "No new trades until then", None)
            return False
        await self.event("risk", f"{req.symbol}: {why}; closed again at once", None)
        return True

    # --- events, news shocks, correlation, the market's ML read --------------------------------------------------------

    async def _ext_get(self, key: tuple, ttl: float, fn) -> Any:
        """Cached for ttl seconds; an unknown answer (a failed lookup) only for EXT_RETRY, so it is asked again soon."""
        hit = self._ext.get(key)
        if hit and time.time() - hit[0] < (ttl if hit[1] is not None else min(ttl, EXT_RETRY)):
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

    def _rel_strength(self, tg: dict, side: str) -> Optional[float]:
        """A stock's change today against the Nifty's, in the trade's direction (%): + = moving the trade's way more than the market."""
        row = tg.get("row") or {}
        ch, nc = row.get("change_pct"), self.scan_info.get("nifty_change_pct")
        if tg.get("kind") != "stock" or ch is None or nc is None:
            return None
        return (1 if side == "long" else -1) * (float(ch) - float(nc))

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
        raw = self._array(nkey)
        bars = resample(raw, 5, self.view.now(), keep=MODEL_BARS, lag=LIVE_LAG, done=float(raw[-1][0]) if len(raw) else None)
        if len(bars) < 200:
            return
        body = body_of("NIFTY", bars.tolist())
        tail = body_of("NIFTY", bars[-KEPT_FIT_BARS:].tolist())
        ml = self.services.ml
        out: dict = {"at": time.time(), "errors": {}}
        async with self._ml_gate:
            try:
                rg = await self._kept_or_fit(out, "hmm", lambda cid: ml.regime_score(cid, tail, 20), lambda: ml.regime(body, 2))
                if rg.get("loglik_per_bar") is not None:
                    out["regime_loglik_per_bar"] = rg["loglik_per_bar"]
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
                an = await self._kept_or_fit(out, "isolation_forest", lambda cid: ml.anomaly_score(cid, tail, 20), lambda: ml.anomaly(body, 20))
                if an.get("flag_rate") is not None:
                    out["anomaly_flag_rate"] = an["flag_rate"]
                out["anomaly_score"] = an.get("latest_score")
                out["anomaly"] = bool(an.get("is_anomaly"))
            except Exception as exc:  # noqa: BLE001
                out["errors"]["anomaly"] = str(exc)[:160]
            try:
                vo = await self._kept_or_fit(out, "garch", lambda cid: ml.volatility_score(cid, tail, 6, 252 * 75), lambda: ml.volatility(body, 6, 252 * 75))
                if vo.get("qlike"):
                    out["garch_qlike"] = vo["qlike"]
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
        """Every open position closed now, swing holdings too, and every waiting order cancelled. A real position is
        closed at Upstox (its own broker, though the kill switch shuts the gates for new real entries). The number
        really closed: what Upstox did not fill stays open, is tried again while the kill switch is on, and is told."""
        self.killed = True
        for oid in list(self.pending):
            await self.cancel_order(oid, "kill switch")
        n = await self.swing.close_all("kill switch", self.view.now()) if not self.replay else 0
        if self.positions:
            keys = list({p.trade_key for p in self.positions.values()} | {p.watch_key for p in self.positions.values()})
            try:
                quotes = await self.view.quotes(keys)
            except Exception:  # noqa: BLE001 - closed at the last prices seen
                quotes = {}
            for p in list(self.positions.values()):
                try:
                    if await self.close(p, "kill switch", self.view.now(), quotes, urgent=True):
                        n += 1
                except Exception as exc:  # noqa: BLE001 - one position's failure must not keep the others open
                    logger.exception("kill switch: closing %s failed", p.id)
                    self.last_error = f"kill switch, {p.symbol}: {type(exc).__name__}: {exc}"[:300]
        left = self.stuck()
        if left:
            await self.event("risk", f"Kill switch: {len(left)} position(s) or order(s) still open at Upstox ("
                             + "; ".join(f"{x['symbol']}: {x['why']}" for x in left[:3]) + "). Tried again while the kill switch is on", None)
        self._save(force=True)
        return n

    def stuck(self) -> List[dict]:
        """What is still open after a kill or stop: positions not closed and real limit orders not cancelled yet."""
        out = [{"symbol": p.symbol, "trade_id": p.id, "why": p.track.get("exit_error") or p.track.get("close_error") or "not closed yet"}
               for p in self.positions.values()]
        out += [{"symbol": x["label"], "order_id": oid, "why": x.get("cancel_error") or "not cancelled yet"} for oid, x in self.pending.items()]
        return out

    async def recover(self) -> None:
        """After a restart: positions of an earlier day (the backend was down at 15:20) are closed as that day's
        square-off would have closed them (the 1-minute bars, gaps.py) and flagged; today's are managed again.
        Orders left working: paper ones expire (a resting paper limit lived in memory). Real ones are read at Upstox
        first (_recover_real): a protective stop of a position managed again keeps resting there."""
        today = ist_date(self.view.now())
        real: List[dict] = []
        try:
            async with db.sessions()() as s:
                left = (await s.execute(select(db.TradingOrder).where(db.TradingOrder.agent_id == self.agent_id, db.TradingOrder.mode == self.mode,
                                                                      db.TradingOrder.status.in_(["open", "pending", "partial"])))).scalars().all()
                for o in left:
                    if o.broker_order_id and o.broker != "paper":
                        day = ist_date(db.aware(o.created_at).timestamp()) if o.created_at else today
                        if day < today:  # a DAY order of an earlier day ended with that day at the exchange (Upstox's order book is the day's)
                            o.status, o.reason = "expired", f"a day order of {day.isoformat()}: it ended with that day at the exchange"
                            continue
                        real.append({"id": o.id, "broker_order_id": o.broker_order_id, "purpose": o.purpose, "trade_id": o.trade_id, "symbol": o.symbol,
                                     "instrument_key": o.instrument_key, "side": o.side, "qty": o.qty, "idem": o.idem_key})
                        continue
                    o.status, o.reason = "expired", "the backend restarted while it waited"
                await s.commit()
        except Exception:  # noqa: BLE001
            logger.exception("could not expire waiting orders")
        for o in real:
            try:
                await self._recover_real(o, today)
            except Exception:  # noqa: BLE001 - one order's trouble must not stop the others
                logger.exception("could not recover a real order")
        late = [p for p in self.positions.values() if ist_date(p.entry_ts) < today]
        # A real one is not sent again: Upstox squares off intraday positions itself (an order now would open the opposite
        # position). Its price is Upstox's own, from that day's trade history, when the trades there match (equity);
        # positions of one instrument, day and side are matched together.
        found: Dict[tuple, Optional[float]] = {}
        groups: Dict[tuple, int] = {}
        for p in late:
            if p.track.get("broker") == "upstox":
                g = (p.trade_key, ist_date(p.entry_ts), p.exec_side, p.instrument)
                groups[g] = groups.get(g, 0) + p.qty
        for g, need in groups.items():
            found[g] = await self._outside_earlier(self.broker_of("upstox"), g[0], g[3], "sell" if g[2] == "long" else "buy", g[1], need)
        for p in late:
            day = ist_date(p.entry_ts).isoformat()
            if p.track.get("broker") != "upstox":
                # Not at today's price: the square-off (or a stop or target before it) of its own day, from the 1-minute
                # bars; booked for now at the last price seen when they cannot be read, and priced again later (gaps.py).
                await self.close(p, "square-off 15:20 (the backend was down)", self.view.now(), {})
                await self.event("risk", f"{p.symbol} was still open from {day} (the backend was down at 15:20): closed as that day's square-off "
                                 "would have closed it, from Upstox's 1-minute bars", p.underlying)
                continue
            px = found.get((p.trade_key, ist_date(p.entry_ts), p.exec_side, p.instrument))
            if px is not None:
                await self.close(p, "square-off by Upstox (the backend was down)", self.view.now(), {},
                                 done_at=(px, f"Upstox's own square-off on {day}, at its trade price (Upstox's trade history)"))
                await self.event("risk", f"{p.symbol} (real) was still open from {day} (the backend was down at 15:20): Upstox squared it off itself; "
                                 f"booked at its trade price ₹{px:,.2f} from Upstox's trade history", p.underlying)
                continue
            await self.close(p, "square-off 15:20 (the backend was down)", self.view.now(), {}, no_order=True)
            await self.event("risk", f"{p.symbol} (real) was still open from {day} (the backend was down at 15:20): Upstox squares off intraday "
                             "positions itself, so no order was sent now. Its trades could not be matched in Upstox's trade history"
                             + (" (it names no instrument for F&O trades)" if p.instrument != "equity" else "")
                             + ", so the price is the estimate from the 1-minute bars: check it in Upstox's contract note", p.underlying)
        if self.positions:
            await self.event("system", f"Resumed after a restart: managing {len(self.positions)} open position(s)")

    async def _recover_real(self, o: dict, today: date) -> None:
        """A real order left working when the backend stopped, read at Upstox before anything is done with it:
        - a protective stop of a position managed again today: kept resting (found filled: that was the position's exit;
          found cancelled or rejected: a new one is placed);
        - a resting limit entry: cancelled; what filled of it while the backend was down is sold again at once (its plan
          was in memory and is lost);
        - an exit or part exit: cancelled for the rest; what filled is booked on its position;
        - anything else (an older stop): cancelled; a fill found is booked on its position.
        Orders of an earlier day are not read here: they ended with their day (recover marks them expired)."""
        brk = self.broker_of("upstox")
        now = self.view.now()
        p = self.positions.get(o["trade_id"]) if o["trade_id"] else None
        today_pos = p is not None and ist_date(p.entry_ts) >= today
        if o["purpose"] == "stop" and today_pos and p.track.get("stop_order") in (None, o["broker_order_id"]):
            p.track["stop_order"] = o["broker_order_id"]
            try:
                st = await brk.status(o["broker_order_id"])
            except BrokerError as exc:
                await self.event("error", f"{p.symbol}: its stop order at Upstox could not be read after the restart ({exc}); it is left resting there", p.underlying)
                return
            if st.status in ("open", "partial"):
                p.track["stop_record"] = o["id"]
                return  # still protecting the position: left as it is
            await self._update_order(o["id"], status=st.status, filled_qty=st.filled_qty or 0, avg_price=st.avg_price,
                                     reason=f"{st.note or st.status} (read after a restart)")
            p.track.pop("stop_order", None)
            if st.status == "filled" and st.avg_price and int(st.filled_qty or 0) >= p.qty:
                await self.close(p, "stop (filled at Upstox while the backend was down)", now, {},
                                 done_at=(float(st.avg_price), "its stop order filled at Upstox while the backend was down"))
                return
            if st.filled_qty and st.avg_price:
                await self._book_part(p, int(st.filled_qty), float(st.avg_price), "its stop order filled in part at Upstox while the backend was down", now)
            if self.cfg.execution.protective_stop and p.instrument != "option" and not p.track.get("closing"):
                await self._protective_stop(p)  # never for a position already out whose record is still to be saved (closing)
            return
        try:
            st = await brk.settle(OrderResult("open", broker_order_id=o["broker_order_id"]))
        except BrokerError as exc:
            st = OrderResult("open", broker_order_id=o["broker_order_id"], note=f"could not be read or cancelled at Upstox ({exc})")
        if st.status == "open":
            await self._update_order(o["id"], reason=f"{st.note} after a restart: check it in Upstox")
            await self.gov.trip(f"unsettled order {self.agent_id[:8]}", f"{o['symbol']}: an order left working at a restart {st.note}", 375, scope=self.agent_id)
            await self.event("error", f"{o['symbol']}: an order left working when the backend stopped {st.note}; no new trades until it is checked in Upstox", None)
            return
        got = int(st.filled_qty or 0)
        await self._update_order(o["id"], status="filled" if st.status == "filled" else "expired", filled_qty=got, avg_price=st.avg_price,
                                 reason=("the backend restarted while it waited" + (f"; {got} filled before" if got else "")))
        if not got or not st.avg_price:
            return
        if o["purpose"] == "entry":
            req = OrderRequest(idem=o["idem"], purpose="entry", symbol=o["symbol"], instrument_key=o["instrument_key"], side=o["side"], qty=got)
            await self._flatten_live(req, got, f"a limit entry filled {got} while the backend was down (its plan was lost in the restart)", brk)
        elif o["purpose"] in ("exit", "partial", "stop") and p is not None:
            what = "stop" if o["purpose"] == "stop" else "exit"
            if got >= p.qty:
                await self.close(p, f"{what} (filled at Upstox while the backend was down)", now, {},
                                 done_at=(float(st.avg_price), f"its {what} order filled at Upstox while the backend was down"))
            else:
                await self._book_part(p, got, float(st.avg_price), f"its {what} order filled in part at Upstox while the backend was down", now)
                await self._move_live_stop(p)

    # --- the end of the day ----------------------------------------------------------------------------------------------

    async def end_of_day(self, day: date) -> dict:
        shadows = await self.resolve_shadows()  # first: what the signals not taken would have done
        await self.after_exits(day)
        try:
            await self._track_models(day)
        except Exception:  # noqa: BLE001 - the day's report never waits on the models' track
            logger.exception("scoring today's model calls failed")
        start = datetime(day.year, day.month, day.day, tzinfo=IST).astimezone(timezone.utc)
        async with db.sessions()() as s:
            trades = (await s.execute(select(db.TradingTrade).where(
                db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.entry_time >= start,
                db.TradingTrade.entry_time < start + timedelta(days=1)))).scalars().all()
        closed = [t for t in trades if t.status == "closed"]
        rej = Counter(d.get("stage") for d in self.decisions if d.get("result") == "rejected" and ist_date(d["at"]) == day)
        reasons = Counter(d.get("reason") for d in self.decisions if d.get("result") == "rejected" and ist_date(d["at"]) == day)
        wrong = Counter(w for t in closed for w in ((t.review or {}).get("wrong") or []))
        right = Counter(w for t in closed for w in ((t.review or {}).get("right") or []))
        start_eq = float(self.state.get("day_start_equity") or self.cfg.risk.capital)
        end_eq = self.equity()
        rep = {
            "day": day.isoformat(), **trade_figures(trades), "signals": sum(1 for d in self.decisions if ist_date(d["at"]) == day),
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
            row.start_equity, row.end_equity, row.report = round(start_eq, 2), round(end_eq, 2), store.clean(rep)  # the start moves with a capital change
            await s.commit()
        await self.event("system", f"Day closed: {rep['trades']} trades, net {'+' if (rep['net'] or 0) >= 0 else '−'}₹{abs(rep['net'] or 0):,.0f}"
                         + (f", win rate {rep['win_rate']:.0%}" if rep["win_rate"] is not None else ""), data={"report": rep})
        # Learning pass: proposals and the trade-outcome model's check.
        await self.relearn()
        await self.learning_pass()
        if self.use_llm and self.cfg.llm_mode != "off":
            await self.daily_review(day, rep)
        return rep

    async def after_exits(self, day: date) -> int:
        """Today's trades closed at their target, followed to the end of the day: how much further (in R) the price went
        after the exit. More than 1R adds the lesson that a trailing exit would have kept more."""
        start = datetime(day.year, day.month, day.day, tzinfo=IST).astimezone(timezone.utc)
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingTrade).where(
                db.TradingTrade.agent_id == self.agent_id, db.TradingTrade.mode == self.mode, db.TradingTrade.status == "closed",
                db.TradingTrade.timeframe != "1d", db.TradingTrade.exit_time >= start, db.TradingTrade.exit_time < start + timedelta(days=1)))).scalars().all()
        rows = [t for t in rows if (t.exit_reason or "").startswith("target") and t.exit_time is not None]
        if not rows:
            return 0
        bars_by: Dict[str, Any] = {}
        n = 0
        for t in rows:
            if t.watch_key not in bars_by:
                try:
                    bars_by[t.watch_key] = await self.view.bars(t.watch_key)
                except Exception:  # noqa: BLE001 - those trades get no after-exit measure
                    bars_by[t.watch_key] = None
            after = after_exit_r(t, bars_by[t.watch_key])
            if after is None:
                continue

            def change(rec, after=after) -> dict:  # on the record as it is when written: nothing of a newer write is lost
                rv = dict(rec.review or {})
                rv["after_exit_r"] = after
                lesson = f"The move went on another {after:.1f}R after the target: a trailing exit would have kept more"
                if after > 1 and lesson not in (rv.get("lessons") or []):
                    rv["lessons"] = list(rv.get("lessons") or []) + [lesson]
                return {"review": store.clean(rv), "track": store.clean({**dict(rec.track or {}), "after_exit_r": after})}

            if await self._amend_closed(t, change):
                n += 1
        return n

    async def resolve_shadows(self) -> dict:
        """Every signal the agent did not take (rejected after its stop and target were known) is followed through the
        1-minute bars after it, with the same stop, target and holding limit: did it reach the target first? These
        shadow outcomes go into the learning record with less weight, so the agent does not learn only from the trades
        it chose (and can see what its filters cost or saved)."""
        todo, self._shadows = self._shadows, []
        if not self.learn:  # the shadow-only strategies' would-be trades are still recorded (governance), nothing is learnt
            todo = [sh for sh in todo if sh.get("stage") == "shadow"]
        if not todo:
            return {"signals": 0}
        bars_by: Dict[str, Any] = {}
        for key in {sh["key"] for sh in todo} | {sh["option"]["key"] for sh in todo if sh.get("option") and sh.get("stage") == "shadow"}:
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
            opt = None
            if sh.get("option") and sh.get("stage") == "shadow":
                opt = option_shadow_outcome(sh, bars_by.get(sh["option"]["key"]))
                stats["option priced" if opt else "option not priced"] += 1
            stats["target first" if label else "not target first"] += 1
            stats[f"saved by {sh['stage']}" if r < 0 else f"missed by {sh['stage']}"] += 1
            out.setdefault(sh["strategy"], []).append({
                "strategy": sh["strategy"], "side": sh["side"], "regime": sh.get("regime"), "snapshot": sh.get("snapshot"), "models": sh.get("models"),
                "symbol": sh["symbol"], "sector": sh.get("sector"), "r": round(r, 4), "label_target_first": label, "exit_reason": reason,
                "day": ist_date(sh["entry_ts"]).isoformat(),
                "timeframe": sh.get("timeframe"), "entry_minute": sh.get("entry_minute"), "rr": sh.get("rr"), "cost_r": sh.get("cost_r"),
                "moved": moved, "rejected_at": sh["stage"], "rejected_why": str(sh.get("reason"))[:200], "version": sh.get("version"), "stop_check": sh.get("stop_check"),
                "mode": self.mode,  # a replay's shadows are replaced when the same day is replayed again
                **({"option_symbol": sh["option"].get("symbol"), "option_entry": sh["option"].get("entry"), "option_gross_r": round(opt[0], 4) if opt else None,
                    "option_cost_r": None if sh["option"].get("cost_r") is None else round(float(sh["option"]["cost_r"]), 4),
                    "option_exit_reason": opt[1] if opt else None, "option_exit": opt[2] if opt else None} if sh.get("option") and sh.get("stage") == "shadow" else {}),
                **({"setups": sh["setups"]} if sh.get("setups") is not None else {}),
            })
        for sid, rows in out.items():
            if self.learn:
                await store.add_samples(rows, "shadow", sid, self.agent_id)
            watched = [r for r in rows if r["rejected_at"] == "shadow"]
            if watched and not self.replay:
                await store.add_shadow_trades(self.cache, sid, self.agent_id, watched)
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
            note = str(data["note"])[:800]
            async with db.sessions()() as s:
                t = await s.get(db.TradingTrade, trade_id)
            # only into the closed record as it is when written (a price put right meanwhile, say, is kept)
            await self._amend_closed(t, lambda rec: {"review": {**(rec.review or {}), "llm_note": note}})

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
                "max_hold": int(self._hold_of(p)), "margin": _r(p.margin), "qty0": p.track.get("qty0") or p.qty,
                "plan": {**(p.track.get("health") or {}), "grade": (p.track.get("plan") or {}).get("grade"),
                         "target_r": _r(abs(p.target - p.watch_entry) / p.risk_w, 2), "stop_r": _r(p.sgn * (p.cur_stop - p.watch_entry) / p.risk_w, 2),
                         "last": (p.track.get("manage") or [None])[-1]},
                "partials": p.track.get("partials") or [], "scale_out": p.sd.scale_out.model_dump() if p.sd and p.sd.scale_out.enabled else None,
                "stop_order": bool(p.track.get("stop_order")),
                "broker": p.track.get("broker") or "paper", "exit_error": p.track.get("exit_error"),  # a real exit Upstox did not fill (yet)
                "closing": ({"reason": p.track["closing"].get("reason"), "price": p.track["closing"].get("price"), "error": p.track.get("close_error")}
                            if p.track.get("closing") else None),  # out, its record not saved yet (saved at the next look)
            })
        pending = [{"order_id": oid, "symbol": x["label"], "underlying": x["sym"], "strategy": x["row"].name, "side": x["side"], "qty": x["qty"],
                    "limit": x["limit"], "stop": x["stop"], "target": x["target"], "placed": x["placed"], "expires": x["expires"], "trigger": x.get("trigger"),
                    "broker": x.get("broker") or "paper", "filled": x.get("filled") or 0, "cancel_error": x.get("cancel_error")}
                   for oid, x in self.pending.items()]
        waiting = [{"symbol": c["label"], "underlying": c["sym"], "strategy": c["row"].name, "side": c["side"], "expected_r": c["rank"]["value"],
                    "win_chance": c["rank"]["p"], "basis": c["rank"]["src"], "grade": c["rank"].get("grade"), "target_r": c["rank"]["k"],
                    "why": c.get("why_waiting"), "since": c.get("since"), "until": c.get("expires")}
                   for c in sorted(self._waiting.values(), key=lambda c: -c["rank"]["value"])]
        brk = self.broker()
        return {
            "mode": self.mode, "paused": self.paused, "killed": self.killed, "now": self.view.now(), "waiting": waiting,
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
            "last_error_at": self.__dict__.get("last_error_at"),
            "pending": pending, "broker": {**brk.describe(), **self.gov.live_status(self.agent_id, self.cfg.execution.broker)},
            "price_feed": self.view.feed_state() if hasattr(self.view, "feed_state") else None, "speed": self.speed(),
            "trading_blocked": self.gov.block(self.agent_id, self.view.now()), "caution": self.gov.caution(self.agent_id)[1],
            "reconciled": self.state.get("reconciled"), "swing": self.swing.snapshot(),
            "settings_problems": dict(self.settings_problems),  # saved settings not usable as saved (the default is used)
        }
