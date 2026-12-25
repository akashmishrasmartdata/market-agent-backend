"""
The backend's own database, MongoDB Atlas (app/mongo.py; MONGODB_URL, see config): agents, schedules,
conversations, the LLM spend, every prediction made (so it can be checked later against what happened), alerts,
the paper portfolios and the autonomous trading agents (trading_*). It is separate from the SmartAgentic platform's database on purpose.

The models below are the schema: each one is a MongoDB collection, its indexes are made at start, a missing database
or collection is made at start too (init_db), and a field added later is simply missing (None) in older documents.
SQLAlchemy only describes the models and builds the statements that app/mongo.py runs on MongoDB: no SQL database.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import AsyncIterator, Optional

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from . import config


def new_id() -> str:
    return str(uuid.uuid4())


def now() -> datetime:
    return datetime.now(timezone.utc)


def aware(dt: Optional[datetime]) -> Optional[datetime]:
    """MongoDB gives datetimes back without their timezone; every datetime stored here is UTC."""
    return dt if dt is None or dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


class Base(DeclarativeBase):
    pass


class Agent(Base):
    __tablename__ = "agents"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    # The whole design (goal, role + skills, instructions, guardrails, budget, rules, watchlist, requirements):
    # app.agent.types.AgentDefinition, validated on every write.
    definition: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="active")  # active | paused
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class Schedule(Base):
    __tablename__ = "schedules"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(200))
    cron: Mapped[str] = mapped_column(String(100))
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata")
    task: Mapped[str] = mapped_column(Text)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    next_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    last_run_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_status: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    last_conversation_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    # Claimed by a worker until this time, so two backends never run the same schedule twice.
    claimed_until: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # Where each run's answer is also sent: telegram | email | whatsapp (it is always in the dashboard's alerts).
    notify: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)


class Conversation(Base):
    __tablename__ = "conversations"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    channel: Mapped[str] = mapped_column(String(20), default="web")  # web | api | schedule
    title: Mapped[str] = mapped_column(String(200), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Message(Base):
    __tablename__ = "messages"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    conversation_id: Mapped[str] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(20))  # user | assistant
    content: Mapped[str] = mapped_column(Text)
    # Assistant turns: the steps run (skill, inputs, ok, ms, summary), the structured report if one was made.
    trace: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    report: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)


class Spend(Base):
    __tablename__ = "llm_spend"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    conversation_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    purpose: Mapped[str] = mapped_column(String(40), default="turn")  # turn | builder | sentiment
    provider: Mapped[str] = mapped_column(String(20))
    model: Mapped[str] = mapped_column(String(80))
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_read_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cache_write_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)


class Prediction(Base):
    """Every forecast the agents give, kept to be checked once its date has passed (the track record)."""

    __tablename__ = "predictions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    symbol: Mapped[str] = mapped_column(String(40))
    made_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    as_of: Mapped[date] = mapped_column(Date)  # the last candle the forecast read
    horizon_days: Mapped[int] = mapped_column(Integer)
    target_date: Mapped[date] = mapped_column(Date, index=True)
    last_close: Mapped[float] = mapped_column(Float)
    likely: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    prob_up: Mapped[float] = mapped_column(Float)
    direction: Mapped[str] = mapped_column(String(20))  # bullish | bearish | sideways
    confidence: Mapped[str] = mapped_column(String(10))  # low | medium | high
    signal: Mapped[str] = mapped_column(String(60))
    models: Mapped[dict] = mapped_column(JSON)
    actual_close: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    evaluated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    outcome: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


Index("ix_predictions_symbol_made", Prediction.symbol, Prediction.made_at)


class ValidationRun(Base):
    """A walk-forward check of the models over many instruments and horizons (app/validation.py)."""

    __tablename__ = "validation_runs"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    status: Mapped[str] = mapped_column(String(20), default="running")  # running | done | failed
    params: Mapped[dict] = mapped_column(JSON)
    progress: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    report: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

class AlertRule(Base):
    """'Tell me when Nifty crosses 26,000': checked on every live trade (app/alerts.py)."""

    __tablename__ = "alert_rules"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200), default="")
    symbol: Mapped[str] = mapped_column(String(40), index=True)
    metric: Mapped[str] = mapped_column(String(20), default="price")  # price | change_pct (today's change)
    direction: Mapped[str] = mapped_column(String(10), default="above")  # above (crosses up) | below (crosses down) | cross (either)
    level: Mapped[float] = mapped_column(Float)
    channels: Mapped[list] = mapped_column(JSON, default=list)  # telegram | email | whatsapp; the dashboard always
    repeat: Mapped[str] = mapped_column(String(10), default="once")  # once (switches off after) | every (each new crossing)
    cooldown_minutes: Mapped[int] = mapped_column(Integer, default=30)
    note: Mapped[str] = mapped_column(Text, default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    last_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # the value at the last check
    last_value_day: Mapped[Optional[date]] = mapped_column(Date, nullable=True)  # its trading day (change_pct starts at 0 each day)
    last_fired_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    fire_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AlertEvent(Base):
    """One alert that went off, a scheduled report, or a channel test: the dashboard's notifications."""

    __tablename__ = "alert_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    rule_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    kind: Mapped[str] = mapped_column(String(20), default="price")  # price | report | test | portfolio
    symbol: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    title: Mapped[str] = mapped_column(String(300))
    body: Mapped[str] = mapped_column(Text, default="")
    value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    deliveries: Mapped[dict] = mapped_column(JSON, default=dict)  # channel -> sent | not set up | failed: why
    read: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)


class Portfolio(Base):
    """A paper portfolio: virtual cash, bought and sold at live prices (app/paper.py). kind 'signals' follows the
    agents' actionable signals by itself, so what they would really have made shows up."""

    __tablename__ = "paper_portfolios"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    kind: Mapped[str] = mapped_column(String(20), default="manual")  # manual | signals
    starting_cash: Mapped[float] = mapped_column(Float)
    cash: Mapped[float] = mapped_column(Float)
    settings: Mapped[dict] = mapped_column(JSON, default=dict)
    benchmark_start: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # the Nifty 50 when it was made
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Position(Base):
    __tablename__ = "paper_positions"
    __table_args__ = (UniqueConstraint("portfolio_id", "symbol", name="uq_paper_position"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    portfolio_id: Mapped[str] = mapped_column(ForeignKey("paper_portfolios.id", ondelete="CASCADE"), index=True)
    symbol: Mapped[str] = mapped_column(String(40))
    quantity: Mapped[int] = mapped_column(Integer)
    avg_price: Mapped[float] = mapped_column(Float)  # without charges (they are in the cash and the totals)
    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    exit_on: Mapped[Optional[date]] = mapped_column(Date, nullable=True)  # a signal's position is sold on this day
    signal_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)


class PaperOrder(Base):
    """Every order: filled at the live price while the exchange is open, else pending until the next open."""

    __tablename__ = "paper_orders"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    portfolio_id: Mapped[str] = mapped_column(ForeignKey("paper_portfolios.id", ondelete="CASCADE"), index=True)
    symbol: Mapped[str] = mapped_column(String(40))
    side: Mapped[str] = mapped_column(String(4))  # buy | sell
    quantity: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(12), default="pending", index=True)  # pending | filled | cancelled | rejected
    price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    charges: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    realized_pnl: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # sells: (price - average) x quantity - charges
    source: Mapped[str] = mapped_column(String(10), default="manual")  # manual | signal | exit
    signal: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    note: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    filled_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class TradingAgent(Base):
    """An autonomous intraday paper trader (app/trading/engine.py): its settings (TraderConfig) and its state (the
    day's equity, the kill switch, the regime, the LLM's outlook...). Paper only: nothing reaches a broker."""

    __tablename__ = "trading_agents"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(12), default="stopped")  # stopped | running | paused (watching, no new trades) | killed
    settings: Mapped[dict] = mapped_column(JSON)
    state: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class TradingStrategy(Base):
    """A strategy (app/trading/strategy.py's StrategyDef): a built-in one or the user's own. Shared by the trading agents."""

    __tablename__ = "trading_strategies"
    id: Mapped[str] = mapped_column(String(60), primary_key=True)  # a built-in's key, or a uuid
    name: Mapped[str] = mapped_column(String(200))
    source: Mapped[str] = mapped_column(String(12), default="user")  # builtin | user | words (written from a description)
    definition: Mapped[dict] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(12), default="active")  # active | paused
    status_note: Mapped[str] = mapped_column(Text, default="")
    # Switched on for the auto traders by the owner (Strategies page): on a single-strategy server only these trade.
    # None or False = off (every strategy starts off).
    trading: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    # Where it trades (Strategies page, app/trading/markets.py): {"index": "all" | [ids], "stocks": "all" | [symbols]};
    # None = NIFTY and BANKNIFTY, and every Nifty 500 stock.
    markets: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    backtest: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # the last backtest's score (verdict, trades, avg R...)
    version: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # the TradingStrategyVersion its rules are
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class TradingStrategyVersion(Base):
    """Every set of rules a strategy has had: kept so versions can be compared (rules and backtests) and restored."""

    __tablename__ = "trading_strategy_versions"
    __table_args__ = (UniqueConstraint("strategy_id", "version", name="uq_trading_strategy_version"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    strategy_id: Mapped[str] = mapped_column(String(60), index=True)
    version: Mapped[int] = mapped_column(Integer)
    name: Mapped[str] = mapped_column(String(200))
    definition: Mapped[dict] = mapped_column(JSON)
    why: Mapped[str] = mapped_column(Text, default="")  # created | edited | reset | a learning proposal | restored version n
    backtest: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # its backtest's score, when one was run on these rules
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class TradingTrade(Base):
    """One paper trade, from the decision to the review. idem_key (strategy:symbol:signal bar:side) makes a signal
    trade at most once, whatever restarts or retries happen."""

    __tablename__ = "trading_trades"
    __table_args__ = (UniqueConstraint("agent_id", "mode", "idem_key", name="uq_trading_trade"), Index("ix_trading_trades_agent_status", "agent_id", "status"))
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[str] = mapped_column(String(36), index=True)
    mode: Mapped[str] = mapped_column(String(40), default="live")  # live | replay:<run id>
    idem_key: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(10), default="open")  # open | closed
    strategy_id: Mapped[str] = mapped_column(String(60))
    strategy_name: Mapped[str] = mapped_column(String(200))
    timeframe: Mapped[str] = mapped_column(String(4))
    symbol: Mapped[str] = mapped_column(String(80))  # what is held (RELIANCE, a NIFTY option or future)
    underlying: Mapped[str] = mapped_column(String(40))  # what the signal was on (RELIANCE, NIFTY)
    sector: Mapped[str] = mapped_column(String(120), default="")
    instrument: Mapped[str] = mapped_column(String(10), default="equity")  # equity | future | option
    trade_key: Mapped[str] = mapped_column(String(80))  # Upstox key of what is held
    watch_key: Mapped[str] = mapped_column(String(80))  # Upstox key whose price the stop and target are on
    side: Mapped[str] = mapped_column(String(5))  # long | short (an option is always bought: long = CE, short = PE)
    qty: Mapped[int] = mapped_column(Integer)
    lot: Mapped[int] = mapped_column(Integer, default=1)
    entry_price: Mapped[float] = mapped_column(Float)  # of what is held
    watch_entry: Mapped[float] = mapped_column(Float)  # the watched price at entry
    stop: Mapped[float] = mapped_column(Float)  # on the watched price
    target: Mapped[float] = mapped_column(Float)
    cur_stop: Mapped[float] = mapped_column(Float)
    margin: Mapped[float] = mapped_column(Float, default=0.0)
    risk_rupees: Mapped[float] = mapped_column(Float)
    entry_charges: Mapped[float] = mapped_column(Float, default=0.0)
    entry_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    exit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    exit_time: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    exit_reason: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    gross: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    charges: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    net: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    r: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    track: Mapped[dict] = mapped_column(JSON, default=dict)  # best, mfe_r, mae_r, path, last price while open
    decision: Mapped[dict] = mapped_column(JSON, default=dict)  # why it was taken: signal rules, checks, models, learner, regime, snapshot
    review: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)  # what went right / wrong, lessons
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class TradingEvent(Base):
    """The activity log: scans, signals, rejections and why, entries, exits, risk stops, learning, the LLM."""

    __tablename__ = "trading_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[str] = mapped_column(String(36), index=True)
    mode: Mapped[str] = mapped_column(String(40), default="live")
    kind: Mapped[str] = mapped_column(String(12))  # system | scan | signal | reject | entry | exit | risk | learn | llm | error
    symbol: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    message: Mapped[str] = mapped_column(Text)
    data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)  # market time (a replay's clock)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class TradingDay(Base):
    """A trading day's result and report (deterministic numbers; the LLM's review in hybrid mode)."""

    __tablename__ = "trading_days"
    __table_args__ = (UniqueConstraint("agent_id", "mode", "day", name="uq_trading_day"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[str] = mapped_column(String(36), index=True)
    mode: Mapped[str] = mapped_column(String(40), default="live")
    day: Mapped[date] = mapped_column(Date)
    start_equity: Mapped[float] = mapped_column(Float)
    end_equity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    report: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    llm_review: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class TradingSample(Base):
    """What a closed trade (live, replay) or a backtest trade teaches (app/trading/learning.py): its conditions at
    entry and its result in R after charges."""

    __tablename__ = "trading_samples"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    source: Mapped[str] = mapped_column(String(10), index=True)  # live | replay | backtest
    agent_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    strategy_id: Mapped[str] = mapped_column(String(60), index=True)
    trade_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    data: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)


class TradingOrder(Base):
    """Every order the trade execution engine (app/trading/broker.py) sends: entries, exits, partial exits, resting
    limit entries; placed, modified, cancelled, filled, rejected or failed. Paper orders fill against the live order
    book; a live broker's order keeps its broker id so it can be reconciled. idem_key stops a retry or a restart from
    sending the same order twice."""

    __tablename__ = "trading_orders"
    __table_args__ = (UniqueConstraint("agent_id", "mode", "idem_key", name="uq_trading_order"), Index("ix_trading_orders_agent_status", "agent_id", "status"))
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[str] = mapped_column(String(36), index=True)
    mode: Mapped[str] = mapped_column(String(40), default="live")
    idem_key: Mapped[str] = mapped_column(String(200))
    trade_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True, index=True)
    purpose: Mapped[str] = mapped_column(String(12))  # entry | exit | partial | stop | target
    broker: Mapped[str] = mapped_column(String(12), default="paper")  # paper | upstox
    broker_order_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    symbol: Mapped[str] = mapped_column(String(80))
    instrument_key: Mapped[str] = mapped_column(String(80))
    side: Mapped[str] = mapped_column(String(4))  # buy | sell
    order_type: Mapped[str] = mapped_column(String(8), default="market")  # market | limit | stop | stop_limit
    qty: Mapped[int] = mapped_column(Integer)
    filled_qty: Mapped[int] = mapped_column(Integer, default=0)
    limit_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    trigger_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_price: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(String(12), default="pending")  # pending | open | partial | filled | cancelled | rejected | failed | expired
    reason: Mapped[str] = mapped_column(Text, default="")
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    data: Mapped[dict] = mapped_column(JSON, default=dict)  # what the order is for (the decision it comes from), its history
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)  # market time
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class TradingAudit(Base):
    """The safety and governance engine's audit trail: every control action and settings change (start, pause, stop,
    kill switches, live-trading permission, manual orders, strategy changes), who asked and what changed."""

    __tablename__ = "trading_audit"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    actor: Mapped[str] = mapped_column(String(80), default="dashboard")  # dashboard | system | a circuit breaker
    action: Mapped[str] = mapped_column(String(60))
    target: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)  # agent / strategy id
    detail: Mapped[str] = mapped_column(Text, default="")
    data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


class TradingCache(Base):
    """Slow-changing data kept across restarts: the Nifty 500 list, the day's liquidity figures, model answers."""

    __tablename__ = "trading_cache"
    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class MarketEvent(Base):
    """A dated event that can move prices (app/market/events.py): results, ex-dates, F&O expiries, RBI policy, CPI,
    GDP, the Budget, or the user's own. restrict_*_minutes = the window around it with no new trades (null = none)."""

    __tablename__ = "market_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    kind: Mapped[str] = mapped_column(String(20), index=True)  # results | dividend | split | bonus | board_meeting | expiry | rbi_policy | cpi | gdp | budget | custom
    symbol: Mapped[Optional[str]] = mapped_column(String(40), nullable=True, index=True)  # RELIANCE.NS, ^NSEI; null = market-wide
    day: Mapped[date] = mapped_column(Date, index=True)
    time: Mapped[Optional[str]] = mapped_column(String(5), nullable=True)  # "HH:MM" IST; null = time not known / all day
    title: Mapped[str] = mapped_column(String(300))
    impact: Mapped[str] = mapped_column(String(10), default="medium")  # high | medium | low
    source: Mapped[str] = mapped_column(String(500), default="user")  # a URL, or yahoo | upstox | user
    restrict_before_minutes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    restrict_after_minutes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    restrict_custom: Mapped[bool] = mapped_column(Boolean, default=False)  # the window was set by hand (a refresh keeps it)
    tentative: Mapped[bool] = mapped_column(Boolean, default=False)  # the date is an estimate (not confirmed by the company)
    note: Mapped[str] = mapped_column(Text, default="")
    ext_key: Mapped[Optional[str]] = mapped_column(String(200), nullable=True, unique=True)  # a system event's identity across refreshes
    created_by: Mapped[str] = mapped_column(String(10), default="user")  # system | user
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


class DashboardUser(Base):
    """A person who signs in to the dashboard (app/sessions.py, app/routes/users.py). One of them is the admin (role
    "admin"): made the first time from the server's ADMIN_USERNAME / ADMIN_PASSWORD, then changed only by the admin
    itself (Account in the dashboard, PUT /auth/me). It alone adds, edits, switches on/off and deletes the other users
    (role "user", or missing in older documents). Only an active user can sign in."""

    __tablename__ = "dashboard_users"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    username: Mapped[str] = mapped_column(String(40), unique=True)  # lower case
    name: Mapped[str] = mapped_column(String(100), default="")
    password_hash: Mapped[str] = mapped_column(String(300))  # pbkdf2_sha256$iterations$salt$hash
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    session_version: Mapped[int] = mapped_column(Integer, default=1)  # +1 signs the user out of every browser
    role: Mapped[Optional[str]] = mapped_column(String(10), nullable=True, default="user")  # admin | user (None = user)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    password_changed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, onupdate=now)


_mongo = None


class DatabaseNotSet(RuntimeError):
    pass


def is_mongo() -> bool:
    """Always: MongoDB Atlas is the only database (kept for the callers that still ask)."""
    return True


def mongo():
    """The MongoDB connection (app/mongo.py), made on first use."""
    global _mongo
    if _mongo is None:
        if not config.MONGODB_URL:
            raise DatabaseNotSet(
                "No database: set MONGODB_URL (or MONGODB_URI) to the MongoDB Atlas connection string, in Backend/.env "
                "or the host's environment (e.g. Render -> Environment), and start the backend again."
            )
        from .mongo import MongoStore

        _mongo = MongoStore(config.MONGODB_URL, config.MONGODB_DB, Base)
    return _mongo


def sessions():
    """Opens sessions: `async with db.sessions()() as s`; they run the SQLAlchemy statements on MongoDB (app/mongo.py)."""
    return mongo().session


async def init_db() -> None:
    """Checks the database at start: makes it and its missing collections, then the indexes (app/mongo.py)."""
    await mongo().init()


async def get_session() -> AsyncIterator[AsyncSession]:
    async with sessions()() as session:
        yield session


def database_setup() -> Optional[dict]:
    """The database's name, whether it was already there when the backend started, and the collections that start
    made (init_db); None before init_db ran."""
    return _mongo.setup if _mongo is not None else None


async def ping() -> None:
    """Raises when the database cannot be reached (for /health)."""
    await mongo().ping()


async def dispose() -> None:
    global _mongo
    if _mongo is not None:
        await _mongo.close()
    _mongo = None
