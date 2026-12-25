"""
The risk engine: every trade passes it, in code, with its settings. Nothing else, not the strategies, the learner or
the LLM, can loosen it: they can only make a trade smaller (a size factor of at most 1) or stop it. Each check is
recorded with the trade or the rejection, so the audit trail says exactly why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator


class RiskConfig(BaseModel):
    capital: float = Field(default=1_000_000, ge=10_000, le=1_000_000_000, description="Virtual starting capital, ₹")
    risk_per_trade_pct: float = Field(default=0.5, gt=0, le=5, description="Most a trade may lose at its stop, % of capital")
    max_daily_loss_pct: float = Field(default=2.0, gt=0, le=20, description="New trades stop for the day at this loss, % of the day's starting equity")
    max_open_positions: int = Field(default=5, ge=1, le=50)
    max_position_pct: float = Field(default=10.0, gt=0, le=100, description="Most capital in one position, %")
    max_sector_pct: float = Field(default=25.0, gt=0, le=100, description="Most capital in one sector, %")
    min_rr: float = Field(default=2.0, ge=0.5, le=10, description="Least reward-to-risk at the target, before charges")
    rr_floor: float = Field(default=1.0, ge=0.5, le=10, description="A nearer target than min_rr (down to this) is allowed only when the trade's win chance makes it pay after charges")
    min_edge_r: float = Field(default=0.1, ge=0, le=2, description="Least expected gain after charges, in R, for a target nearer than min_rr")
    max_cost_share: float = Field(default=0.25, gt=0, le=1, description="Charges may take at most this share of the reward at the target")
    max_consecutive_losses: int = Field(default=3, ge=1, le=50, description="After this many losses in a row, no new trades today")
    max_drawdown_pct: float = Field(default=5.0, gt=0, le=50, description="Trading is suspended when equity falls this far below its peak, %")
    max_trades_per_day: int = Field(default=20, ge=1, le=500)
    max_spread_bps: float = Field(default=15, gt=0, le=500)
    stale_quote_seconds: int = Field(default=30, ge=5, le=600, description="No trade on a price older than this")
    revenge_cooldown_minutes: int = Field(default=30, ge=0, le=375, description="No new trade in a stock for this long after a loss in it")
    start_trading: str = "09:20"
    no_new_after: str = "15:10"
    square_off: str = "15:20"
    slippage_bps: float = Field(default=2.0, ge=0, le=100, description="Extra slippage on every fill, on top of the order book")
    allow_short: bool = True
    leverage: bool = Field(default=False, description="Off: a position needs its full value in cash (futures then cannot be afforded)")
    futures_margin_pct: float = Field(default=15.0, gt=0, le=100, description="Margin blocked for futures when leverage is on")
    max_exposure_pct: float = Field(default=150.0, gt=0, le=1000, description="Most total market exposure (the value of everything held), % of capital")
    correlation_limit: float = Field(default=0.75, ge=0.3, le=1.0, description="Two positions moving together at least this much (5-minute returns) count as correlated")
    max_correlated: int = Field(default=2, ge=0, le=50, description="Most open positions in the same direction correlated with a new one; 0 = no check")

    @field_validator("start_trading", "no_new_after", "square_off", mode="before")
    @classmethod
    def _hours_as_text(cls, v):
        """Kept as text whatever was sent or stored (a number, null): whether it is a real HH:MM is checked when it is
        saved (hours_problems, a 400 from the API) and when it is read (minute_of: the default instead), never here, so a
        bad stored value can never stop a trader from loading and managing its open positions."""
        return v if isinstance(v, str) else ("" if v is None else str(v))


@dataclass
class Book:
    """What the risk engine needs to know about the portfolio right now."""

    capital: float  # starting capital + realised net P&L
    equity: float  # capital + open positions' P&L
    day_start_equity: float
    peak_equity: float
    blocked: float  # cash held by open positions
    open: List[dict]  # {symbol, underlying, sector, margin, side, notional}
    trades_today: int
    consecutive_losses: int
    last_loss_at: Dict[str, float]  # underlying -> epoch seconds of its last losing exit
    killed: bool = False
    suspended: Optional[str] = None
    loss_from: Optional[float] = None  # set when the owner resumed after the daily loss limit: today's loss is counted again from here

    def day_loss_base(self) -> float:
        return self.day_start_equity if self.loss_from is None else self.loss_from


@dataclass
class Candidate:
    symbol: str
    underlying: str
    sector: str
    side: str
    entry: float  # expected fill, per unit
    stop: float
    target: float
    margin_per_unit: float  # cash blocked per unit (price, premium or futures margin)
    risk_per_unit: float  # loss per unit at the stop (premium terms for options)
    reward_per_unit: float
    lot: int
    charges_per_unit: float  # round-trip charges per unit
    spread_bps: Optional[float]
    quote_age_s: Optional[float]
    size_factor: float = 1.0  # from the strategy's status, the learner, the LLM's caution: never above 1
    size_notes: List[str] = field(default_factory=list)
    notional_per_unit: Optional[float] = None  # market value a unit adds to the exposure (default: the entry price)
    correlations: Dict[str, float] = field(default_factory=dict)  # open position's underlying -> correlation of returns with this one
    restriction: Optional[str] = None  # a market event or a circuit breaker that blocks new trades here now
    direction: Optional[str] = None  # the signal's direction (an option is always bought: side = long, direction = short for a put)
    win_prob: Optional[float] = None  # the chance of reaching the target before the stop (the trade plan: its record or the models)
    win_source: Optional[str] = None
    # The quote comes with an order book (live quotes: paper and real): a spread that is not known then refuses the entry.
    # A replay's (and the shadow paper test's) quotes are built from bars without a book: there the spread is not known
    # and not checked, as before (the engine sets this from its view).
    need_spread: bool = True


# --- the trading hours (HH:MM, IST) -------------------------------------------------------------------------------------

SESSION = (9 * 60 + 15, 15 * 60 + 30)  # NSE's normal session, IST minutes of the day
HOURS = ("start_trading", "no_new_after", "square_off")
_HHMM = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")


def hhmm(value) -> Optional[int]:
    """'HH:MM' (24-hour, two digits each) -> the IST minute of the day; None for anything else ('0920', '9:20', '15:60',
    1520, None). Never raises."""
    if not isinstance(value, str):
        return None
    m = _HHMM.fullmatch(value)
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def _in_session(minute: Optional[int]) -> bool:
    return minute is not None and SESSION[0] <= minute <= SESSION[1]


def hours_problems(cfg: "RiskConfig") -> List[str]:
    """What is wrong with the trading-hours settings, in words that say what to send (empty = all fine): each one a real
    HH:MM time inside the session (09:15–15:30), new trades starting before they stop, and stopping no later than the
    square-off. Checked when settings are saved (the API answers 400 with these)."""
    out: List[str] = []
    mins: Dict[str, int] = {}
    for name in HOURS:
        v = getattr(cfg, name, None)
        m = hhmm(v)
        if m is None:
            out.append(f"{name} is {v!r}, not a time: send it as HH:MM, 24-hour with two digits each (e.g. {RiskConfig.model_fields[name].default!r})")
        elif not _in_session(m):
            out.append(f"{name} {v} is outside the trading session: send a time from 09:15 to 15:30")
        else:
            mins[name] = m
    if "start_trading" in mins and "no_new_after" in mins and mins["start_trading"] >= mins["no_new_after"]:
        out.append(f"start_trading ({cfg.start_trading}) must be earlier than no_new_after ({cfg.no_new_after})")
    if "no_new_after" in mins and "square_off" in mins and mins["no_new_after"] > mins["square_off"]:
        out.append(f"no_new_after ({cfg.no_new_after}) must not be later than square_off ({cfg.square_off})")
    return out


def minute_of(cfg: "RiskConfig", name: str) -> Tuple[int, Optional[str]]:
    """A trading-hours setting as the IST minute of the day, for reading at trade time: a stored value that is not a real
    HH:MM inside the session (saved before it was checked) falls back to the code's default, and why is returned so the
    engine can report it. Never raises: a bad setting must never stop the exits."""
    v = getattr(cfg, name, None)
    m = hhmm(v)
    if _in_session(m):
        return m, None
    d = RiskConfig.model_fields[name].default
    return hhmm(d), f"the {name} setting {v!r} is not a valid HH:MM time in the session (09:15–15:30): the default {d} is used instead"


def check(cfg: RiskConfig, book: Book, c: Candidate, minute_ist: int, now_ts: float) -> dict:
    """{ok, qty, checks: [{check, ok, detail}], reason}. qty is in units (a multiple of the lot)."""
    checks: List[dict] = []

    def add(name: str, ok: bool, detail: str) -> bool:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        return ok

    add("Kill switch", not book.killed, "off" if not book.killed else "the kill switch is on")
    add("Events and safety", c.restriction is None, c.restriction or "nothing blocks trading here now")
    add("Trading suspended", book.suspended is None, book.suspended or "no")
    (start, bad_start), (stop_new, bad_stop) = minute_of(cfg, "start_trading"), minute_of(cfg, "no_new_after")
    add("Trading hours", start <= minute_ist < stop_new, f"new trades {start // 60:02d}:{start % 60:02d}–{stop_new // 60:02d}:{stop_new % 60:02d}"
        + "".join(f" ({x})" for x in (bad_start, bad_stop) if x))
    add("Short selling", c.side == "long" or cfg.allow_short, "allowed" if cfg.allow_short else "switched off")
    waiting = sum(1 for p in book.open if p.get("pending"))  # entries placed and not filled yet: each becomes a trade when it fills
    add("Trades today", book.trades_today + waiting < cfg.max_trades_per_day,
        f"{book.trades_today} of {cfg.max_trades_per_day}" + (f" (+{waiting} waiting to fill)" if waiting else ""))
    n_open = sum(1 for p in book.open if not p.get("swing"))  # swing holdings have their own limit
    add("Open positions", n_open < cfg.max_open_positions, f"{n_open} of {cfg.max_open_positions}")
    held = any(p["underlying"] == c.underlying for p in book.open)
    add("No averaging", not held, "already holding it" if held else "not held")
    last = book.last_loss_at.get(c.underlying)
    cool = last is not None and now_ts - last < cfg.revenge_cooldown_minutes * 60
    add("No revenge trade", not cool, f"lost on it {int((now_ts - last) // 60)} min ago (cool-down {cfg.revenge_cooldown_minutes} min)" if cool else "no recent loss on it")
    day_pnl = book.equity - book.day_loss_base()
    limit = -cfg.max_daily_loss_pct / 100 * book.day_start_equity
    add("Daily loss", day_pnl > limit, f"today {day_pnl:+,.0f} ₹ (limit {limit:,.0f})" + (" since you resumed" if book.loss_from is not None else ""))
    dd = book.equity / book.peak_equity - 1 if book.peak_equity else 0
    add("Drawdown", dd > -cfg.max_drawdown_pct / 100, f"{dd:.2%} from the peak (limit -{cfg.max_drawdown_pct:g}%)")
    add("Losses in a row", book.consecutive_losses < cfg.max_consecutive_losses, f"{book.consecutive_losses} (limit {cfg.max_consecutive_losses})")
    sgn = 1 if c.side == "long" else -1
    stop_ok = c.risk_per_unit > 0 and sgn * (c.entry - c.stop) > 0
    add("Stop-loss set", stop_ok, f"stop {c.stop:,.2f} vs entry {c.entry:,.2f}")
    rr = c.reward_per_unit / c.risk_per_unit if c.risk_per_unit > 0 else 0
    rr_ok, rr_text = rr >= cfg.min_rr * 0.98, f"1:{rr:.2f} (least 1:{cfg.min_rr:g})"
    if not rr_ok and c.win_prob is not None and c.risk_per_unit > 0:
        p = max(0.0, min(1.0, c.win_prob))
        ev = p * rr - (1 - p) - c.charges_per_unit / c.risk_per_unit
        if rr < cfg.rr_floor * 0.98:
            rr_text += f"; never under 1:{cfg.rr_floor:g}"
        elif ev >= cfg.min_edge_r:
            rr_ok = True
            rr_text = (f"1:{rr:.2f}, nearer than 1:{cfg.min_rr:g} because a {p:.0%} win chance" + (f" ({c.win_source})" if c.win_source else "")
                       + f" gives {ev:+.2f}R expected after charges (least {cfg.min_edge_r:+.2f}R)")
        else:
            rr_text += f"; a {p:.0%} win chance gives only {ev:+.2f}R expected after charges (least {cfg.min_edge_r:+.2f}R)"
    add("Reward to risk", rr_ok, rr_text)
    cost_share = c.charges_per_unit / c.reward_per_unit if c.reward_per_unit > 0 else 1
    add("Charges vs reward", cost_share <= cfg.max_cost_share, f"charges take {cost_share:.0%} of the reward (most {cfg.max_cost_share:.0%})")
    if c.spread_bps is None:
        # A live quote with no two-sided book: the cost of getting in and out is not known, so no new trade on it.
        add("Spread", not c.need_spread, "unknown: the quote has no bid and ask" if c.need_spread else "unknown (a replay's quotes have no order book)")
    else:
        add("Spread", c.spread_bps <= cfg.max_spread_bps, f"{c.spread_bps:.1f} bps (most {cfg.max_spread_bps:g})")
    add("Fresh price", c.quote_age_s is not None and c.quote_age_s <= cfg.stale_quote_seconds,
        "no price" if c.quote_age_s is None else f"{c.quote_age_s:.0f} s old (most {cfg.stale_quote_seconds} s)")
    if cfg.max_correlated > 0 and book.open:
        cdir = c.direction or c.side
        same = [p for p in book.open if p.get("side") == cdir and (c.correlations.get(p["underlying"]) or 0) >= cfg.correlation_limit]
        names = ", ".join(f"{p['underlying']} {c.correlations[p['underlying']]:.2f}" for p in same)
        known = sum(1 for p in book.open if p["underlying"] in c.correlations)
        add("Correlation", len(same) < cfg.max_correlated,
            f"{len(same)} open {cdir} position(s) move with it ({names}); most {cfg.max_correlated - 1}" if same
            else f"no open {cdir} position moves with it (≥ {cfg.correlation_limit:.2f})" + ("" if known == len(book.open) else f"; {len(book.open) - known} not measured"))

    qty = 0
    if all(x["ok"] for x in checks):
        factor = max(0.0, min(1.0, c.size_factor))
        risk_budget = book.capital * cfg.risk_per_trade_pct / 100 * factor
        available = book.capital - book.blocked
        sector_used = sum(p["margin"] for p in book.open if p.get("sector") == c.sector)
        sector_room = book.capital * cfg.max_sector_pct / 100 - sector_used
        lot = max(1, c.lot)

        def units(money: float, per_unit: float) -> int:
            return int(money // per_unit // lot * lot) if per_unit > 0 and money > 0 else 0

        exposure_used = sum(p.get("notional", p["margin"]) for p in book.open)
        exposure_room = book.capital * cfg.max_exposure_pct / 100 - exposure_used
        sizes = {
            "risk": units(risk_budget, c.risk_per_unit + c.charges_per_unit),
            "position cap": units(book.capital * cfg.max_position_pct / 100, c.margin_per_unit),
            "cash": units(available, c.margin_per_unit),
            "sector cap": units(sector_room, c.margin_per_unit),
            "exposure cap": units(exposure_room, c.notional_per_unit or c.entry),
        }
        qty = min(sizes.values())
        limiting = min(sizes, key=sizes.get)
        note = f"{qty} units: limited by {limiting} ({', '.join(f'{k} {v}' for k, v in sizes.items())})"
        if factor < 1:
            note += f"; size × {factor:.2f} ({'; '.join(c.size_notes)})"
        add("Position size", qty >= lot, note if qty >= lot else f"less than one lot after the limits ({note})")
    failed = [x for x in checks if not x["ok"]]
    return {"ok": not failed, "qty": qty if not failed else 0, "checks": checks, "reason": "; ".join(f"{x['check']}: {x['detail']}" for x in failed)}


def suspension(cfg: RiskConfig, book: Book) -> Optional[str]:
    """Whether new trades must stop now, and why (the engine records it and keeps monitoring open positions)."""
    if book.killed:
        return "kill switch"
    if book.equity - book.day_loss_base() <= -cfg.max_daily_loss_pct / 100 * book.day_start_equity:
        return f"daily loss limit ({cfg.max_daily_loss_pct:g}%) reached: no new trades today"
    if book.peak_equity and book.equity / book.peak_equity - 1 <= -cfg.max_drawdown_pct / 100:
        return f"drawdown limit ({cfg.max_drawdown_pct:g}% below the peak) reached: trading suspended until you resume it"
    if book.consecutive_losses >= cfg.max_consecutive_losses:
        return f"{book.consecutive_losses} losses in a row: no new trades today"
    return None
