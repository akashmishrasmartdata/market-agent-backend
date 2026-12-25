"""
The safety and governance engine: limits above every trader, permissions, emergency controls and the audit trail.

  global kill switch   every trader's positions closed now and no trader may trade or start until it is released
  portfolio limits     across all live traders: the day's total loss, open positions and market exposure
  circuit breakers     automatic, timed stops on new trades: the Nifty falling (rising) fast, market data going stale,
                       orders failing, a runaway number of entries; "caution" breakers (unusual market activity,
                       the hidden Markov model's turbulent state) only make new trades smaller
  account mode         the dashboard's Demo / Real account switch (typed confirmation to go Real): on Demo nothing new
                       reaches Upstox, whatever else is set
  live permission      real orders need LIVE_TRADING_ENABLED=1, Upstox connected (the daily sign-in), the Real account,
                       the trader set to the broker AND a permission given here with a typed confirmation (revocable;
                       given per trader)
  audit trail          every control action and change, who asked and what changed (table trading_audit)

Everything here is deterministic code; no model or LLM can loosen a limit or clear a breaker.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Deque, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from sqlalchemy import desc, select

from .. import config, db, upstox_account
from . import store

logger = logging.getLogger("trading.governance")
IST = ZoneInfo("Asia/Kolkata")


def _minutes_to_midnight(now: float) -> float:
    """Minutes from now to the next midnight in India."""
    t = datetime.fromtimestamp(now, IST)
    end = (t + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1.0, (end - t).total_seconds() / 60)


KEY = "governance"
LIVE_PHRASE = "I ACCEPT REAL MONEY RISK"


class Limits(BaseModel):
    max_daily_loss_all_pct: float = Field(default=3.0, gt=0, le=50, description="New trades stop for every trader when their total loss today reaches this % of their total capital")
    max_open_all: int = Field(default=15, ge=1, le=500, description="Most open positions across all traders")
    max_exposure_all_pct: float = Field(default=200.0, gt=0, le=2000, description="Most total market exposure across all traders, % of their total capital")


class Breakers(BaseModel):
    nifty_move_pct: float = Field(default=1.2, gt=0, le=20, description="Halt new trades when the Nifty moves this much within the window, %")
    nifty_window_minutes: int = Field(default=15, ge=1, le=120)
    halt_minutes: int = Field(default=30, ge=1, le=375, description="How long a market halt lasts")
    stale_data_seconds: int = Field(default=120, ge=10, le=3600, description="Halt new trades when no fresh quote arrived for this long in the session")
    max_order_failures: int = Field(default=3, ge=1, le=100, description="Halt a trader's new trades after this many failed orders within 10 minutes")
    max_entries_per_minute: int = Field(default=6, ge=1, le=100, description="Halt a trader that opens more trades than this in one minute (a runaway)")
    caution_size: float = Field(default=0.5, gt=0, le=1, description="Size factor while unusual activity or the turbulent state is seen")


class GovernanceState(BaseModel):
    kill_all: bool = False
    kill_reason: str = ""
    killed_at: Optional[float] = None
    limits: Limits = Field(default_factory=Limits)
    breakers: Breakers = Field(default_factory=Breakers)
    active: Dict[str, dict] = Field(default_factory=dict)  # name -> {why, until (epoch), scope ("all" or an agent id), kind (halt|caution), at}
    live: Dict[str, dict] = Field(default_factory=dict)  # agent id -> {granted_at, max_order_value, note}
    account_mode: str = "demo"  # demo | real: the dashboard's switch; Real = the owner's account at Upstox
    manual_max_order_value: float = 100_000.0  # the most one order placed by hand on the Real account page may be worth


class Governance:
    def __init__(self, cache: Optional[store.Cache] = None, persist: bool = True) -> None:
        """persist=False: a replay's own governance (its breakers live and die with the replay; nothing is stored)."""
        self.persist = persist
        self.cache = cache or store.Cache()
        self.s = GovernanceState()
        self._failures: Dict[str, Deque[float]] = {}
        self._entries: Dict[str, Deque[float]] = {}
        self._loaded = False

    # --- persistence -------------------------------------------------------------------------------------------------

    async def load(self) -> None:
        if not self.persist:
            return
        try:
            v = await self.cache.get(KEY)
        except Exception:  # noqa: BLE001 - defaults are safe ones
            logger.exception("could not load the governance settings")
            v = None
        if v:
            try:
                self.s = GovernanceState.model_validate(v)
            except Exception:  # noqa: BLE001 - a bad stored value falls back to defaults (and is said in the log)
                logger.exception("stored governance settings were not valid; defaults used")
        self._loaded = True

    async def save(self) -> None:
        if self.persist:
            await self.cache.put(KEY, self.s.model_dump())

    # --- audit -------------------------------------------------------------------------------------------------------

    async def audit(self, action: str, target: Optional[str] = None, detail: str = "", data: Optional[dict] = None, actor: str = "dashboard") -> None:
        if not self.persist:
            return
        try:
            async with db.sessions()() as s:
                s.add(db.TradingAudit(action=action, target=target, detail=detail[:2000], data=store.clean(data) if data else None, actor=actor))
                await s.commit()
        except Exception:  # noqa: BLE001 - an audit write failing must never stop a safety action
            logger.exception("audit write failed")

    @staticmethod
    async def audit_log(limit: int = 200, target: Optional[str] = None) -> List[dict]:
        async with db.sessions()() as s:
            q = select(db.TradingAudit).order_by(desc(db.TradingAudit.at)).limit(limit)
            if target:
                q = q.where(db.TradingAudit.target == target)
            rows = (await s.execute(q)).scalars().all()
        return [{"id": r.id, "at": db.aware(r.at).isoformat(), "actor": r.actor, "action": r.action, "target": r.target, "detail": r.detail, "data": r.data}
                for r in rows]

    # --- the global kill switch -----------------------------------------------------------------------------------------

    async def kill_all(self, reason: str, actor: str = "dashboard") -> None:
        self.s.kill_all, self.s.kill_reason, self.s.killed_at = True, reason or "global kill switch", time.time()
        await self.save()
        await self.audit("kill_all", None, self.s.kill_reason, actor=actor)

    async def release_all(self, actor: str = "dashboard") -> None:
        self.s.kill_all, self.s.kill_reason, self.s.killed_at = False, "", None
        await self.save()
        await self.audit("release_all", None, "global kill switch released", actor=actor)

    # --- circuit breakers ---------------------------------------------------------------------------------------------

    def _expire(self, now: float) -> None:
        for k in [k for k, v in self.s.active.items() if v.get("until") and v["until"] <= now]:
            self.s.active.pop(k, None)

    async def trip(self, name: str, why: str, minutes: float, scope: str = "all", kind: str = "halt", now: Optional[float] = None) -> bool:
        """Turns a breaker on (or extends it). True when it was not already on."""
        now = now or time.time()
        new = name not in self.s.active
        self.s.active[name] = {"why": why, "until": now + minutes * 60, "scope": scope, "kind": kind, "at": now}
        if new:
            await self.save()
            await self.audit("breaker", None if scope == "all" else scope, f"{name}: {why}", {"minutes": minutes, "kind": kind}, actor="circuit breaker")
        return new

    async def clear(self, name: str, actor: str = "dashboard") -> None:
        if self.s.active.pop(name, None) is not None:
            await self.save()
            await self.audit("breaker_cleared", None, name, actor=actor)

    def block(self, agent_id: str, now: Optional[float] = None) -> Optional[str]:
        """Why new trades are not allowed for this trader now (None = allowed)."""
        if self.s.kill_all:
            return f"global kill switch: {self.s.kill_reason}"
        self._expire(now or time.time())
        for name, b in self.s.active.items():
            if b.get("kind") == "halt" and b.get("scope") in ("all", agent_id):
                left = max(0, int(((b.get("until") or 0) - (now or time.time())) // 60))
                return f"circuit breaker ({name}): {b['why']}" + (f"; {left} min left" if left else "")
        return None

    def caution(self, agent_id: str, now: Optional[float] = None) -> Tuple[float, List[str]]:
        self._expire(now or time.time())
        notes = [f"{name}: {b['why']}" for name, b in self.s.active.items() if b.get("kind") == "caution" and b.get("scope") in ("all", agent_id)]
        return (self.s.breakers.caution_size if notes else 1.0), notes

    async def note_order_failure(self, agent_id: str, why: str, now: Optional[float] = None) -> None:
        now = now or time.time()
        q = self._failures.setdefault(agent_id, deque())
        q.append(now)
        while q and q[0] < now - 600:
            q.popleft()
        if len(q) >= self.s.breakers.max_order_failures:
            await self.trip(f"order failures {agent_id[:8]}", f"{len(q)} orders failed within 10 minutes (last: {why})", self.s.breakers.halt_minutes, scope=agent_id, now=now)

    async def note_entry(self, agent_id: str, now: float) -> None:
        q = self._entries.setdefault(agent_id, deque())
        q.append(now)
        while q and q[0] < now - 60:
            q.popleft()
        if len(q) > self.s.breakers.max_entries_per_minute:
            await self.trip(f"runaway {agent_id[:8]}", f"{len(q)} trades opened within a minute", self.s.breakers.halt_minutes, scope=agent_id, now=now)

    async def check_market(self, closes: List[Tuple[float, float]], now: float) -> Optional[str]:
        """closes = [(epoch, Nifty price)] of the last minutes: a fast move trips the market halt."""
        b = self.s.breakers
        win = [c for t, c in closes if t >= now - b.nifty_window_minutes * 60]
        if len(win) < 2:
            return None
        hi, lo, last = max(win), min(win), win[-1]
        drop, rise = (last / hi - 1) * 100, (last / lo - 1) * 100
        if drop <= -b.nifty_move_pct or rise >= b.nifty_move_pct:
            why = f"the Nifty moved {drop if drop <= -b.nifty_move_pct else rise:+.2f}% within {b.nifty_window_minutes} minutes"
            await self.trip("market halt", why, b.halt_minutes, now=now)
            return why
        return None

    async def check_data(self, last_quote_at: Optional[float], now: float, in_session: bool) -> None:
        if not in_session or last_quote_at is None:
            return
        age = now - last_quote_at
        if age >= self.s.breakers.stale_data_seconds:
            await self.trip("stale data", f"no fresh market data for {int(age)} s", 5, now=now)
        elif "stale data" in self.s.active:
            self.s.active.pop("stale data", None)
            await self.save()
            await self.audit("breaker_cleared", None, "stale data: quotes are fresh again", actor="circuit breaker")

    async def check_portfolio(self, books: List[dict], now: float) -> None:
        """books = each live trader's {capital, day_pnl, open, exposure}: the portfolio limits across traders."""
        if not books:
            return
        cap = sum(b["capital"] for b in books) or 1.0
        pnl = sum(b["day_pnl"] for b in books)
        lim = self.s.limits
        if pnl <= -lim.max_daily_loss_all_pct / 100 * cap:
            # Today's loss: on until midnight (IST), when every trader's day starts again; not a full 24 hours.
            await self.trip("portfolio daily loss", f"all traders together lost ₹{abs(pnl):,.0f} today ({pnl / cap:.2%} of ₹{cap:,.0f})", _minutes_to_midnight(now), now=now)

    def portfolio_room(self, books: List[dict], extra: float = 0.0) -> Optional[str]:
        """Whether one more position fits the portfolio limits (open count and exposure). Resting limit entries and
        orders being sent count too (each book's "pending" and "pending_exposure"). extra: the new position's value,
        when it is known (just before its order): then it must fit too, not only what is open already."""
        if not books:
            return None
        lim = self.s.limits
        n = sum(b["open"] + b.get("pending", 0) for b in books)
        if n >= lim.max_open_all:
            return f"{n} positions open or being opened across all traders (most {lim.max_open_all})"
        cap = sum(b["capital"] for b in books) or 1.0
        exp = sum(b["exposure"] + b.get("pending_exposure", 0.0) for b in books)
        most = lim.max_exposure_all_pct / 100 * cap
        if exp >= most:
            return f"market exposure across all traders is {exp / cap:.0%} of their capital (most {lim.max_exposure_all_pct:g}%)"
        if extra > 0 and exp + extra > most:
            return (f"this ₹{extra:,.0f} position would take market exposure across all traders to {(exp + extra) / cap:.0%} of their "
                    f"capital (most {lim.max_exposure_all_pct:g}%)")
        return None

    # --- live trading permission ------------------------------------------------------------------------------------------

    def live_status(self, agent_id: str, broker_setting: str) -> dict:
        """Every gate for real orders, each with whether it is open."""
        perm = self.s.live.get(agent_id)
        gates = [
            {"gate": "LIVE_TRADING_ENABLED=1 in Backend/.env", "open": config.LIVE_TRADING_ENABLED},
            {"gate": "Upstox connected (Connect Upstox on the Real account page, once a day)", "open": upstox_account.connected()},
            {"gate": "the dashboard is on the Real account (Demo / Real switch)", "open": self.s.account_mode == "real"},
            {"gate": "the trader's broker setting is Upstox", "open": broker_setting == "upstox"},
            {"gate": "live trading allowed for this trader (Safety page)", "open": perm is not None},
            {"gate": "no global kill switch", "open": not self.s.kill_all},
        ]
        return {"live": all(g["open"] for g in gates), "gates": gates, "permission": perm}

    async def grant_live(self, agent_id: str, phrase: str, max_order_value: float, note: str = "") -> None:
        if not config.LIVE_TRADING_ENABLED:
            raise ValueError(config.PAPER_ONLY_TEXT)
        if phrase.strip() != LIVE_PHRASE:
            raise ValueError(f'type exactly "{LIVE_PHRASE}" to allow real orders')
        self.s.live[agent_id] = {"granted_at": datetime.now(timezone.utc).isoformat(), "max_order_value": max_order_value, "note": note}
        await self.save()
        await self.audit("live_granted", agent_id, f"real orders allowed (most ₹{max_order_value:,.0f} an order)", {"note": note})

    # --- the Demo / Real account switch ---------------------------------------------------------------------------------

    def real_problems(self) -> List[str]:
        """Why the dashboard cannot be on the Real account now (empty = it can)."""
        out = []
        if not config.LIVE_TRADING_ENABLED:
            out.append("real orders are switched off on this server (LIVE_TRADING_ENABLED=1 is not set)")
        if not upstox_account.connected():
            out.append("Upstox is not connected (press Connect Upstox and sign in; it ends every day at 3:30 IST)")
        if self.s.kill_all:
            out.append("the global kill switch is on")
        return out

    def real_on(self) -> bool:
        """The Real account is chosen AND usable now."""
        return self.s.account_mode == "real" and not self.real_problems()

    async def set_account_mode(self, mode: str, phrase: str = "", actor: str = "dashboard") -> None:
        if mode not in ("demo", "real"):
            raise ValueError("the account is either demo or real")
        if mode == "real":
            problems = self.real_problems()
            if problems:
                raise ValueError("the Real account cannot be used yet: " + "; ".join(problems))
            if phrase.strip() != upstox_account.REAL_PHRASE:
                raise ValueError(f'type exactly "{upstox_account.REAL_PHRASE}" to switch to the real account')
        if self.s.account_mode == mode:
            return
        self.s.account_mode = mode
        await self.save()
        who = (upstox_account.session_info() or {}).get("user_id")
        await self.audit("account_mode", None, "switched to the REAL account" + (f" (Upstox {who})" if who else "") if mode == "real" else "switched to the demo (paper) account",
                         actor=actor)

    async def set_manual_limit(self, value: float, actor: str = "dashboard") -> None:
        if not 1_000 <= value <= 10_000_000:
            raise ValueError("the most an order may be worth is between ₹1,000 and ₹1,00,00,000")
        if value != self.s.manual_max_order_value:
            old, self.s.manual_max_order_value = self.s.manual_max_order_value, float(value)
            await self.save()
            await self.audit("manual_order_limit", None, f"the most a hand-placed real order may be worth: ₹{old:,.0f} -> ₹{value:,.0f}", actor=actor)

    async def revoke_live(self, agent_id: str, actor: str = "dashboard") -> None:
        if self.s.live.pop(agent_id, None) is not None:
            await self.save()
            await self.audit("live_revoked", agent_id, "real orders no longer allowed", actor=actor)

    async def update(self, limits: Optional[Limits] = None, breakers: Optional[Breakers] = None, actor: str = "dashboard") -> None:
        """New portfolio limits and / or breaker settings (each change is audited)."""
        changes = {}
        if limits is not None and limits != self.s.limits:
            changes["limits"] = {"from": self.s.limits.model_dump(), "to": limits.model_dump()}
            self.s.limits = limits
        if breakers is not None and breakers != self.s.breakers:
            changes["breakers"] = {"from": self.s.breakers.model_dump(), "to": breakers.model_dump()}
            self.s.breakers = breakers
        if changes:
            await self.save()
            await self.audit("safety_settings", None, "changed: " + ", ".join(changes), changes, actor=actor)

    def snapshot(self) -> dict:
        self._expire(time.time())
        return {**self.s.model_dump(), "live_phrase": LIVE_PHRASE, "live_trading_enabled": config.LIVE_TRADING_ENABLED,
                "trading_token_set": upstox_account.connected(), "paper_only": not config.LIVE_TRADING_ENABLED, "real_on": self.real_on(),
                "paper_only_text": config.PAPER_ONLY_TEXT if not config.LIVE_TRADING_ENABLED else None}
