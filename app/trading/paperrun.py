"""
Extended live paper trading (the outside review's Phase 8): a paper run with its pass marks set before the results,
the health of every session, alerts while it runs, a replay check of each day and the scorecard.

Why: the first live paper run (14–16 Dec 2026, the backend on the laptop) showed what unit tests cannot. On 15 Dec
Upstox could not be reached from 09:32 to 15:29: the trader was blind for most of the session with four positions open,
and nothing said so outside its activity log; the day's results were made from the last prices seen (now gaps.py).
Ten trades in two sessions also say nothing yet about an edge: the scorecard says how many it takes.

  a run          POST /v1/trading/agents/{id}/run {sessions, min_trades, min_uptime_pct, note}, one at a time a trader.
                 It counts the sessions that open after it starts. Noted at the start: the trader's settings, its
                 strategies' versions and the models in use (a fingerprint); a later change is listed with its day,
                 so a result is read against the rules that made it. Pass marks, fixed at the start: every counted
                 session watched with prices for at least min_uptime_pct of its minutes, the drawdown within the
                 trader's own limit, and the clean trades' 90% range of the average R above zero.
  health         every WATCH_SECONDS in the session, each running trader's minute is "o" (its loop stepped and its
                 quotes were read), "d" (no quotes: a data gap), "s" (its loop did not finish a step: stuck or failing)
                 or "-" (not watched: the backend or the trader was not running). One letter a minute, kept a day
                 (cache health:<agent>:<day>), with each problem's first error and the positions left without a price.
  alerts         a data gap, a stuck loop or a refused Upstox token that lasts ALERT_AFTER, and its end; the backend
                 (re)starting during a session. To the dashboard's alerts and the channels in TRADING_ALERT_CHANNELS
                 (default: every channel set up in the backend's environment).
  replay check   each counted session is replayed outside the busy hours of a later day (its traded and shortlisted
                 stocks, the trader's settings) and matched trade by trade with live (compare.match_day): how far
                 replays, and so backtests, can be trusted for this trader.
  scorecard      GET /v1/trading/agents/{id}/run: per session (watched %, gaps, trades, result, replay check), the
                 trades after charges in R with their 90% range, the clean ones apart from those held through a data
                 gap or still waiting for a price, drawdown, per strategy and market regime, and the verdict.

Paper only: nothing here places, changes or cancels an order.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import select

from .. import db
from . import compare, gaps, store
from .pipelines import quiet_hours
from .views import IST

logger = logging.getLogger("trading.paperrun")

WATCH_SECONDS = 20.0  # how often the running traders are looked at in the session
STUCK_SECONDS = 120.0  # no finished step this long: the loop is stuck (or every step fails)
DATA_SECONDS = 150.0  # no quotes read this long: a data gap (a scan reads them every minute)
OPENING_GRACE = 150.0  # the day's first scan reads quotes about 30 s after 09:16
ALERT_AFTER = 120.0  # a problem is said once it lasts this long (a refused token at once)
RESTART_AFTER = 120.0  # the backend starting this long after the open is said
CHECK_EVERY = 300.0  # how often the replay checks are looked at
EDGE_R = 0.1  # the edge the scorecard sizes its "trades needed" for
MIN_FOR_VERDICT = 30  # clean trades before the result gets a verdict
RUN_KEY, HEALTH_KEY = "run:", "health:"
RANK = {"-": 0, "o": 1, "d": 2, "s": 3}  # a minute keeps the worst status seen in it
KINDS = {"d": "data", "s": "stuck", "-": "down"}
CHANNELS = ("telegram", "email", "whatsapp")


class RunError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class RunSettings(BaseModel):
    sessions: int = Field(default=20, ge=5, le=250, description="Sessions the run lasts")
    min_trades: int = Field(default=100, ge=10, le=5000, description="Trades needed before the run gives its verdict")
    min_uptime_pct: float = Field(default=95.0, ge=50, le=100, description="A session counts as watched when it had prices for at least this % of its minutes")
    note: str = Field(default="", max_length=500)


# --- pure helpers (tested directly) ----------------------------------------------------------------------------------


def clock(ts: float) -> str:
    return datetime.fromtimestamp(ts, IST).strftime("%H:%M")


def first_session(now: float, holidays=()) -> date:
    """The first session a run started now counts: today's if it has not opened yet (09:15 IST), else the next one."""
    t = datetime.fromtimestamp(now, IST)
    d = t.date() if t.hour * 60 + t.minute < 9 * 60 + 15 else t.date() + timedelta(days=1)
    while d.weekday() >= 5 or d in holidays:
        d += timedelta(days=1)
    return d


def sessions_between(first: date, last: date, holidays=()) -> List[date]:
    out, d = [], first
    while d <= last:
        if d.weekday() < 5 and d not in holidays:
            out.append(d)
        d += timedelta(days=1)
    return out


def mark(minutes: str, idx: int, status: str) -> str:
    """The minute string with minute idx set to the worse of what it had and status."""
    if not 0 <= idx < len(minutes) or RANK[status] <= RANK[minutes[idx]]:
        return minutes
    return minutes[:idx] + status + minutes[idx + 1:]


def spans_of(rec: dict, upto: Optional[int] = None) -> List[dict]:
    """The problems of a day's health record as spans: {kind, from, to, minutes, why, positions}."""
    m = rec.get("m") or ""
    o = float(rec.get("open") or 0)
    end = len(m) if upto is None else max(0, min(len(m), upto))
    out: List[dict] = []
    i = 0
    while i < end:
        ch = m[i]
        if ch == "o":
            i += 1
            continue
        j = i
        while j < end and m[j] == ch:
            j += 1
        why = next((rec.get("why", {}).get(str(k)) for k in range(i, j) if rec.get("why", {}).get(str(k))), None)
        blind = [int(rec.get("blind", {}).get(str(k)) or 0) for k in range(i, j)]
        out.append({"kind": KINDS[ch], "from": clock(o + i * 60), "to": clock(o + j * 60), "minutes": j - i, "why": why,
                    "positions_without_price": max(blind) if blind else 0})
        i = j
    return out


def summarize(rec: dict, upto: Optional[int] = None) -> dict:
    """A day's health in numbers: minutes watched with prices (uptime), with a data gap, stuck, not watched."""
    m = rec.get("m") or ""
    n = len(m) if upto is None else max(0, min(len(m), upto))
    part = m[:n]
    c = Counter(part)
    return {"minutes": n, "ok": c.get("o", 0), "data_gap": c.get("d", 0), "stuck": c.get("s", 0), "not_watched": c.get("-", 0),
            "uptime_pct": round(100.0 * c.get("o", 0) / n, 1) if n else None,
            "blind_minutes": sum(1 for k in (rec.get("blind") or {}) if int(k) < n), "spans": spans_of(rec, n)}


def drawdown(nets: List[float], capital: float) -> dict:
    """Peak-to-trough fall of the cumulative result (closed trades in exit order), ₹ and % of capital."""
    peak = cur = worst = 0.0
    for x in nets:
        cur += x
        peak = max(peak, cur)
        worst = min(worst, cur - peak)
    return {"rupees": round(-worst, 2), "pct": round(-worst / capital * 100, 3) if capital else None}


def trades_needed(rs: List[float], edge: float = EDGE_R) -> Optional[int]:
    """Trades it takes for a 90% range of the average R to be narrower than ±edge (so an edge that size shows), from
    the spread of these results (1R when there are fewer than 10)."""
    sd = float(np.std(rs, ddof=1)) if len(rs) >= 10 else 1.0
    if not math.isfinite(sd) or sd <= 0:
        return None
    return int(math.ceil((1.645 * sd / edge) ** 2))


def verdict_of(run: dict, sessions: List[dict], clean: dict, dd: dict, n_all: int) -> Tuple[str, str]:
    """(verdict, why) of a run so far against its own pass marks."""
    counted = [s for s in sessions if s["state"] == "done"]
    watched = [s for s in counted if s.get("watched")]
    done = len(counted) >= run["sessions"]
    unwatched = [s["day"] for s in counted if not s.get("watched")]
    limit = run.get("max_drawdown_pct")
    lo, hi = (clean.get("ci90") or [None, None])
    bits: List[str] = []
    if counted and len(watched) < len(counted):
        bits.append(f"{len(counted) - len(watched)} of {len(counted)} sessions had prices for less than {run['min_uptime_pct']:g}% of their minutes "
                    f"({', '.join(unwatched[:5])}{'…' if len(unwatched) > 5 else ''}), so their results say less")
    if limit and dd.get("pct") is not None and dd["pct"] > limit:
        bits.append(f"the drawdown ({dd['pct']:.2f}% of capital) went past the trader's own limit of {limit:g}%")
    if clean["trades"] < MIN_FOR_VERDICT:
        res = ("too_early", f"{clean['trades']} clean trade{'s' if clean['trades'] != 1 else ''} so far: at least {MIN_FOR_VERDICT} are needed before the "
                            "average says anything")
    elif hi is not None and hi < 0:
        res = ("losing", f"losing after charges: {clean['avg_r']:+.2f}R a trade, and even the 90% best case ({hi:+.2f}R) is below zero")
    elif lo is not None and lo > 0:
        res = ("edge", f"profitable after charges so far: {clean['avg_r']:+.2f}R a trade, 90% range {lo:+.2f}R to {hi:+.2f}R, above zero")
    else:
        res = ("no_edge_yet", f"no edge shown yet: {clean['avg_r']:+.2f}R a trade, but the 90% range ({lo:+.2f}R to {hi:+.2f}R) still includes zero")
    if done and n_all < run["min_trades"]:
        return "inconclusive", (f"Finished its {run['sessions']} sessions with {n_all} trades, fewer than the {run['min_trades']} it set out to need, "
                                f"so it cannot pass: " + "; ".join([res[1]] + bits) + ". Run it longer, or with more strategies on.")
    if done:
        ok = res[0] == "edge" and not bits
        return ("pass" if ok else "fail"), ("Passed its pass marks: " if ok else "Did not pass: ") + "; ".join([res[1]] + bits) + "."
    if bits and res[0] in ("too_early", "no_edge_yet"):
        return res[0], res[1][0].upper() + res[1][1:] + ". Also: " + "; ".join(bits) + "."
    return res[0], res[1][0].upper() + res[1][1:] + ("." if not bits else ". Also: " + "; ".join(bits) + ".")


# --- the watch, the runs and the scorecard ---------------------------------------------------------------------------


class PaperRuns:
    def __init__(self, manager, cache: store.Cache, notifier=None, clock_fn=time.time, channels: Optional[str] = None) -> None:
        self.m = manager
        self.cache = cache
        self.notifier = notifier
        self.clock = clock_fn
        self._channels = channels  # TRADING_ALERT_CHANNELS
        self.health: Dict[Tuple[str, str], dict] = {}
        self._saved: Dict[Tuple[str, str], float] = {}
        self.problems: Dict[Tuple[str, str], dict] = {}
        self._booted = clock_fn()
        self._start_noted: set = set()
        self._check_at = 0.0
        self._task: Optional[asyncio.Task] = None
        self.last_tick: Optional[float] = None
        self.last_error: Optional[str] = None
        self.sent: List[dict] = []

    # --- the loop ------------------------------------------------------------------------------------------------

    def start(self, every: float = WATCH_SECONDS) -> None:
        async def loop() -> None:
            while True:
                await asyncio.sleep(every)
                try:
                    await self.tick()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - the watch must never stop
                    self.last_error = f"{type(exc).__name__}: {exc}"[:300]
                    logger.exception("paper-run watch failed")

        if self._task is None or self._task.done():
            self._task = asyncio.create_task(loop(), name="paper-run-watch")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        for key in list(self.health):
            await self._save(key)

    def describe(self) -> dict:
        return {"on": self._task is not None, "last_tick": datetime.fromtimestamp(self.last_tick, timezone.utc).isoformat() if self.last_tick else None,
                "last_error": self.last_error, "channels": self.channels(), "problems": [{"agent_id": k[0], "kind": k[1], "since": clock(v["since"])} for k, v in self.problems.items()]}

    async def tick(self) -> None:
        now = self.clock()
        self.last_tick = now
        for aid, tr in list(self.m.live.items()):
            try:
                await self._watch(aid, tr, now)
            except Exception:  # noqa: BLE001 - one trader's problem must not stop the others' watch
                logger.exception("watching trader %s failed", aid)
        await self._finish_days(now)
        if now - self._check_at >= CHECK_EVERY:
            self._check_at = now
            await self._replay_checks(now)

    # --- health ----------------------------------------------------------------------------------------------------

    @staticmethod
    def status(tr, now: float, open_ts: float) -> Tuple[str, Optional[str]]:
        """This moment of a running trader: o (stepping, quotes read), d (no quotes), s (no finished step)."""
        if now - float(getattr(tr, "beat", 0.0) or 0.0) > STUCK_SECONDS:
            return "s", getattr(tr, "last_error", None) or "the trader's loop has not finished a step"
        if now - open_ts < OPENING_GRACE:
            return "o", None
        limit = max(DATA_SECONDS, float(getattr(tr.cfg, "scan_seconds", 60) or 60) * 2 + 30)
        if now - float(getattr(tr, "data_ok_at", 0.0) or 0.0) > limit:
            return "d", getattr(tr, "data_error", None) or "no quotes read"
        return "o", None

    async def record(self, aid: str, day: date, open_ts: Optional[float] = None, close_ts: Optional[float] = None) -> Optional[dict]:
        key = (aid, day.isoformat())
        rec = self.health.get(key)
        if rec is None:
            rec = await self.cache.get(f"{HEALTH_KEY}{aid}:{day.isoformat()}")
            if open_ts is not None and close_ts is not None:
                n = max(1, int(round((close_ts - open_ts) / 60)))
                if not isinstance(rec, dict) or len(rec.get("m") or "") != n:
                    rec = {"day": day.isoformat(), "open": open_ts, "close": close_ts, "m": "-" * n, "why": {}, "blind": {}, "starts": [],
                           "symbols": [], "final": False}
            if isinstance(rec, dict):
                self.health[key] = rec
        return rec if isinstance(rec, dict) else None

    async def _save(self, key: Tuple[str, str]) -> None:
        rec = self.health.get(key)
        if rec is None:
            return
        self._saved[key] = self.clock()
        try:
            await self.cache.put(f"{HEALTH_KEY}{key[0]}:{key[1]}", store.clean(rec))
        except Exception:  # noqa: BLE001 - kept in memory; saved at the next try
            logger.exception("could not save the session health")

    async def _watch(self, aid: str, tr, now: float) -> None:
        day = datetime.fromtimestamp(now, IST).date()
        sess = getattr(tr, "_session", {}).get(day)
        if not sess:
            return  # no session today (a holiday), or the trader has not read today's yet
        o, c = sess
        if not (o <= now < c):
            if now >= c:
                for k in [k for k in self.problems if k[0] == aid]:
                    del self.problems[k]  # the session is over: the next one starts afresh
            return
        rec = await self.record(aid, day, o, c)
        idx = int((now - o) // 60)
        st, why = self.status(tr, now, o)
        rec["m"] = mark(rec["m"], idx, st)
        if st != "o" and why and str(idx) not in rec["why"]:
            rec["why"][str(idx)] = str(why)[:200]
        blind = sorted(p.symbol for p in tr.positions.values() if now - float(p.track.get("seen") or p.entry_ts) >= gaps.GAP_SECONDS)
        if blind:
            rec["blind"][str(idx)] = max(len(blind), int(rec["blind"].get(str(idx)) or 0))
        syms = set(rec.get("symbols") or []) | set((getattr(tr, "day_symbols", {}) or {}).get(day.isoformat(), set()))
        rec["symbols"] = sorted(syms)[:300]
        if self._booted > o + RESTART_AFTER and (aid, day) not in self._start_noted:
            self._start_noted.add((aid, day))
            before = rec["m"][: int((self._booted - o) // 60)]
            rec["starts"].append(clock(self._booted))
            gap = f"{clock(o + (len(before.rstrip('-')) * 60))}–{clock(self._booted)}"
            what = "restarted" if before.strip("-") else "started"
            await self._alert(aid, "restart", f"{tr.name}: the backend {what} during the session ({clock(self._booted)})",
                              f"{tr.name} is trading again with {len(tr.positions)} open position(s). The minutes {gap} were not watched; "
                              "positions open then are checked against Upstox's 1-minute bars of that time.")
        await self._problems(aid, tr, now, st, why, blind)
        if now - self._saved.get((aid, day.isoformat()), 0.0) >= 60:
            await self._save((aid, day.isoformat()))

    async def _problems(self, aid: str, tr, now: float, st: str, why: Optional[str], blind: List[str]) -> None:
        err = str(getattr(tr, "data_error", "") or "")
        token = "token" in err.lower() and ("refused" in err.lower() or "401" in err)
        held = (f" {len(blind)} open position(s) have no price now ({', '.join(blind[:6])}); their exits are worked out from Upstox's "
                "1-minute bars when data is back." if blind else "")
        await self._flag(aid, "token", token, now, 0.0, f"{tr.name}: Upstox refused the market-data token",
                         f"Live paper trading has no prices until a new token is in place: {err}.{held}",
                         f"{tr.name}: Upstox accepts the market-data token again")
        await self._flag(aid, "data", st == "d" and not token, now, ALERT_AFTER, f"{tr.name}: no market data since {{since}}",
                         f"The trader could not read Upstox's quotes since {{since}} ({why or 'no answer'}). New trades are halted meanwhile.{held} "
                         "If it lasts, check the server's internet connection, its firewall, or Upstox's status.",
                         f"{tr.name}: market data is back")
        await self._flag(aid, "stuck", st == "s", now, ALERT_AFTER, f"{tr.name}: the trader has not finished a step since {{since}}",
                         f"Last problem: {why or 'unknown'}. Open positions: {len(tr.positions)}. Restarting the backend restarts the trader with "
                         "its positions.", f"{tr.name}: the trader is stepping again")

    async def _flag(self, aid: str, kind: str, active: bool, now: float, after: float, title_on: str, body_on: str, title_off: str) -> None:
        key = (aid, kind)
        p = self.problems.get(key)
        if active:
            if p is None:
                p = self.problems[key] = {"since": now, "sent": False}
            if not p["sent"] and now - p["since"] >= after:
                p["sent"] = True
                since = clock(p["since"])
                await self._alert(aid, kind, title_on.replace("{since}", since), body_on.replace("{since}", since))
        elif p is not None:
            del self.problems[key]
            if p["sent"]:
                mins = round((now - p["since"]) / 60)
                await self._alert(aid, kind + "_cleared", title_off, f"After about {mins} minute{'s' if mins != 1 else ''} ({clock(p['since'])}–{clock(now)}).")

    def channels(self) -> List[str]:
        if self._channels is not None and self._channels.strip():
            return [c.strip() for c in self._channels.split(",") if c.strip() in CHANNELS]
        if self.notifier is None:
            return []
        return [c for c in CHANNELS if self.notifier.ready(c)]

    async def _alert(self, aid: str, kind: str, title: str, body: str) -> None:
        self.sent = (self.sent + [{"at": self.clock(), "agent_id": aid, "kind": kind, "title": title}])[-30:]
        logger.warning("paper-run alert: %s — %s", title, body)
        if self.notifier is None:
            return
        try:
            from ..alerts import record as record_alert

            await record_alert(self.notifier, "trading", title, body, self.channels(), path="/autotrader")
        except Exception:  # noqa: BLE001 - the watch goes on; the log has it
            logger.exception("could not send the paper-run alert")

    async def _finish_days(self, now: float) -> None:
        today = datetime.fromtimestamp(now, IST).date().isoformat()
        for key, rec in list(self.health.items()):
            if not rec.get("final") and now >= float(rec["close"]) + 60:
                rec["final"] = True
                rec["summary"] = summarize(rec)
                await self._save(key)
                await self._note_changes(key[0], date.fromisoformat(key[1]))
            elif now - self._saved.get(key, 0.0) >= 60:
                await self._save(key)
            if rec.get("final") and key[1] < today:
                self.health.pop(key, None)
                self._saved.pop(key, None)

    # --- runs ------------------------------------------------------------------------------------------------------

    def _holidays(self) -> set:
        ev = getattr(self.m.services, "events", None)
        return set(getattr(ev, "holidays", None) or set())

    async def current(self, aid: str) -> Optional[dict]:
        run = await self.cache.get(f"{RUN_KEY}{aid}")
        return run if isinstance(run, dict) else None

    async def fingerprint(self, a) -> dict:
        """The trader's settings, its strategies' versions and the models in use, with a short digest."""
        settings = dict(a.settings or {})
        sids = list(settings.get("strategies") or [])
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingStrategy).where(db.TradingStrategy.id.in_(sids)))).scalars().all() if sids else []
        strats = {r.id: {"version": r.version, "status": r.status} for r in rows}
        try:
            champs = await self.m.pipelines.in_use()
        except Exception:  # noqa: BLE001 - noted as unknown
            champs = None
        models = None if champs is None else {k: hashlib.sha1(json.dumps(v, sort_keys=True, default=str).encode()).hexdigest()[:8] for k, v in champs.items()}
        parts = {"settings": settings, "strategies": strats, "models": models}
        risk = settings.get("risk") or {}
        return {"digest": hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12],
                "settings_digest": hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:12],
                "strategies": strats, "models": models,
                "summary": {"capital": risk.get("capital"), "risk_per_trade_pct": risk.get("risk_per_trade_pct"), "strategies_on": len(sids),
                            "use_models": settings.get("use_models"), "unvalidated": settings.get("unvalidated"), "llm_mode": settings.get("llm_mode")}}

    @staticmethod
    def diff(a: dict, b: dict) -> List[str]:
        """What changed between two fingerprints, in words."""
        out = []
        if a.get("settings_digest") != b.get("settings_digest"):
            out.append("the trader's settings")
        sa, sb = a.get("strategies") or {}, b.get("strategies") or {}
        for sid in sorted(set(sa) | set(sb)):
            x, y = sa.get(sid), sb.get(sid)
            if x is None:
                out.append(f"{sid} added")
            elif y is None:
                out.append(f"{sid} removed")
            elif x.get("version") != y.get("version"):
                out.append(f"{sid} rules v{x.get('version')} → v{y.get('version')}")
            elif x.get("status") != y.get("status"):
                out.append(f"{sid} {x.get('status')} → {y.get('status')}")
        ma, mb = a.get("models") or {}, b.get("models") or {}
        for k in sorted(set(ma) | set(mb)):
            if ma.get(k) != mb.get(k):
                out.append(f"model {k}: " + ("now in use" if k not in ma else "no longer used" if k not in mb else "a new champion"))
        return out

    async def start_run(self, aid: str, s: RunSettings) -> dict:
        cur = await self.current(aid)
        if cur and cur.get("status") == "running":
            raise RunError("A paper run is already going for this trader. End it first to start another.", 409)
        a = await self.m._agent(aid)
        now = self.clock()
        first = first_session(now, self._holidays())
        if cur:
            await self.cache.put(f"{RUN_KEY}{aid}:{cur['id']}", cur)
        risk = (a.settings or {}).get("risk") or {}
        run = {"id": db.new_id()[:8], "agent_id": aid, "agent": a.name, "status": "running", "started_at": now, "first_day": first.isoformat(),
               **s.model_dump(), "capital": float(risk.get("capital") or 0) or None, "max_drawdown_pct": risk.get("max_drawdown_pct"),
               "fingerprint": await self.fingerprint(a), "changes": [], "checks": {}, "ended_at": None, "end_reason": None}
        await self.cache.put(f"{RUN_KEY}{aid}", run)
        await self.m.gov.audit("paper_run", aid, f"paper run {run['id']} started: {s.sessions} sessions from {first.isoformat()}, at least {s.min_trades} trades",
                               {"sessions": s.sessions, "min_trades": s.min_trades, "min_uptime_pct": s.min_uptime_pct})
        return run

    async def end_run(self, aid: str, why: str = "ended by hand") -> dict:
        run = await self.current(aid)
        if not run or run.get("status") != "running":
            raise RunError("No paper run is going for this trader.", 404)
        run.update({"status": "ended", "ended_at": self.clock(), "end_reason": why})
        await self.cache.put(f"{RUN_KEY}{aid}", run)
        await self.m.gov.audit("paper_run", aid, f"paper run {run['id']} ended: {why}")
        return run

    async def past_runs(self, aid: str) -> List[dict]:
        rows = await self.cache.prefix(f"{RUN_KEY}{aid}:")
        return sorted([r for r in rows.values() if isinstance(r, dict)], key=lambda r: -(r.get("started_at") or 0))

    async def _note_changes(self, aid: str, day: date) -> None:
        """After a session: the trader's fingerprint against the run's latest; a change is listed with its day."""
        run = await self.current(aid)
        if not run or run.get("status") != "running" or day.isoformat() < run["first_day"]:
            return
        try:
            a = await self.m._agent(aid)
        except Exception:  # noqa: BLE001 - the trader was deleted: the run ends below
            await self.end_run(aid, "the trader was deleted")
            return
        fp = await self.fingerprint(a)
        last = (run["changes"][-1]["fingerprint"] if run["changes"] else run["fingerprint"])
        if fp["digest"] != last.get("digest"):
            run["changes"].append({"day": day.isoformat(), "what": self.diff(last, fp) or ["something in the rules or models"], "fingerprint": fp})
            await self.cache.put(f"{RUN_KEY}{aid}", run)

    # --- the replay check of each session ---------------------------------------------------------------------------

    async def _replay_checks(self, now: float) -> None:
        if quiet_hours(now) or any(r.get("status") in ("loading", "running") for r in self.m.replays.values()):
            return
        today = datetime.fromtimestamp(now, IST).date()
        runs = await self.cache.prefix(RUN_KEY)
        for key, run in runs.items():
            if not isinstance(run, dict) or key.count(":") != 1 or run.get("status") not in ("running", "done"):
                continue
            aid = run["agent_id"]
            checks = run.setdefault("checks", {})
            changed = False
            for d, c in list(checks.items()):  # finished replays: compared with live
                if c.get("status") == "running":
                    rr = self.m.replays.get(c["replay"]) or await self.cache.get(f"replay:{c['replay']}")
                    if isinstance(rr, dict) and rr.get("status") == "done":
                        res = await compare.replay_vs_live(aid, rr)
                        checks[d] = {"status": "done", "replay": c["replay"], "verdict": res["verdict"], "why": res["why"], "summary": res["summary"]}
                        changed = True
                    elif isinstance(rr, dict) and rr.get("status") in ("failed", "cancelled"):
                        checks[d] = {"status": "failed", "replay": c["replay"], "why": rr.get("note")}
                        changed = True
                    elif rr is None:
                        checks[d] = {"status": "failed", "replay": c["replay"], "why": "the replay was lost (the backend restarted while it ran)"}
                        changed = True
            if changed:
                await self.cache.put(key, run)
            if any(c.get("status") == "running" for c in checks.values()):
                return  # one replay at a time
            due = [d for d in sessions_between(date.fromisoformat(run["first_day"]), today - timedelta(days=1), self._holidays())
                   if d.isoformat() not in checks and (today - d).days <= 300]
            for d in due[-5:]:
                syms = await self._day_symbols(aid, d)
                if not syms:
                    checks[d.isoformat()] = {"status": "skipped", "why": "no live trades or shortlisted stocks that session"}
                    await self.cache.put(key, run)
                    continue
                from .manager import ReplayParams, TradingError

                try:
                    a = await self.m._agent(aid)
                    cfg_index = bool(((a.settings or {}).get("index") or {}).get("enabled", True))
                    rr = await self.m.replay(aid, ReplayParams(day=d, symbols=syms, index=cfg_index, models=bool((a.settings or {}).get("use_models"))))
                except (TradingError, ValueError) as exc:
                    checks[d.isoformat()] = {"status": "failed", "why": str(exc)[:300]}
                    await self.cache.put(key, run)
                    continue
                checks[d.isoformat()] = {"status": "running", "replay": rr["id"]}
                await self.cache.put(key, run)
                return

    async def _day_symbols(self, aid: str, d: date) -> List[str]:
        """The stocks a session's replay check replays: the ones live traded and shortlisted that day."""
        start = datetime(d.year, d.month, d.day, tzinfo=IST).astimezone(timezone.utc)
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == aid, db.TradingTrade.mode == "live",
                                                                  db.TradingTrade.entry_time >= start, db.TradingTrade.entry_time < start + timedelta(days=1)))).scalars().all()
        syms = {t.underlying for t in rows if t.instrument == "equity"}
        rec = await self.record(aid, d)
        syms |= set((rec or {}).get("symbols") or [])
        return sorted(syms)[:150]

    # --- the scorecard ---------------------------------------------------------------------------------------------

    async def scorecard(self, aid: str) -> dict:
        run = await self.current(aid)
        if not run:
            return {"run": None, "past": await self.past_runs(aid)}
        now = self.clock()
        today = datetime.fromtimestamp(now, IST).date()
        first = date.fromisoformat(run["first_day"])
        holidays = self._holidays()
        end_day = today
        if run.get("ended_at"):
            end_day = min(today, datetime.fromtimestamp(run["ended_at"], IST).date())
        days = sessions_between(first, end_day, holidays)[: run["sessions"]]
        start = datetime(first.year, first.month, first.day, tzinfo=IST).astimezone(timezone.utc)
        async with db.sessions()() as s:
            trades = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == aid, db.TradingTrade.mode == "live",
                                                                    db.TradingTrade.entry_time >= start))).scalars().all()
            day_rows = (await s.execute(select(db.TradingDay).where(db.TradingDay.agent_id == aid, db.TradingDay.mode == "live",
                                                                    db.TradingDay.day >= first))).scalars().all()
        by_day_row = {r.day.isoformat() if hasattr(r.day, "isoformat") else str(r.day): r for r in day_rows}
        counted = {d.isoformat() for d in days}
        closed = sorted([t for t in trades if t.status == "closed" and t.exit_time is not None and _ist_day(t.entry_time) in counted],
                        key=lambda t: db.aware(t.exit_time))
        pending = [t for t in closed if (t.track or {}).get("price_pending")]
        gapped = [t for t in closed if (t.track or {}).get("gaps") and not (t.track or {}).get("price_pending")]
        clean = [t for t in closed if not (t.track or {}).get("gaps") and not (t.track or {}).get("price_pending")]
        priced = [t for t in closed if not (t.track or {}).get("price_pending")]
        sessions = []
        for d in days:
            k = d.isoformat()
            rec = await self.record(aid, d)
            live_now = k == today.isoformat() and rec is not None and not rec.get("final")
            upto = max(0, int((now - float(rec["open"])) // 60)) if live_now else None
            h = summarize(rec, upto) if rec else None
            dt = [t for t in closed if _ist_day(t.entry_time) == k]
            row = by_day_row.get(k)
            state = "to come" if d > today or (d == today and rec is None) else "in session" if live_now else "done"
            watched = bool(h and h["uptime_pct"] is not None and h["uptime_pct"] >= run["min_uptime_pct"]) if state == "done" else None
            rs = [t.r for t in dt if t.r is not None and not (t.track or {}).get("price_pending")]
            sessions.append({
                "day": k, "state": state, "watched": watched, "health": h, "starts": (rec or {}).get("starts") or [],
                "trades": len(dt), "net": round(sum(t.net or 0 for t in dt), 2), "avg_r": round(float(np.mean(rs)), 3) if rs else None,
                "with_gaps": sum(1 for t in dt if (t.track or {}).get("gaps")), "price_pending": sum(1 for t in dt if (t.track or {}).get("price_pending")),
                "regime": ((row.report or {}).get("regime") if row is not None and row.report else None),
                "check": (run.get("checks") or {}).get(k),
            })
        if run["status"] == "running" and sum(1 for x in sessions if x["state"] == "done") >= run["sessions"]:
            run.update({"status": "done", "ended_at": now, "end_reason": f"its {run['sessions']} sessions are over ({len(closed)} trades)"})
            await self.cache.put(f"{RUN_KEY}{aid}", run)
        cap = float(run.get("capital") or 0) or 1.0
        res_clean = compare.outcome([float(t.r) for t in clean if t.r is not None])
        res_all = compare.outcome([float(t.r) for t in priced if t.r is not None])
        nets = [float(t.net or 0) for t in priced]
        dd = drawdown(nets, cap)
        wins = sum(x for x in nets if x > 0)
        losses = -sum(x for x in nets if x < 0)
        by_strategy: Dict[str, List[float]] = {}
        by_regime: Dict[str, List[float]] = {}
        for t in clean:
            if t.r is None:
                continue
            by_strategy.setdefault(t.strategy_name, []).append(float(t.r))
            by_regime.setdefault(str((t.decision or {}).get("regime") or "unknown"), []).append(float(t.r))
        checks = [x["check"] for x in sessions if x.get("check") and x["check"].get("status") == "done"]
        agree = [c["summary"]["agreement"] for c in checks if c.get("summary", {}).get("agreement") is not None]
        verdict, why = verdict_of(run, sessions, res_clean, dd, len(closed))
        done_sessions = [x for x in sessions if x["state"] == "done"]
        return {
            "run": {k: v for k, v in run.items() if k != "checks"},
            "progress": {"sessions_done": len(done_sessions), "sessions": run["sessions"], "trades": len(closed), "min_trades": run["min_trades"],
                         "watched_sessions": sum(1 for x in done_sessions if x["watched"]),
                         "uptime_pct": round(float(np.mean([x["health"]["uptime_pct"] for x in done_sessions if x["health"] and x["health"]["uptime_pct"] is not None] or [0.0])), 1) if done_sessions else None},
            "verdict": verdict, "why": why,
            "results": {
                "clean": res_clean, "all_priced": res_all, "with_gaps": len(gapped), "price_pending": len(pending),
                "net": round(sum(nets), 2), "return_pct": round(sum(nets) / cap * 100, 3), "charges": round(sum(float(t.charges or 0) for t in priced), 2),
                "profit_factor": round(wins / losses, 2) if losses else None, "drawdown": dd,
                "trades_needed": trades_needed([float(t.r) for t in clean if t.r is not None]), "edge_r": EDGE_R,
            },
            "by_strategy": sorted(({"strategy": k, **compare.outcome(v)} for k, v in by_strategy.items()), key=lambda x: -x["trades"]),
            "by_regime": sorted(({"regime": k, **compare.outcome(v)} for k, v in by_regime.items()), key=lambda x: -x["trades"]),
            "replay_check": {"days": len(checks), "median_agreement": round(float(np.median(agree)), 3) if agree else None,
                             "close": sum(1 for c in checks if c.get("verdict") == "close"), "differs": sum(1 for c in checks if c.get("verdict") == "differs")},
            "sessions": sessions,
            "changes": [{"day": c["day"], "what": c["what"]} for c in run.get("changes") or []],
            "past": await self.past_runs(aid),
            "storage_warning": db.storage_warning(),
        }

    async def health_of(self, aid: str, day: date) -> Optional[dict]:
        rec = await self.record(aid, day)
        if rec is None:
            return None
        now = self.clock()
        live_now = not rec.get("final") and float(rec["open"]) <= now < float(rec["close"])
        upto = int((now - float(rec["open"])) // 60) + 1 if live_now else None
        return {"day": rec["day"], "open": clock(float(rec["open"])), "close": clock(float(rec["close"])), "minutes": rec["m"],
                "upto": upto, "summary": summarize(rec, upto), "starts": rec.get("starts") or [], "final": bool(rec.get("final"))}


def _ist_day(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    return db.aware(dt).astimezone(IST).date().isoformat()
