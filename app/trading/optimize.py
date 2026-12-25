"""
Continuous optimisation from measured performance (the outside review's Phase 10).

Each evening after the close (outside the market's busy hours) the next strategy in use is optimised on fresh bars,
one strategy at a time and each at most every `every_days`, so the optimiser keeps working through them:

1. A small, fixed menu of changes, each one the strategy language can carry (so the backtest, the editor and the live
   trader run the same rule): no new entries after 14:00 or 13:00, none in the first 15 minutes, only on the trend's
   side (VWAP, the 50 EMA, Supertrend), the stop 0.75x or 1.5x as far, the target at 1.5R or 3R, half the holding
   time. The menu is what Phase 9's learner kept skipping (the last 90 minutes, against Supertrend, VWAP and the 50
   EMA) and the levels; it is fixed, so the search cannot fit noise by trying everything.
2. Walk-forward: every change is backtested on the same bars as the rules in use. The older two thirds of the sessions
   choose: the change with the best day-by-day gain whose trades also average better (Phase 9: better days from fewer
   trades are not better trades), its 90% range clear of zero. The newest third, which chose nothing, checks that one
   change only, by the same test.
3. A change that passes becomes the strategy's next version by itself only when the server allows it
   (OPTIMIZER_AUTO_APPLY, config.py; off by default), the optimizer's auto-apply setting is on, the server is
   paper-only, it is not the single strategy (SINGLE_STRATEGY) and no paper run of a trader using the strategy is going
   on; otherwise it is proposed (kept on the run) and applied by hand (apply). One change a run: the next run starts
   from the new rules, so changes add up one tested step at a time.
4. After it is applied, its live and replayed trades are followed. Once it has MIN_LIVE of them, if they do reliably
   worse than the version before did (that version's own live and replayed trades, or with too few of them its
   backtest in the checking third), the previous rules are restored as the next version.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sqlalchemy import select

from .. import config, db
from . import lab, store
from . import strategy as strategies
from .pipelines import RUN_FROM, quiet_hours
from .versus import CAPITAL, day_of, daily, paired, per_trade, score
from .views import IST

logger = logging.getLogger("trading.optimize")

CHOOSE_SHARE = 2 / 3  # the older sessions that choose; the newest third checks
MIN_SESSIONS = 30  # sessions of bars before a run decides anything (at least 10 to check on)
MIN_CHECK_SESSIONS = 10
MIN_TRADES = 20  # trades of the change in each part before it can be chosen or pass
MIN_LIVE = 30  # live and replayed trades of an applied change before it is judged against the version before
DEFAULT_DAYS = 120  # calendar days of bars (about 80 sessions)
DEFAULT_EVERY = 7  # days between two runs of one strategy
SETTINGS_KEY = "optimizer:settings"
KEY = "optimizer:"  # + strategy id: its runs and applied changes
DRAWS = 2000
FOLLOW_EVERY = 3600  # seconds between two looks at the applied changes' live trades (it reads the whole record)

DECISION_TEXT = {
    "passed": "a change passed the check",
    "nothing_better": "no change did better while choosing: the rules stay",
    "failed_check": "the chosen change did not hold up on the newest sessions: the rules stay",
    "too_few_sessions": "too few sessions of bars to choose and check",
    "error": "the run failed",
}


class OptimizeError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# --- the menu -------------------------------------------------------------------------------------------------------------


def _minutes(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:])


def _uses(rule, ind: str) -> bool:
    """Whether a rule tree reads indicator `ind` anywhere."""
    if isinstance(rule, dict):
        if rule.get("ind") == ind:
            return True
        return any(_uses(v, ind) for v in rule.values())
    if isinstance(rule, list):
        return any(_uses(v, ind) for v in rule)
    return False


def _gate(d: dict, long_c: dict, short_c: dict) -> dict:
    d = copy.deepcopy(d)
    for side, c in (("long_entry", long_c), ("short_entry", short_c)):
        if d.get(side):
            d[side] = {"all": [d[side], c]}
    return d


GATES = {
    "with_vwap": ("only on VWAP's side (above it to buy, below it to sell)", "vwap",
                  ({"left": "close", "op": "gt", "right": {"ind": "vwap", "params": {}, "out": "vwap"}},
                   {"left": "close", "op": "lt", "right": {"ind": "vwap", "params": {}, "out": "vwap"}})),
    "with_ema50": ("only on the 50 EMA's side", None,
                   ({"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 50}}},
                    {"left": "close", "op": "lt", "right": {"ind": "ema", "params": {"period": 50}}})),
    "with_supertrend": ("only with Supertrend (pointing up to buy, down to sell)", "supertrend",
                        ({"left": {"ind": "supertrend", "params": {}, "out": "direction"}, "op": "gt", "right": 0},
                         {"left": {"ind": "supertrend", "params": {}, "out": "direction"}, "op": "lt", "right": 0})),
}


def menu(definition: dict) -> List[Tuple[str, str, dict]]:
    """(key, what it does, the changed definition) for every change on the menu this strategy can take."""
    sd = strategies.parse(definition)
    base = sd.model_dump(mode="json")
    out: List[Tuple[str, str, dict]] = []
    start, end = _minutes(sd.session_start), _minutes(sd.session_end)
    for hhmm in ("14:00", "13:00"):
        if end > _minutes(hhmm) > start + 30:
            out.append((f"end_{hhmm.replace(':', '')}", f"no new entries after {hhmm}", {**base, "session_end": hhmm}))
    if start < 9 * 60 + 30 and end > 9 * 60 + 60:
        out.append(("start_0930", "no entries before 09:30 (skip the opening 15 minutes)", {**base, "session_start": "09:30"}))
    for key, (text, ind, (lc, sc)) in GATES.items():
        rules = [base.get("long_entry"), base.get("short_entry")]
        if ind and any(_uses(r, ind) for r in rules):
            continue  # it already reads this indicator: the gate would be the rule itself or fight it
        if key == "with_ema50" and any("'period': 50" in str(r) and _uses(r, "ema") for r in rules):
            continue
        out.append((key, text, _gate(base, lc, sc)))
    stop = base.get("stop") or {}
    if stop.get("type") in ("atr", "pct"):
        for m in (0.75, 1.5):
            out.append((f"stop_x{m:g}", f"the stop {m:g}x as far ({stop['value'] * m:g} {stop['type']})",
                        {**base, "stop": {**stop, "value": round(float(stop["value"]) * m, 3)}}))
    target = base.get("target") or {}
    if target.get("type") == "rr":
        for rr in (1.5, 3.0):
            if abs(float(target.get("value") or 0) - rr) > 1e-9:
                out.append((f"target_{rr:g}R", f"the target at {rr:g}R", {**base, "target": {**target, "value": rr}, "min_rr": min(float(base.get("min_rr", 1.5)), rr)}))
    if int(base.get("max_hold_minutes") or 0) >= 30:
        h = int(base["max_hold_minutes"]) // 2
        out.append(("hold_half", f"half the holding time ({h} minutes)", {**base, "max_hold_minutes": h}))
    good = []
    for key, text, d in out:
        try:
            good.append((key, text, strategies.parse(d).model_dump(mode="json")))
        except strategies.StrategyError as exc:  # never offer a change the strategy language refuses
            logger.warning("optimizer menu %s left out: %s", key, exc)
    return good


# --- the decision (pure: tested without backtests) -------------------------------------------------------------------------


def _avg_r(trades: Sequence[dict]) -> Optional[float]:
    rs = [float(t["r"]) for t in trades if t.get("r") is not None]
    return round(float(np.mean(rs)), 4) if rs else None


def assess(base: Sequence[dict], cand: Sequence[dict], days: Sequence[str]) -> dict:
    """The change against the rules in use over `days`: day by day (after charges), and per trade."""
    ds = set(days)
    b = [t for t in base if day_of(t["entry_time"]) in ds]
    c = [t for t in cand if day_of(t["entry_time"]) in ds]
    p = paired(daily(b), daily(c), list(days))
    pt = per_trade(b, c, list(days))
    rb, rc = _avg_r(b), _avg_r(c)
    out = {"paired": p, "per_trade": pt, "trades": [len(b), len(c)], "avg_r": [rb, rc],
           "net": [round(sum(float(t.get("net") or 0) for t in b), 2), round(sum(float(t.get("net") or 0) for t in c), 2)]}
    lo, tlo = p["ci90"][0], pt["ci90"][0]
    if len(c) < MIN_TRADES:
        out.update(ok=False, why=f"{len(c)} trades: at least {MIN_TRADES} are needed")
    elif lo is None or lo <= 0:
        out.update(ok=False, why="its days were not clearly better (the 90% range includes zero or is below it)")
    elif tlo is None or tlo <= 0:
        out.update(ok=False, why=(f"better days, but its trades are not clearly better: {rb:+.2f}R → {rc:+.2f}R a trade (the change "
                                  f"{pt['ci90'][0]:+.2f}R to {pt['ci90'][1]:+.2f}R): only fewer trades"))
    else:
        out.update(ok=True, why=(f"better by ₹{p['mean_day']:,.0f} a day (90% range ₹{p['ci90'][0]:,.0f} to ₹{p['ci90'][1]:,.0f}), "
                                 f"{rb:+.2f}R → {rc:+.2f}R a trade (the change {pt['ci90'][0]:+.2f}R to {pt['ci90'][1]:+.2f}R)"))
    return out


def split(sessions: Sequence[str]) -> Tuple[List[str], List[str]]:
    s = sorted(sessions)
    k = int(round(len(s) * CHOOSE_SHARE))
    return s[:k], s[k:]


def decide(base: Sequence[dict], cands: Dict[str, Sequence[dict]], sessions: Sequence[str], labels: Optional[Dict[str, str]] = None) -> dict:
    """Chooses on the older sessions, checks the one chosen on the newest. Every candidate's choosing figures are kept;
    only the chosen one is checked, so the newest sessions are used once."""
    choose, check = split(sessions)
    labels = labels or {}
    res: dict = {"sessions": len(sessions), "check_sessions": len(check), "choose_period": [choose[0], choose[-1]] if choose else None,
                 "check_period": [check[0], check[-1]] if check else None}
    if len(sessions) < MIN_SESSIONS or len(check) < MIN_CHECK_SESSIONS:
        return res | {"decision": "too_few_sessions", "why": f"{len(sessions)} sessions: at least {MIN_SESSIONS} are needed", "candidates": [], "chosen": None}
    def part(days: List[str]) -> List[dict]:
        ds = set(days)
        return [t for t in base if day_of(t["entry_time"]) in ds]

    res["base"] = {"choose": score(part(choose), None, choose, CAPITAL), "check": score(part(check), None, check, CAPITAL)}
    rows = []
    for key, tr in cands.items():
        a = assess(base, tr, choose)
        rows.append({"key": key, "label": labels.get(key, key), "choose": a})
    ok = [r for r in rows if r["choose"]["ok"]]
    rows.sort(key=lambda r: -(r["choose"]["paired"]["mean_day"] or -1e18))
    res["candidates"] = rows
    if not ok:
        return res | {"decision": "nothing_better", "why": DECISION_TEXT["nothing_better"], "chosen": None}
    best = max(ok, key=lambda r: r["choose"]["paired"]["mean_day"])
    chk = assess(base, cands[best["key"]], check)
    res.update(chosen=best["key"], chosen_label=best["label"], check=chk)
    if chk["ok"]:
        return res | {"decision": "passed", "why": f"{best['label']}: on the newest {len(check)} sessions, which chose nothing, {chk['why']}"}
    return res | {"decision": "failed_check", "why": f"{best['label']} was best while choosing, but on the newest {len(check)} sessions {chk['why']}"}


def follow_verdict(new_r: Sequence[float], old_r: Sequence[float], old_expected: Optional[float], seed: int = 3) -> Tuple[str, str]:
    """An applied change's live and replayed trades against the version before: 'waiting', 'kept' or 'rollback'."""
    if len(new_r) < MIN_LIVE:
        return "waiting", f"{len(new_r)} live and replayed trades of the new rules: judged at {MIN_LIVE}"
    a = np.asarray(new_r, float)
    rng = np.random.default_rng(seed)
    am = a[rng.integers(0, len(a), size=(DRAWS, len(a)))].mean(axis=1)
    if len(old_r) >= MIN_LIVE:
        b = np.asarray(old_r, float)
        bm = b[rng.integers(0, len(b), size=(DRAWS, len(b)))].mean(axis=1)
        hi = float(np.percentile(am - bm, 95))
        if hi < 0:
            return "rollback", (f"its {len(a)} trades averaged {a.mean():+.2f}R against {b.mean():+.2f}R for the rules before "
                                f"({len(b)} trades): reliably worse")
        return "kept", f"its {len(a)} trades averaged {a.mean():+.2f}R against {b.mean():+.2f}R for the rules before ({len(b)} trades): not worse"
    if old_expected is not None:
        hi = float(np.percentile(am, 95))
        if hi < old_expected:
            return "rollback", (f"its {len(a)} trades averaged {a.mean():+.2f}R (at most {hi:+.2f}R), below the {old_expected:+.2f}R the rules "
                                "before made in the backtest's checking sessions")
        return "kept", f"its {len(a)} trades averaged {a.mean():+.2f}R; the rules before made {old_expected:+.2f}R in the checking sessions"
    return "kept", f"its {len(a)} trades averaged {a.mean():+.2f}R; nothing to compare them with"


# --- the backtests ----------------------------------------------------------------------------------------------------------


def _sessions(frames) -> List[str]:
    days = set()
    for f in frames.values():
        ts = np.asarray(f.t, float)
        if len(ts):
            # one timestamp a day is enough: the bars of a day share its date
            d = (ts + 19800) // 86400
            for x in np.unique(d):
                days.add(datetime.fromtimestamp(float(x) * 86400, IST).strftime("%Y-%m-%d"))
    return sorted(days)


async def optimize(market, definition: dict, symbols: Optional[List[str]] = None, days: Optional[int] = None, plan: Optional[dict] = None,
                   progress: Optional[Callable[[str, float], None]] = None) -> dict:
    """Every change on the menu backtested on the same bars as the rules in use, then decide()."""
    t0 = time.time()
    sd = strategies.parse(definition)
    if sd.swing or sd.live_only:
        raise OptimizeError("only intraday strategies that past bars can test are optimised")
    items = menu(definition)
    d = int(days or DEFAULT_DAYS)
    frames, mk, lots, problems = await lab.frames_for(market, sd, symbols or lab.DEFAULT_SYMBOLS, d)
    if not frames:
        raise OptimizeError("no bars could be loaded: " + "; ".join(problems[:4]))
    start = int((mk or {}).get("start_ts") or 0)
    sessions = [x for x in _sessions(frames) if not start or x >= day_of(start)]

    def trades_of(defn: dict) -> List[dict]:
        res = lab.run_on(strategies.parse(defn), frames, mk, lots, CAPITAL, plan)
        out = []
        for t in res.get("_trades") or []:
            out.append({k: t.get(k) for k in ("entry_time", "exit_time", "symbol", "side", "r", "net", "reason")})
        return out

    if progress:
        progress("backtesting the rules in use", 0.05)
    base = await asyncio.to_thread(trades_of, sd.model_dump(mode="json"))
    cands: Dict[str, List[dict]] = {}
    for n, (key, text, defn) in enumerate(items):
        if progress:
            progress(f"backtesting: {text}", 0.05 + 0.9 * n / max(1, len(items)))
        cands[key] = await asyncio.to_thread(trades_of, defn)
    res = decide(base, cands, sessions, {k: t for k, t, _ in items})
    res.update(at=time.time(), seconds=round(time.time() - t0, 1), days=d, symbols=len(frames), problems=problems[:10],
               definitions={k: defn for k, _, defn in items if k == res.get("chosen")})
    return res


# --- the job ----------------------------------------------------------------------------------------------------------------


class Optimizer:
    """Runs on the manager's pipeline loop: one strategy a tick after the close, its applied changes followed."""

    def __init__(self, services, cache, in_use: Callable[[], List[str]], busy: Callable[[str], "asyncio.Future"], plan: Callable[[], Optional[dict]],
                 clock: Callable[[], float] = time.time) -> None:
        self.services = services
        self.cache = cache
        self.in_use = in_use  # the strategies the live traders use
        self.busy = busy  # async: why a strategy must not change now (a paper run of a trader using it), or None
        self.plan = plan
        self.clock = clock
        self.task: Optional[asyncio.Task] = None
        self.status: dict = {"state": "idle"}
        self._followed_at = 0.0

    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    async def _own_settings(self) -> dict:
        """The optimizer's own settings as saved (the owner's choices), before the server's switches."""
        s = await self.cache.get(SETTINGS_KEY) or {}
        return {"auto_apply": bool(s.get("auto_apply", True)), "every_days": int(s.get("every_days") or DEFAULT_EVERY), "days": int(s.get("days") or DEFAULT_DAYS)}

    async def settings(self) -> dict:
        own = await self._own_settings()
        # auto_apply: whether a passing change is applied by itself now. Only when the server allows it
        # (OPTIMIZER_AUTO_APPLY, off by default) and never for the single strategy (ATPS: "automatic unvalidated updates:
        # false"); otherwise it is proposed and the owner applies it after paper-testing it. The saved setting is kept
        # (auto_apply_setting) and takes effect only once the server allows it (auto_apply_allowed).
        allowed = bool(config.OPTIMIZER_AUTO_APPLY)
        return {"auto_apply": own["auto_apply"] and allowed and not config.SINGLE_STRATEGY, "auto_apply_setting": own["auto_apply"],
                "auto_apply_allowed": allowed, "every_days": own["every_days"], "days": own["days"], "paper_only": not config.LIVE_TRADING_ENABLED,
                "single_strategy": config.SINGLE_STRATEGY}

    async def set_settings(self, **kw) -> dict:
        # From the saved settings, not the effective ones: a switch that is off on this server never overwrites the
        # owner's saved choice.
        cur = await self._own_settings()
        cur.update({k: v for k, v in kw.items() if v is not None and k in cur})
        await self.cache.put(SETTINGS_KEY, cur)
        return await self.settings()

    async def record(self, sid: str) -> dict:
        return await self.cache.get(KEY + sid) or {"runs": [], "applied": []}

    async def _save(self, sid: str, rec: dict) -> None:
        rec["runs"] = rec.get("runs", [])[-10:]
        rec["applied"] = rec.get("applied", [])[-20:]
        await self.cache.put(KEY + sid, store.clean(rec))

    # --- running one strategy ---------------------------------------------------------------------------------------

    async def start(self, sid: str, trigger: str = "manual", now: Optional[float] = None) -> dict:
        if self.running():
            raise OptimizeError("the optimizer is already running", 409)
        if quiet_hours(now or self.clock()):
            raise OptimizeError("it backtests the strategy about ten times: run it after 15:45 or before 08:45 IST, or at the weekend, so the "
                                "live traders keep the server", 409)
        row = (await store.load_strategies([sid])).get(sid)
        if row is None:
            raise OptimizeError("that strategy does not exist (deleted?)", 404)
        sd = strategies.parse(row.definition)
        if sd.swing or sd.live_only:
            raise OptimizeError("only intraday strategies that past bars can test are optimised")
        self.status = {"state": "running", "strategy": sid, "name": row.name, "started_at": self.clock(), "progress": 0.0, "step": "loading bars",
                       "trigger": trigger}
        self.task = asyncio.create_task(self._run(sid, trigger), name=f"optimize-{sid}")
        return self.status

    async def _run(self, sid: str, trigger: str) -> Optional[dict]:
        def prog(what: str, x: float) -> None:
            self.status.update({"step": what, "progress": round(x, 3)})

        rec = await self.record(sid)
        try:
            row = (await store.load_strategies([sid]))[sid]
            st = await self.settings()
            res = await optimize(self.services.market, row.definition, None, st["days"], self.plan(), prog)
            res.update(strategy=sid, name=row.name, version=row.version, trigger=trigger)
            if res["decision"] == "passed":
                why_not = None
                if config.SINGLE_STRATEGY:
                    why_not = "the single strategy is changed only by hand, after a paper test (no automatic updates)"
                elif not config.OPTIMIZER_AUTO_APPLY:
                    why_not = "automatic changes are off on this server (OPTIMIZER_AUTO_APPLY): apply it by hand after a paper test"
                elif not st["auto_apply"]:
                    why_not = "auto-apply is off"
                elif not st["paper_only"]:
                    why_not = "real orders are switched on: changes are applied by hand"
                else:
                    why_not = await self.busy(sid)
                if why_not:
                    res["applied"] = False
                    res["proposed"] = f"proposed, not applied: {why_not}"
                else:
                    await self._apply(sid, res, rec, "automatically")
            self.status = {"state": "done", "strategy": sid, "finished_at": self.clock(), "decision": res["decision"]}
        except asyncio.CancelledError:
            self.status = {"state": "cancelled", "strategy": sid, "finished_at": self.clock()}
            raise
        except Exception as exc:  # noqa: BLE001 - said on the page; the loop goes on with the next strategy
            logger.exception("optimizing %s failed", sid)
            res = {"at": self.clock(), "strategy": sid, "decision": "error", "why": str(exc)[:300], "trigger": trigger}
            self.status = {"state": "failed", "strategy": sid, "finished_at": self.clock(), "error": str(exc)[:300]}
        rec = await self.record(sid)  # an apply above saved it
        rec["runs"] = rec.get("runs", []) + [res]
        rec["last_run"] = res.get("at") or self.clock()
        await self._save(sid, rec)
        return res

    async def _apply(self, sid: str, res: dict, rec: dict, how: str) -> int:
        defn = (res.get("definitions") or {}).get(res["chosen"])
        if not defn:
            raise OptimizeError("that run kept no changed rules to apply")
        chk = res.get("check") or {}
        why = f"optimizer: {res.get('chosen_label')} ({how}; checked on the newest {res.get('check_sessions')} sessions: {chk.get('why', '')})"
        async with db.sessions()() as s:
            row = await s.get(db.TradingStrategy, sid)
            if row is None:
                raise OptimizeError("that strategy does not exist (deleted?)", 404)
            if row.version != res.get("version"):
                raise OptimizeError("the strategy was changed after this run: run the optimizer again", 409)
            frm = row.version
            sd = strategies.parse(defn)
            row.definition, row.name, row.backtest = sd.model_dump(mode="json"), sd.name, None
            to = await store.add_version(s, row, why)
            await s.commit()
        rec = await self.record(sid)
        rec.setdefault("applied", []).append({"at": self.clock(), "from": frm, "to": to, "change": res["chosen"], "label": res.get("chosen_label"),
                                              "how": how, "expected": {"before": (chk.get("avg_r") or [None, None])[0],
                                                                       "after": (chk.get("avg_r") or [None, None])[1]},
                                              "state": "waiting", "why": f"judged after {MIN_LIVE} live and replayed trades"})
        await self._save(sid, rec)
        res["applied"] = {"from": frm, "to": to}
        try:  # the new version's standard backtest straight away, as after an edit (its verdict sets the live size)
            std = await lab.backtest(self.services.market, sd, None, None, self.plan())
            await lab.save_backtest(sid, sd, std)
            res["standard_backtest"] = {k: std.get(k) for k in ("verdict", "why", "trades", "avg_r", "net_rupees")}
        except Exception as exc:  # noqa: BLE001 - the change stands; the verdict comes with the next backtest
            logger.warning("standard backtest of %s v%s failed: %s", sid, to, exc)
            res["standard_backtest"] = {"error": str(exc)[:200]}
        await store.event("optimizer", "live", "learn", f"Optimizer changed {sd.name} (v{frm} → v{to}): {res.get('chosen_label')}", data={"strategy": sid})
        return to

    async def apply(self, sid: str) -> dict:
        """Applies the last run's passed change by hand."""
        rec = await self.record(sid)
        last = (rec.get("runs") or [None])[-1]
        if not last or last.get("decision") != "passed" or last.get("applied"):
            raise OptimizeError("there is no passed change waiting to be applied", 404)
        from .discovery import locked
        if why := locked(sid):
            raise OptimizeError(why, 409)
        to = await self._apply(sid, last, rec, "by hand")
        rec = await self.record(sid)
        rec["runs"][-1]["applied"] = {"from": last["version"], "to": to}
        rec["runs"][-1].pop("proposed", None)
        await self._save(sid, rec)
        return rec

    async def undo(self, sid: str, why: str = "undone by hand") -> dict:
        """The rules before the last applied change, restored as the next version."""
        rec = await self.record(sid)
        live = [a for a in rec.get("applied", []) if a.get("state") in ("waiting", "kept")]
        if not live:
            raise OptimizeError("no applied change to undo", 404)
        a = live[-1]
        async with db.sessions()() as s:
            row = await s.get(db.TradingStrategy, sid)
            if row is None:
                raise OptimizeError("that strategy does not exist (deleted?)", 404)
            if row.version != a["to"]:
                raise OptimizeError(f"the strategy was changed after the optimizer's v{a['to']}: restore a version on the Strategies page", 409)
            old = (await s.execute(select(db.TradingStrategyVersion).where(db.TradingStrategyVersion.strategy_id == sid,
                                                                             db.TradingStrategyVersion.version == a["from"]))).scalars().first()
            if old is None:
                raise OptimizeError(f"version {a['from']} is not kept", 404)
            row.definition, row.name, row.backtest = old.definition, old.name, old.backtest  # its own verdict comes back with it
            to = await store.add_version(s, row, f"optimizer: back to v{a['from']} ({why})")
            await s.commit()
        a.update(state="rolled back" if why != "undone by hand" else "undone", why=why, back_to=to, ended_at=self.clock())
        await self._save(sid, rec)
        await store.event("optimizer", "live", "learn", f"Optimizer restored {row.name} v{a['from']} as v{to}: {why}", data={"strategy": sid})
        return rec

    # --- following applied changes ------------------------------------------------------------------------------------

    async def follow(self, samples: Optional[List[dict]] = None) -> List[dict]:
        """Each applied change still waiting: its live and replayed trades against the version before."""
        recs = await self.cache.prefix(KEY)
        out = []
        for k, rec in recs.items():
            if k == SETTINGS_KEY or not isinstance(rec, dict):
                continue
            sid = k[len(KEY):]
            for a in rec.get("applied", []):
                if a.get("state") != "waiting":
                    continue
                if samples is None:
                    samples = await store.samples()

                def rs(v: int) -> List[float]:
                    return [float(s["r"]) for s in samples if s.get("strategy") == sid and str(s.get("strategy_version")) == str(v)
                            and s.get("source") in ("live", "replay") and s.get("r") is not None]

                v, why = follow_verdict(rs(a["to"]), rs(a["from"]), (a.get("expected") or {}).get("before"))
                a["live"] = {"trades": len(rs(a["to"])), "before_trades": len(rs(a["from"]))}
                if v == "rollback":
                    await self._save(sid, rec)
                    await self.undo(sid, f"rolled back: {why}")
                    out.append({"strategy": sid, "verdict": v, "why": why})
                    rec = await self.record(sid)
                    break
                a.update(state="kept" if v == "kept" else "waiting", why=why)
                out.append({"strategy": sid, "verdict": v, "why": why})
            await self._save(sid, rec)
        return out

    # --- the schedule ---------------------------------------------------------------------------------------------------

    async def due(self, now: float) -> Optional[str]:
        """The strategy in use whose last run is the oldest, when it is older than `every_days`."""
        st = await self.settings()
        best, best_at = None, None
        for sid in self.in_use():
            row = (await store.load_strategies([sid])).get(sid)
            if row is None or row.status != "active":
                continue
            try:
                sd = strategies.parse(row.definition)
            except strategies.StrategyError:
                continue
            if sd.swing or sd.live_only:
                continue
            last = (await self.record(sid)).get("last_run") or 0
            if now - last < st["every_days"] * 86400 - 2 * 3600:
                continue
            if best_at is None or last < best_at:
                best, best_at = sid, last
        return best

    async def tick(self, now: Optional[float] = None) -> Optional[str]:
        """After the close (or at the weekend) and when nothing else runs: follows the applied changes, then optimises the
        next strategy due. Returns the strategy started."""
        now = now or self.clock()
        t = datetime.fromtimestamp(now, IST)
        m = t.hour * 60 + t.minute
        if quiet_hours(now) or (t.weekday() < 5 and m < RUN_FROM) or self.running():
            return None
        if now - self._followed_at >= FOLLOW_EVERY:
            self._followed_at = now
            try:
                await self.follow()
            except Exception:  # noqa: BLE001
                logger.exception("following the optimizer's changes failed")
        sid = await self.due(now)
        if sid:
            await self.start(sid, "schedule", now)
        return sid

    async def view(self) -> dict:
        recs = await self.cache.prefix(KEY)
        rows = []
        for k, rec in recs.items():
            if k == SETTINGS_KEY or not isinstance(rec, dict):
                continue
            last = (rec.get("runs") or [None])[-1]
            rows.append({"strategy": k[len(KEY):], "last": {kk: vv for kk, vv in (last or {}).items() if kk != "definitions"} if last else None,
                         "runs": [{kk: r.get(kk) for kk in ("at", "decision", "why", "chosen_label", "applied", "proposed", "trigger", "sessions")}
                                  for r in rec.get("runs", [])[:-1]][::-1],
                         "applied": rec.get("applied", [])[::-1], "last_run": rec.get("last_run")})
        rows.sort(key=lambda r: -(r.get("last_run") or 0))
        ids = list(dict.fromkeys(list(self.in_use()) + [r["strategy"] for r in rows]))
        found = await store.load_strategies(ids) if ids else {}
        names = {k: v.name for k, v in found.items()}
        versions = {k: v.version for k, v in found.items()}
        return {"settings": await self.settings(), "status": self.status, "strategies": rows, "in_use": list(self.in_use()), "names": names,
                "versions": versions,
                "menu": ["no new entries after 14:00 / 13:00", "no entries before 09:30", "only on VWAP's / the 50 EMA's / Supertrend's side",
                         "the stop 0.75x / 1.5x as far", "the target at 1.5R / 3R", "half the holding time"],
                "rules": {"choose_share": CHOOSE_SHARE, "min_sessions": MIN_SESSIONS, "min_trades": MIN_TRADES, "min_live": MIN_LIVE}}

    async def stop(self) -> None:
        if self.running():
            self.task.cancel()
