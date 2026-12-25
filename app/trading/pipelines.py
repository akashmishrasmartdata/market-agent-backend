"""
Model retraining pipelines: one per model the trader uses, separate from what the learner does with each model's calls.

The learner (learning.py) decides how much a model's call counts from how often it was right (that is model selection).
These pipelines change the models themselves: each one trains, refits or recalibrates its model on fresh market data,
checks the result on data the fit never saw next to the model in use (the champion), and only then lets the trader use
it. A model that stops passing its own check on new data is retired: the trader goes back to what it did before (the
per-call fit, or the per-instrument models).

  direction            LightGBM + XGBoost: one pooled model per bar size (5m, 15m) from an intraday dataset (the
                       DATA_SYMBOLS' last sessions), tested session by session on the latest ones next to the per-
                       instrument models the trader trains each morning and next to the champion (on sessions it never
                       saw). Promoted only when it beats the base rate, the per-instrument models and the champion.
  kronos               Kronos-mini fine-tuned weekly on the same 5-minute bars with their clock times; judged on held-out
                       windows (cross-entropy of the forecast bars' tokens and sampled forecasts) next to the pre-trained
                       weights and the champion. The pre-trained model's own scores there are the forecast evaluation.
  hmm, garch,          recalibrated each evening on the Nifty futures' last ~60 sessions of 5-minute bars, the latest
  isolation_forest     5 sessions held out: the new fit must pass its own check there (HMM: better than one Gaussian;
                       GARCH: better than EWMA; Isolation Forest: flag rate within 3x of the share it is set to) and be
                       better than the champion on the same bars. The trader's market check then scores the kept model
                       every 5 minutes instead of fitting a new one on each call.
  finbert              no retraining (pre-trained, non-commercial licence): evaluated on labelled headlines, by people
                       (POST .../finbert/labels) and by the market (the stock's move over the next session, net of the
                       Nifty's, beyond +-1%).
  trade_outcome        the trade-outcome model's champion / challenger (meta.py): the challenger learns from all but the
                       newest trades and both are scored on those newest ones.
  strategy_selection   the bandit's allocation by market regime (allocation.py), checked walk-forward: day by day, the
                       sizes it would have given from the trades before that day, applied to that day's trades.

A model that passes takes over by itself only with MODEL_AUTO_PROMOTE on (config.py; off by default): otherwise it is kept
as a pending candidate (its metrics, when and why) next to the champion in use, and becomes the champion only when the owner
approves it (approve / reject below, the API's /pipelines/{key}/candidates/{slot}/approve). Retiring a champion that fails
its own check is a safety action and is never held back.

Scheduled after the market's close (from RUN_FROM, never during the session), each at its own interval, one at a time;
also on demand (heavy ones only outside market hours) and when live drift is seen (direction: the champion's live hit
rate below its tested accuracy). Every run is kept (RUNS_KEPT per pipeline) with its data, scores and decision.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .. import config
from ..intraday import DEFAULT_SYMBOLS, finished, in_session
from ..market.data import MarketDataError
from ..ml_server import MlServerError
from . import allocation, store
from .views import IST

logger = logging.getLogger("trading.pipelines")

KEY = "pipeline:"
SETTINGS_KEY = "pipeline-settings"
LABELS_KEY = "pipeline-labels:finbert"
TRACK_PREFIX = "models:track:"
RUNS_KEPT = 30
RUN_FROM = 16 * 60  # IST minute of day after which scheduled runs may start on a weekday
QUIET = (8 * 60 + 45, 15 * 60 + 45)  # heavy runs are not started by hand in this IST window on weekdays
DATA_SYMBOLS = list(DEFAULT_SYMBOLS)
DIRECTION_FRAMES = {"5m": 6, "15m": 2}  # bar size -> bars ahead (the trader's ahead_for: about 30 minutes)
DIRECTION_DAYS = 180  # calendar days of bars fetched (about 120 sessions)
MARKET_DAYS = 90
HOLDOUT_SESSIONS = 5
BARS_PER_SESSION_5M = 75
LABEL_MOVE_PCT = 1.0  # FinBERT market labels: the stock's move net of the Nifty's over the next session
LABELS_KEPT = 3000
TRACK_DAYS = 90
DRIFT_MIN_CALLS = 300

SPECS: Dict[str, dict] = {
    "direction": {"name": "LightGBM + XGBoost", "task": "up or down in about 30 minutes", "requirement": "Intraday dataset-based retraining",
                  "every_days": 1, "heavy": True},
    "kronos": {"name": "Kronos-mini", "task": "price paths (expected return)", "requirement": "Periodic fine-tuning and forecast evaluation",
               "every_days": 7, "heavy": True},
    "hmm": {"name": "Hidden Markov model", "task": "market regime (turbulent?)", "requirement": "Market regime recalibration", "every_days": 1},
    "garch": {"name": "GARCH(1,1)", "task": "expected volatility", "requirement": "Volatility parameter refitting", "every_days": 1},
    "isolation_forest": {"name": "Isolation Forest", "task": "unusual market activity", "requirement": "Anomaly model retraining", "every_days": 1},
    "finbert": {"name": "FinBERT", "task": "news sentiment", "requirement": "Labelled financial sentiment evaluation", "every_days": 7},
    "trade_outcome": {"name": "Trade-outcome model", "task": "will a trade reach its target first?", "requirement": "Continuous validated candidate training",
                      "every_days": 1},
    "strategy_selection": {"name": "Strategy allocation (bandit)", "task": "each strategy's share of risk in each market regime",
                           "requirement": "Market regime-based performance learning", "every_days": 1},
}
# Pipelines whose champion the trader uses (the others only evaluate, or are used through meta.py / allocation.py).
USED_BY_TRADER = ("direction", "kronos", "hmm", "garch", "isolation_forest")


class PipelineError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


def _r(x: Any, n: int = 4) -> Any:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), n)


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, IST).isoformat()


def series_body(symbol: str, bars: List[list]) -> dict:
    """Bars with their clock times (IST, with the offset: the ML server keeps the wall-clock time)."""
    return {"symbol": symbol, "dates": [_iso(b[0]) for b in bars], "open": [b[1] for b in bars], "high": [b[2] for b in bars],
            "low": [b[3] for b in bars], "close": [b[4] for b in bars], "volume": [b[5] for b in bars]}


def _missing_route(exc: MlServerError) -> bool:
    return exc.status in (404, 405)


def _mean(xs: List[Optional[float]]) -> Optional[float]:
    v = [x for x in xs if x is not None]
    return float(np.mean(v)) if v else None


def quiet_hours(now: float) -> bool:
    """True during the trading day's busy window (heavy runs would slow the ML server the trader needs)."""
    t = datetime.fromtimestamp(now, IST)
    m = t.hour * 60 + t.minute
    return t.weekday() < 5 and QUIET[0] <= m < QUIET[1]


def classification_report(pairs: List[Tuple[str, str]]) -> dict:
    """pairs: (true label, predicted label). Accuracy, the majority baseline, macro F1, per-class precision / recall
    and the confusion matrix (rows = true)."""
    classes = ["positive", "neutral", "negative"]
    n = len(pairs)
    if not n:
        return {"n": 0}
    acc = sum(t == p for t, p in pairs) / n
    counts = {c: sum(t == c for t, _ in pairs) for c in classes}
    majority = max(counts.values()) / n
    per, f1s = {}, []
    for c in classes:
        tp = sum(t == c and p == c for t, p in pairs)
        fp = sum(t != c and p == c for t, p in pairs)
        fn = sum(t == c and p != c for t, p in pairs)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec and rec else 0.0
        if counts[c]:
            f1s.append(f1)
        per[c] = {"n": counts[c], "precision": _r(prec), "recall": _r(rec), "f1": _r(f1)}
    se = math.sqrt(max(acc * (1 - acc), 1e-12) / n)
    return {"n": n, "accuracy": _r(acc), "majority_baseline": _r(majority), "beats_baseline": acc - 2 * se > majority,
            "macro_f1": _r(float(np.mean(f1s)) if f1s else None), "classes": per,
            "confusion": {t: {p: sum(a == t and b == p for a, b in pairs) for p in classes} for t in classes}}


def bandit_check(samples: List[dict], days: int = 60, draws: int = 1000, seed: int = 11) -> dict:
    """Walk-forward check of the bandit's sizes: for each day with live or replay trades, the allocation from the samples
    before that day only, applied to that day's trades. Bandit-weighted mean R (sum f r / sum f) next to the flat mean;
    a positive difference means it gave more of the risk to what then did better. A 90% interval from resampling days."""
    rows = [t for t in samples if t.get("r") is not None and t.get("strategy") and t.get("day")]
    real = sorted({t["day"] for t in rows if t.get("source") in ("live", "replay")})[-days:]
    out_rows = []
    for d in real:
        before = [t for t in rows if t["day"] < d]
        if not before:
            continue
        alloc = allocation.compute(before)
        for t in rows:
            if t["day"] == d and t.get("source") in ("live", "replay"):
                f, _ = allocation.factor(alloc, t["strategy"], t.get("regime") or "uncertain")
                out_rows.append((d, float(np.clip(t["r"], -3, 6)), f, t.get("regime") or "uncertain"))
    if len(out_rows) < 30 or len({x[0] for x in out_rows}) < 5:
        return {"trades": len(out_rows), "days": len({x[0] for x in out_rows}), "verdict": "too few",
                "note": "needs 30 live or replay trades over 5 days with earlier trades to learn from"}
    r = np.array([x[1] for x in out_rows])
    f = np.array([x[2] for x in out_rows])
    day_of = np.array([x[0] for x in out_rows])
    flat, weighted = float(r.mean()), float((f * r).sum() / f.sum())
    uniq = sorted(set(day_of))
    idx = {d: np.where(day_of == d)[0] for d in uniq}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(draws):
        pick = np.concatenate([idx[d] for d in rng.choice(uniq, len(uniq))])
        diffs.append(float((f[pick] * r[pick]).sum() / f[pick].sum() - r[pick].mean()))
    lo, hi = float(np.percentile(diffs, 5)), float(np.percentile(diffs, 95))
    verdict = "helps" if lo > 0 else "hurts" if hi < 0 else "unclear"
    by_regime = {}
    for reg in sorted({x[3] for x in out_rows}):
        k = np.array([x[3] == reg for x in out_rows])
        by_regime[reg] = {"trades": int(k.sum()), "flat_mean_r": _r(r[k].mean(), 3), "bandit_mean_r": _r((f[k] * r[k]).sum() / f[k].sum(), 3),
                          "sized_down": int((f[k] < 1).sum())}
    return {"trades": len(out_rows), "days": len(uniq), "flat_mean_r": _r(flat, 3), "bandit_mean_r": _r(weighted, 3),
            "difference_r": _r(weighted - flat, 3), "interval_90": [_r(lo, 3), _r(hi, 3)], "sized_down": int((f < 1).sum()),
            "verdict": verdict, "by_regime": by_regime}


class Pipelines:
    def __init__(self, services, cache, meta=None, on_change: Optional[Callable[[], Any]] = None) -> None:
        self.services = services
        self.cache = cache
        self.meta = meta
        self.on_change = on_change
        self._lock = asyncio.Lock()
        self.running: Optional[str] = None
        self._task: Optional[asyncio.Task] = None

    # --- records -------------------------------------------------------------------------------------------------------

    async def record(self, key: str) -> dict:
        got = await self.cache.get(KEY + key)
        base = {"key": key, **SPECS[key], "state": "never run", "champion": {}, "pending": {}, "runs": [], "drift": None, "last_run": None}
        return {**base, **(got or {}), **{k: SPECS[key][k] for k in SPECS[key]}}

    async def _save(self, rec: dict) -> None:
        await self.cache.put(KEY + rec["key"], rec)

    async def settings(self) -> dict:
        got = await self.cache.get(SETTINGS_KEY) or {}
        return {"use": {k: bool((got.get("use") or {}).get(k, True)) for k in USED_BY_TRADER}}

    async def set_use(self, key: str, use: bool) -> dict:
        if key not in USED_BY_TRADER:
            raise PipelineError(f"{SPECS.get(key, {}).get('name', key)} is not used by the trader directly: nothing to switch")
        s = await self.settings()
        s["use"][key] = bool(use)
        await self.cache.put(SETTINGS_KEY, s)
        await self._changed()
        return s

    async def status(self, now: Optional[float] = None) -> dict:
        now = now or time.time()
        use = (await self.settings())["use"]
        rows = []
        for key in SPECS:
            rec = await self.record(key)
            rec["used_by_trader"] = key in USED_BY_TRADER
            rec["in_use"] = bool(rec.get("champion")) and use.get(key, True) if key in USED_BY_TRADER else None
            rec["use"] = use.get(key) if key in USED_BY_TRADER else None
            rec["next_due"] = self._next_due(rec, now)
            rec["runs"] = list(reversed(rec.get("runs") or []))[:10]
            rows.append(rec)
        return {"pipelines": rows, "running": self.running, "data_symbols": DATA_SYMBOLS,
                "schedule": "after the close (16:00 IST), each at its own interval; heavy runs never during market hours"}

    async def in_use(self) -> dict:
        """What the trader should use now: each used pipeline's champion (when switched on)."""
        use = (await self.settings())["use"]
        out: Dict[str, Any] = {}
        for key in USED_BY_TRADER:
            if not use.get(key, True):
                continue
            ch = (await self.record(key)).get("champion") or {}
            if ch:
                out[key] = ch
        return out

    async def _changed(self) -> None:
        if self.on_change:
            try:
                res = self.on_change()
                if asyncio.iscoroutine(res):
                    await res
            except Exception:  # noqa: BLE001 - the traders pick it up on their next refresh anyway
                logger.exception("could not tell the traders about the new models")

    def _next_due(self, rec: dict, now: float) -> Optional[float]:
        last = rec.get("last_run")
        every = rec["every_days"] * 86400 - 2 * 3600
        due = (last or 0) + every
        t = datetime.fromtimestamp(max(due, now), IST)
        # The next moment at or after `due` when a scheduled run may start.
        for _ in range(10):
            m = t.hour * 60 + t.minute
            if t.weekday() >= 5 or m >= RUN_FROM:
                return t.timestamp()
            t = t.replace(hour=RUN_FROM // 60, minute=RUN_FROM % 60, second=0, microsecond=0)
        return t.timestamp()

    # --- running -------------------------------------------------------------------------------------------------------

    async def due(self, now: Optional[float] = None) -> List[str]:
        now = now or time.time()
        out = []
        for key in SPECS:
            rec = await self.record(key)
            if (rec.get("drift") or {}).get("state") == "drifting" and not (rec.get("drift") or {}).get("handled") and not quiet_hours(now):
                out.append(key)
                continue
            nd = self._next_due(rec, now)
            if nd is not None and nd <= now:
                out.append(key)
        return out

    async def tick(self, now: Optional[float] = None) -> List[str]:
        """Runs the pipelines that are due, one after another (the manager calls this every few minutes)."""
        now = now or time.time()
        try:
            await self.check_drift(now)
        except Exception:  # noqa: BLE001
            logger.exception("drift check failed")
        ran = []
        for key in await self.due(now):
            rec = await self.record(key)
            trigger = "drift" if (rec.get("drift") or {}).get("state") == "drifting" else "schedule"
            await self.run(key, trigger)
            ran.append(key)
        return ran

    def start(self, key: str, trigger: str = "manual", now: Optional[float] = None) -> None:
        """A run by hand, in the background (POST .../run); refused while another runs or, for a heavy one, during market
        hours."""
        if key not in SPECS:
            raise PipelineError(f"no pipeline {key!r}; there are: {', '.join(SPECS)}", 404)
        if self.running or (self._task and not self._task.done()):
            raise PipelineError(f"the {SPECS[self.running or key]['name']} pipeline is running; try again when it has finished", 409)
        if SPECS[key].get("heavy") and quiet_hours(now or time.time()):
            raise PipelineError(f"the {SPECS[key]['name']} pipeline keeps the ML server busy for minutes, so it runs only outside market hours "
                                "(before 08:45 or after 15:45 IST, or at the weekend)", 409)
        self._task = asyncio.create_task(self.run(key, trigger), name=f"pipeline-{key}")

    async def run(self, key: str, trigger: str = "schedule") -> dict:
        async with self._lock:
            self.running = key
            started = time.time()
            rec = await self.record(key)
            rec["state"] = "running"
            await self._save(rec)
            try:
                run = await getattr(self, f"_run_{key}")(rec)
            except MlServerError as exc:
                if _missing_route(exc):
                    run = {"decision": "waiting", "why": "the ML server does not have this pipeline's routes yet (its update needs deploying)"}
                else:
                    run = {"decision": "error", "why": f"the ML server failed: {exc}"}
            except MarketDataError as exc:
                run = {"decision": "error", "why": f"market data failed: {exc}"}
            except Exception as exc:  # noqa: BLE001 - one pipeline failing never stops the others or the trader
                logger.exception("pipeline %s failed", key)
                run = {"decision": "error", "why": f"{type(exc).__name__}: {exc}"[:300]}
            finally:
                self.running = None
            run.update({"at": started, "trigger": trigger, "seconds": round(time.time() - started, 1)})
            rec = await self.record(key)  # the run may have changed the champion
            rec.update({k: v for k, v in run.pop("_record", {}).items()})
            rec["runs"] = (rec.get("runs") or [])[-(RUNS_KEPT - 1):] + [run]
            rec["last_run"] = started
            rec["state"] = {"promoted": "ok", "kept champion": "ok", "evaluated": "ok", "retired": "retired", "no model": "no model",
                            "waiting": "waiting", "error": "error", "candidate pending": "candidate pending"}.get(run["decision"], "ok")
            if trigger == "drift" and rec.get("drift"):
                rec["drift"]["handled"] = True
            await self._save(rec)
        if run["decision"] in ("promoted", "retired") and key in USED_BY_TRADER:
            await self._changed()
        return run

    # --- promotion: by itself only with MODEL_AUTO_PROMOTE, else the owner's approval ------------------------------------

    @staticmethod
    def _passed(champions: dict, pending: dict, slot: str, new: dict, champ_fails: bool, why: str, metrics: Any) -> str:
        """A new model that passed its held-out checks, for one slot (a bar size, "5m", "nifty"). MODEL_AUTO_PROMOTE on:
        it becomes the champion now, as before ("promoted"). Off (the default): it is kept as the slot's pending candidate,
        with its metrics, when and why, and the champion in use stays ("candidate pending") — unless that champion now
        fails its own check, which retires it at once (a safety action: "retired"; the trader goes back to what it did
        before a champion, never to the unapproved candidate)."""
        if config.MODEL_AUTO_PROMOTE:
            champions[slot] = new
            pending.pop(slot, None)
            return "promoted"
        pending[slot] = {"candidate": new, "metrics": metrics, "at": time.time(), "why": why,
                         "replaces": (champions.get(slot) or {}).get("id"), "state": "waiting for the owner's approval (MODEL_AUTO_PROMOTE is off)"}
        if champ_fails and slot in champions:
            champions.pop(slot, None)
            return "retired"
        return "candidate pending"

    async def candidates(self) -> List[dict]:
        """Every model waiting for the owner's approval: per pipeline and slot, the candidate, its metrics, when and why,
        and the champion it would replace (none = nothing in use there now)."""
        out: List[dict] = []
        for key in SPECS:
            if key == "trade_outcome":
                continue
            rec = await self.record(key)
            for slot, c in (rec.get("pending") or {}).items():
                out.append({"pipeline": key, "name": SPECS[key]["name"], "slot": slot, **c, "champion_now": (rec.get("champion") or {}).get(slot)})
        if self.meta is not None:
            st = await self.meta.load()
            c = st.get("pending")
            if c:
                out.append({"pipeline": "trade_outcome", "name": SPECS["trade_outcome"]["name"], "slot": "all", "candidate": c,
                            "metrics": {"auc": c.get("auc"), "holdout": c.get("holdout"), "trades": c.get("trades")}, "at": c.get("at"),
                            "why": c.get("why"), "replaces": (st.get("champion") or {}).get("model_id"), "champion_now": st.get("champion"),
                            "state": "waiting for the owner's approval (MODEL_AUTO_PROMOTE is off)"})
        return out

    async def decide(self, key: str, slot: str, approve: bool, by: Optional[str] = None, note: str = "") -> dict:
        """The owner's decision on a pending candidate: approved, it becomes the slot's champion (the traders use it at
        once); rejected, it is dropped and the champion stays. The only way a candidate becomes a champion while
        MODEL_AUTO_PROMOTE is off."""
        if key not in SPECS:
            raise PipelineError(f"no pipeline {key!r}; there are: {', '.join(SPECS)}", 404)
        if key == "trade_outcome":
            if self.meta is None:
                raise PipelineError("no trade-outcome model here", 404)
            try:
                return await (self.meta.approve(by, note) if approve else self.meta.reject(by, note))
            except ValueError as exc:
                raise PipelineError(str(exc), 404) from exc
        if self._lock.locked():
            raise PipelineError(f"the {SPECS[self.running or key]['name']} pipeline is running; decide when it has finished", 409)
        async with self._lock:
            rec = await self.record(key)
            pending = dict(rec.get("pending") or {})
            c = pending.pop(slot, None)
            if c is None:
                raise PipelineError(f"the {SPECS[key]['name']} pipeline has no candidate waiting for {slot!r}", 404)
            champions = dict(rec.get("champion") or {})
            entry = {"at": time.time(), "slot": slot, "candidate": (c.get("candidate") or {}).get("id"), "by": by or "owner", "note": note,
                     "decision": "approved" if approve else "rejected", "replaced": (champions.get(slot) or {}).get("id")}
            if approve:
                champions[slot] = {**(c.get("candidate") or {}), "approved": {"at": entry["at"], "by": entry["by"], "note": note}}
            rec.update(champion=champions, pending=pending, state="candidate pending" if pending else "ok" if champions else "no model")
            rec["decisions"] = (rec.get("decisions") or [])[-(RUNS_KEPT - 1):] + [entry]
            await self._save(rec)
        if approve and key in USED_BY_TRADER:
            await self._changed()
        return {"pipeline": key, "slot": slot, **entry, "champion": champions.get(slot)}

    # --- data ----------------------------------------------------------------------------------------------------------

    def _market(self):
        m = self.services.market
        if not hasattr(m, "intraday_bars"):
            raise PipelineError("these pipelines need intraday bars from Upstox (UPSTOX_ACCESS_TOKEN in Backend/.env)")
        return m

    async def _dataset(self, interval: str, days: int) -> Tuple[List[dict], List[dict]]:
        market = self._market()
        series, skipped = [], []
        for sym in DATA_SYMBOLS:
            try:
                inst, bars = await market.intraday_bars(sym, interval, days)
            except MarketDataError as exc:
                skipped.append({"symbol": sym, "reason": str(exc)[:160]})
                continue
            bars = in_session(finished(bars, interval), inst.exchange)
            if len(bars) < 1000:
                skipped.append({"symbol": sym, "reason": f"only {len(bars)} bars of {interval}"})
                continue
            series.append(series_body(sym, bars[-12000:]))
        return series, skipped

    async def _nifty_bars(self) -> Tuple[str, List[list]]:
        """The Nifty futures' 5-minute bars (what the trader's market check reads), or the index's when the futures
        cannot be looked up (then the Isolation Forest has no volume: the trader then fits on each call, as before)."""
        market = self._market()
        try:
            f = await market.index_future("NIFTY")
            if f and f.get("key") and hasattr(market, "key_bars"):
                bars = await market.key_bars(f["key"], "5m", MARKET_DAYS, name="NIFTY FUT")
                bars = in_session(finished(bars, "5m"), "NFO")
                if len(bars) >= 600:
                    return "NIFTY futures", bars
        except Exception as exc:  # noqa: BLE001
            logger.warning("Nifty futures bars for the pipelines: %s", exc)
        inst, bars = await market.intraday_bars("^NSEI", "5m", MARKET_DAYS)
        return "Nifty 50 index", in_session(finished(bars, "5m"), inst.exchange)

    # --- direction -----------------------------------------------------------------------------------------------------

    async def _run_direction(self, rec: dict) -> dict:
        ml = self.services.ml
        champions = dict(rec.get("champion") or {})
        pending = dict(rec.get("pending") or {})
        out: dict = {"frames": {}}
        promoted = retired = waiting = False
        series5, skipped = await self._dataset("5m", DIRECTION_DAYS)
        out["data"] = {"symbols": [s["symbol"] for s in series5], "skipped": skipped, "days": DIRECTION_DAYS}
        if len(series5) < 2:
            return {**out, "decision": "error", "why": "too few instruments with bars for the dataset"}
        for tf, ahead in DIRECTION_FRAMES.items():
            series = series5 if tf == "5m" else [s for s in [_resample_body(x, 15) for x in series5] if len(s["dates"]) > 400]
            champ = champions.get(tf)
            res = await ml.direction_pooled(series, ahead, test_days=10, max_days=120, keep=True, champion=(champ or {}).get("id"))
            verdict = _judge_direction(res)
            frame = {"ahead": ahead, "sessions": res.get("sessions"), "tested": res.get("test_sessions"), "rows": res.get("tested_rows"),
                     "metrics": verdict["metrics"], "checks": verdict["checks"], "candidate": res.get("model_id")}
            if verdict["promote"]:
                new = {"id": res.get("model_id"), "ahead": ahead, "until": res.get("last_session"), "since": time.time(),
                       "accuracy": verdict["metrics"]["pooled"]["accuracy"], "edge": verdict["edge_by_model"], "metrics": verdict["metrics"]}
                frame["decision"] = self._passed(champions, pending, tf, new, bool(champ and verdict["champion_fails"]), verdict["why"],
                                                 verdict["metrics"])
                promoted |= frame["decision"] == "promoted"
                retired |= frame["decision"] == "retired"
                waiting |= frame["decision"] != "promoted"
            elif champ and verdict["champion_fails"]:
                champions.pop(tf, None)
                frame["decision"] = "retired"
                retired = True
            else:
                frame["decision"] = "kept champion" if champ else "no model"
            frame["why"] = verdict["why"]
            out["frames"][tf] = frame
        decision = ("promoted" if promoted else "retired" if retired else "candidate pending" if waiting
                    else ("kept champion" if champions else "no model"))
        why = "; ".join(f"{tf}: {f['why']}" for tf, f in out["frames"].items())
        return {**out, "decision": decision, "why": why, "_record": {"champion": champions, "pending": pending}}

    # --- kronos --------------------------------------------------------------------------------------------------------

    async def _run_kronos(self, rec: dict) -> dict:
        ml = self.services.ml
        champions = dict(rec.get("champion") or {})
        pending = dict(rec.get("pending") or {})
        champ = champions.get("5m")
        series, skipped = await self._dataset("5m", 90)
        if not series:
            return {"decision": "error", "why": "no instrument had enough bars", "data": {"skipped": skipped}}
        res = await ml.kronos_finetune(series, DIRECTION_FRAMES["5m"], champion=(champ or {}).get("id"), model="kronos-mini", context=256,
                                       steps=300, batch=16, learning_rate=2e-5, holdout_share=0.2, eval_windows=8, ce_windows=48, samples=8,
                                       max_seconds=1500)
        h = res.get("holdout") or {}
        ce = h.get("cross_entropy") or {}
        fc = h.get("forecasts") or {}
        ref = "champion" if ce.get("champion") is not None else "pretrained"
        tuned_skill = (fc.get("fine_tuned") or {}).get("skill")
        ref_skill = (fc.get(ref) or {}).get("skill")
        skill_ok = tuned_skill is None or ref_skill is None or tuned_skill >= ref_skill - 0.01
        run = {"data": {"symbols": [s["symbol"] for s in series], "skipped": skipped, "days": 90},
               "metrics": {"cross_entropy": ce, "forecasts": fc, "steps": res.get("steps"), "loss_start": res.get("loss_start"),
                           "loss_end": res.get("loss_end"), "train_seconds": res.get("train_seconds")},
               "evaluation": fc.get("pretrained"), "candidate": res.get("variant_id")}
        champ_fails = bool(champ and ce.get("champion") is not None and ce.get("pretrained") is not None and ce["champion"] > ce["pretrained"])
        if res.get("better") and skill_ok:
            new = {"id": res.get("variant_id"), "ahead": DIRECTION_FRAMES["5m"], "since": time.time(), "cross_entropy": ce.get("fine_tuned"),
                   "skill": tuned_skill, "direction_hit_rate": (fc.get("fine_tuned") or {}).get("direction_hit_rate")}
            why = f"the fine-tuned weights forecast the held-out bars better (cross-entropy {ce.get('fine_tuned')} vs {ref} {ce.get(ref)})"
            how = self._passed(champions, pending, "5m", new, champ_fails, why, run["metrics"])
            if how == "retired":
                why += "; the fine-tuned champion in use now forecasts them worse than the pre-trained weights: back to the pre-trained until you decide"
            return {**run, "decision": how, "why": why, "_record": {"champion": champions, "pending": pending}}
        if champ_fails:
            champions.pop("5m", None)
            return {**run, "decision": "retired", "_record": {"champion": champions},
                    "why": "the fine-tuned champion now forecasts the held-out bars worse than the pre-trained weights: back to the pre-trained"}
        why = ("the fine-tuned weights were not better on the held-out bars" if not res.get("better")
               else f"lower cross-entropy but worse sampled forecasts (skill {tuned_skill} vs {ref_skill})")
        return {**run, "decision": "kept champion" if champ else "no model", "why": why}

    # --- market models: HMM, GARCH, Isolation Forest ---------------------------------------------------------------------

    async def _market_fit(self, rec: dict, kind: str) -> dict:
        ml = self.services.ml
        source, bars = await self._nifty_bars()
        bars = bars[-4900:]
        if len(bars) < 600:
            return {"decision": "error", "why": f"only {len(bars)} five-minute bars of the Nifty"}
        body = series_body("NIFTY", bars)
        holdout = HOLDOUT_SESSIONS * BARS_PER_SESSION_5M
        champions = dict(rec.get("champion") or {})
        pending = dict(rec.get("pending") or {})
        champ = champions.get("nifty")
        refit = {"keep": True, "holdout": holdout}
        if champ:
            refit["champion"] = champ["id"]
        data = {"instrument": source, "bars": len(bars), "from": _iso(bars[0][0])[:10], "to": _iso(bars[-1][0])[:10], "holdout_bars": holdout}
        if kind == "hmm":
            res = await ml.regime(body, 2, **refit)
            h = res.get("holdout") or {}
            passes = bool(h.get("beats_gaussian")) and (res.get("validation") or {}).get("status") != "FAILED"
            champ_fails = h.get("champion_beats_gaussian") is False
            metrics = {"holdout_loglik": h.get("candidate"), "champion_loglik": h.get("champion"), "gaussian_loglik": h.get("gaussian"),
                       "turbulent_auc": h.get("turbulent_auc"), "champion_turbulent_auc": h.get("champion_turbulent_auc"),
                       "validation": (res.get("validation") or {}).get("status"), "states": [s.get("label") for s in res.get("states") or []]}
            own = "explains the unseen bars better than one Gaussian" if passes else "does not explain the unseen bars better than one Gaussian"
        elif kind == "garch":
            res = await ml.volatility(body, 6, 252 * 75, **refit)
            h = res.get("holdout") or {}
            passes = bool(h.get("beats_ewma"))
            champ_fails = h.get("champion") is not None and h.get("ewma") is not None and h["champion"] >= h["ewma"]
            metrics = {"holdout_qlike": h.get("candidate"), "champion_qlike": h.get("champion"), "ewma_qlike": h.get("ewma"),
                       "params": res.get("params"), "validation": (res.get("validation") or {}).get("status")}
            own = "forecasts the unseen bars' volatility better than EWMA" if passes else "does not beat EWMA on the unseen bars"
        else:
            res = await ml.anomaly(body, 20, **refit)
            h = res.get("holdout") or {}
            c = h.get("candidate") or {}
            cc = h.get("champion") or {}
            limit = math.log(3)
            passes = c.get("calibration") is not None and c["calibration"] <= limit
            champ_fails = cc.get("calibration") is not None and cc["calibration"] > limit
            metrics = {"holdout": c, "champion": cc or None, "contamination": res.get("contamination"), "features": res.get("features")}
            own = (f"calls {c.get('flag_rate')} of the unseen bars unusual (set to {res.get('contamination')})" if c.get("flag_rate") is not None
                   else "could not be checked on the unseen bars")
        better = bool(h.get("better"))
        run = {"data": data, "metrics": metrics, "candidate": res.get("model_id")}
        if passes and better:
            new = {"id": res.get("model_id"), "since": time.time(), "metrics": metrics, "instrument": source,
                   "volume": "volume_z" in (res.get("features") or []) if kind == "isolation_forest" else None}
            why = f"the new fit {own}" + (" and beats the champion there" if champ else "")
            how = self._passed(champions, pending, "nifty", new, bool(champ and champ_fails), why, metrics)
            if how == "retired":
                why += "; the champion in use no longer passes its own check on the latest bars: the trader fits on each call until you decide"
            return {**run, "decision": how, "why": why, "_record": {"champion": champions, "pending": pending}}
        if champ and champ_fails:
            champions.pop("nifty", None)
            return {**run, "decision": "retired", "_record": {"champion": champions},
                    "why": f"the champion no longer passes on the latest bars and the new fit {'is not better' if passes else own}: "
                           "the trader fits on each call again"}
        why = own if not passes else "the champion is still better on the unseen bars"
        return {**run, "decision": "kept champion" if champ else "no model", "why": why}

    async def _run_hmm(self, rec: dict) -> dict:
        return await self._market_fit(rec, "hmm")

    async def _run_garch(self, rec: dict) -> dict:
        return await self._market_fit(rec, "garch")

    async def _run_isolation_forest(self, rec: dict) -> dict:
        return await self._market_fit(rec, "isolation_forest")

    # --- FinBERT -------------------------------------------------------------------------------------------------------

    async def labels(self) -> dict:
        got = await self.cache.get(LABELS_KEY) or {}
        return {"human": got.get("human") or [], "market": got.get("market") or [], "pending": got.get("pending") or []}

    async def add_labels(self, items: List[dict], by: str = "user") -> dict:
        lab = await self.labels()
        known = {x["text"] for x in lab["human"]}
        added = 0
        for it in items:
            text = str(it.get("text") or "").strip()[:1000]
            label = str(it.get("label") or "").lower()
            if not text or label not in ("positive", "neutral", "negative"):
                raise PipelineError("each label needs a text and one of positive, neutral, negative")
            if text in known:
                lab["human"] = [x for x in lab["human"] if x["text"] != text]
            lab["human"].append({"text": text, "label": label, "by": by, "at": time.time()})
            known.add(text)
            added += 1
        lab["human"] = lab["human"][-LABELS_KEPT:]
        await self.cache.put(LABELS_KEY, lab)
        return {"added": added, "human_labels": len(lab["human"])}

    async def _market_labels(self, lab: dict) -> dict:
        """Headlines of the dataset's stocks, labelled by what the stock did over the next session (75 five-minute bars)
        net of the Nifty, once that session has passed."""
        sentiment = getattr(self.services, "sentiment", None)
        if sentiment is None or not hasattr(self.services.market, "intraday_bars"):
            return {"added": 0, "note": "no news or intraday bars here"}
        pending = {x["text"]: x for x in lab["pending"]}
        done = {x["text"] for x in lab["market"]}
        for sym in [s for s in DATA_SYMBOLS if not s.startswith("^")]:
            try:
                res = await sentiment.sentiment(sym)
            except Exception:  # noqa: BLE001
                continue
            for h in res.get("headlines") or []:
                if h.get("title") and h.get("published") and h["title"] not in done:
                    pending.setdefault(h["title"], {"text": h["title"], "symbol": sym, "published": h["published"]})
        _, nifty = await self.services.market.intraday_bars("^NSEI", "5m", 12)
        bars_of: Dict[str, List[list]] = {}
        added, still = 0, []
        now = time.time()
        for p in pending.values():
            try:
                t = datetime.fromisoformat(str(p["published"]).replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
            if now - t > 12 * 86400:
                continue  # too old for the bars kept here
            if p["symbol"] not in bars_of:
                try:
                    bars_of[p["symbol"]] = (await self.services.market.intraday_bars(p["symbol"], "5m", 12))[1]
                except MarketDataError:
                    bars_of[p["symbol"]] = []
            move = _reaction(bars_of[p["symbol"]], nifty, t)
            if move is None:
                still.append(p)
                continue
            label = "positive" if move >= LABEL_MOVE_PCT else "negative" if move <= -LABEL_MOVE_PCT else "neutral"
            lab["market"].append({**p, "move_pct": _r(move, 3), "label": label})
            added += 1
        lab["market"] = lab["market"][-LABELS_KEPT:]
        lab["pending"] = still[-LABELS_KEPT:]
        return {"added": added, "pending": len(lab["pending"])}

    async def _run_finbert(self, rec: dict) -> dict:
        lab = await self.labels()
        gathered = await self._market_labels(lab)
        await self.cache.put(LABELS_KEY, lab)
        texts = list(dict.fromkeys([x["text"] for x in lab["human"]] + [x["text"] for x in lab["market"]]))
        if not texts:
            return {"decision": "evaluated", "why": "no labelled headlines yet", "data": gathered}
        scores: Dict[str, Tuple[str, float]] = {}
        for i in range(0, len(texts), 64):
            part = texts[i : i + 64]
            res = await self.services.ml.sentiment(part)
            for t, r in zip(part, res.get("results") or []):
                if r.get("label"):
                    scores[t] = (str(r["label"]), float(r.get("score") or 0))
        human = classification_report([(x["label"], scores[x["text"]][0]) for x in lab["human"] if x["text"] in scores])
        market = classification_report([(x["label"], scores[x["text"]][0]) for x in lab["market"] if x["text"] in scores])
        calls = [(scores[x["text"]][1], x["move_pct"]) for x in lab["market"] if x["text"] in scores and scores[x["text"]][0] != "neutral"]
        agree = sum((s > 0) == (m > 0) for s, m in calls if m != 0)
        n = sum(1 for _, m in calls if m != 0)
        direction = {"calls": n, "same_direction": _r(agree / n) if n else None,
                     "beats_coin": bool(n >= 30 and agree / n - 2 * math.sqrt(0.25 / n) > 0.5)}
        if human.get("n", 0) >= 50:
            trusted = bool(human.get("beats_baseline"))
            why = (f"on {human['n']} headlines labelled by people it is right {human['accuracy']:.0%} of the time "
                   f"(always saying the commonest label: {human['majority_baseline']:.0%})")
        elif n >= 30:
            trusted = direction["beats_coin"]
            why = f"its positive / negative calls went the way the stock then moved {direction['same_direction']:.0%} of the time ({n} calls)"
        else:
            trusted = None
            why = f"too few labels to judge it ({human.get('n', 0)} by people, {n} market-labelled calls); label headlines to speed this up"
        return {"decision": "evaluated", "why": why, "data": {**gathered, "human_labels": len(lab["human"]), "market_labels": len(lab["market"])},
                "metrics": {"human": human, "market": market, "direction": direction, "trusted": trusted},
                "_record": {"trusted": trusted}}

    # --- trade outcome, strategy selection -------------------------------------------------------------------------------

    async def _run_trade_outcome(self, rec: dict) -> dict:
        if self.meta is None:
            return {"decision": "error", "why": "no trade-outcome model here"}
        st = await self.meta.check(await store.samples())
        state = st.get("state")
        decision = {"useful": "promoted" if (st.get("decision") or "").startswith("the new model took over") else "kept champion",
                    "no edge": "no model", "learning": "no model", "waiting": "waiting", "error": "error"}.get(state, "kept champion")
        if (st.get("decision") or "").startswith("rolled back"):
            decision = "retired"
        elif (st.get("decision") or "").startswith("a new model passed"):  # MODEL_AUTO_PROMOTE off: it waits for the owner (meta.py)
            decision = "candidate pending"
        return {"decision": decision, "why": st.get("decision") or st.get("note"), "metrics": {k: st.get(k) for k in
                ("trades", "live_trades", "win_rate", "models", "holdout", "live_check", "champion")},
                "_record": {"champion": {"all": st["champion"]} if st.get("champion") and st.get("useful") else {}}}

    async def _run_strategy_selection(self, rec: dict) -> dict:
        samples = await store.samples()
        check = await asyncio.to_thread(bandit_check, samples)
        alloc = await asyncio.to_thread(allocation.compute, samples)
        table = {reg: sorted(({"strategy": sid, **{k: a[k] for k in ("n", "mean_r", "p_positive", "factor")}} for sid, a in rows.items()),
                             key=lambda x: -x["p_positive"])[:8]
                 for reg, rows in alloc.items()}
        why = {"helps": f"its sizes gave more risk to what then did better: {check.get('difference_r')}R a trade (90% interval {check.get('interval_90')})",
               "hurts": f"its sizes gave more risk to what then did worse: {check.get('difference_r')}R a trade (90% interval {check.get('interval_90')})",
               "unclear": f"no clear effect yet: {check.get('difference_r')}R a trade (90% interval {check.get('interval_90')})"}.get(check["verdict"],
                                                                                                                                    check.get("note"))
        return {"decision": "evaluated", "why": why, "metrics": {"walk_forward": check, "by_regime": table}, "_record": {"verdict": check["verdict"]}}

    # --- live drift --------------------------------------------------------------------------------------------------------

    async def track(self, days: int = 5) -> Dict[tuple, dict]:
        """The trader's model calls scored at their own horizon (engine.py, end of day), last `days` days: (model, bar
        size, how it was made) -> {n, hits, brier}."""
        rows = []
        for value in (await self.cache.prefix(TRACK_PREFIX)).values():
            rows += value or []
        if not rows:
            return {}
        recent = sorted({r["day"] for r in rows})[-days:]
        out: Dict[tuple, dict] = defaultdict(lambda: {"n": 0, "hits": 0, "brier": 0.0, "days": set()})
        for r in rows:
            if r["day"] in recent:
                o = out[(r["model"], r["tf"], r.get("how") or "own")]
                o["n"] += r["n"]
                o["hits"] += r["hits"]
                o["brier"] += r["brier"]
                o["days"].add(r["day"])
        return {k: {"n": v["n"], "hit_rate": _r(v["hits"] / v["n"]) if v["n"] else None, "brier": _r(v["brier"] / v["n"]) if v["n"] else None,
                    "days": len(v["days"])} for k, v in out.items()}

    async def check_drift(self, now: Optional[float] = None) -> dict:
        """Direction champion: its live hit rate on the last sessions next to the accuracy it was promoted with. Below by
        more than two standard errors (at least DRIFT_MIN_CALLS calls) = drifting: retrained at the next tick, and retired
        then unless a new model passes."""
        rec = await self.record("direction")
        champions = rec.get("champion") or {}
        if not champions:
            return {}
        tr = await self.track()
        drift: dict = {"at": now or time.time(), "frames": {}, "state": "stable"}
        for tf, ch in champions.items():
            calls = [tr.get((m, tf, "pooled")) for m in ("lightgbm", "xgboost")]
            calls = [c for c in calls if c and c["n"]]
            if not calls:
                continue
            n = sum(c["n"] for c in calls)
            live = sum(c["hit_rate"] * c["n"] for c in calls) / n
            tested = ch.get("accuracy")
            se = math.sqrt(max(tested * (1 - tested), 1e-9) / n) if tested is not None else None
            low = tested is not None and n >= DRIFT_MIN_CALLS and live < tested - 2 * se
            drift["frames"][tf] = {"calls": n, "live_hit_rate": _r(live), "tested_accuracy": tested, "drifting": bool(low)}
            if low:
                drift["state"] = "drifting"
        old = rec.get("drift") or {}
        if drift["state"] == "drifting" and old.get("state") == "drifting":
            drift["handled"] = old.get("handled", False)
        rec["drift"] = drift
        await self._save(rec)
        return drift


def _judge_direction(res: dict) -> dict:
    """Promote the pooled model only when, averaged over LightGBM and XGBoost, on the tested sessions it beats the base
    rate (log loss and accuracy), the per-instrument models on the same rows (log loss), and the champion on the
    sessions the champion never saw (log loss)."""
    models = res.get("models") or []

    def avg(part: str, key: str) -> Optional[float]:
        return _mean([(m.get(part) or {}).get(key) for m in models])

    pooled = {k: _r(avg("pooled", k)) for k in ("accuracy", "baseline_accuracy", "edge", "log_loss", "base_log_loss", "brier", "base_brier", "auc", "rows")}
    shared = {k: _r(avg("pooled_on_shared_rows", k)) for k in ("accuracy", "log_loss", "rows")}
    single = {k: _r(avg("single", k)) for k in ("accuracy", "baseline_accuracy", "log_loss", "brier", "rows")}
    champ = {k: _r(avg("champion", k)) for k in ("accuracy", "log_loss", "rows")}
    vs_champ = {k: _r(avg("pooled_on_champion_rows", k)) for k in ("accuracy", "log_loss", "rows")}
    checks = {
        "beats_base_rate": pooled["log_loss"] is not None and pooled["base_log_loss"] is not None and pooled["log_loss"] < pooled["base_log_loss"]
        and (pooled["edge"] or 0) > 0,
        "beats_per_instrument": single["log_loss"] is None or (shared["log_loss"] is not None and shared["log_loss"] < single["log_loss"]),
        "beats_champion": not champ.get("rows") or (vs_champ["log_loss"] is not None and champ["log_loss"] is not None
                                                    and vs_champ["log_loss"] <= champ["log_loss"]),
    }
    champion_fails = bool(champ.get("rows")) and champ["log_loss"] is not None and pooled["base_log_loss"] is not None \
        and champ["log_loss"] >= pooled["base_log_loss"]
    promote = all(checks.values())
    failed = [k.replace("_", " ") for k, v in checks.items() if not v]
    why = (f"passed every check (accuracy {pooled['accuracy']} vs base {pooled['baseline_accuracy']}; log loss {pooled['log_loss']} vs "
           f"per-instrument {single['log_loss']})" if promote else
           f"did not pass: {', '.join(failed)} (accuracy {pooled['accuracy']} vs base {pooled['baseline_accuracy']}; log loss {pooled['log_loss']} "
           f"vs base {pooled['base_log_loss']}, per-instrument {single['log_loss']}, champion {champ['log_loss']})")
    if champion_fails and not promote:
        why += "; the champion is no worse than the base rate no more"
    return {"promote": promote, "checks": checks, "champion_fails": champion_fails, "why": why,
            "metrics": {"pooled": pooled, "pooled_on_shared_rows": shared, "per_instrument": single, "champion": champ, "pooled_on_champion_rows": vs_champ},
            "edge_by_model": {m["model"]: (m.get("pooled") or {}).get("edge") for m in models}}


def _resample_body(body: dict, minutes: int) -> dict:
    """5-minute bars with clock times -> `minutes` bars of the same sessions (a bar starts at 09:15 + k x minutes)."""
    out = {"symbol": body["symbol"], "dates": [], "open": [], "high": [], "low": [], "close": [], "volume": []}
    cur = None
    for i, d in enumerate(body["dates"]):
        t = datetime.fromisoformat(d)
        m = t.hour * 60 + t.minute - (9 * 60 + 15)
        slot = (t.date(), m // minutes)
        if slot != cur:
            cur = slot
            start = t.replace(hour=(9 * 60 + 15 + slot[1] * minutes) // 60, minute=(9 * 60 + 15 + slot[1] * minutes) % 60)
            out["dates"].append(start.isoformat())
            out["open"].append(body["open"][i])
            out["high"].append(body["high"][i])
            out["low"].append(body["low"][i])
            out["close"].append(body["close"][i])
            out["volume"].append(body["volume"][i])
        else:
            out["high"][-1] = max(out["high"][-1], body["high"][i])
            out["low"][-1] = min(out["low"][-1], body["low"][i])
            out["close"][-1] = body["close"][i]
            out["volume"][-1] += body["volume"][i]
    return out


def _reaction(bars: List[list], nifty: List[list], t: float, ahead: int = BARS_PER_SESSION_5M) -> Optional[float]:
    """The stock's move (%) from the first bar starting at or after `t` over the next `ahead` bars, minus the Nifty's over
    the same bars; None while those bars are not all there yet."""
    if not bars or not nifty:
        return None
    times = [b[0] for b in bars]
    i = next((k for k, x in enumerate(times) if x >= t), None)
    if i is None or i + ahead >= len(bars):
        return None
    a, b = bars[i][1], bars[i + ahead][4]
    ntimes = {b2[0]: k for k, b2 in enumerate(nifty)}
    j, k = ntimes.get(bars[i][0]), ntimes.get(bars[i + ahead][0])
    if j is None or k is None:
        return None
    return (b / a - 1) * 100 - (nifty[k][4] / nifty[j][1] - 1) * 100


def future_times(last_t: float, minutes: int, n: int) -> List[float]:
    """Start times of the next n bars of `minutes` after the bar starting at last_t, inside NSE's hours (09:15-15:30)
    on weekdays (holidays are not known here: a bar forecast for one is for the next session)."""
    step = timedelta(minutes=minutes)
    t = datetime.fromtimestamp(last_t, IST)
    out: List[float] = []
    while len(out) < n:
        t = t + step
        close_t = t.replace(hour=15, minute=30, second=0, microsecond=0)
        open_t = t.replace(hour=9, minute=15, second=0, microsecond=0)
        if t >= close_t or t.weekday() >= 5:
            d = t.date() + timedelta(days=1)
            while d.weekday() >= 5:
                d += timedelta(days=1)
            t = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST)
        elif t < open_t:
            t = open_t
        out.append(t.timestamp())
    return out


def score_calls(log: List[dict], bars_of: Callable[[str, int], np.ndarray]) -> List[dict]:
    """The trader's model calls of one day scored at their own horizon: each call (P(up) of a bar) against the close
    `ahead` bars later in the same session. -> rows {model, tf, how, n, hits, brier, up} (one per model, bar size and
    how the answer was made)."""
    agg: Dict[tuple, dict] = defaultdict(lambda: {"n": 0, "hits": 0, "brier": 0.0, "up": 0})
    cache: Dict[tuple, Tuple[np.ndarray, Dict[int, int]]] = {}
    for c in log:
        ck = (c["key"], c["minutes"])
        if ck not in cache:
            bars = bars_of(c["key"], c["minutes"])
            cache[ck] = (bars, {int(b[0]): i for i, b in enumerate(bars)} if len(bars) else {})
        bars, pos = cache[ck]
        i = pos.get(int(c["bar"]))
        if i is None or i + c["ahead"] >= len(bars):
            continue
        j = i + c["ahead"]
        if datetime.fromtimestamp(bars[j][0], IST).date() != datetime.fromtimestamp(bars[i][0], IST).date():
            continue
        up = float(bars[j][4] > bars[i][4])
        how = c.get("how")
        for model, p in (c.get("calls") or {}).items():
            if p is None:
                continue
            o = agg[(model, c["tf"], how.get(model, "own") if isinstance(how, dict) else (how or "own"))]
            o["n"] += 1
            o["hits"] += int((p >= 0.5) == (up == 1.0))
            o["brier"] += (p - up) ** 2
            o["up"] += int(up)
    return [{"model": m, "tf": tf, "how": how, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in o.items()}}
            for (m, tf, how), o in agg.items()]


__all__ = ["Pipelines", "PipelineError", "SPECS", "score_calls", "classification_report", "bandit_check", "series_body"]
