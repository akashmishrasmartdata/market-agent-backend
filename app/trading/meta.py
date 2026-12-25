"""
The trade-outcome model (meta-labelling): LightGBM and XGBoost on the ML server learn, from every closed paper trade
(and, with less weight, replay and backtest trades), whether a trade taken in these conditions ends in profit after
charges. The ML server keeps nothing: the record is sent each time.

It is trained and checked walk-forward against the base rate (always guessing the record's win rate) in the background,
after each learning pass and every few closed trades; the ML server keeps the trained models, so a candidate trade is
scored in milliseconds and the decision never waits for training. Only while the check says it helps (`useful`) does
the agent ask it about new trades, and then it can only stop a trade whose chance of reaching its target first is below
what its reward-to-risk needs to break even, or make it smaller: never make one bigger.

A challenger that passes takes over by itself only with MODEL_AUTO_PROMOTE on (config.py; off by default). Off, it is kept
as the pending candidate (status["pending"]: its model, AUC, holdout scores, when and why) and the champion stays in use
(none, if there was none) until the owner approves it (approve(); reject() drops it). Rolling back a model whose live
predictions are worse than the base rate, and using none when no model beats the base rate, are safety actions and stay
automatic.

The label is the trade-success one: did the price reach the target before the stop within the holding time (from the
trade's path), not merely "did it close up". Signals the agent did not take are followed to their outcome too (shadow
outcomes, engine.py), so it does not learn only from the trades it chose.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict, List, Optional

import numpy as np

from .. import config
from ..ml_server import MlServerError
from . import learning
from .strategy import REGIMES

logger = logging.getLogger("trading.meta")

MIN_TRADES = 60
MAX_ROWS = 5000
CHECK_EVERY = 10  # new closed trades between re-checks (also once a day after the close)
HOLDOUT_SHARE = 0.2  # the newest trades the challenger does not learn from: it and the champion are judged on them
MIN_HOLDOUT = 20
MAX_SCORE = 500  # the ML server scores at most this many trades in one call (a bigger holdout was refused with 422)


def features(t: dict) -> Dict[str, Optional[float]]:
    """A trade's conditions at entry as numbers (missing = None; the tree models handle it)."""
    s = t.get("snapshot") or {}
    side = 1.0 if t.get("side", "long") == "long" else -1.0
    out: Dict[str, Optional[float]] = {f"s_{k}": (None if v is None else float(v)) for k, v in s.items()}
    out["side"] = side
    for k in ("vwap_dist_atr", "ema20_dist_atr", "ema50_dist_atr", "macd_hist", "day_change_pct", "roc10", "supertrend_dir", "di_spread"):
        v = s.get(k)
        out[f"a_{k}"] = None if v is None else float(v) * side  # in the trade's direction
    reg = t.get("regime") or "uncertain"
    for r in REGIMES:
        out[f"regime_{r}"] = 1.0 if reg == r else 0.0
    em = t.get("entry_minute")
    out["entry_minute"] = None if em is None else float(em)
    p = (t.get("models") or {}).get("prob_up")
    out["models_for_side"] = None if p is None else (p if side > 0 else 1 - p)
    out["rr"] = t.get("rr")
    out["cost_r"] = t.get("cost_r")
    out["scanner_score"] = t.get("scanner_score")
    return out


class MetaModel:
    def __init__(self, ml, cache, auto_promote: Optional[bool] = None) -> None:
        """auto_promote: None = MODEL_AUTO_PROMOTE (read at each check: the live model); True only for a simulation's own
        model that never trades (versus.walk_meta replays what the layer adds, in memory)."""
        self.ml = ml
        self.cache = cache
        self.auto_promote = auto_promote
        self.status: dict = {"state": "learning", "note": f"needs {MIN_TRADES} closed trades", "useful": False}
        self._loaded = False
        self._since = 0
        self._training: Optional[asyncio.Task] = None

    def _auto(self) -> bool:
        return bool(config.MODEL_AUTO_PROMOTE) if self.auto_promote is None else bool(self.auto_promote)

    async def load(self) -> dict:
        if not self._loaded:
            got = await self.cache.get("meta:status")
            if got:
                self.status = got
            self._loaded = True
        return self.status

    @staticmethod
    def _rows(samples: List[dict]):
        rows, won, w, at = [], [], [], []
        for t in samples[-MAX_ROWS:]:
            if t.get("r") is None:
                continue
            label = t.get("label_target_first")
            rows.append(features(t))
            won.append(int(label) if label in (0, 1) else (1 if t["r"] > 0 else 0))
            w.append(learning.WEIGHT.get(t.get("source", "live"), 1.0))
            at.append(float(t.get("saved_at") or 0.0))
        return rows, won, w, at

    async def check(self, samples: List[dict]) -> dict:
        """Re-trains and re-validates on the record (after the close, and every CHECK_EVERY new trades)."""
        await self.load()
        rows, won, w, at = self._rows(samples)
        live = sum(1 for t in samples if t.get("source") in ("live", "replay"))
        if len(rows) < MIN_TRADES or len(set(won)) < 2:
            self.status = {"state": "learning", "useful": False, "trades": len(rows), "live_trades": live,
                           "note": f"{len(rows)} trades so far; it starts learning at {MIN_TRADES}", "at": time.time(),
                           "pending": self.status.get("pending"), "decisions": self.status.get("decisions")}
        else:
            try:
                h = min(MAX_SCORE, max(MIN_HOLDOUT, int(len(rows) * HOLDOUT_SHARE))) if len(rows) >= MIN_TRADES + MIN_HOLDOUT else 0
                if h and len(set(won[:-h])) < 2:
                    h = 0
                if h:
                    # The challenger learns from all but the newest h trades; both it and the champion are scored on those.
                    res = await self.ml.outcome(rows[:-h], won[:-h], w[:-h], rows[-h:], True, True)
                    res["holdout"] = await self._holdout(res, rows[-h:], won[-h:], w[-h:], at[-h:], won[:-h], w[:-h])
                else:
                    res = await self.ml.outcome(rows, won, w, [], True, True)
                res = self._champion(res, samples)
                if h and res.get("decision", "").startswith("the new model took over"):
                    # Validated without the newest trades; the model in use then learns from all of them.
                    final = await self.ml.outcome(rows, won, w, [], False, True)
                    if final.get("model_id"):
                        res["model_id"] = final["model_id"]
                        res["champion"] = {**res["champion"], "model_id": final["model_id"]}
                elif h and res.get("candidate"):
                    # The same for a candidate waiting for the owner: what would be used once approved learns from all of them.
                    final = await self.ml.outcome(rows, won, w, [], False, True)
                    if final.get("model_id"):
                        res["candidate"] = {**res["candidate"], "model_id": final["model_id"]}
                self.status = {"state": "useful" if res.get("useful") else "no edge", "useful": bool(res.get("useful")), "trades": len(rows),
                               "model_id": res.get("model_id"), "champion": res.get("champion"), "previous": res.get("previous"),
                               "pending": res.get("candidate") or self.status.get("pending"), "decisions": self.status.get("decisions"),
                               "decision": res.get("decision"), "live_check": res.get("live_check"), "holdout": res.get("holdout"),
                               "history": (self.status.get("history") or [])[-29:] + [
                                   {"at": time.time(), "trades": len(rows), "useful": bool(res.get("useful")),
                                    "models": [{k: m.get(k) for k in ("model", "auc", "brier", "base_brier", "useful")} for m in res.get("models", [])]}],
                               "live_trades": live, "win_rate": res.get("win_rate"), "models": res.get("models"), "at": time.time(),
                               "note": "it beats the base rate out of sample: used to skip trades below break-even" if res.get("useful")
                               else "a new model passed its checks and waits for your approval: none is used for decisions until then"
                               if res.get("candidate") else "it does not beat the base rate out of sample yet: not used for decisions"}
            except MlServerError as exc:
                missing = exc.status in (404, 405)
                self.status = {**self.status, "state": "waiting" if missing else "error", "useful": False, "at": time.time(),
                               "note": "the ML server has no trade-outcome model yet (it needs its update deployed)" if missing else f"could not be checked: {exc}"}
        self._since = 0
        await self.cache.put("meta:status", self.status)
        return self.status

    async def _holdout(self, res: dict, rows: List[dict], won: List[int], w: List[float], at: List[float], train_won: List[int],
                       train_w: List[float]) -> dict:
        """Brier scores (weighted like the samples) on the newest trades, which the challenger did not learn from: the
        challenger's and the base rate's (the older trades' win rate) on all of them; the champion's next to the
        challenger's on those saved after the champion was trained (never seen by either)."""
        y = np.array(won, float)
        ww = np.array(w, float)
        base_rate = float(np.average(np.array(train_won, float), weights=np.array(train_w, float)))

        def brier(p, k=None) -> Optional[float]:
            if p is None or len(p) != len(y):
                return None
            k = np.ones(len(y), bool) if k is None else k
            return round(float(np.average((np.array(p, float)[k] - y[k]) ** 2, weights=ww[k])), 4) if k.any() else None

        champ = self.status.get("champion") or {}
        unseen = np.array(at, float) > float(champ.get("at") or 0)
        champ_p, note = None, None
        if champ.get("model_id") and unseen.sum() >= MIN_HOLDOUT // 2:
            try:
                champ_p = (await self.ml.outcome_score(champ["model_id"], rows)).get("probs")
            except MlServerError as exc:
                note = "the champion is no longer kept on the ML server" if exc.status == 404 else f"the champion could not be scored: {exc}"
        elif champ.get("model_id"):
            note = f"only {int(unseen.sum())} of the newest trades came after the champion: too few to compare on"
        base_p = np.full(len(y), base_rate)
        out = {"trades": len(y), "challenger_brier": brier(res.get("probs")), "base_brier": brier(base_p),
               "champion_rows": int(unseen.sum()) if champ_p is not None else 0,
               "champion_brier": brier(champ_p, unseen), "challenger_brier_same_rows": brier(res.get("probs"), unseen) if champ_p is not None else None,
               "base_brier_same_rows": brier(base_p, unseen) if champ_p is not None else None, "note": note}
        out["challenger_beats_base"] = out["challenger_brier"] is not None and out["challenger_brier"] < out["base_brier"]
        out["champion_beats_base"] = None if out["champion_brier"] is None else out["champion_brier"] < out["base_brier_same_rows"]
        return out

    def _champion(self, res: dict, samples: List[dict]) -> dict:
        """Champion / challenger: the newly trained model (the challenger) replaces the one in use (the champion) only
        when it is useful out of sample (its walk-forward check, and the newest trades it did not learn from, where it
        must beat the base rate) and not weaker than the champion on those same newest trades (with no such score: not
        clearly weaker than the champion's AUC was); and the model in use is rolled back (no longer used) when its own
        live predictions turn out worse than simply using the base rate."""
        champ = self.status.get("champion")
        hold = res.get("holdout") or None
        if hold is not None and not hold.get("challenger_beats_base"):
            res = {**res, "useful": False}
        good = [m for m in res.get("models") or [] if m.get("useful") and m.get("auc") is not None]
        auc = max((m["auc"] for m in good), default=None)
        live = [(float(t["meta_p"]), int(t.get("label_target_first") if t.get("label_target_first") in (0, 1) else (t.get("r") or 0) > 0))
                for t in samples if t.get("source") == "live" and t.get("meta_p") is not None][-40:]
        live_check = None
        degraded = False
        if len(live) >= 20:
            ps = np.array([x[0] for x in live])
            ys = np.array([x[1] for x in live], float)
            brier = float(np.mean((ps - ys) ** 2))
            base = float(np.mean((ys.mean() - ys) ** 2))
            degraded = brier > base + 0.01
            live_check = {"trades": len(live), "brier": round(brier, 4), "base_brier": round(base, 4), "worse_than_base": degraded}
        out = dict(res)
        out["live_check"] = live_check
        same_rows = hold is not None and hold.get("champion_brier") is not None and champ and champ.get("model_id")
        if not res.get("useful") and same_rows and hold.get("champion_beats_base"):
            out["useful"], out["model_id"] = True, champ["model_id"]
            out["champion"], out["previous"] = champ, self.status.get("previous")
            out["decision"] = (f"kept the champion: on the {hold['champion_rows']} trades since it was trained it still beats the base rate (Brier "
                               f"{hold['champion_brier']:.3f} vs {hold['base_brier_same_rows']:.3f}) and the new model does not ({hold['challenger_brier']})")
        elif not res.get("useful"):
            out["decision"] = "no model beats the base rate out of sample: none is used"
            out["champion"], out["previous"] = None, champ
        elif same_rows and hold["challenger_brier_same_rows"] > hold["champion_brier"]:
            out["model_id"] = champ["model_id"]
            out["champion"], out["previous"] = champ, self.status.get("previous")
            out["decision"] = (f"kept the champion: on the {hold['champion_rows']} trades since it was trained its Brier {hold['champion_brier']:.3f} beat the new "
                               f"model's {hold['challenger_brier_same_rows']:.3f}")
        elif not same_rows and champ and champ.get("auc") is not None and auc is not None and auc < champ["auc"] - 0.02 and champ.get("model_id"):
            out["model_id"] = champ["model_id"]
            out["champion"], out["previous"] = champ, (self.status.get("previous"))
            out["decision"] = f"kept the champion (AUC {champ['auc']:.3f}): the new model was weaker out of sample (AUC {auc:.3f})"
        else:
            new = {"model_id": res.get("model_id"), "auc": auc, "at": time.time(), "trades": len(samples)}
            evidence = (
                f" (on the {hold['champion_rows']} trades since the champion was trained: Brier {hold['challenger_brier_same_rows']:.3f} vs its "
                f"{hold['champion_brier']:.3f}, base {hold['base_brier_same_rows']:.3f})"
                if same_rows else f" (on the newest {hold['trades']} trades: Brier {hold['challenger_brier']:.3f} vs base {hold['base_brier']:.3f})" if hold
                else f" (AUC {auc:.3f} vs {champ['auc']:.3f})" if champ and champ.get("auc") is not None and auc is not None else "")
            if self._auto():
                out["champion"] = new
                out["previous"] = champ
                out["decision"] = "the new model took over" + evidence
            else:
                # MODEL_AUTO_PROMOTE off: the challenger waits for the owner; the champion in use stays, unless it no longer
                # beats the base rate on the trades since it was trained (then none is used: a safety action).
                out["candidate"] = {**new, "why": "it beats the base rate out of sample" + evidence, "holdout": hold}
                champ_fails = bool(same_rows and hold.get("champion_beats_base") is False)
                wait = "a new model passed its checks" + evidence + ": it waits for your approval (MODEL_AUTO_PROMOTE is off)"
                if champ and champ.get("model_id") and not champ_fails:
                    out["model_id"], out["champion"], out["previous"] = champ["model_id"], champ, self.status.get("previous")
                    out["decision"] = wait + "; the champion stays in use"
                else:
                    out["useful"], out["model_id"], out["champion"], out["previous"] = False, None, None, champ
                    out["decision"] = wait + ("; the champion no longer beats the base rate on the newest trades: none is used until then" if champ
                                              else "; none is used until then")
        if degraded and out.get("useful"):
            out["useful"] = False
            out["decision"] = (f"rolled back: on the last {live_check['trades']} live trades its predictions (Brier {live_check['brier']:.3f}) were worse "
                               f"than the base rate ({live_check['base_brier']:.3f}); not used until it is better again")
        return out

    async def approve(self, by: Optional[str] = None, note: str = "") -> dict:
        """The owner's approval of the pending candidate: it becomes the champion and is used for new trades from now."""
        await self.load()
        c = self.status.get("pending")
        if not c or not c.get("model_id"):
            raise ValueError("no trade-outcome model is waiting for approval")
        entry = {"at": time.time(), "decision": "approved", "by": by or "owner", "note": note, "candidate": c.get("model_id"),
                 "replaced": (self.status.get("champion") or {}).get("model_id")}
        champ = {k: c.get(k) for k in ("model_id", "auc", "at", "trades")}
        self.status = {**self.status, "champion": {**champ, "approved": {"at": entry["at"], "by": entry["by"], "note": note}},
                       "previous": self.status.get("champion"), "model_id": c["model_id"], "useful": True, "state": "useful", "pending": None,
                       "decision": f"approved by {entry['by']}: the model that {c.get('why') or 'passed its checks'} is in use",
                       "note": "approved by the owner: used to skip trades below break-even",
                       "decisions": (self.status.get("decisions") or [])[-29:] + [entry]}
        await self.cache.put("meta:status", self.status)
        return {"pipeline": "trade_outcome", "slot": "all", **entry, "champion": self.status["champion"]}

    async def reject(self, by: Optional[str] = None, note: str = "") -> dict:
        """The owner's rejection of the pending candidate: dropped; the model in use (if any) stays."""
        await self.load()
        c = self.status.get("pending")
        if not c:
            raise ValueError("no trade-outcome model is waiting for approval")
        entry = {"at": time.time(), "decision": "rejected", "by": by or "owner", "note": note, "candidate": c.get("model_id")}
        self.status = {**self.status, "pending": None, "decisions": (self.status.get("decisions") or [])[-29:] + [entry]}
        await self.cache.put("meta:status", self.status)
        return {"pipeline": "trade_outcome", "slot": "all", **entry, "champion": self.status.get("champion")}

    def note_closed(self) -> bool:
        """True when enough new trades closed to re-check."""
        self._since += 1
        return self._since >= CHECK_EVERY

    def check_later(self, samples: List[dict]) -> None:
        """Re-trains in the background (never awaited by a decision)."""
        if self._training is None or self._training.done():
            self._training = asyncio.create_task(self.check(list(samples)))

    async def win_chance(self, samples: List[dict], candidate: dict) -> Optional[float]:
        """The chance this candidate reaches its target first, from the kept model, only while it is validated as useful;
        None otherwise or when the score is not ready (then the decision goes on without it, it never waits)."""
        await self.load()
        if not self.status.get("useful") or not self.status.get("model_id"):
            return None
        try:
            res = await self.ml.outcome_score(self.status["model_id"], [features(candidate)])
        except MlServerError as exc:
            if exc.status == 404:  # the ML server restarted: train again in the background
                self.check_later(samples)
            else:
                logger.warning("trade-outcome model unavailable: %s", exc)
            return None
        probs = res.get("probs") or []
        return float(probs[0]) if probs else None
