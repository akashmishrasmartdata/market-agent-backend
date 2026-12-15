"""
Capital allocation across strategies by reinforcement learning (a Thompson-sampling contextual bandit; the context
is the market regime). Each strategy's average result in R in this regime is a belief, updated with every closed
trade (live 1.0, replay 0.7, shadow 0.5, backtest 0.3 weight, as in learning.py) and started from a sceptical prior
(mean 0R, worth PRIOR_TRADES trades). Sampling that belief many times gives, per strategy:
  p_positive  the chance its true average is above zero after charges
  p_best      the chance it is the best of the strategies seen in this regime
and from them the share of the risk budget it gets: a size factor of 1 (well supported), 0.75 (unclear) or 0.5
(the evidence leans negative). It never enlarges a trade (the risk engine's limits stay the ceiling) and never
switches a strategy off by itself (the learner and the proposals do that, with their own stricter tests).

This is the exploration / exploitation trade-off done honestly: a strategy with little evidence keeps a fair share
(it can still prove itself), one whose evidence is clearly bad gets less, and nothing is decided on one lucky day.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from .learning import WEIGHT

PRIOR_TRADES = 10.0  # the prior is worth this many trades at 0R
PRIOR_SD = 1.0  # R
MIN_EVIDENCE = 10.0  # weighted trades in this regime before the bandit changes a size
DRAWS = 4000


def _stats(rows: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    """Weighted mean, sd and weight of R."""
    w = np.array([x[1] for x in rows], float)
    r = np.clip(np.array([x[0] for x in rows], float), -3, 6)  # one outlier must not decide
    tw = float(w.sum())
    if tw <= 0:
        return 0.0, PRIOR_SD, 0.0
    m = float((w * r).sum() / tw)
    var = float((w * (r - m) ** 2).sum() / tw) if len(r) > 1 else PRIOR_SD ** 2
    return m, max(np.sqrt(var), 0.25), tw


def compute(samples: List[dict], seed: int = 7) -> Dict[str, dict]:
    """regime -> {strategy -> {n, mean_r, p_positive, p_best, factor, why}} (plus "any" over all regimes)."""
    by: Dict[str, Dict[str, List[Tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    for t in samples:
        r = t.get("r")
        sid = t.get("strategy")
        if r is None or not sid:
            continue
        w = WEIGHT.get(t.get("source") or "live", 0.5)
        by[t.get("regime") or "uncertain"][sid].append((float(r), w))
        by["any"][sid].append((float(r), w))
    rng = np.random.default_rng(seed)
    out: Dict[str, dict] = {}
    for regime, strats in by.items():
        ids = sorted(strats)
        post = []
        for sid in ids:
            m, sd, n = _stats(strats[sid])
            # Normal belief about the mean: the prior (0R, PRIOR_TRADES) and the data (m, n) combined.
            pm = (n * m) / (n + PRIOR_TRADES)
            ps = sd / np.sqrt(n + PRIOR_TRADES)
            post.append((sid, m, n, pm, ps))
        draws = np.stack([rng.normal(pm, ps, DRAWS) for _, _, _, pm, ps in post]) if post else np.zeros((0, DRAWS))
        best = np.argmax(draws, axis=0) if len(post) > 1 else np.zeros(DRAWS, int)
        res = {}
        for i, (sid, m, n, pm, ps) in enumerate(post):
            p_pos = float((draws[i] > 0).mean())
            p_best = float((best == i).mean()) if len(post) > 1 else 1.0
            if n < MIN_EVIDENCE:
                factor, why = 1.0, f"{n:.0f} weighted trades in this regime: too few to change its size"
            elif p_pos >= 0.6:
                factor, why = 1.0, f"{p_pos:.0%} chance its average is above zero here"
            elif p_pos >= 0.4:
                factor, why = 0.75, f"unclear here ({p_pos:.0%} chance of a positive average): three-quarter size"
            else:
                factor, why = 0.5, f"the evidence leans negative here ({p_pos:.0%} chance of a positive average): half size"
            res[sid] = {"n": round(n, 1), "mean_r": round(m, 3), "belief_r": round(pm, 3), "p_positive": round(p_pos, 3), "p_best": round(p_best, 3),
                        "factor": factor, "why": why}
        out[regime] = res
    return out


def factor(alloc: Dict[str, dict], strategy_id: str, regime: str) -> Tuple[float, Optional[str]]:
    """The bandit's size factor for this strategy now, and why (None when it changes nothing)."""
    a = (alloc.get(regime) or {}).get(strategy_id)
    if a is None or a["factor"] >= 1:
        return 1.0, None
    return a["factor"], f"capital allocation (bandit, {regime}): {a['why']}"


def shares(alloc: Dict[str, dict], regime: str) -> List[dict]:
    """The risk budget shares in a regime: each strategy's factor weighted by its chance of being the best."""
    rows = alloc.get(regime) or {}
    if not rows:
        return []
    raw = {sid: a["factor"] * (0.5 + a["p_best"]) for sid, a in rows.items()}
    tot = sum(raw.values()) or 1.0
    return sorted(({"strategy": sid, "share": round(v / tot, 3), **rows[sid]} for sid, v in raw.items()), key=lambda x: -x["share"])
