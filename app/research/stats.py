"""
Statistical significance and overfitting tests (P3.7).

Trades of one day are not independent (the same market moves them all), so every test resamples or clusters by
SESSION, never by trade:
    day_t           mean net R with a standard error clustered by session -> t and a one-sided p-value (mean <= 0)
    day_bootstrap   sessions drawn with replacement: the 90% range of the mean and a one-sided p-value
    diff_bootstrap  the difference of two means (a rule vs its matched random entries), sessions drawn together
    bh / holm       Benjamini-Hochberg false discovery rate and Holm's family-wise correction over every test run
    spa             White's Reality Check and Hansen's SPA on the daily results of every rule tried (stationary bootstrap):
                    could the best of them be this good by luck?
    pbo             probability of backtest overfitting by combinatorially symmetric cross-validation (Bailey et al.):
                    how often the rule best in one half of the sessions is below the median in the other half
    deflated_sharpe the chosen Sharpe against the best Sharpe N rules with no skill would show (app.trading.discovery)
"""

from __future__ import annotations

import itertools
import math
import statistics
from typing import Dict, List, Optional, Sequence

import numpy as np

from app.trading.discovery import deflated_sharpe  # noqa: F401  (re-exported)

_ND = statistics.NormalDist()


def _by_day(x: np.ndarray, days: np.ndarray):
    u, inv = np.unique(days, return_inverse=True)
    return u, inv


def day_t(x: np.ndarray, days: np.ndarray) -> dict:
    """Mean with a session-clustered standard error; p = P(mean <= 0) one-sided."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 5:
        return {"n": n, "mean": float(x.mean()) if n else None, "se": None, "t": None, "p": None}
    m = float(x.mean())
    u, inv = _by_day(x, days)
    sums = np.bincount(inv, weights=x - m)
    g = len(u)
    se = math.sqrt(float((sums ** 2).sum())) / n * math.sqrt(g / max(g - 1, 1))
    t = m / se if se > 0 else (math.inf if m > 0 else -math.inf)
    return {"n": n, "sessions": g, "mean": m, "se": se, "t": t, "p": 1 - _ND.cdf(t) if math.isfinite(t) else (0.0 if t > 0 else 1.0)}


def day_bootstrap(x: np.ndarray, days: np.ndarray, n: int = 2000, seed: int = 7, ci: float = 0.90) -> dict:
    """Sessions drawn with replacement (all of a session's trades together): the range of the mean and p = the share
    of resampled means, moved to a true mean of 0, at least as high as the one seen."""
    x = np.asarray(x, float)
    if len(x) < 5:
        return {"mean": float(x.mean()) if len(x) else None, "ci": [None, None], "p": None}
    u, inv = _by_day(x, days)
    sums = np.bincount(inv, weights=x)
    cnt = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(u), size=(n, len(u)))
    means = sums[pick].sum(1) / cnt[pick].sum(1)
    m = float(x.mean())
    lo, hi = np.percentile(means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    p = (1 + int(((means - m) >= m).sum())) / (n + 1)
    return {"mean": m, "ci": [float(lo), float(hi)], "p": p}


def diff_bootstrap(a: np.ndarray, a_days: np.ndarray, b: np.ndarray, b_days: np.ndarray, n: int = 2000, seed: int = 7, ci: float = 0.90) -> dict:
    """mean(a) - mean(b), the same sessions drawn for both; p = P(difference <= 0) one-sided."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or len(b) < 5:
        return {"diff": None, "ci": [None, None], "p": None}
    u = np.unique(np.r_[a_days, b_days])
    ia, ib = np.searchsorted(u, a_days), np.searchsorted(u, b_days)
    sa, ca = np.bincount(ia, weights=a, minlength=len(u)), np.bincount(ia, minlength=len(u)).astype(float)
    sb, cb = np.bincount(ib, weights=b, minlength=len(u)), np.bincount(ib, minlength=len(u)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(u), size=(n, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = sa[pick].sum(1) / ca[pick].sum(1) - sb[pick].sum(1) / cb[pick].sum(1)
    d = d[np.isfinite(d)]
    obs = float(a.mean() - b.mean())
    lo, hi = np.percentile(d, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    p = (1 + int(((d - obs) >= obs).sum())) / (len(d) + 1)
    return {"diff": obs, "ci": [float(lo), float(hi)], "p": p}


def bh(p: Sequence[Optional[float]], q: float = 0.05) -> dict:
    """Benjamini-Hochberg over every test (a missing p counts as 1): which pass at false discovery rate q, and each
    test's adjusted q-value."""
    pv = np.array([1.0 if x is None or not np.isfinite(x) else float(x) for x in p])
    m = len(pv)
    if not m:
        return {"reject": np.zeros(0, bool), "q": np.zeros(0)}
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    qv = np.minimum.accumulate(ranked[::-1])[::-1]
    out_q = np.empty(m)
    out_q[order] = np.minimum(qv, 1.0)
    return {"reject": out_q <= q, "q": out_q, "tests": m}


def holm(p: Sequence[Optional[float]], alpha: float = 0.05) -> np.ndarray:
    pv = np.array([1.0 if x is None or not np.isfinite(x) else float(x) for x in p])
    m = len(pv)
    order = np.argsort(pv)
    adj = np.maximum.accumulate(pv[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def stationary_indices(T: int, n: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap: n resamples of T indices, blocks of mean length `block`."""
    idx = np.empty((n, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, n)
    new = rng.random((n, T)) < 1 / block
    starts = rng.integers(0, T, (n, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def spa(R: np.ndarray, n: int = 1000, block: float = 5.0, seed: int = 7) -> dict:
    """R: sessions x rules, each rule's net result per session over a benchmark of 0 (no trade). White's Reality
    Check p-value and Hansen's SPA p-values (consistent, lower, upper) for 'the best rule has no edge'."""
    R = np.asarray(R, float)
    T, k = R.shape
    if T < 20 or k < 1:
        return {"rc_p": None, "spa_p": None, "rules": k, "sessions": T}
    rng = np.random.default_rng(seed)
    d = R.mean(0)
    idx = stationary_indices(T, n, block, rng)
    boot = np.stack([R[idx[b]].mean(0) for b in range(n)])  # n x k
    sq = math.sqrt(T)
    omega = np.sqrt(T) * boot.std(0)
    omega[omega <= 0] = np.inf
    stat = max(float((sq * d / omega).max()), 0.0)
    rc = float(sq * d.max())
    rc_star = (sq * (boot - d)).max(1)
    out = {"rules": k, "sessions": T, "best_mean": float(d.max()), "rc_p": float((rc_star >= rc).mean())}
    thr = -math.sqrt(2 * math.log(math.log(T)))
    for name, g in (("spa_p_lower", np.maximum(d, 0)), ("spa_p", np.where(sq * d / omega >= thr, d, 0.0)), ("spa_p_upper", d)):
        z = np.maximum((sq * (boot - g) / omega).max(1), 0.0)
        out[name] = float((z >= stat).mean())
    return out


def pbo(R: np.ndarray, blocks: int = 10, metric: str = "sharpe") -> dict:
    """Probability of backtest overfitting (CSCV): the sessions cut into `blocks` blocks in time order; for every way of
    taking half of them as 'in sample' the best rule there is ranked in the other half. PBO = the share of splits where
    it ranks at or below the median. Also: how the in-sample best did out of sample on average."""
    R = np.asarray(R, float)
    T, k = R.shape
    if k < 2 or T < blocks * 5:
        return {"pbo": None, "splits": 0, "rules": k}
    cut = np.array_split(np.arange(T), blocks)
    logits, oos_best, deg = [], [], []

    def score(x: np.ndarray) -> np.ndarray:
        if metric == "mean":
            return x.mean(0)
        sd = x.std(0, ddof=1)
        return np.where(sd > 0, x.mean(0) / np.where(sd > 0, sd, 1), 0.0)

    combos = list(itertools.combinations(range(blocks), blocks // 2))
    for c in combos:
        ins = np.concatenate([cut[i] for i in c])
        oos = np.concatenate([cut[i] for i in range(blocks) if i not in c])
        s_in, s_out = score(R[ins]), score(R[oos])
        best = int(np.argmax(s_in))
        rank = (s_out < s_out[best]).sum() + 0.5 * ((s_out == s_out[best]).sum() - 1)
        w = (rank + 0.5) / k
        w = min(max(w, 1e-6), 1 - 1e-6)
        logits.append(math.log(w / (1 - w)))
        oos_best.append(float(s_out[best]))
        deg.append((float(s_in[best]), float(s_out[best])))
    lg = np.array(logits)
    return {"pbo": float((lg <= 0).mean()), "splits": len(combos), "rules": k, "oos_of_is_best_mean": float(np.mean(oos_best)),
            "oos_of_is_best_below_zero": float((np.array(oos_best) < 0).mean()),
            "is_vs_oos_slope": float(np.polyfit([a for a, _ in deg], [b for _, b in deg], 1)[0]) if len(deg) > 2 else None}


def sharpe_daily(daily: np.ndarray) -> Optional[float]:
    d = np.asarray(daily, float)
    if len(d) < 2:
        return None
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else None


def summary(r: np.ndarray, days: np.ndarray, boot: bool = True) -> Dict[str, object]:
    """The numbers of one set of trades: count, sessions, win rate, mean / median net R, mean gross R, the day-clustered
    t and p and, with boot, the bootstrap range and p."""
    r = np.asarray(r, float)
    out: Dict[str, object] = {"trades": int(len(r)), "sessions": int(len(np.unique(days))) if len(r) else 0}
    if not len(r):
        return out
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    out.update({"win_rate": float((r > 0).mean()), "avg_r": float(r.mean()), "median_r": float(np.median(r)),
                "pf_r": float(pos / neg) if neg > 0 else None})
    t = day_t(r, days)
    out.update({"t": t["t"], "p": t["p"]})
    if boot:
        bt = day_bootstrap(r, days)
        out.update({"ci90": bt["ci"], "p_boot": bt["p"]})
    return out


# --- the same tests from per-session sums (the scan keeps sums per rule and session, not every trade) ------------------

def day_t_agg(S: np.ndarray, N: np.ndarray) -> dict:
    """day_t from per-session sums S and counts N (sessions without trades may be included with 0, 0)."""
    S, N = np.asarray(S, float), np.asarray(N, float)
    keep = N > 0
    S, N = S[keep], N[keep]
    n = float(N.sum())
    if n < 5:
        return {"n": int(n), "mean": float(S.sum() / n) if n else None, "se": None, "t": None, "p": None}
    m = float(S.sum() / n)
    g = len(S)
    se = math.sqrt(float(((S - N * m) ** 2).sum())) / n * math.sqrt(g / max(g - 1, 1))
    t = m / se if se > 0 else (math.inf if m > 0 else -math.inf)
    return {"n": int(n), "sessions": g, "mean": m, "se": se, "t": t, "p": 1 - _ND.cdf(t) if math.isfinite(t) else (0.0 if t > 0 else 1.0)}


def boot_agg(S: np.ndarray, N: np.ndarray, n: int = 2000, seed: int = 7, ci: float = 0.90) -> dict:
    """day_bootstrap from per-session sums: every session of the period is drawn (sessions without trades too)."""
    S, N = np.asarray(S, float), np.asarray(N, float)
    if N.sum() < 5:
        return {"mean": None, "ci": [None, None], "p": None}
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(S), size=(n, len(S)))
    with np.errstate(invalid="ignore", divide="ignore"):
        means = S[pick].sum(1) / N[pick].sum(1)
    means = means[np.isfinite(means)]
    m = float(S.sum() / N.sum())
    lo, hi = np.percentile(means, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"mean": m, "ci": [float(lo), float(hi)], "p": (1 + int(((means - m) >= m).sum())) / (len(means) + 1)}


def diff_agg(S1: np.ndarray, N1: np.ndarray, S2: np.ndarray, N2: np.ndarray, n: int = 2000, seed: int = 7, ci: float = 0.90) -> dict:
    """mean 1 - mean 2 from per-session sums over the same sessions (drawn together); p = P(difference <= 0)."""
    S1, N1, S2, N2 = (np.asarray(a, float) for a in (S1, N1, S2, N2))
    if N1.sum() < 5 or N2.sum() < 5:
        return {"diff": None, "ci": [None, None], "p": None}
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(S1), size=(n, len(S1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        d = S1[pick].sum(1) / N1[pick].sum(1) - S2[pick].sum(1) / N2[pick].sum(1)
    d = d[np.isfinite(d)]
    obs = float(S1.sum() / N1.sum() - S2.sum() / N2.sum())
    lo, hi = np.percentile(d, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"diff": obs, "ci": [float(lo), float(hi)], "p": (1 + int(((d - obs) >= obs).sum())) / (len(d) + 1)}
