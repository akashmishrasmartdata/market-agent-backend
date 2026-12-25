"""
Strategy comparison and ML research readiness (the owner's review of 24 Dec 2026, sections 8, 9 and 11.8-9).

- rank(): strategies compared on net expectancy, return on capital, profit factor, maximum drawdown, consistency
  across market regimes, risk-adjusted return, win rate and execution reliability, with configurable weights. Every
  ranking is PRELIMINARY: a strategy with fewer than MIN_TRADES trades or under MIN_COMPLETE of its trades with a
  complete market record is not ranked; each metric carries its sample size and the expectancy its 95% interval
  (a day-block bootstrap); overlap() shows how much the strategies' trades coincide (correlated, not independent).
- model_matrix(): the research dataset prepared for logistic regression, random forest, XGBoost, LightGBM and CatBoost
  (encodings and missing values per family), every parameter fitted on the train part only.
- brier / log_loss / calibration / expected_net / psi: how a model will be judged once one may be trained.
- readiness(): prediction stays DISABLED; the stage the data has reached (5 / 20 / 60 / 120 / 250 / 500 sessions).

Nothing here trades, trains a model or changes a strategy.
"""

from __future__ import annotations

import math
import random
import statistics
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import analytics as A

MIN_TRADES = A.FEW  # 20
MIN_SESSIONS = 10  # distinct sessions with a trade (the trades of one day are not independent)
MIN_COMPLETE = 0.8  # of ALL its closed trades (an unknown record counts as not complete)
MIN_PIT = 0.8  # of its closed trades with a market snapshot verified complete before the decision
PF_CAP = 10.0  # the profit factor of a strategy with wins and no loss, for its rank
MAX_MISSING = 2  # weighted metrics a strategy may lack and still be ranked (each missing one counts as the middle, 0.5)
RECENT_SHARE = 0.3  # the latest share of a strategy's trades, in time order: its recent period
OOS_SHARE = RECENT_SHARE  # (the name before 3.1)
# initial research weights (Phase 3 review), NOT validated weights; completeness, sample size and point in time are gates, not scores.
# Phase 3.1: "out_of_sample" is "recent_period": the latest trades of the same paper record, already seen in every earlier
# comparison: a later period, never untouched out-of-sample data (none exists for these strategies yet)
DEFAULT_WEIGHTS = {"net_expectancy": 25.0, "profit_factor": 15.0, "max_drawdown": 15.0, "recent_period": 15.0, "regime_consistency": 10.0,
                   "risk_adjusted": 10.0, "execution": 5.0, "win_rate": 5.0, "return_on_capital": 0.0}
WEIGHT_ALIASES = {"out_of_sample": "recent_period"}
METRIC_DEFS = {
    "net_expectancy": "the mean net P&L a trade (after charges), Rs",
    "recent_period": f"the mean net a trade over the latest {int(RECENT_SHARE * 100)}% of its trades in time order: a recent period of the same "
                     "paper record, NOT untouched out-of-sample data (it is in every comparison already) and not an independent validation",
    "return_on_capital": "the period's net P&L in % of the book's capital (weight 0 by default)",
    "profit_factor": "gross winning net / gross losing net",
    "max_drawdown": "the largest fall of the cumulative net from its peak in exit order, Rs, per paper book (the worst book when several; closer to 0 is better)",
    "regime_consistency": "the share of the entry-time regimes (trend direction x volatility, 3+ trades each) with a positive mean net",
    "risk_adjusted": "the mean daily net / its standard deviation x sqrt(252) over the sessions this same version (and book, by=book) was "
                     "switched on, a session on without a trade = 0 (days with a trade only when its sessions are not known; 5+ days)",
    "win_rate": "the share of trades with a positive net (its 95% interval: a session-level bootstrap)",
    "execution": "the share of signals entered in full (no incomplete entry) among those entered or refused for execution reasons "
                 "(the book's depth, the spread, a missing quote)",
}
STAGES = ((5, "data quality verification"), (20, "initial strategy comparison"), (60, "exploratory ML research"), (120, "market regime analysis"),
          (250, "broader model development"), (500, "long-term robustness testing"))
EXEC_FLAGS = ("low_liquidity", "high_spread", "missing_data")


def parse_weights(text: Optional[str]) -> Dict[str, float]:
    """'net_expectancy:30,win_rate:10' over DEFAULT_WEIGHTS (unknown names refused; negative weights refused)."""
    w = dict(DEFAULT_WEIGHTS)
    if not text:
        return w
    for part in text.split(","):
        if not part.strip():
            continue
        k, _, v = part.partition(":")
        k = WEIGHT_ALIASES.get(k.strip(), k.strip())
        if k not in w:
            raise ValueError(f"unknown weight {k!r}; the metrics are {', '.join(w)}")
        x = float(v)
        if x < 0 or not math.isfinite(x):
            raise ValueError(f"weight {k} must be 0 or more")
        w[k] = x
    if sum(w.values()) <= 0:
        raise ValueError("the weights add up to 0")
    return w


def _bootstrap_mean(by_day: Dict[str, List[float]], n: int = 1000, seed: int = 7) -> Optional[Tuple[float, float]]:
    """The 95% interval of the mean net a trade, resampling whole days (trades of a day are not independent)."""
    days = [v for v in by_day.values() if v]
    if len(days) < 5:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        pick = [rng.choice(days) for _ in days]
        xs = [x for d in pick for x in d]
        means.append(sum(xs) / len(xs))
    means.sort()
    return round(means[int(0.025 * n)], 2), round(means[int(0.975 * n) - 1], 2)


def _bootstrap_rate(by_day: Dict[str, List[float]], n: int = 1000, seed: int = 7) -> Optional[Tuple[float, float]]:
    """The 95% interval of the win rate (%), resampling whole sessions (Phase 3.1: a trade-level interval treats the
    trades of one day, one market, as independent and is too narrow)."""
    days = [v for v in by_day.values() if v]
    if len(days) < 5:
        return None
    rng = random.Random(seed)
    rates = []
    for _ in range(n):
        pick = [rng.choice(days) for _ in days]
        xs = [x for d in pick for x in d]
        rates.append(100.0 * sum(1 for x in xs if x > 0) / len(xs))
    rates.sort()
    return round(rates[int(0.025 * n)], 1), round(rates[int(0.975 * n) - 1], 1)


def mtm_drawdown(closed: List[dict]) -> Optional[float]:
    """The drawdown with each trade's worst point inside it (its MAE, the lowest open P&L recorded) and not only its
    exit: the closed equity before it plus its MAE, against the peak so far. Valid for ONE book (one position at a
    time); trades of several books are taken book by book and the worst is given (Phase 3.1: adding MAEs of books
    whose positions overlapped is not a portfolio's drawdown)."""
    if not closed:
        return None
    books: Dict[str, List[dict]] = {}
    for r in closed:
        books.setdefault(str(r.get("book_id") or r.get("sid") or ""), []).append(r)
    if len(books) > 1:
        return min(x for x in (mtm_drawdown(v) for v in books.values()) if x is not None)
    eq = peak = dd = 0.0
    for r in sorted(closed, key=lambda x: x.get("exit_at") or 0):
        low = min(_num(r.get("mae_rs")) if _num(r.get("mae_rs")) is not None else 0.0, r["net"], 0.0)
        dd = min(dd, eq + low - peak)
        eq += r["net"]
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return round(dd, 2)


def book_drawdown(closed: List[dict]) -> Optional[float]:
    """The largest fall of the cumulative net from its peak, in exit order, book by book (one paper book's equity), the
    worst book given (Phase 3.2: trades of several books or versions pooled in one row order are not one equity curve)."""
    if not closed:
        return None
    books: Dict[str, List[dict]] = {}
    for r in closed:
        books.setdefault(str(r.get("book_id") or r.get("sid") or ""), []).append(r)
    worst = 0.0
    for v in books.values():
        eq = peak = dd = 0.0
        for r in sorted(v, key=lambda x: (x.get("exit_at") or 0, x.get("entry_at") or 0)):
            eq += r["net"]
            peak = max(peak, eq)
            dd = min(dd, eq - peak)
        worst = min(worst, dd)
    return round(worst, 2)


def _dd_basis(closed: List[dict]) -> str:
    return "per book (the worst book)" if len({str(r.get("book_id") or r.get("sid") or "") for r in closed}) > 1 else "one book"


def strategy_metrics(trades: List[dict], signals: List[dict], rejected: List[dict], capital: float,
                     sessions_on: Optional[Sequence[str]] = None) -> dict:
    """sessions_on: the days the strategy was switched on and watched with its data without a trade (routes: a no-trade
    session; Phase 3.2: never a downtime, missing-data or unknown session): each a 0 in its daily returns (the
    risk-adjusted return); without them only the days with trades are known."""
    closed = [r for r in trades if not r.get("open") and r.get("net") is not None]
    nets = [r["net"] for r in closed]
    n = len(nets)
    g = A.group_stats(closed)
    by_day: Dict[str, List[float]] = {}
    for r in closed:
        by_day.setdefault(r["day"], []).append(r["net"])
    days_all = sorted(set(by_day) | set(sessions_on or []))
    daily = [sum(by_day.get(d, [])) for d in days_all]
    ra = None
    if len(daily) >= 5:
        sd = statistics.pstdev(daily)
        ra = round(statistics.mean(daily) / sd * math.sqrt(252), 3) if sd > 0 else None
    groups: Dict[Tuple, List[float]] = {}
    for r in closed:
        k = (r.get("r_trend_direction"), r.get("r_volatility"))
        if None not in k:
            groups.setdefault(k, []).append(r["net"])
    big = [v for v in groups.values() if len(v) >= 3]
    consistency = round(sum(1 for v in big if sum(v) / len(v) > 0) / len(big), 3) if len(big) >= 2 else None
    entered = [s for s in signals if s.get("outcome") == "traded"]
    incomplete = sum(1 for r in trades if r.get("incomplete"))
    exec_refused = sum(1 for x in rejected if x.get("later") != "traded" and any((x.get("flags") or {}).get(f) for f in EXEC_FLAGS))
    denom = len(entered) + exec_refused
    execution = round((len(entered) - incomplete) / denom, 3) if denom else None
    known = [r.get("market_complete") for r in closed if r.get("market_complete") is not None]
    pit_ok = sum(1 for r in closed if A.pit_state(r) == "verified")
    # the recent period: the latest RECENT_SHARE of its trades by entry time (a later period of the same record, not out of sample)
    by_entry = sorted(closed, key=lambda r: r.get("entry_at") or 0)
    late = by_entry[-max(1, int(round(n * RECENT_SHARE))):] if n >= 10 else []
    oos = round(sum(r["net"] for r in late) / len(late), 2) if late else None
    books = {str(r.get("book_id") or r.get("sid") or "") for r in closed}
    pf = g["profit_factor"]
    if pf is None and n:  # no loss (or no win): the ratio is not defined; capped so a strategy with no loss is not ranked as worst
        pf = PF_CAP if any(x > 0 for x in nets) and not any(x < 0 for x in nets) else 0.0 if any(x < 0 for x in nets) else None
    return {
        "trades": n, "days": len(by_day), "open": sum(1 for r in trades if r.get("open")),
        "net_expectancy": g["avg_net"], "expectancy_95": _bootstrap_mean(by_day),
        "return_on_capital": round(100.0 * sum(nets) / capital, 3) if capital and n else None,
        "profit_factor": pf, "max_drawdown": book_drawdown(closed) if n else None, "max_drawdown_basis": _dd_basis(closed) if n else None,
        "max_drawdown_pct": round(100.0 * book_drawdown(closed) / capital, 3) if capital and n else None,
        "mtm_drawdown": mtm_drawdown(closed), "mtm_drawdown_basis": "per book (the worst book)" if len(books) > 1 else "one book", "worst_open_loss": min((_num(r.get("mae_rs")) for r in closed if _num(r.get("mae_rs")) is not None), default=None),
        "regime_consistency": consistency, "regime_groups": len(big), "risk_adjusted": ra,
        "risk_adjusted_days": len(daily),
        "risk_adjusted_basis": "days with trades and the no-trade sessions watched with their data (0 each; downtime, missing-data and unknown sessions left out)"
                               if sessions_on else "days with trades only",
        "win_rate": g["win_rate"], "win_rate_95": _bootstrap_rate(by_day), "win_rate_95_trades": g["win_rate_95"],
        "win_rate_95_basis": "session-level bootstrap (5+ sessions; none under)", "execution": execution,
        "signals": len(signals), "entered": len(entered), "incomplete_entries": incomplete, "refused_for_execution": exec_refused,
        "avg_slippage_rs": round(sum((r.get("entry_slippage_rs") or 0) + (r.get("exit_slippage_rs") or 0) for r in closed) / n, 2) if n else None,
        "net": g["net"],
        # of ALL closed trades: one whose record's completeness is not known counts as not complete (never left out of the count)
        "completeness": round(sum(1 for x in known if x) / n, 3) if n else None, "completeness_known": round(len(known) / n, 3) if n else None,
        "completeness_counts": {"complete": sum(1 for x in known if x), "incomplete": sum(1 for x in known if not x), "unknown": n - len(known),
                                "of": n},
        "pit_verified": round(pit_ok / n, 3) if n else None, "recent_period": oos, "recent_period_trades": len(late),
        "avg_charges": round(sum(r.get("charges") or 0 for r in closed) / n, 2) if n else None,
    }


def _pct_ranks(vals: Dict[str, Optional[float]], higher_better: bool = True) -> Dict[str, float]:
    have = {k: v for k, v in vals.items() if v is not None}
    if not have:
        return {}
    if len(have) == 1:
        return {k: 0.5 for k in have}
    order = sorted(have, key=lambda k: have[k], reverse=not higher_better)
    out = {}
    for i, k in enumerate(order):
        same = [j for j, kk in enumerate(order) if have[kk] == have[k]]
        out[k] = round(statistics.mean(same) / (len(order) - 1), 4)  # 0 worst .. 1 best (ties share)
    return out


def rank(metrics: Dict[str, dict], names: Dict[str, str], weights: Optional[Dict[str, float]] = None) -> dict:
    """Two levels. 1, the gates: enough closed trades (MIN_TRADES), the market record's completeness KNOWN and at least
    MIN_COMPLETE, and at most MAX_MISSING weighted metrics that cannot be computed. 2, the rank of those that pass: each
    metric's percentile among them, then the weighted mean over EVERY weight (a missing metric counts as the middle,
    0.5, and is listed: its weight is never dropped, which would favour a strategy for lacking it). Never a validation."""
    w = weights or dict(DEFAULT_WEIGHTS)
    ok, not_ranked = {}, []
    for sid, m in metrics.items():
        why = []
        if m["trades"] < MIN_TRADES:
            why.append(f"{m['trades']} closed trades (needs {MIN_TRADES})")
        if (m.get("days") or 0) < MIN_SESSIONS:
            why.append(f"{m.get('days') or 0} sessions with a trade (needs {MIN_SESSIONS})")
        if m.get("completeness") is None or not m.get("completeness_known"):
            why.append("the completeness of its market records is not known")
        elif m["completeness"] < MIN_COMPLETE:
            why.append(f"{100 * m['completeness']:.0f}% of its trades have a complete market record (needs {100 * MIN_COMPLETE:.0f}%; "
                       f"an unknown one counts as not complete)")
        if m.get("pit_verified") is None or m["pit_verified"] < MIN_PIT:
            why.append(f"{100 * (m.get('pit_verified') or 0):.0f}% of its trades have a market snapshot verified complete before the decision "
                       f"(needs {100 * MIN_PIT:.0f}%)")
        lack = [k for k in w if w[k] > 0 and m.get(k) is None]
        if len(lack) > MAX_MISSING:
            why.append(f"{len(lack)} metrics cannot be computed yet ({', '.join(lack)}; at most {MAX_MISSING})")
        if why:
            not_ranked.append({"sid": sid, "name": names.get(sid, sid), "why": why,
                               **{k: m.get(k) for k in ("trades", "days", "net", "net_expectancy", "risk_adjusted", "risk_adjusted_days", "risk_adjusted_basis",
                                                        "completeness_counts")}})
        else:
            ok[sid] = m
    ranks = {k: _pct_ranks({s: m.get(k) for s, m in ok.items()}, higher_better=True) for k in w}  # drawdown is <= 0: nearer 0 ranks higher
    rows = []
    for sid, m in ok.items():
        parts = {k: ranks[k][sid] for k in w if sid in ranks[k] and w[k] > 0}
        missing = [k for k in w if w[k] > 0 and k not in parts]
        tw = sum(w[k] for k in w if w[k] > 0)
        score = round(100.0 * (sum(w[k] * v for k, v in parts.items()) + sum(w[k] * 0.5 for k in missing)) / tw, 1) if tw else None
        rows.append({"sid": sid, "name": names.get(sid, sid), "score": score, "metric_ranks": parts, "metrics_used": len(parts), "missing_metrics": missing,
                     "validation": "NOT VALIDATED", "approved_for_real_trading": False, **m})
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return {"status": "PRELIMINARY", "ranked": rows, "not_ranked": sorted(not_ranked, key=lambda x: -x["trades"]), "weights": w,
            "gates": {"min_trades": MIN_TRADES, "min_sessions": MIN_SESSIONS, "min_complete": MIN_COMPLETE, "min_pit_verified": MIN_PIT,
                      "max_missing_metrics": MAX_MISSING}, "metrics": METRIC_DEFS,
            "weights_note": "initial research weights, not validated; win rate alone never picks a strategy (one large option-selling loss can "
                            "undo many small wins)",
            "note": "a preliminary research comparison of paper trades: not validated, never used by any strategy or the trading engine. "
                    "Ranks are percentiles among the ranked strategies only; small samples and correlated trades make them uncertain."}


def overlap(trades_by_sid: Dict[str, List[dict]]) -> List[dict]:
    """Each pair of strategies: the share of the first's trades open at the same time as one of the second's, and the
    correlation of their daily net on days both traded (5+ days)."""
    out = []
    sids = sorted(trades_by_sid)
    for i, a in enumerate(sids):
        for b in sids[i + 1:]:
            ta, tb = trades_by_sid[a], trades_by_sid[b]
            if not ta or not tb:
                continue

            def ov(x: dict, ys: List[dict]) -> bool:
                xe = x.get("exit_at") or x.get("entry_at")
                return any(y.get("entry_at") is not None and x.get("entry_at") is not None and y["entry_at"] <= xe and (y.get("exit_at") or y["entry_at"]) >= x["entry_at"]
                           for y in ys)

            share = sum(1 for x in ta if ov(x, tb)) / len(ta)
            da, db = {}, {}
            for x in ta:
                if x.get("net") is not None:
                    da[x["day"]] = da.get(x["day"], 0.0) + x["net"]
            for x in tb:
                if x.get("net") is not None:
                    db[x["day"]] = db.get(x["day"], 0.0) + x["net"]
            both = sorted(set(da) & set(db))
            corr = None
            if len(both) >= 5:
                xa, xb = [da[d] for d in both], [db[d] for d in both]
                if statistics.pstdev(xa) > 0 and statistics.pstdev(xb) > 0:
                    corr = round(statistics.correlation(xa, xb), 3)
            out.append({"a": a, "b": b, "overlap_share": round(share, 3), "days_both": len(both), "daily_net_corr": corr})
    out.sort(key=lambda r: -r["overlap_share"])
    return out


def period_key(day: str, period: str) -> str:
    d = date.fromisoformat(day)
    if period == "day":
        return day
    if period == "week":
        y, w, _ = d.isocalendar()
        return f"{y}-W{w:02d}"
    if period == "month":
        return day[:7]
    return "custom"


# --- the research dataset for each model family -------------------------------------------------------------------------


def _num(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)) and math.isfinite(float(x)):
        return float(x)
    return None


FAMILIES = {
    "logistic_regression": {"categorical": "one-hot (train vocabulary)", "missing": "train median + a missing indicator", "scale": "standardized (train mean / sd)"},
    "random_forest": {"categorical": "one-hot (train vocabulary)", "missing": "train median + a missing indicator", "scale": None},
    "xgboost": {"categorical": "one-hot (train vocabulary)", "missing": "left as NaN (handled natively)", "scale": None},
    "lightgbm": {"categorical": "integer codes (train vocabulary; unseen -1)", "missing": "left as NaN (handled natively)", "scale": None},
    "catboost": {"categorical": "the strings (handled natively)", "missing": "left as NaN (handled natively)", "scale": None},
}


def model_matrix(ds: dict, family: str, label: str = "y_win") -> dict:
    """The dataset as the family takes it. Every parameter (vocabularies, medians, means, sds) comes from the train part
    only, so nothing of the validation or test parts leaks into the preparation."""
    if family not in FAMILIES:
        raise ValueError(f"family is one of {', '.join(FAMILIES)}")
    rows = ds["rows"]
    train = [r for r in rows if r["split"] == "train"]
    feats, cats = list(ds["features"]), list(ds["categories"])
    num = _num
    prep: Dict[str, Any] = {"family": family, **FAMILIES[family], "fitted_on": "train", "train_rows": len(train)}
    vocab = {c: sorted({str(r.get(c)) for r in train if r.get(c) is not None}) for c in cats}
    med, mean, sd = {}, {}, {}
    for f in feats:
        xs = [num(r.get(f)) for r in train]
        xs = [x for x in xs if x is not None]
        med[f] = statistics.median(xs) if xs else 0.0
        mean[f] = statistics.mean(xs) if xs else 0.0
        sd[f] = statistics.pstdev(xs) if len(xs) > 1 else 0.0
    prep.update({"vocabulary": vocab, "median": med} if family in ("logistic_regression", "random_forest") else {"vocabulary": vocab})
    if family == "logistic_regression":
        prep.update({"mean": mean, "sd": sd})
    out_rows, columns = [], []
    for r in rows:
        x: Dict[str, Any] = {}
        for f in feats:
            v = num(r.get(f))
            if family in ("logistic_regression", "random_forest"):
                x[f"{f}__missing"] = 1.0 if v is None else 0.0
                v = med[f] if v is None else v
                if family == "logistic_regression":
                    v = (v - mean[f]) / sd[f] if sd[f] > 0 else 0.0
                x[f] = v
            else:
                x[f] = v if v is not None else float("nan")
        for c in cats:
            v = r.get(c)
            if family in ("logistic_regression", "random_forest", "xgboost"):
                for word in vocab[c]:
                    x[f"{c}={word}"] = 1.0 if v is not None and str(v) == word else 0.0
            elif family == "lightgbm":
                x[c] = vocab[c].index(str(v)) if v is not None and str(v) in vocab[c] else -1
            else:
                x[c] = None if v is None else str(v)
        if not columns:
            columns = list(x)
        y = r.get(label)
        out_rows.append({"trade_id": r["trade_id"], "split": r["split"], "y": None if y is None else (1.0 if y is True else 0.0 if y is False else y), **x})
    return {"dataset_id": ds["id"], "family": family, "label": label, "columns": columns, "rows": out_rows, "prep": prep,
            "categorical_columns": cats if family in ("lightgbm", "catboost") else [], "status": ds["status"],
            "note": "prepared for research only; no model is trained or used by any strategy"}


# --- how a model will be judged -------------------------------------------------------------------------------------------


def brier(p: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if not p or len(p) != len(y):
        return None
    return round(sum((a - b) ** 2 for a, b in zip(p, y)) / len(p), 6)


def log_loss(p: Sequence[float], y: Sequence[float], eps: float = 1e-15) -> Optional[float]:
    if not p or len(p) != len(y):
        return None
    s = 0.0
    for a, b in zip(p, y):
        a = min(1 - eps, max(eps, a))
        s += -(b * math.log(a) + (1 - b) * math.log(1 - a))
    return round(s / len(p), 6)


def calibration(p: Sequence[float], y: Sequence[float], bins: int = 10) -> List[dict]:
    """Reliability: in each probability bin, the mean predicted against the share that happened."""
    out = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = [j for j, a in enumerate(p) if (lo <= a < hi) or (i == bins - 1 and a == 1.0)]
        if idx:
            out.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(idx), "mean_p": round(sum(p[j] for j in idx) / len(idx), 4),
                        "observed": round(sum(y[j] for j in idx) / len(idx), 4)})
    return out


def expected_net(p: Sequence[float], nets: Sequence[float], threshold: float = 0.5) -> dict:
    """What taking only the trades with p >= threshold would have netted (after charges: the nets are the paper trades')."""
    taken = [n for a, n in zip(p, nets) if a >= threshold]
    return {"threshold": threshold, "taken": len(taken), "of": len(nets), "net": round(sum(taken), 2),
            "per_trade": round(sum(taken) / len(taken), 2) if taken else None, "all_net": round(sum(nets), 2)}


def psi(base: Sequence[float], recent: Sequence[float], bins: int = 10) -> Optional[float]:
    """The population stability index of a feature: the base part's deciles against the recent values (drift; above
    0.25 is usually read as a large shift)."""
    b = sorted(x for x in base if x is not None)
    r = [x for x in recent if x is not None]
    if len(b) < bins or len(r) < bins:
        return None
    edges = [b[int(len(b) * i / bins)] for i in range(1, bins)]

    def shares(xs: Sequence[float]) -> List[float]:
        c = [0] * bins
        for x in xs:
            k = sum(1 for e in edges if x > e)
            c[k] += 1
        return [max(v / len(xs), 1e-4) for v in c]

    pb, pr = shares(b), shares(r)
    return round(sum((q - p_) * math.log(q / p_) for p_, q in zip(pb, pr)), 4)


def readiness(ds: dict) -> dict:
    """Prediction is DISABLED whatever the data: this says which research stage the recorded data allows and what a
    model must pass before it may be used anywhere (the owner decides; nothing switches on by itself)."""
    n = ds.get("sessions") or 0
    stage = None
    for need, name in STAGES:
        if n >= need:
            stage = name
    nxt = next(((need, name) for need, name in STAGES if n < need), None)
    ind = ds.get("independence") or {}
    return {
        "prediction": "DISABLED", "sessions": n, "rows": len(ds.get("rows") or []) if isinstance(ds.get("rows"), list) else ds.get("rows"),
        "independent": {"days": ind.get("days"), "clusters": ind.get("clusters"), "rows_per_cluster": ind.get("rows_per_cluster")},
        "stage": stage or "collecting (under 5 sessions)", "next_stage": {"sessions": nxt[0], "name": nxt[1]} if nxt else None,
        "stages": [{"sessions": a, "name": b, "reached": n >= a} for a, b in STAGES],
        "families_prepared": list(FAMILIES),
        "validation_plan": ["chronological train / validation / test by day, oldest first, with an embargo between parts",
                            "rows whose outcome reaches into a later part purged", "a final forward test on sessions recorded after the model is frozen",
                            "probability calibration (reliability bins), Brier score, log loss", "expected net after charges of taking the trades it favours",
                            "drift of each feature (PSI) between the train part and recent sessions"],
        "gate_note": ds.get("gate_note"),
        "note": "no model is trained, kept or used; strategy_predictions and ml_model_versions stay empty until a model passes the validation "
                "plan and the owner approves it; even then it never changes a strategy's rules or the trading engine",
    }


def trades_by(rows: List[dict]) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for r in rows:
        out.setdefault(r.get("sid") or "", []).append(r)
    return out


def day_span(rows: List[dict]) -> Tuple[Optional[str], Optional[str]]:
    days = sorted({r["day"] for r in rows if r.get("day")})
    return (days[0], days[-1]) if days else (None, None)


__all__ = ["rank", "strategy_metrics", "overlap", "model_matrix", "brier", "log_loss", "calibration", "expected_net", "psi", "readiness", "parse_weights",
           "period_key"]


# --- strategy x market condition (Phase 3 E) -------------------------------------------------------------------------------

# each dimension: its label, and a row's class (the entry-time regime class from the decision snapshot; None: not known)
MATRIX_DIMS: Dict[str, Tuple[str, Any]] = {
    "trend": ("Trend direction", lambda r: r.get("r_trend_direction")),
    "trend_strength": ("Trend strength", lambda r: r.get("r_trend_strength")),
    "structure": ("Market structure", lambda r: r.get("r_market_structure")),
    "volatility": ("Volatility (India VIX class)", lambda r: r.get("r_volatility")),
    "vix": ("India VIX at entry", lambda r: A.DIMENSIONS["vix"][1](r)),
    "opening": ("Opening gap", lambda r: r.get("r_opening")),
    "breadth": ("NIFTY 50 breadth", lambda r: r.get("r_breadth")),
    "concentration": ("Index move concentration", lambda r: r.get("r_concentration")),
    "sector": ("Strongest sector", lambda r: r.get("m_strongest_sector")),
    "iv_level": ("IV level", lambda r: r.get("r_iv_level")),
    "iv_change": ("IV change", lambda r: r.get("r_iv_change")),
    "pcr": ("Put-call ratio (OI)", lambda r: A.DIMENSIONS["pcr"][1](r)),
    "liquidity": ("Option liquidity (spread)", lambda r: r.get("r_liquidity")),
    "sentiment": ("Sentiment", lambda r: r.get("r_sentiment")),
    "news": ("News / events", lambda r: r.get("r_event")),
    "session": ("Trading session", lambda r: r.get("r_session")),
    "expiry": ("Expiry", lambda r: r.get("r_expiry")),
    "dte": ("Days to expiry", lambda r: A.DIMENSIONS["dte"][1](r)),
    "weekday": ("Weekday", lambda r: r.get("weekday")),
}
UNKNOWN = "not known"  # a row whose class was not recorded: its own column, never counted as neutral or zero


def cell(trades: List[dict]) -> dict:
    """One strategy's trades in one market condition: what happened, with its sample and interval. Never a verdict:
    status is INSUFFICIENT DATA under A.FEW trades and RESEARCH from there (never "profitable")."""
    closed = [r for r in trades if not r.get("open") and r.get("net") is not None]
    n = len(closed)
    if not n:
        return {"trades": 0, "status": "NO TRADES"}
    g = A.group_stats(closed)
    by_day: Dict[str, List[float]] = {}
    for r in closed:
        by_day.setdefault(r["day"], []).append(r["net"])
    daily = [sum(v) for v in by_day.values()]
    sd = statistics.pstdev(daily) if len(daily) >= 5 else 0.0
    known = [r.get("market_complete") for r in closed if r.get("market_complete") is not None]
    return {"trades": n, "sessions": len(by_day), "win_rate": g["win_rate"], "win_rate_95": _bootstrap_rate(by_day), "win_rate_95_trades": g["win_rate_95"],
            "net": g["net"],
            "avg_net": g["avg_net"], "expectancy_95": _bootstrap_mean(by_day), "profit_factor": g["profit_factor"],
            "max_drawdown": book_drawdown(closed), "max_drawdown_basis": _dd_basis(closed), "avg_charges": round(sum(r.get("charges") or 0 for r in closed) / n, 2),
            "risk_adjusted": round(statistics.mean(daily) / sd * math.sqrt(252), 3) if sd > 0 else None,
            "completeness": round(sum(1 for x in known if x) / n, 3),
            "completeness_counts": {"complete": sum(1 for x in known if x), "incomplete": sum(1 for x in known if not x), "unknown": n - len(known), "of": n},
            "pit_verified": round(sum(1 for r in closed if A.pit_state(r) == "verified") / n, 3),
            "status": "INSUFFICIENT DATA" if n < A.FEW else "RESEARCH"}


def matrix(rows: List[dict], dim: str, key=lambda r: r.get("sid"), names: Optional[Dict[str, str]] = None) -> dict:
    """Strategies (rows) x the classes of one market dimension (columns), each cell's results (cell). The classes are
    those recorded at the entry; "not known" is its own column."""
    if dim not in MATRIX_DIMS:
        raise ValueError(f"dimension is one of {', '.join(MATRIX_DIMS)}")
    label, fn = MATRIX_DIMS[dim]
    groups: Dict[str, Dict[str, List[dict]]] = {}
    classes: Dict[str, int] = {}
    for r in rows:
        if r.get("open") or r.get("net") is None:
            continue
        c = fn(r)
        c = UNKNOWN if c is None else str(c)
        classes[c] = classes.get(c, 0) + 1
        groups.setdefault(key(r) or "?", {}).setdefault(c, []).append(r)
    cols = sorted(classes, key=lambda c: (c == UNKNOWN, -classes[c], c))
    out = []
    for k in sorted(groups):
        cells = {c: cell(groups[k].get(c, [])) for c in cols}
        out.append({"key": k, "name": (names or {}).get(k.split("|")[0], k), "cells": cells,
                    "trades": sum(x.get("trades", 0) for x in cells.values())})
    return {"dimension": dim, "label": label, "classes": cols, "rows": out, "validation": "NOT VALIDATED",
            "note": "what happened in each recorded condition; small cells are INSUFFICIENT DATA. A cell is never called profitable or "
                    "accurate: 16 strategies trade the same market, so their trades are not independent"}


def period_report(rows: List[dict], period: str, key=lambda r: r.get("sid")) -> List[dict]:
    """Each period (day | week | month | all) and strategy: the closed trades' results (cell)."""
    by: Dict[str, Dict[str, List[dict]]] = {}
    for r in rows:
        if r.get("open") or r.get("net") is None or not r.get("day"):
            continue
        pk = "all" if period == "all" else period_key(r["day"], period)
        by.setdefault(pk, {}).setdefault(key(r) or "?", []).append(r)
    out = []
    for pk in sorted(by, reverse=True):
        items = {k: cell(v) for k, v in sorted(by[pk].items())}
        allr = [r for v in by[pk].values() for r in v]
        out.append({"period": pk, "strategies": items, "total": cell(allr)})
    return out


def rolling(rows: List[dict], window: int = 20, key=lambda r: r.get("sid")) -> Dict[str, List[dict]]:
    """Each strategy's closed trades in exit order with the rolling expectancy, profit factor and drawdown of its last
    `window` trades, and its cumulative net and drawdown from the peak."""
    by: Dict[str, List[dict]] = {}
    for r in rows:
        if not r.get("open") and r.get("net") is not None:
            by.setdefault(key(r) or "?", []).append(r)
    out: Dict[str, List[dict]] = {}
    for k, v in by.items():
        v.sort(key=lambda r: r.get("exit_at") or r.get("entry_at") or 0)
        eq = peak = 0.0
        pts = []
        for i, r in enumerate(v):
            eq += r["net"]
            peak = max(peak, eq)
            last = [x["net"] for x in v[max(0, i + 1 - window): i + 1]]
            wins, losses = sum(x for x in last if x > 0), -sum(x for x in last if x < 0)
            e2 = p2 = d2 = 0.0
            for x in last:
                e2 += x
                p2 = max(p2, e2)
                d2 = min(d2, e2 - p2)
            pts.append({"trade_id": r.get("trade_id"), "day": r.get("day"), "at": r.get("exit_at"), "net": r["net"], "cum_net": round(eq, 2),
                        "drawdown": round(eq - peak, 2), "window": len(last), "rolling_expectancy": round(sum(last) / len(last), 2),
                        "rolling_profit_factor": round(wins / losses, 3) if losses else None, "rolling_drawdown": round(d2, 2)})
        out[k] = pts
    return out


def group_key(by: str):
    """How rows are compared: strategy | version (strategy and rules version) | book (version and paper book)."""
    if by == "strategy":
        return lambda r: r.get("sid")
    if by == "version":
        return lambda r: f"{r.get('sid')}|{r.get('version_id') or r.get('strategy_version') or '?'}"
    if by == "book":
        return lambda r: f"{r.get('sid')}|{r.get('version_id') or r.get('strategy_version') or '?'}|{r.get('book_id') or '?'}"
    raise ValueError("by is strategy, version or book")


# --- the future strategy suitability model: its interface only (Phase 3 F; nothing is trained or used) ---------------------

MODEL_STATUS = "INSUFFICIENT_DATA"


def suitability_output(sid: str, version: Optional[str], regime: Optional[Dict[str, Any]], dataset_status: str) -> dict:
    """What a strategy suitability model will answer for one strategy in the current market. No model exists: every
    prediction is null, the status says why, and execution_allowed is always False (a prediction never reaches a
    strategy, a paper book or the trading engine; only an owner-approved, independently validated model could ever
    be considered, and not by this code)."""
    return {"strategy": sid, "strategy_version": version, "market_regime": regime, "win_probability": None, "expected_net_profit": None,
            "expected_drawdown": None, "suitability_score": None, "calibrated": False, "model_id": None,
            "model_status": MODEL_STATUS if dataset_status != "ok" else "NO_MODEL_TRAINED", "execution_allowed": False,
            "why": "no model is trained: the data is too short for independent validation" if dataset_status != "ok"
                   else "no model is trained or approved (training needs the owner's decision; predictions stay disabled)"}
