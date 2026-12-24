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
MIN_COMPLETE = 0.8
DEFAULT_WEIGHTS = {"net_expectancy": 25.0, "return_on_capital": 15.0, "profit_factor": 15.0, "max_drawdown": 15.0, "regime_consistency": 10.0,
                   "risk_adjusted": 10.0, "win_rate": 5.0, "execution": 5.0}
METRIC_DEFS = {
    "net_expectancy": "the mean net P&L a trade (after charges), Rs",
    "return_on_capital": "the period's net P&L in % of the book's capital",
    "profit_factor": "gross winning net / gross losing net",
    "max_drawdown": "the largest fall of the cumulative net from its peak, Rs (closer to 0 is better)",
    "regime_consistency": "the share of the entry-time regimes (trend direction x volatility, 3+ trades each) with a positive mean net",
    "risk_adjusted": "the mean daily net / its standard deviation x sqrt(252) (days with a trade; 5+ days)",
    "win_rate": "the share of trades with a positive net",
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
        k = k.strip()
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


def strategy_metrics(trades: List[dict], signals: List[dict], rejected: List[dict], capital: float) -> dict:
    closed = [r for r in trades if not r.get("open") and r.get("net") is not None]
    nets = [r["net"] for r in closed]
    n = len(nets)
    g = A.group_stats(closed)
    by_day: Dict[str, List[float]] = {}
    for r in closed:
        by_day.setdefault(r["day"], []).append(r["net"])
    daily = [sum(v) for v in by_day.values()]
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
    complete = [r.get("market_complete") for r in trades if r.get("market_complete") is not None]
    return {
        "trades": n, "days": len(by_day), "open": sum(1 for r in trades if r.get("open")),
        "net_expectancy": g["avg_net"], "expectancy_95": _bootstrap_mean(by_day),
        "return_on_capital": round(100.0 * sum(nets) / capital, 3) if capital and n else None,
        "profit_factor": g["profit_factor"], "max_drawdown": g["max_drawdown_rs"] if n else None,
        "max_drawdown_pct": round(100.0 * g["max_drawdown_rs"] / capital, 3) if capital and n else None,
        "regime_consistency": consistency, "regime_groups": len(big), "risk_adjusted": ra,
        "win_rate": g["win_rate"], "win_rate_95": g["win_rate_95"], "execution": execution,
        "signals": len(signals), "entered": len(entered), "incomplete_entries": incomplete, "refused_for_execution": exec_refused,
        "avg_slippage_rs": round(sum((r.get("entry_slippage_rs") or 0) + (r.get("exit_slippage_rs") or 0) for r in closed) / n, 2) if n else None,
        "net": g["net"], "completeness": round(sum(1 for x in complete if x) / len(complete), 3) if complete else None,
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
    """Ranks the strategies that pass the gates (MIN_TRADES, MIN_COMPLETE): each metric's percentile among them, then
    the weighted mean (a metric that cannot be computed for a strategy leaves its weight out for it)."""
    w = weights or dict(DEFAULT_WEIGHTS)
    ok, not_ranked = {}, []
    for sid, m in metrics.items():
        why = []
        if m["trades"] < MIN_TRADES:
            why.append(f"{m['trades']} closed trades (needs {MIN_TRADES})")
        if m.get("completeness") is not None and m["completeness"] < MIN_COMPLETE:
            why.append(f"{100 * m['completeness']:.0f}% of its trades have a complete market record (needs {100 * MIN_COMPLETE:.0f}%)")
        if why:
            not_ranked.append({"sid": sid, "name": names.get(sid, sid), "why": why, **{k: m.get(k) for k in ("trades", "days", "net", "net_expectancy")}})
        else:
            ok[sid] = m
    ranks = {k: _pct_ranks({s: m.get(k) for s, m in ok.items()}, higher_better=True) for k in w}  # drawdown is <= 0: nearer 0 ranks higher
    rows = []
    for sid, m in ok.items():
        parts = {k: ranks[k][sid] for k in w if sid in ranks[k] and w[k] > 0}
        tw = sum(w[k] for k in parts)
        score = round(100.0 * sum(w[k] * v for k, v in parts.items()) / tw, 1) if tw else None
        rows.append({"sid": sid, "name": names.get(sid, sid), "score": score, "metric_ranks": parts, "metrics_used": len(parts), **m})
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0)))
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return {"status": "PRELIMINARY", "ranked": rows, "not_ranked": sorted(not_ranked, key=lambda x: -x["trades"]), "weights": w,
            "gates": {"min_trades": MIN_TRADES, "min_complete": MIN_COMPLETE}, "metrics": METRIC_DEFS,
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
