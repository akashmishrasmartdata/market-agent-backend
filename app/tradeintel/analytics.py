"""
Reading the records: trades with the market at their decision (flat rows), results by market condition, the research
dataset (point in time, chronological splits) and the daily suitability. Everything here only reads; nothing changes
a trade or a strategy, and nothing here is a validated prediction (the owner's rules): a group with fewer than FEW
trades is shown with its count and no conclusion, and the suitability says INSUFFICIENT DATA until there is enough.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
from datetime import date, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from . import features as F
from .snapshot import day_of

FEW = 20  # trades in a group under this: its numbers are shown, no conclusion is drawn
MAX_DAYS = 400
NEED_DAYS = 60  # independent sessions before any model is even trained (research only)
NEED_TRADES = 100  # closed trades of a strategy before its suitability is more than INSUFFICIENT DATA
NOTE = ("Paper trades only (no order is ever sent). Results by market condition describe what happened; they are not "
        "validated predictions. A group with fewer than %d trades has no conclusion." % FEW)


def span(frm: Optional[str], to: Optional[str], today: date) -> Tuple[date, date]:
    t = date.fromisoformat(to) if to else today
    f = date.fromisoformat(frm) if frm else t - timedelta(days=30)
    if f > t or (t - f).days > MAX_DAYS:
        raise ValueError(f"from must not be after to, at most {MAX_DAYS} days")
    return f, t


def day_filter(f: date, t: date, sid: Optional[str] = None) -> dict:
    q: Dict[str, Any] = {"day": {"$gte": f.isoformat(), "$lte": t.isoformat()}}
    if sid:
        q["sid"] = sid
    return q


# --- the market at a decision, in a few words --------------------------------------------------------------------------


def _bucket(x: Optional[float], edges: Sequence[Tuple[float, str]], top: str) -> Optional[str]:
    if x is None:
        return None
    for edge, label in edges:
        if x < edge:
            return label
    return top


def market_fields(m: Optional[dict]) -> Dict[str, Any]:
    """The numbers and labels a trade row carries from its decision snapshot (what was known at the entry)."""
    m = m or {}
    n = m.get("nifty") or {}
    fut, spot, vix = n.get("future") or {}, n.get("spot") or {}, n.get("vix") or {}
    rg, br, se, op = m.get("regime") or {}, m.get("breadth") or {}, m.get("sentiment") or {}, m.get("options") or {}
    news, sec = m.get("news") or {}, m.get("sectors") or {}
    return {
        "m_snapshot_id": m.get("_id"), "m_at": m.get("at"), "m_missing": len(m.get("missing") or []) if m else None,
        "m_fut": fut.get("ltp"), "m_fut_change_pct": fut.get("change_pct"), "m_gap_pct": fut.get("gap_pct"), "m_from_open_pct": fut.get("from_open_pct"),
        "m_range_pos": fut.get("range_pos"), "m_vs_vwap_pct": fut.get("vs_vwap_pct"), "m_spot": spot.get("ltp"), "m_basis": n.get("basis"),
        "m_vix": vix.get("ltp"), "m_vix_change_pct": vix.get("change_pct"),
        "m_rvol": (n.get("volume") or {}).get("fut_rvol_tod"), "m_rv_today_pct": (n.get("realized") or {}).get("rv_today_pct"),
        "m_hv20_pct": (n.get("realized") or {}).get("hv20_pct"),
        "m_regime": rg.get("primary"), "m_regime_labels": ", ".join(rg.get("labels") or []) or None, "m_trend": rg.get("direction"),
        "m_adx_5m": rg.get("trend_strength"),
        "m_breadth_pct_up": br.get("pct_up"), "m_ad_ratio": br.get("ad_ratio"), "m_above_vwap_pct": br.get("above_vwap_pct"),
        "m_weighted_breadth": br.get("weighted_breadth"), "m_top_gainers": ", ".join(br.get("top_gainers") or []) or None,
        "m_top_losers": ", ".join(br.get("top_losers") or []) or None,
        "m_strongest_sector": sec.get("strongest"), "m_weakest_sector": sec.get("weakest"),
        "m_sentiment": se.get("nifty_sentiment"), "m_sentiment_overall": se.get("overall"), "m_sent_news": se.get("news"),
        "m_sent_technical": se.get("technical"), "m_sent_options": se.get("options"), "m_sent_breadth": se.get("breadth"),
        "m_sent_global": se.get("global"), "m_news_label": news.get("label"), "m_news_shock": news.get("shock"),
        "m_pcr": op.get("pcr_oi"), "m_atm_iv": op.get("atm_iv"), "m_iv_rank": op.get("iv_rank"), "m_skew": op.get("skew_iv_pts"),
        "m_term_structure": op.get("term_structure_iv_pts"), "m_max_pain_dist_pct": op.get("max_pain_dist_pct"),
        "m_expected_move_pct": op.get("expected_move_pct"), "m_fut_oi_buildup": op.get("fut_oi_buildup"), "m_event": m.get("event"),
        **{f"x_{k}": (m.get("features") or {}).get(k) for k in F.FEATURE_DEFS},
        **{f"r_{k}": ((m.get("regime2") or {}).get(k) or [None, None])[1] for k in F.REGIME_RULES},
        **{f"rv_{k}": _numeric(((m.get("regime2") or {}).get(k) or [None, None])[0]) for k in F.REGIME_RULES if k not in NON_NUMERIC_REGIME},
    }


NON_NUMERIC_REGIME = ("event",)


def _numeric(x: Any) -> Optional[float]:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) else None


def contract_fields(t: dict) -> Dict[str, Any]:
    """The traded contracts before the entry (trade.entry_contract, point in time): the legs' mean premium change over 5
    and 15 minutes, their widest spread and its change over 5 minutes."""
    legs = [x for x in (t.get("entry_contract") or []) if isinstance(x, dict)]

    def agg(k: str, fn) -> Optional[float]:
        v = [x[k] for x in legs if x.get(k) is not None and (x.get("chain_at") is None or t.get("entry_at") is None or x["chain_at"] <= t["entry_at"] + 0.5)]
        return round(fn(v), 4) if v else None

    return {"c_premium_chg_5m_pct": agg("premium_chg_5m_pct", lambda v: sum(v) / len(v)), "c_premium_chg_15m_pct": agg("premium_chg_15m_pct", lambda v: sum(v) / len(v)),
            "c_spread_pct": agg("spread_pct", max), "c_spread_chg_5m": agg("spread_chg_5m", max)}


TRADE_FIELDS = ("trade_id", "day", "weekday", "sid", "strategy_name", "strategy_version", "verified", "book_id", "entry_at", "entry_time", "exit_at",
                "exit_time", "held_min",
                "expiry", "days_to_expiry", "structure", "trade_direction", "net_delta", "lots", "quantity", "capital_used", "margin_basis", "credit",
                "max_loss", "max_gain", "rr_planned", "rr_realized", "gross", "charges", "net", "return_pct", "result", "exit_reason", "exit_kind",
                "manual", "incomplete", "entry_slippage_rs", "exit_slippage_rs", "mfe_rs", "mae_rs", "entry_reason", "open", "market_complete",
                "version_id")


def flat_trade(t: dict, m: Optional[dict]) -> dict:
    return {k: t.get(k) for k in TRADE_FIELDS} | market_fields(m) | contract_fields(t)


async def trades_with_market(store, f: date, t: date, sid: Optional[str] = None, closed_only: bool = False, limit: int = 5000) -> List[dict]:
    """The trades of these days (oldest first) as flat rows, each with the market of its decision snapshot."""
    q = day_filter(f, t, sid)
    if closed_only:
        q["open"] = False
    trades = await store.find("strategy_trade_history", q, sort=[("entry_at", 1)], limit=limit)
    ids = sorted({x["decision_snapshot_id"] for x in trades if x.get("decision_snapshot_id")})
    snaps = {s["_id"]: s for s in await store.find("market_snapshots", {"_id": {"$in": ids}})} if ids else {}
    return [flat_trade(x, snaps.get(x.get("decision_snapshot_id"))) for x in trades]


# --- results by market condition ----------------------------------------------------------------------------------------

DIMENSIONS: Dict[str, Tuple[str, Callable[[dict], Optional[str]]]] = {
    "strategy": ("Strategy", lambda r: r.get("strategy_name")),
    "regime": ("Regime at entry", lambda r: r.get("m_regime")),
    "trend": ("5-minute trend at entry", lambda r: r.get("m_trend")),
    "vix": ("India VIX at entry", lambda r: _bucket(r.get("m_vix"), ((12, "under 12"), (15, "12-15"), (18, "15-18"), (22, "18-22")), "22 and over")),
    "vix_move": ("India VIX today at entry", lambda r: _bucket(r.get("m_vix_change_pct"), ((-5, "down 5%+"), (0, "down"), (5, "up")), "up 5%+")),
    "gap": ("Opening gap", lambda r: _bucket(r.get("m_gap_pct"), ((-0.3, "gap down"), (0.3, "flat open")), "gap up")),
    "move": ("NIFTY futures today at entry", lambda r: _bucket(r.get("m_fut_change_pct"), ((-1, "down 1%+"), (-0.3, "down"), (0.3, "flat"), (1, "up")), "up 1%+")),
    "breadth": ("NIFTY 50 breadth at entry", lambda r: _bucket(r.get("m_breadth_pct_up"), ((0.3, "under 30% up"), (0.45, "30-45% up"), (0.55, "45-55% up"), (0.7, "55-70% up")), "70%+ up")),
    "sentiment": ("Overall sentiment at entry", lambda r: r.get("m_sentiment")),
    "news": ("News at entry", lambda r: r.get("m_news_shock") or r.get("m_news_label")),
    "pcr": ("Put-call ratio (OI) at entry", lambda r: _bucket(r.get("m_pcr"), ((0.8, "under 0.8"), (1.0, "0.8-1.0"), (1.2, "1.0-1.2")), "1.2 and over")),
    "iv_rank": ("IV rank at entry", lambda r: _bucket(r.get("m_iv_rank"), ((20, "under 20"), (50, "20-50"), (80, "50-80")), "80 and over")),
    "dte": ("Days to expiry", lambda r: None if r.get("days_to_expiry") is None else _bucket(float(r["days_to_expiry"]), ((0.5, "expiry day"), (1.5, "1 day"), (3.5, "2-3 days"), (7.5, "4-7 days")), "over 7 days")),
    "weekday": ("Weekday", lambda r: r.get("weekday")),
    "time": ("Entry time", lambda r: _time_bucket(r.get("entry_time"))),
    "direction": ("Trade direction", lambda r: r.get("trade_direction")),
    "sector": ("Strongest sector at entry", lambda r: r.get("m_strongest_sector")),
    "exit": ("Exit", lambda r: r.get("exit_kind")),
    "result": ("Result", lambda r: r.get("result")),
}


def _time_bucket(t: Optional[str]) -> Optional[str]:
    if not t:
        return None
    h, mi = int(t[:2]), int(t[3:5])
    m = h * 60 + mi
    for end, label in ((600, "09:15-10:00"), (660, "10:00-11:00"), (720, "11:00-12:00"), (780, "12:00-13:00"), (840, "13:00-14:00")):
        if m < end:
            return label
    return "14:00-15:30"


def wilson(k: int, n: int, z: float = 1.96) -> Optional[Tuple[float, float]]:
    """The 95% Wilson interval of a win rate (k wins of n): how little a small sample says."""
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * max(0.0, c - h), 1), round(100 * min(1.0, c + h), 1)


def group_stats(rows: List[dict]) -> dict:
    nets = [r["net"] for r in rows if r.get("net") is not None]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x < 0]
    eq = peak = dd = 0.0
    for x in nets:
        eq += x
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    n = len(nets)
    return {"trades": n, "wins": len(wins), "losses": len(losses), "win_rate": round(100 * len(wins) / n, 1) if n else None,
            "win_rate_95": wilson(len(wins), n), "net": round(sum(nets), 2), "avg_net": round(sum(nets) / n, 2) if n else None,
            "avg_win": round(sum(wins) / len(wins), 2) if wins else None, "avg_loss": round(sum(losses) / len(losses), 2) if losses else None,
            "profit_factor": round(sum(wins) / -sum(losses), 3) if losses and wins else None, "max_drawdown_rs": round(dd, 2),
            "days": len({r.get("day") for r in rows}), "few": n < FEW,
            "avg_return_pct": round(sum(r["return_pct"] for r in rows if r.get("return_pct") is not None) / n, 3) if n and all(r.get("return_pct") is not None for r in rows) else None}


def by_market(rows: List[dict], dims: Iterable[str]) -> Dict[str, dict]:
    """Closed trades grouped by each dimension: every group's results, with its count (and FEW: no conclusion)."""
    closed = [r for r in rows if not r.get("open") and r.get("net") is not None]
    out = {}
    for d in dims:
        if d not in DIMENSIONS:
            continue
        label, fn = DIMENSIONS[d]
        groups: Dict[str, List[dict]] = {}
        for r in closed:
            k = fn(r)
            groups.setdefault("unknown" if k is None else str(k), []).append(r)
        out[d] = {"label": label, "groups": sorted(({"value": k, **group_stats(v)} for k, v in groups.items()), key=lambda g: -g["trades"])}
    return out


def summary(rows: List[dict]) -> dict:
    closed = [r for r in rows if not r.get("open") and r.get("net") is not None]
    by_sid: Dict[str, List[dict]] = {}
    for r in closed:
        by_sid.setdefault(r["sid"], []).append(r)
    return {"all": group_stats(closed), "open": sum(1 for r in rows if r.get("open")),
            "strategies": sorted(({"sid": k, "name": v[0].get("strategy_name"), **group_stats(v)} for k, v in by_sid.items()), key=lambda x: -x["net"])}


# --- the research dataset ------------------------------------------------------------------------------------------------

LEGACY = ("m_fut_change_pct", "m_gap_pct", "m_from_open_pct", "m_range_pos", "m_vs_vwap_pct", "m_basis", "m_vix", "m_vix_change_pct", "m_rvol",
          "m_rv_today_pct", "m_hv20_pct", "m_adx_5m", "m_breadth_pct_up", "m_ad_ratio", "m_above_vwap_pct", "m_weighted_breadth",
          "m_sentiment_overall", "m_sent_news", "m_sent_technical", "m_sent_options", "m_sent_breadth", "m_sent_global", "m_pcr", "m_atm_iv",
          "m_iv_rank", "m_skew", "m_term_structure", "m_max_pain_dist_pct", "m_expected_move_pct", "days_to_expiry", "net_delta", "rr_planned")
STRATEGY_FEATURES = ("s_prev_trades", "s_win_rate_20", "s_expectancy_20", "s_drawdown_rs", "s_days_since_last")
CONTRACT_FEATURES = ("c_premium_chg_5m_pct", "c_premium_chg_15m_pct", "c_spread_pct", "c_spread_chg_5m")
FEATURES = (LEGACY + tuple(f"x_{k}" for k in F.FEATURE_DEFS) + tuple(f"rv_{k}" for k in F.REGIME_RULES if k not in NON_NUMERIC_REGIME)
            + CONTRACT_FEATURES + STRATEGY_FEATURES)
CATEGORIES = ("sid", "weekday", "m_regime", "m_trend", "m_sentiment", "m_news_shock", "m_fut_oi_buildup", "m_strongest_sector", "trade_direction") + tuple(
    f"r_{k}" for k in F.REGIME_RULES)
LABELS = ("result", "net", "return_pct", "rr_realized", "mfe_rs", "mae_rs", "exit_kind")
DATASET_VERSION = 2

# where each feature column comes from (the Parquet's metadata and /v1/tradeintel/dataset)
FEATURE_GROUPS: Dict[str, str] = {**{f"x_{k}": v["category"] for k, v in F.FEATURE_DEFS.items()}, **{f"rv_{k}": "regime" for k in F.REGIME_RULES},
                                  **{f"r_{k}": "regime" for k in F.REGIME_RULES}, **{k: "contract" for k in CONTRACT_FEATURES},
                                  **{k: "strategy_history" for k in STRATEGY_FEATURES}, **{k: "market_v1" for k in LEGACY}}
FEATURE_GROUPS.update({"days_to_expiry": "time", "net_delta": "trade_plan", "rr_planned": "trade_plan"})


def feature_definitions() -> Dict[str, dict]:
    out = {f"x_{k}": {**v, "source": "the decision snapshot's features (features.market_features)"} for k, v in F.FEATURE_DEFS.items()}
    out.update({f"rv_{k}": {"category": "regime", "def": v, "source": "the decision snapshot's regime2 (its number)"} for k, v in F.REGIME_RULES.items()
                if k not in NON_NUMERIC_REGIME})
    out.update({f"r_{k}": {"category": "regime", "def": v, "source": "the decision snapshot's regime2 (its class)", "kind": "category"} for k, v in F.REGIME_RULES.items()})
    out.update({
        "c_premium_chg_5m_pct": {"category": "contract", "unit": "%", "def": "the traded legs' mean premium (mid) change over the 5 minutes before the entry", "source": "near-the-money chains recorded at or before the entry"},
        "c_premium_chg_15m_pct": {"category": "contract", "unit": "%", "def": "the same over 15 minutes", "source": "near-the-money chains recorded at or before the entry"},
        "c_spread_pct": {"category": "contract", "unit": "%", "def": "the widest bid-ask spread of the traded legs (% of mid) at the entry's minute", "source": "near-the-money chain"},
        "c_spread_chg_5m": {"category": "contract", "unit": "% points", "def": "that spread against 5 minutes earlier", "source": "near-the-money chains"},
        "s_prev_trades": {"category": "strategy_history", "unit": "trades", "def": "the strategy's trades closed before this entry", "source": "earlier closed trades only"},
        "s_win_rate_20": {"category": "strategy_history", "unit": "%", "def": "the win rate of its last 20 trades closed before this entry (None under 5)", "source": "earlier closed trades only"},
        "s_expectancy_20": {"category": "strategy_history", "unit": "Rs", "def": "the mean net of those trades (None under 5)", "source": "earlier closed trades only"},
        "s_drawdown_rs": {"category": "strategy_history", "unit": "Rs", "def": "the strategy's drawdown from its peak cumulative net at this entry", "source": "earlier closed trades only"},
        "s_days_since_last": {"category": "strategy_history", "unit": "days", "def": "calendar days since its last closed trade", "source": "earlier closed trades only"},
    })
    for k in LEGACY:
        out.setdefault(k, {"category": FEATURE_GROUPS.get(k, "market_v1"), "def": "the decision snapshot's field (version 1 of the dataset)", "source": "the decision snapshot"})
    return out


def strategy_history(rows: List[dict]) -> Dict[str, dict]:
    """trade_id -> the strategy's own results before that entry: only trades whose exit came before it (no outcome of
    this trade, or of any trade still open at its entry, can enter)."""
    by: Dict[str, List[dict]] = {}
    for r in rows:
        if r.get("net") is not None and r.get("exit_at") is not None:
            by.setdefault(r.get("sid") or "", []).append(r)
    for v in by.values():
        v.sort(key=lambda r: r["exit_at"])
    out: Dict[str, dict] = {}
    for r in rows:
        at = r.get("entry_at")
        prior = [x for x in by.get(r.get("sid") or "", []) if at is not None and x["exit_at"] < at]
        last = prior[-20:]
        nets = [x["net"] for x in prior]
        eq = peak = 0.0
        for x in nets:
            eq += x
            peak = max(peak, eq)
        out[r["trade_id"]] = {
            "s_prev_trades": len(prior),
            "s_win_rate_20": round(100.0 * sum(1 for x in last if x["net"] > 0) / len(last), 1) if len(last) >= 5 else None,
            "s_expectancy_20": round(sum(x["net"] for x in last) / len(last), 2) if len(last) >= 5 else None,
            "s_drawdown_rs": round(eq - peak, 2) if prior else None,
            "s_days_since_last": round((at - prior[-1]["exit_at"]) / 86400.0, 2) if prior and at is not None else None,
            "_prior_max_exit": prior[-1]["exit_at"] if prior else None,
        }
    return out


def overlap(rows: List[dict]) -> dict:
    """How independent the rows are: trades of several strategies open at the same time are one market episode, not
    several observations. Clusters: trades linked by overlapping [entry, exit] times (any strategy), per day."""
    by_day: Dict[str, List[dict]] = {}
    for r in rows:
        if r.get("entry_at") is not None:
            by_day.setdefault(r["day"], []).append(r)
    clusters = 0
    biggest = 0
    for ds in by_day.values():
        ds.sort(key=lambda r: r["entry_at"])
        end, size = None, 0
        for r in ds:
            e = r.get("exit_at") or r["entry_at"]
            if end is None or r["entry_at"] > end:
                clusters += 1
                biggest = max(biggest, size)
                end, size = e, 1
            else:
                end, size = max(end, e), size + 1
        biggest = max(biggest, size)
    n = len(rows)
    return {"rows": n, "days": len(by_day), "clusters": clusters, "largest_cluster": biggest,
            "rows_per_cluster": round(n / clusters, 2) if clusters else None,
            "note": "trades open at the same time share one market: the independent observations are nearer the clusters (or the days) than the rows"}


def regime_ok(r: dict, regime: Optional[str]) -> bool:
    """A row's entry regime is this: "dimension:class" (e.g. volatility:high) for one dimension's class, or a bare class
    (any dimension, or the version-1 m_regime label)."""
    if not regime:
        return True
    dim, sep, cls = regime.partition(":")
    if sep and dim in F.REGIME_RULES:
        return r.get(f"r_{dim}") == cls
    return r.get("m_regime") == regime or regime in {r.get(f"r_{k}") for k in F.REGIME_RULES}


def dataset(rows: List[dict], train: float = 0.6, valid: float = 0.2, embargo_days: int = 1, complete_only: bool = False,
            feature_groups: Optional[Sequence[str]] = None, regime: Optional[str] = None) -> dict:
    """One row per closed trade (version 2): features only from what was known at its entry (its decision snapshot,
    taken at or before the entry: checked, a later one is left out; the contracts' chains before it; the strategy's
    trades closed before it), its labels from its outcome. Split by day, oldest first (train, validation, test), with
    `embargo_days` sessions left out between the parts and any row whose exit falls in a later part purged. No value is
    made up: a missing one stays missing. complete_only: without the trades whose market record has gaps;
    feature_groups: only these groups' features (FEATURE_GROUPS); regime: only rows whose entry regime is this
    (regime_ok)."""
    closed = [r for r in rows if not r.get("open") and r.get("net") is not None and not r.get("incomplete")]
    leaks = [r["trade_id"] for r in closed if r.get("m_at") is not None and r.get("entry_at") is not None and r["m_at"] > r["entry_at"] + 0.5]
    no_snap = [r["trade_id"] for r in closed if r.get("m_snapshot_id") is None]
    gaps = [r["trade_id"] for r in closed if r.get("market_complete") is False]
    hist = strategy_history(closed)
    drop = set(leaks) | set(no_snap) | (set(gaps) if complete_only else set())
    use = [r for r in closed if r["trade_id"] not in drop]
    if regime:
        use = [r for r in use if regime_ok(r, regime)]
    days = sorted({r["day"] for r in use})
    n = len(days)
    a = int(round(n * train))
    b = int(round(n * (train + valid)))
    parts = {"train": days[:a], "valid": days[a + embargo_days: b], "test": days[b + embargo_days:]}
    left_out = sorted(set(days) - set(parts["train"]) - set(parts["valid"]) - set(parts["test"]))
    part_of = {d: p for p, ds in parts.items() for d in ds}
    nxt = {"train": (parts["valid"] or parts["test"] or [None])[0], "valid": (parts["test"] or [None])[0], "test": None}
    feats = [k for k in FEATURES if not feature_groups or FEATURE_GROUPS.get(k) in feature_groups]
    cats = [k for k in CATEGORIES if not feature_groups or k in ("sid", "weekday") or FEATURE_GROUPS.get(k, "market_v1") in feature_groups]
    out_rows, purged = [], []
    for r in use:
        p = part_of.get(r["day"])
        if p is None:
            continue
        if nxt[p] and r.get("exit_at") is not None and day_of(r["exit_at"]) >= nxt[p]:
            purged.append(r["trade_id"])  # its outcome reaches into the next part
            continue
        sh = hist.get(r["trade_id"]) or {}
        row = {"trade_id": r["trade_id"], "day": r["day"], "split": p, "entry_at": r.get("entry_at"), "m_at": r.get("m_at"),
               "version_id": r.get("version_id"), "market_complete": r.get("market_complete")}
        row.update({k: r.get(k) for k in cats})
        row.update({k: (sh.get(k) if k in STRATEGY_FEATURES else r.get(k)) for k in feats})
        row.update({f"y_{k}": r.get(k) for k in LABELS})
        row["y_win"] = None if r.get("result") is None else r["result"] == "WIN"
        out_rows.append(row)
    h = hashlib.sha1(json.dumps([DATASET_VERSION, feats, cats, LABELS, train, valid, embargo_days, complete_only, regime,
                                 [x["trade_id"] for x in out_rows]]).encode()).hexdigest()[:12]
    enough = n >= NEED_DAYS and len(out_rows) >= NEED_TRADES
    return {"id": f"ds:{h}", "version": DATASET_VERSION, "rows": out_rows, "features": feats, "categories": cats,
            "labels": [f"y_{k}" for k in LABELS] + ["y_win"],
            "splits": {p: {"days": len(ds), "from": ds[0] if ds else None, "to": ds[-1] if ds else None, "rows": sum(1 for x in out_rows if x["split"] == p)}
                       for p, ds in parts.items()},
            "embargo_days": embargo_days, "embargoed_days": left_out, "purged": purged,
            "left_out": {"snapshot_after_entry": leaks, "no_snapshot": no_snap, **({"market_incomplete": gaps} if complete_only else {})},
            "market_incomplete": gaps, "independence": overlap([r for r in use if part_of.get(r["day"])]),
            "sessions": n, "status": "ok" if enough else "INSUFFICIENT DATA",
            "why": None if enough else f"{n} sessions and {len(out_rows)} trades recorded; research needs at least {NEED_DAYS} sessions and {NEED_TRADES} trades",
            "gate_note": f"{NEED_DAYS} sessions and {NEED_TRADES} trades only open exploratory research; they do not make a model reliable "
                         "(16 strategies trade the same market: correlated trades are not independent observations)",
            "point_in_time": "features from the decision snapshot (the last minute's snapshot at or before the entry), the contracts' chains "
                             "before the entry and the strategy's trades closed before it; never the trade's own outcome or a retrospective label",
            "filters": {"complete_only": complete_only, "feature_groups": list(feature_groups or []), "regime": regime},
            "created_at": time.time()}


def dataset_meta(ds: dict, params: dict) -> dict:
    """What ml_dataset_versions keeps of a dataset: how to make it again (not its rows: they come from the records)."""
    return {"_id": ds["id"], "version": ds["version"], "created_at": ds["created_at"], "params": params, "features": ds["features"],
            "categories": ds["categories"], "labels": ds["labels"], "splits": ds["splits"], "rows": len(ds["rows"]), "sessions": ds["sessions"],
            "trade_ids": [r["trade_id"] for r in ds["rows"]], "left_out": ds["left_out"], "status": ds["status"]}


# --- the day's suitability ------------------------------------------------------------------------------------------------

SUIT_DIMS = ("regime", "vix", "breadth", "sentiment", "dte", "gap")


def suitability(rows: List[dict], now_market: Optional[dict], sids: Dict[str, str], dte_now: Optional[int]) -> dict:
    """For each strategy: how its past trades did in the market conditions of now (each dimension on its own). Not a
    prediction: with fewer than NEED_TRADES trades a strategy says INSUFFICIENT DATA, and every group shows its count."""
    cur = flat_trade({"days_to_expiry": dte_now}, now_market) if now_market else None
    out = []
    for sid, name in sids.items():
        mine = [r for r in rows if r.get("sid") == sid and not r.get("open") and r.get("net") is not None]
        item: Dict[str, Any] = {"sid": sid, "name": name, "trades": len(mine), "status": "ok" if len(mine) >= NEED_TRADES else "INSUFFICIENT DATA",
                                "matches": {}}
        if cur is not None:
            for d in SUIT_DIMS:
                label, fn = DIMENSIONS[d]
                v = fn(cur)
                if v is None:
                    continue
                same = [r for r in mine if fn(r) == v]
                item["matches"][d] = {"label": label, "now": v, **group_stats(same)}
        out.append(item)
    return {"strategies": out, "market_snapshot_id": (now_market or {}).get("_id"), "market_at": (now_market or {}).get("at"),
            "need_trades": NEED_TRADES, "few": FEW,
            "note": "descriptive: how each strategy's past paper trades did in conditions like now's. Not a validated prediction; it never "
                    "changes a strategy or the trading engine."}


# --- export -------------------------------------------------------------------------------------------------------------


def to_csv(rows: List[dict]) -> str:
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v) for k, v in r.items()})
    return buf.getvalue()


def to_parquet(rows: List[dict], meta: Optional[dict] = None) -> bytes:
    """Parquet (pyarrow), zstd-compressed; nested values as JSON text; `meta` (the schema version, feature definitions,
    strategy versions, source times, data quality) in the file's key-value metadata under b"tradeintel"."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    flat = [{k: (json.dumps(r.get(k), default=str) if isinstance(r.get(k), (dict, list)) else r.get(k)) for k in cols} for r in rows]
    table = pa.Table.from_pylist(flat) if flat else pa.table({"empty": pa.array([], pa.string())})
    if meta is not None:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), b"tradeintel": json.dumps(meta, default=str).encode()})
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd")
    return buf.getvalue()


def read_parquet(body: bytes) -> Tuple[List[dict], Optional[dict]]:
    """The rows and the tradeintel metadata of a file written by to_parquet."""
    import pyarrow.parquet as pq

    t = pq.read_table(io.BytesIO(body))
    md = (t.schema.metadata or {}).get(b"tradeintel")
    return t.to_pylist(), (json.loads(md) if md else None)


def today() -> date:
    return date.fromisoformat(day_of(time.time()))
