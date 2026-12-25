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
        "m_available_at": m.get("available_at"), "m_pit_v": ((m.get("pit") or {}).get("v") or 1) if m else None,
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

    ats = [x["chain_at"] for x in legs if x.get("chain_at") is not None]
    return {"c_premium_chg_5m_pct": agg("premium_chg_5m_pct", lambda v: sum(v) / len(v)), "c_premium_chg_15m_pct": agg("premium_chg_15m_pct", lambda v: sum(v) / len(v)),
            "c_spread_pct": agg("spread_pct", max), "c_spread_chg_5m": agg("spread_chg_5m", max),
            "c_available_at": max(ats) if ats else None,  # the latest chain these features were read from (per-feature point in time)
            "c_unknown_legs": sum(1 for x in legs if x.get("chain_at") is None)}  # legs whose chain time is not recorded (Phase 3.2: strict leaves the group empty)


TRADE_FIELDS = ("trade_id", "day", "weekday", "sid", "strategy_name", "strategy_version", "verified", "book_id", "entry_at", "entry_time", "exit_at",
                "exit_time", "held_min",
                "expiry", "days_to_expiry", "structure", "trade_direction", "net_delta", "lots", "quantity", "capital_used", "margin_basis", "credit",
                "max_loss", "max_gain", "rr_planned", "rr_realized", "gross", "charges", "net", "return_pct", "result", "exit_reason", "exit_kind",
                "manual", "incomplete", "entry_slippage_rs", "exit_slippage_rs", "mfe_rs", "mae_rs", "entry_reason", "open", "market_complete",
                "version_id", "decision_at", "rebuilt", "decision_at_source", "signal_observed_at", "fill_at", "fill_at_source", "quote_at",
                "exit_decision_at", "exit_fill_at", "exit_quote_at", "fill_delay_s", "persisted_at", "outcome_available_at", "unresolved_exit",
                "exit_decision_at_source", "exit_fill_at_source", "first_persisted_at")


def fill_fields(t: dict) -> Dict[str, Any]:
    """Known only at the paper fill, after the decision (Phase 3.1: kept apart from the contracts' pre-decision features,
    group contract_fill, left out of decision-time datasets): how long the fill took after the decision, how old the
    exchange quote it filled on was, the entry slippage against the mid."""
    fa, qa = _n(t.get("fill_at")), _n(t.get("quote_at"))
    return {"f_fill_delay_s": t.get("fill_delay_s"), "f_quote_age_s": round(fa - qa, 3) if fa is not None and qa is not None and t.get("fill_at_source") == "observed" else None,
            "f_entry_slippage_rs": t.get("entry_slippage_rs")}


def _n(x: Any) -> Optional[float]:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def flat_trade(t: dict, m: Optional[dict]) -> dict:
    return {k: t.get(k) for k in TRADE_FIELDS} | market_fields(m) | contract_fields(t) | fill_fields(t) | {"outcome_versions": t.get("outcome_versions")}


SOURCES = {"paper": "strategy_trade_history", "shadow": "shadow_trades"}  # never pooled: a shadow trade is hypothetical


async def trades_with_market(store, f: date, t: date, sid: Optional[str] = None, closed_only: bool = False, limit: int = 5000,
                             source: str = "paper") -> List[dict]:
    """The trades of these days (oldest first) as flat rows, each with the market of its decision snapshot. source:
    paper (the books' trades) or shadow (hypothetical trades): one or the other, never both."""
    if source not in SOURCES:
        raise ValueError(f"source is one of {', '.join(SOURCES)}")
    q = day_filter(f, t, sid)
    if closed_only:
        q["open"] = False
    trades = await store.find(SOURCES[source], q, sort=[("entry_at", 1)], limit=limit)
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
CONTRACT_FEATURES = ("c_premium_chg_5m_pct", "c_premium_chg_15m_pct", "c_spread_pct", "c_spread_chg_5m")  # before the decision (chains read before it)
FILL_FEATURES = ("f_fill_delay_s", "f_quote_age_s", "f_entry_slippage_rs")  # at the fill, after the decision (fill_fields)
FEATURES = (LEGACY + tuple(f"x_{k}" for k in F.FEATURE_DEFS) + tuple(f"rv_{k}" for k in F.REGIME_RULES if k not in NON_NUMERIC_REGIME)
            + CONTRACT_FEATURES + STRATEGY_FEATURES + FILL_FEATURES)
CATEGORIES = ("sid", "weekday", "m_regime", "m_trend", "m_sentiment", "m_news_shock", "m_fut_oi_buildup", "m_strongest_sector", "trade_direction") + tuple(
    f"r_{k}" for k in F.REGIME_RULES)
LABELS = ("result", "net", "return_pct", "rr_realized", "mfe_rs", "mae_rs", "exit_kind", "held_min")
DATASET_VERSION = 6  # 6: versioned outcomes (history from the version known at the decision, labels purged and checked by their own version's confirmed availability, unknown ones left out when strict), contracts of unknown chain time left empty when strict, unresolved exits apart; 5: outcome_available_at for history and purging, history per version and book, fill features apart; 4: per-feature point in time, pit_strict and normal_only by default, strategy history per version, frozen by trade, exact rows kept
FILL_GROUPS = ("trade_plan", "contract_fill")  # features known only at the fill (its prices), after the decision: left out of decision-time datasets
NOT_MARKET_GROUPS = ("contract", "contract_fill", "strategy_history", "time", "trade_plan")  # every other group comes from the decision snapshot
LEGACY_PIT_MARGIN_S = 30.0  # a v1 snapshot (no available_at) counts as known this long after it began (recorder.LEGACY_PIT_MARGIN_S)


def pit_state(r: dict) -> str:
    """A row's point-in-time check: "verified" (its snapshot was complete at or before the decision), "unverified_v1"
    (a snapshot written before available_at existed, begun at least LEGACY_PIT_MARGIN_S before the decision: very
    likely complete, not proven), or "after_decision" (it may hold what was read after the decision: never a row)."""
    dec = r.get("decision_at") if r.get("decision_at") is not None else r.get("entry_at")
    if dec is None or r.get("m_snapshot_id") is None:
        return "after_decision"
    if r.get("m_available_at") is not None:
        return "verified" if r["m_available_at"] <= dec else "after_decision"
    return "unverified_v1" if r.get("m_at") is not None and r["m_at"] <= dec - LEGACY_PIT_MARGIN_S else "after_decision"

def feature_pit(r: dict, sh: dict) -> Dict[str, str]:
    """Each feature group's own point-in-time check against the row's decision time: the market (its decision
    snapshot: pit_state), the contracts (the latest chain read), the strategy's history (its last earlier exit). A
    group that fails has its features left empty (pit_nulled), never filled in."""
    dec = r.get("decision_at") if r.get("decision_at") is not None else r.get("entry_at")
    out = {"market": pit_state(r)}
    ca = r.get("c_available_at")
    if r.get("c_unknown_legs"):
        out["contract"] = "unknown"  # a leg's chain time not recorded: not proven before the decision (left empty when strict)
    else:
        out["contract"] = "none" if ca is None else ("verified" if dec is not None and ca <= dec else "after_decision")
    pm = sh.get("_prior_max_avail")
    if sh.get("_state") == "unknown_availability":
        out["strategy_history"] = "unknown"  # an earlier outcome's availability not recorded: left empty when strict
    elif pm is None or (dec is not None and pm <= dec):
        out["strategy_history"] = "verified" if sh.get("_state", "verified") == "verified" else "assumed"
    else:
        out["strategy_history"] = "after_decision"
    out["trade_plan"] = "at_fill"
    out["contract_fill"] = "at_fill"
    return out


# where each feature column comes from (the Parquet's metadata and /v1/tradeintel/dataset)
FEATURE_GROUPS: Dict[str, str] = {**{f"x_{k}": v["category"] for k, v in F.FEATURE_DEFS.items()}, **{f"rv_{k}": "regime" for k in F.REGIME_RULES},
                                  **{f"r_{k}": "regime" for k in F.REGIME_RULES}, **{k: "contract" for k in CONTRACT_FEATURES},
                                  **{k: "strategy_history" for k in STRATEGY_FEATURES}, **{k: "market_v1" for k in LEGACY}}
FEATURE_GROUPS.update({"days_to_expiry": "time", "net_delta": "trade_plan", "rr_planned": "trade_plan", **{k: "contract_fill" for k in FILL_FEATURES}})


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
        "f_fill_delay_s": {"category": "contract_fill", "unit": "s", "def": "seconds from the decision to the last leg's paper fill (observed)", "source": "the trial's clock; at the fill, never in a decision-time dataset"},
        "f_quote_age_s": {"category": "contract_fill", "unit": "s", "def": "how old the oldest exchange quote the legs filled on was at the fill", "source": "the quotes' exchange times; at the fill"},
        "f_entry_slippage_rs": {"category": "contract_fill", "unit": "Rs", "def": "the entry's slippage against the legs' mid", "source": "the fill; at the fill"},
    })
    for k in LEGACY:
        out.setdefault(k, {"category": FEATURE_GROUPS.get(k, "market_v1"), "def": "the decision snapshot's field (version 1 of the dataset)", "source": "the decision snapshot"})
    return out


def _abnormal(r: dict) -> bool:
    """An outcome not of the strategy's own rules: a manual exit, a trade rebuilt from a book, one closed after an
    UNRESOLVED_EXIT, or an incomplete record. Never part of a strategy's history features."""
    return bool(r.get("manual") or r.get("rebuilt") or r.get("unresolved_exit") or r.get("incomplete"))


def _versions(x: dict) -> List[dict]:
    return sorted((v for v in (x.get("outcome_versions") or {}).values() if isinstance(v, dict)), key=lambda v: int(v.get("v") or 0))


def outcome_known(x: dict, at: float, strict: bool) -> Tuple[Optional[dict], str]:
    """The version of trade x's outcome that was known at `at` (Phase 3.2), and how: ("verified": its availability
    confirmed after its commit; "assumed": an unconfirmed time taken as it, never when strict; "unknown": a version
    written before `at` whose availability is not confirmed, or a record from before versions: with strict nothing is
    taken). A correction made after `at` never enters: the version before it is the one known then."""
    vs = _versions(x)
    if not vs:  # a record from before versions: its outcome_available_at (if any) was stamped before its commit
        if strict:
            return None, "unknown"
        av = x.get("outcome_available_at") or x.get("exit_at")
        return ({"net": x.get("net"), "exit_at": x.get("exit_at"), "available_at": av, **{k: x.get(k) for k in ("manual", "rebuilt", "unresolved_exit", "incomplete")}}
                if av is not None and av <= at else None), "assumed"
    known, how = None, "verified"
    for v in vs:
        av = v.get("available_at")
        if av is None or v.get("legacy"):
            wa = v.get("written_at")
            if strict:
                if wa is None or wa <= at or av is not None and av <= at:
                    return None, "unknown"  # it may have been in the database at `at`: when, not known
                continue
            av = av if av is not None else (wa if wa is not None else v.get("exit_at"))
            if av is not None and av <= at:
                known, how = {**v, "available_at": av}, "assumed"
            continue
        if av <= at:
            known, how = v, ("assumed" if how == "assumed" else "verified")
    return known, how


def label_available_at(r: dict, strict: bool) -> Optional[float]:
    """When the row's label (its current outcome: the last version) was confirmed in the database. None when strict and
    not confirmed (a record from before versions, a version whose confirmation was lost): the row is left out, never
    assumed (Phase 3.2: the exit time stood in for it). Not strict: the unconfirmed time, else the exit time."""
    vs = _versions(r)
    if not vs:
        return None if strict else (r.get("outcome_available_at") or r.get("exit_at"))
    last = vs[-1]
    if last.get("available_at") is not None and not last.get("legacy"):
        return last["available_at"]
    if strict:
        return None
    return last.get("available_at") or last.get("written_at") or r.get("exit_at")


def strategy_history(rows: List[dict], strict: bool = True) -> Dict[str, dict]:
    """trade_id -> the strategy's own results before that decision (Phase 3.1): only earlier trades of the same strategy
    version AND book whose outcome was available at or before this trade's decision (the exit time alone is not enough:
    a result rebuilt or written late was not known yet), and only normal outcomes (_abnormal: manual, rebuilt,
    unresolved, incomplete trades never enter). Phase 3.2: each earlier trade enters with the version of its outcome
    known at the decision (outcome_known; a correction made later never enters an earlier decision's history). An
    earlier exit whose availability is not confirmed: with strict (training) the history is "unknown" and its features
    are left empty; otherwise its time is assumed (said in _state)."""
    by: Dict[Tuple[str, str, str], List[dict]] = {}

    def key(r: dict) -> Tuple[str, str, str]:  # one strategy version's own trades in one book (another version's or book's never enter)
        return (r.get("sid") or "", str(r.get("version_id") or r.get("strategy_version") or ""), str(r.get("book_id") or ""))

    for r in rows:
        if not r.get("open") and (r.get("net") is not None and r.get("exit_at") is not None or _versions(r)):
            by.setdefault(key(r), []).append(r)  # a trade whose current outcome is abnormal may have had a normal version known earlier (and back)
    out: Dict[str, dict] = {}
    for r in rows:
        at = r.get("decision_at") if r.get("decision_at") is not None else r.get("entry_at")
        prior, unknown, assumed = [], 0, 0
        for x in by.get(key(r), []):
            if at is None or x.get("trade_id") == r.get("trade_id"):
                continue  # its own outcome
            if not _versions(x) and (x.get("exit_at") is None or x["exit_at"] >= at or _abnormal(x)):
                continue  # one that ended after this decision, or not of the strategy's rules
            v, how = outcome_known(x, at, strict)
            if how == "unknown":
                unknown += 1
                continue
            if v is None or v.get("net") is None or v.get("exit_at") is None or v["exit_at"] >= at or _abnormal(v):
                continue  # not known yet, ended after this decision, or that version is not of the strategy's rules
            if how == "assumed":
                assumed += 1
            prior.append((v["available_at"], {"net": v["net"], "exit_at": v["exit_at"]}))
        prior.sort(key=lambda p: p[0])
        state = "unknown_availability" if unknown else ("assumed_exit_time" if assumed else "verified")
        xs = [x for _, x in prior]
        last = xs[-20:]
        nets = [x["net"] for x in xs]
        eq = peak = 0.0
        for v in nets:
            eq += v
            peak = max(peak, eq)
        out[r["trade_id"]] = {
            "s_prev_trades": len(xs),
            "s_win_rate_20": round(100.0 * sum(1 for x in last if x["net"] > 0) / len(last), 1) if len(last) >= 5 else None,
            "s_expectancy_20": round(sum(x["net"] for x in last) / len(last), 2) if len(last) >= 5 else None,
            "s_drawdown_rs": round(eq - peak, 2) if xs else None,
            "s_days_since_last": round((at - xs[-1]["exit_at"]) / 86400.0, 2) if xs and at is not None else None,
            "_prior_max_avail": prior[-1][0] if prior else None, "_state": state, "_unknown": unknown,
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
            feature_groups: Optional[Sequence[str]] = None, regime: Optional[str] = None, pit_strict: bool = True, normal_only: bool = True,
            frozen: Optional[Dict[str, str]] = None, feature_time: str = "decision", folds: int = 0, kind: Optional[str] = None,
            source: str = "paper") -> dict:
    """One row per closed trade (version 4): features only from what was known at its decision (its decision snapshot,
    complete at or before the decision; the contracts' chains before it; the same strategy version's trades closed
    before it), each feature group checked on its own (feature_pit: a group read after the decision is left empty), its
    labels from its outcome (known at outcome_available_at). Split by day, oldest first (train, validation, test), with
    `embargo_days` sessions left out between the parts and any row whose outcome falls in a later part purged. No
    value is made up: a missing one stays missing.

    Defaults are for training (Phase 3): pit_strict (only rows whose market snapshot is verified complete before the
    decision: the unverified v1 ones are left out) and normal_only (no manual exits, no trades rebuilt from a book).
    kind: "manual" or "rebuilt" gives those trades only, apart (never mixed into the normal set); "all" gives
    every trade (research only). feature_time "decision" (default) leaves out the features known only at the fill
    (FILL_GROUPS); "fill" keeps them (a model used after the entry only). complete_only: without the trades whose market
    record has gaps; feature_groups: only these groups' features; regime: only rows whose entry regime is this.
    frozen: a kept dataset's split of each trade (trade_id -> split): those trades keep their part; a trade not in it is
    "new" when after the kept days, or "late" (recorded later for a kept day: never put into a kept part, listed).
    folds: chronological walk-forward folds (expanding train, the next block as test, the embargo between, purged)."""
    closed = [r for r in rows if not r.get("open") and r.get("net") is not None and not r.get("incomplete")]
    kind = kind or ("normal" if normal_only else "all")
    lab = {r["trade_id"]: label_available_at(r, pit_strict) for r in closed}
    label_unknown = [r["trade_id"] for r in closed if lab[r["trade_id"]] is None] if pit_strict else []
    no_snap = [r["trade_id"] for r in closed if r.get("m_snapshot_id") is None]
    pit = {r["trade_id"]: pit_state(r) for r in closed}
    leaks = [k for k, v in pit.items() if v == "after_decision" and k not in set(no_snap)]
    unverified = [k for k, v in pit.items() if v == "unverified_v1"]
    gaps = [r["trade_id"] for r in closed if r.get("market_complete") is False]
    manual = {r["trade_id"] for r in closed if r.get("manual")}
    rebuilt = {r["trade_id"] for r in closed if r.get("rebuilt")}
    unresolved = {r["trade_id"] for r in closed if r.get("unresolved_exit")}
    hist = strategy_history(closed, strict=pit_strict)
    by_kind = {"normal": lambda r: r["trade_id"] not in manual and r["trade_id"] not in rebuilt and r["trade_id"] not in unresolved,
               "manual": lambda r: r["trade_id"] in manual, "rebuilt": lambda r: r["trade_id"] in rebuilt,
               "unresolved": lambda r: r["trade_id"] in unresolved, "all": lambda r: True}  # an exit after UNRESOLVED_EXIT: its own category (Phase 3.2)
    if kind not in by_kind:
        raise ValueError(f"kind is one of {', '.join(by_kind)}")
    drop = set(leaks) | set(no_snap) | (set(gaps) if complete_only else set()) | (set(unverified) if pit_strict else set()) | set(label_unknown)
    other_kind = [r["trade_id"] for r in closed if not by_kind[kind](r)]
    drop |= set(other_kind)
    use = [r for r in closed if r["trade_id"] not in drop]
    if regime:
        use = [r for r in use if regime_ok(r, regime)]
    days = sorted({r["day"] for r in use})
    n = len(days)
    a = int(round(n * train))
    b = int(round(n * (train + valid)))
    parts = {"train": days[:a], "valid": days[a + embargo_days: b], "test": days[b + embargo_days:]}
    left_out = sorted(set(days) - set(parts["train"]) - set(parts["valid"]) - set(parts["test"]))
    day_part = {d: p for p, ds in parts.items() for d in ds}
    part_of: Dict[str, str] = {r["trade_id"]: day_part[r["day"]] for r in use if r["day"] in day_part}
    late: List[str] = []
    if frozen:  # the kept split, trade by trade: a kept trade keeps its part; a later trade is "new", one added to a kept day is "late"
        kept_days = [r["day"] for r in use if r["trade_id"] in frozen]
        last_kept = max(kept_days) if kept_days else None
        part_of = {}
        for r in use:
            if r["trade_id"] in frozen:
                part_of[r["trade_id"]] = frozen[r["trade_id"]]
            elif last_kept is None or r["day"] > last_kept:
                part_of[r["trade_id"]] = "new"
            else:
                late.append(r["trade_id"])
        parts = {p: sorted({r["day"] for r in use if part_of.get(r["trade_id"]) == p}) for p in ("train", "valid", "test", "new")}
        left_out = []
    order = ("train", "valid", "test", "new")
    first_day = {p: (parts.get(p) or [None])[0] for p in order}
    nxt = {p: next((first_day[q] for q in order[i + 1:] if first_day.get(q)), None) for i, p in enumerate(order)}
    groups_ok = [g for g in set(FEATURE_GROUPS.values())] if not feature_groups else list(feature_groups)
    feats = [k for k in FEATURES if FEATURE_GROUPS.get(k) in groups_ok and (feature_time == "fill" or FEATURE_GROUPS.get(k) not in FILL_GROUPS)]
    cats = [k for k in CATEGORIES if not feature_groups or k in ("sid", "weekday") or FEATURE_GROUPS.get(k, "market_v1") in feature_groups]
    out_rows, purged, nulled = [], [], 0
    for r in use:
        p = part_of.get(r["trade_id"])
        if p is None:
            continue
        outcome_at = lab[r["trade_id"]]  # its label (the outcome's last version) known from then: confirmed when strict (Phase 3.2)
        if nxt.get(p) and outcome_at is not None and day_of(outcome_at) >= nxt[p]:
            purged.append(r["trade_id"])  # its outcome reaches into the next part
            continue
        sh = hist.get(r["trade_id"]) or {}
        fp = feature_pit(r, sh)
        bad = {g for g, v in fp.items() if v == "after_decision" or (pit_strict and v == "unknown")}
        dec = r.get("decision_at") or r.get("entry_at")
        row = {"trade_id": r["trade_id"], "day": r["day"], "split": p, "source": source, "kind": kind, "entry_at": r.get("entry_at"), "decision_at": dec,
               "m_at": r.get("m_at"), "m_available_at": r.get("m_available_at"), "c_available_at": r.get("c_available_at"),
               "s_available_at": sh.get("_prior_max_avail"), "outcome_available_at": r.get("outcome_available_at"),
               "label_available_at": outcome_at, "outcome_version": (_versions(r)[-1].get("v") if _versions(r) else None), "exit_at": r.get("exit_at"),
               "fill_at": r.get("fill_at"), "quote_at": r.get("quote_at"), "exit_decision_at": r.get("exit_decision_at"),
               "exit_fill_at": r.get("exit_fill_at"), "decision_at_source": r.get("decision_at_source"), "pit": pit[r["trade_id"]], "pit_features": fp,
               "version_id": r.get("version_id"), "book_id": r.get("book_id"), "market_complete": r.get("market_complete"),
               "is_manual": bool(r.get("manual")), "is_rebuilt": bool(r.get("rebuilt"))}
        row.update({k: r.get(k) for k in cats})
        vals = {}
        for k in feats:
            g = FEATURE_GROUPS.get(k)
            grp = "market" if g not in NOT_MARKET_GROUPS else g
            v = sh.get(k) if k in STRATEGY_FEATURES else r.get(k)
            vals[k] = None if grp in bad else v  # a group read after the decision: left empty, never filled in
        row.update(vals)
        row["pit_nulled"] = sorted(bad) or None
        nulled += 1 if bad else 0
        row.update({f"y_{k}": r.get(k) for k in LABELS})
        row["y_win"] = None if r.get("result") is None else r["result"] == "WIN"
        ek = r.get("exit_kind")
        row["y_target_exit"] = None if ek is None else ek == "target"  # the trade ended at its target (not proven to be "before the stop" per leg)
        row["y_stop_exit"] = None if ek is None else ek == "stop"
        row["y_net_positive"] = None if r.get("net") is None else r["net"] > 0  # after charges (net is after charges)
        out_rows.append(row)
    fold_info = _walk_forward(out_rows, folds, embargo_days) if folds and not frozen else []
    h = hashlib.sha1(json.dumps([DATASET_VERSION, feats, cats, LABELS, train, valid, embargo_days, complete_only, regime, pit_strict, kind,
                                 feature_time, folds, source, bool(frozen), [x["trade_id"] for x in out_rows]]).encode()).hexdigest()[:12]
    content = rows_sha256(out_rows)
    enough = n >= NEED_DAYS and len(out_rows) >= NEED_TRADES
    return {"id": f"ds:{h}", "version": DATASET_VERSION, "rows": out_rows, "features": feats, "categories": cats, "content_sha256": content,
            "schema": {"features": {k: FEATURE_GROUPS.get(k) for k in feats}, "categories": cats, "feature_time": feature_time},
            "labels": [f"y_{k}" for k in LABELS] + ["y_win", "y_target_exit", "y_stop_exit", "y_net_positive"],
            "splits": {p: {"days": len(ds), "from": ds[0] if ds else None, "to": ds[-1] if ds else None, "rows": sum(1 for x in out_rows if x["split"] == p)}
                       for p, ds in parts.items()},
            "folds": fold_info, "embargo_days": embargo_days, "embargoed_days": left_out, "purged": purged, "late": late,
            "left_out": {"snapshot_after_decision": leaks, "no_snapshot": no_snap, **({"market_incomplete": gaps} if complete_only else {}),
                         **({"pit_unverified_v1": unverified, "label_availability_unknown": label_unknown} if pit_strict else {}),
                         f"not_{kind}": other_kind},
            "pit": {"verified": sum(1 for x in out_rows if x["pit"] == "verified"), "unverified_v1": sum(1 for x in out_rows if x["pit"] == "unverified_v1"),
                    "rows_with_a_group_left_empty": nulled, "strict": pit_strict,
                    "rule": "each feature group must have been available at or before the row's decision (decision_at): the market snapshot "
                            "(available_at), the contracts' chains (c_available_at), the same strategy version's earlier exits (s_available_at); "
                            "a group read later is left empty. A v1 snapshot (written before available_at existed) is unverified and left out "
                            f"with pit_strict (else it must have begun {LEGACY_PIT_MARGIN_S:.0f} s before). A label is known at label_available_at: the "
                            "confirmed availability of the outcome version it is from (a later correction is a new version); with pit_strict a row "
                            "whose label availability is not confirmed is left out, never given its exit time"},
            "market_incomplete": gaps, "independence": overlap([r for r in use if r["trade_id"] in part_of]),
            "sessions": n, "status": "ok" if enough else "INSUFFICIENT DATA",
            "why": None if enough else f"{n} sessions and {len(out_rows)} trades recorded; research needs at least {NEED_DAYS} sessions and {NEED_TRADES} trades",
            "gate_note": f"{NEED_DAYS} sessions and {NEED_TRADES} trades only open exploratory research; they do not make a model reliable "
                         "(16 strategies trade the same market: correlated trades are not independent observations)",
            "point_in_time": "features from the decision snapshot (complete before the decision), the contracts' chains before it and the same "
                             "strategy version's trades closed before it; never the trade's own outcome, a fill-time value (unless feature_time=fill) "
                             "or a retrospective label",
            "filters": {"complete_only": complete_only, "feature_groups": list(feature_groups or []), "regime": regime, "pit_strict": pit_strict,
                        "normal_only": kind == "normal", "kind": kind, "feature_time": feature_time, "folds": folds, "source": source,
                        "frozen": bool(frozen)},
            "for_training": pit_strict and kind == "normal" and feature_time == "decision",
            "created_at": time.time()}


def _walk_forward(rows: List[dict], k: int, embargo_days: int) -> List[dict]:
    """Chronological walk-forward folds over the rows' days: fold i trains on every day before its test block (an
    expanding window), leaves `embargo_days` out, tests on the next block; a train row whose outcome reaches the test
    block is purged from that fold. Each row gets folds: {i: "train" | "test" | None}."""
    days = sorted({r["day"] for r in rows})
    if k <= 0 or len(days) < k + 1:
        for r in rows:
            r["folds"] = {}
        return [{"why": f"{len(days)} days: too few for {k} folds"}] if k else []
    block = len(days) // (k + 1)
    out = []
    for r in rows:
        r["folds"] = {}
    for i in range(k):
        tr_days = days[: block * (i + 1)]
        te_days = days[block * (i + 1) + embargo_days: block * (i + 2)] if i < k - 1 else days[block * (i + 1) + embargo_days:]
        if not tr_days or not te_days:
            continue
        start = te_days[0]
        n_tr = n_te = purged = 0
        for r in rows:
            if r["day"] in te_days:
                r["folds"][str(i)] = "test"
                n_te += 1
            elif r["day"] in tr_days:
                oa = r.get("label_available_at") if "label_available_at" in r else (r.get("outcome_available_at") or r.get("exit_at"))  # the label's own availability (Phase 3.2)
                if oa is not None and day_of(oa) >= start:
                    r["folds"][str(i)] = None
                    purged += 1
                else:
                    r["folds"][str(i)] = "train"
                    n_tr += 1
        out.append({"fold": i, "train_from": tr_days[0], "train_to": tr_days[-1], "test_from": te_days[0], "test_to": te_days[-1],
                    "train_rows": n_tr, "test_rows": n_te, "purged": purged})
    return out


def rows_sha256(rows: List[dict]) -> str:
    """The SHA-256 of a dataset's rows (each row's JSON with sorted keys, in order): the same records give the same hash."""
    return hashlib.sha256("\n".join(json.dumps(x, sort_keys=True, default=str) for x in rows).encode()).hexdigest()


def dataset_meta(ds: dict, params: dict) -> dict:
    """What ml_dataset_versions keeps of a dataset: how to make it again (not its rows: they come from the records)."""
    return {"_id": ds["id"], "version": ds["version"], "created_at": ds["created_at"], "params": params, "features": ds["features"],
            "categories": ds["categories"], "labels": ds["labels"], "splits": ds["splits"], "rows": len(ds["rows"]), "sessions": ds["sessions"],
            "trade_ids": [r["trade_id"] for r in ds["rows"]], "split_of": {r["trade_id"]: r["split"] for r in ds["rows"]},
            "content_sha256": ds.get("content_sha256"), "left_out": ds["left_out"], "status": ds["status"]}


# --- frozen datasets: the exact rows, kept once (Phase 3 F) --------------------------------------------------------------

ROWS_CHUNK = 500  # rows a dataset_rows document (well under MongoDB's 16 MB)


FREEZE_VERSION = 2  # 2 (Phase 3.1): content-addressed id, BUILDING then VERIFIED after every chunk is read back and checked


def frozen_identity(ds: dict, params: dict) -> str:
    """A frozen dataset's id from its whole content: the schema, the exact rows (features, labels, each row's part: their
    SHA-256), the label and feature lists and the parameters that made it. The same content gives the same id; any change
    (a corrected trade, another setting) gives another id, so a frozen dataset is never changed: a correction is a new
    dataset beside it."""
    body = json.dumps({"dataset_version": ds.get("version"), "freeze_version": FREEZE_VERSION, "schema": ds.get("schema"), "features": ds.get("features"),
                       "categories": ds.get("categories"), "labels": ds.get("labels"), "params": params, "rows_sha256": ds.get("content_sha256"),
                       "rows": len(ds.get("rows") or [])}, sort_keys=True, default=str)
    return "fz:" + hashlib.sha256(body.encode()).hexdigest()[:32]


async def _check_chunks(store, fid: str, want: Optional[List[List[dict]]], content_sha: Optional[str], n_rows: Optional[int],
                        n_chunks: Optional[int]) -> Tuple[List[dict], List[str]]:
    """Reads a frozen dataset's chunks back and checks each one's own SHA-256, against the rows meant to be there (want),
    the count and the whole rows' SHA-256. Returns (rows, problems)."""
    chunks = sorted(await store.find("dataset_rows", {"dataset_id": fid}, limit=100000), key=lambda c: c.get("i", 0))
    problems: List[str] = []
    rows: List[dict] = []
    for c in chunks:
        got = c.get("rows") or []
        if rows_sha256(got) != c.get("sha256"):
            problems.append(f"chunk {c.get('i')} differs from its own SHA-256")
        if want is not None and (c.get("i", -1) >= len(want) or rows_sha256(want[c["i"]]) != c.get("sha256")):
            problems.append(f"chunk {c.get('i')} is not the dataset's rows (written by an earlier, different freeze or changed)")
        rows += got
    if n_chunks is not None and len(chunks) != n_chunks:
        problems.append(f"{len(chunks)} chunks found, {n_chunks} expected")
    if n_rows is not None and len(rows) != n_rows:
        problems.append(f"{len(rows)} rows found, {n_rows} expected")
    if content_sha is not None and rows_sha256(rows) != content_sha:
        problems.append("the rows' SHA-256 differs from the dataset's")
    return rows, problems


async def freeze(store, ds: dict, params: dict) -> dict:
    """Keeps a dataset as it is (Phase 3.1): its id is its content (frozen_identity). Its description is written first as
    BUILDING; its exact rows (dataset_rows, chunks under the id, each with its SHA-256) are written once (add_new: never
    replaced); every chunk is read back and checked against the rows, the count and the whole SHA-256; only then does
    the description become VERIFIED (compare-and-swap). ok False with the problems when anything differs: a freeze that
    does not verify is never reported as frozen. A freeze interrupted half-way is BUILDING and is carried on by the
    same freeze (the same content, the same id); a retry of changed data is another id."""
    from .store import rev_of

    fid = frozen_identity(ds, params)
    rows = ds["rows"]
    parts = [rows[i:i + ROWS_CHUNK] for i in range(0, len(rows), ROWS_CHUNK)]
    have = await store.get("ml_dataset_versions", fid)
    if have and have.get("state") == "VERIFIED":
        _rows, problems = await _check_chunks(store, fid, parts, have.get("content_sha256"), have.get("rows"), have.get("chunks"))
        return {"id": fid, "new": False, "ok": not problems, "state": "VERIFIED" if not problems else "CORRUPT", "problems": problems,
                "content_sha256": have.get("content_sha256"), "rows": have.get("rows"), "chunks": have.get("chunks")}
    if have is None:
        meta = dataset_meta(ds, params)
        meta.update({"_id": fid, "state": "BUILDING", "building_since": time.time(), "spec_id": ds["id"], "freeze_version": FREEZE_VERSION,
                     "rows_stored": False, "chunks": len(parts), "rows_dataset_id": fid, "schema": ds.get("schema"), "folds": ds.get("folds"),
                     "late": ds.get("late"), "row_ids": {p: [r["trade_id"] for r in rows if r["split"] == p] for p in sorted({r["split"] for r in rows})},
                     "filters": ds.get("filters"), "for_training": ds.get("for_training"), "_rev": 1})
        await store.add_new("ml_dataset_versions", meta)  # another freeze of the same content may have made it first: the same description
        have = await store.get("ml_dataset_versions", fid)
    for i, part in enumerate(parts):
        await store.add_new("dataset_rows", {"_id": f"{fid}:{i:05d}", "dataset_id": fid, "i": i, "part": None, "n": len(part), "sha256": rows_sha256(part),
                                             "rows": part})
    _rows, problems = await _check_chunks(store, fid, parts, ds.get("content_sha256"), len(rows), len(parts))
    for _ in range(4):
        cur = await store.get("ml_dataset_versions", fid)
        if cur is None:
            problems.append("its description disappeared while it was written")
            break
        if cur.get("state") == "VERIFIED":
            break  # another freeze of the same content verified it first
        upd = dict(cur)
        if problems:
            upd.update({"last_problems": problems, "last_try_at": time.time(), "_rev": int(cur.get("_rev") or 0) + 1})
        else:
            upd.update({"state": "VERIFIED", "rows_stored": True, "verified_at": time.time(), "frozen_at": time.time(), "last_problems": None,
                        "_rev": int(cur.get("_rev") or 0) + 1})
        if await store.cas_put("ml_dataset_versions", upd, rev_of(cur)):
            break
    final = await store.get("ml_dataset_versions", fid) or {}
    ok = not problems and final.get("state") == "VERIFIED"
    return {"id": fid, "new": not (have or {}).get("rows_stored"), "ok": ok, "state": final.get("state") or "BUILDING", "problems": problems,
            "content_sha256": ds.get("content_sha256"), "rows": len(rows), "chunks": len(parts), "spec_id": ds["id"]}


async def load_frozen(store, ds_id: str) -> dict:
    """A frozen dataset's description and exact rows, with the integrity check (every chunk's and the whole SHA-256,
    the row count): ok False and the problems when anything differs, or when it was never VERIFIED (a freeze
    interrupted half-way stays BUILDING and is never served as frozen)."""
    meta = await store.get("ml_dataset_versions", ds_id)
    if not meta or not (meta.get("rows_stored") or meta.get("state")):
        return {"meta": meta, "rows": [], "ok": False, "problems": ["no frozen rows for this id (POST /dataset/freeze keeps them)"]}
    rows, problems = await _check_chunks(store, meta.get("rows_dataset_id") or ds_id, None, meta.get("content_sha256"), meta.get("rows"), meta.get("chunks"))
    if meta.get("state") not in (None, "VERIFIED"):
        problems.insert(0, f"the dataset is {meta.get('state')}: its freeze never verified ({'; '.join(meta.get('last_problems') or []) or 'interrupted'})")
    return {"meta": meta, "rows": rows, "ok": not problems, "problems": problems}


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
