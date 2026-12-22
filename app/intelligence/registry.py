"""
The intelligence engines in one place: their descriptions, the four ways a strategy can use each (context,
confirmation, mandatory, research only), the conditions MANDATORY means, and the numbers each gives for research and
the trade-outcome model.

Technical indicators (EMA, RSI, VWAP...) stay in the indicator registry (app/trading/indicators.py): a strategy names
the ones its rules need; these engines run for every strategy in the background.
"""

from __future__ import annotations

import logging
import time
from contextvars import ContextVar
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..trading.indicators import REGISTRY, Frame
from . import (candlestick, chart_patterns, fair_value_gap, liquidity, market_regime, market_structure, options_intelligence, order_flow,
               price_action, smart_money, supply_demand, support_resistance, volume_profile)
from .base import CONFIRMATION, CONTEXT, MANDATORY, MODE_TEXT, MODES, RESEARCH_ONLY, Module

MODULES: Dict[str, Module] = {m.id: m for m in (
    market_structure.MODULE, smart_money.MODULE, fair_value_gap.MODULE, liquidity.MODULE, volume_profile.MODULE, price_action.MODULE,
    candlestick.MODULE, chart_patterns.MODULE, support_resistance.MODULE, supply_demand.MODULE, order_flow.MODULE, market_regime.MODULE,
    options_intelligence.MODULE,
)}
PER_BAR = [k for k, m in MODULES.items() if m.per_bar]
# The detectors this layer added to the indicator registry (each has its own no-look-ahead test).
DETECTORS = ("swing_state", "smc", "smc_blocks", "fvg_zones", "liquidity", "vp", "price_action", "candle_bias", "chart_bias", "sr_zones",
             "regime_state", "flow_approx") + candlestick.NEW_PATTERNS
assert all(d in REGISTRY for d in DETECTORS)


logger = logging.getLogger("intelligence")

# A starting point to research with (the review of 22 Dec), not a validated trading configuration: nothing is mandatory
# until feature contribution and ablation studies show an engine helps. Offered in the builder; never applied by itself.
RESEARCH_PRESET = {
    "market_structure": CONTEXT, "market_regime": CONTEXT, "price_action": CONFIRMATION, "candlestick_patterns": CONFIRMATION,
    "chart_patterns": RESEARCH_ONLY, "smart_money_concepts": RESEARCH_ONLY, "fair_value_gap": RESEARCH_ONLY, "liquidity": CONFIRMATION,
    "support_resistance": CONFIRMATION, "supply_demand": RESEARCH_ONLY, "volume_profile": RESEARCH_ONLY, "order_flow": RESEARCH_ONLY,
    "options_intelligence": CONTEXT,
}


class IntelError(ValueError):
    pass


# Set only while the research builds a throwaway copy with an engine MANDATORY (research.with_mandatory, never saved):
# an engine that may not be mandatory in a strategy can still be measured that way.
_STUDY: ContextVar[bool] = ContextVar("intel_study", default=False)


def check_modes(modes: Dict[str, str]) -> Dict[str, str]:
    """A strategy's modes, checked: known engines, known modes, MANDATORY only where it can be. Research only is the
    default, so it is not stored."""
    out: Dict[str, str] = {}
    for k, v in (modes or {}).items():
        m = MODULES.get(k)
        if m is None:
            raise IntelError(f"unknown market intelligence engine {k!r} (known: {', '.join(MODULES)})")
        v = str(v).lower()
        if v not in MODES:
            raise IntelError(f"{m.label}: the mode is one of {', '.join(MODES)}")
        if v == MANDATORY and not (m.can_be_mandatory or (m.rule is not None and _STUDY.get())):
            raise IntelError(f"{m.label} cannot be mandatory: {m.not_mandatory}")
        if v != RESEARCH_ONLY:
            out[k] = v
    return out


def rule(module: str, side: str, tf: Optional[str] = None) -> dict:
    """The condition MANDATORY means for this engine and side, read on chart `tf` (None: the strategy's own)."""
    r = MODULES[module].rule(side)
    return _on(r, tf) if tf else r


def _on(c: dict, tf: str) -> dict:
    if "all" in c or "any" in c:
        g = "all" if "all" in c else "any"
        return {g: [_on(x, tf) for x in c[g]]}
    if "not" in c:
        return {"not": _on(c["not"], tf)}
    out = dict(c)
    for k in ("left", "right", "low", "high"):
        o = out.get(k)
        if isinstance(o, dict) and "ind" in o:
            out[k] = {**o, "tf": tf}
        elif o == "close" and k == "left":
            out[k] = {"ind": "price", "params": {}, "out": "close", "tf": tf}
    return out


# Engine status at a bar: what a None value means.
AVAILABLE, WARMING_UP, NO_DATA, ERROR = "AVAILABLE", "WARMING_UP", "UNAVAILABLE", "ERROR"
_logged: Dict[tuple, float] = {}


def _log(mid: str, f: Frame, exc: Exception) -> None:
    """A calculation error, logged once per engine, symbol and error kind per 10 minutes (structured: engine=, symbol=)."""
    k = (mid, f.symbol, type(exc).__name__)
    now = time.time()
    if now - _logged.get(k, 0) > 600:
        _logged[k] = now
        logger.warning("intelligence engine failed: engine=%s symbol=%s timeframe=%sm bars=%d error=%s: %s", mid, f.symbol, f.interval, f.n,
                       type(exc).__name__, exc)


def status(mid: str, f: Frame, i: int) -> tuple:
    """(status, why) of one engine at bar i, before reading it."""
    m = MODULES[mid]
    if not m.per_bar:
        return NO_DATA, "read from the live option chain, not from bars"
    why = m.warm(f, i)
    if why:
        return (NO_DATA if why.startswith("no ") else WARMING_UP), why
    return AVAILABLE, None


def features(f: Frame, i: int, modules: Optional[List[str]] = None, with_status: bool = False):
    """Every engine's numbers at bar i, prefixed mi_, at full precision. modules=None: every engine; [] none. A value
    of None means unknown: the engine is warming up, has no data, or failed (with_status=True also returns which,
    per engine); it never stands for neutral."""
    out: Dict[str, Optional[float]] = {}
    st: Dict[str, dict] = {}
    for k in (PER_BAR if modules is None else modules):
        m = MODULES[k]
        if not m.per_bar:
            continue
        state, why = status(k, f, i)
        vals: Dict[str, Optional[float]] = {}
        try:
            vals = m.features(f, i)
        except Exception as exc:  # noqa: BLE001 - one engine's failure is logged and reported, never raised into trading
            _log(k, f, exc)
            state, why = ERROR, f"{type(exc).__name__}: {exc}"[:200]
            vals = {}  # its features are absent: unknown, as None is
        for name, v in vals.items():
            out[f"mi_{name}"] = None if state != AVAILABLE or v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v)
        st[k] = {"status": state, "why": why}
    return (out, st) if with_status else out


def agree(f: Frame, side: str, modules: Optional[List[str]] = None) -> Dict[str, np.ndarray]:
    """For each engine that can be mandatory, at every bar: whether its condition for `side` holds (what MANDATORY
    would have done), from the strategy rule evaluator itself."""
    from ..trading.strategy import evaluate, norm_cond  # here: the strategy module imports this package

    out: Dict[str, np.ndarray] = {}
    for k in (PER_BAR if modules is None else modules):
        m = MODULES[k]
        if m.rule is None:
            continue
        try:
            out[k] = evaluate(norm_cond(m.rule(side), k), f)
        except Exception as exc:  # noqa: BLE001 - failed closed: an engine that cannot be read never agrees
            _log(k, f, exc)
            out[k] = np.zeros(f.n, bool)
    return out


def _fmt(x) -> str:
    return "—" if x is None else (f"{x:,.2f}" if isinstance(x, float) else str(x))


def context_line(mid: str, f: Frame, i: int) -> Optional[str]:
    """One line of what an engine sees at bar i, for a decision's notes (a CONTEXT engine). None when unknown."""
    m = MODULES[mid]
    if not m.per_bar or status(mid, f, i)[0] != AVAILABLE:
        return None
    try:
        r = m.read(f, i)
    except Exception as exc:  # noqa: BLE001
        _log(mid, f, exc)
        return None
    lab = m.label.lower()
    if mid == "market_structure":
        lb = r.get("last_break") or {}
        return f"{lab}: {_fmt(r.get('structure'))}" + (f", last {lb['type']} {lb['direction'].lower()} {lb['bars_ago']} bar(s) ago" if lb else "")
    if mid == "market_regime":
        return f"{lab}: {_fmt(r.get('regime'))}, volatility {_fmt(r.get('volatility'))}"
    if mid == "smart_money_concepts":
        return f"smart money: price in {_fmt(r.get('price_zone'))}" + (f", BOS {r['bos'].lower()}" if r.get("bos") else "") + (f", CHoCH {r['choch'].lower()}" if r.get("choch") else "")
    if mid == "fair_value_gap":
        return f"fair value gaps: {r.get('active_bullish')} bullish / {r.get('active_bearish')} bearish open" + (f", nearest bullish {r['nearest_bullish_zone']}" if r.get("nearest_bullish_zone") else "")
    if mid == "liquidity":
        return f"liquidity: buy-side {_fmt(r.get('buy_side_level'))}, sell-side {_fmt(r.get('sell_side_level'))}" + (f", recent {r['recent_sweep'].lower().replace('_', '-')} sweep" if r.get("recent_sweep") else "")
    if mid == "volume_profile":
        pv = r.get("previous_session") or {}
        return f"volume profile (approximate): {_fmt(r.get('position'))}, previous POC {_fmt(pv.get('poc'))}"
    if mid == "price_action":
        ev = r.get("last_event") or {}
        return f"price action: {ev.get('event', 'no event').lower()}" + (f" {ev.get('bars_ago')} bar(s) ago" if ev else "")
    if mid == "candlestick_patterns":
        return f"candles: {_fmt(r.get('pattern'))}, last 2 bars {_fmt(r.get('bias'))}"
    if mid == "chart_patterns":
        return f"chart pattern: {_fmt(r.get('pattern'))} {_fmt(r.get('status'))}"
    if mid == "support_resistance":
        sp, rs = r.get("support") or {}, r.get("resistance") or {}
        return f"support {_fmt(sp.get('high'))} ({_fmt(sp.get('room_atr'))} ATR), resistance {_fmt(rs.get('low'))} ({_fmt(rs.get('room_atr'))} ATR)"
    if mid == "supply_demand":
        d_, s_ = r.get("demand") or {}, r.get("supply") or {}
        return f"demand {_fmt(d_.get('low'))}–{_fmt(d_.get('high'))}, supply {_fmt(s_.get('low'))}–{_fmt(s_.get('high'))}"
    if mid == "order_flow":
        return f"order flow (approximate): cumulative delta slope {_fmt(r.get('cvd_slope'))}" + (", absorption" if r.get("absorption_approx") else "")
    return None


def evaluate_signal(sd, f: Frame, side: str) -> dict:
    """The engines at a strategy's signal (its last bar): every engine's numbers and status (recorded with the decision
    for research; they decide nothing), the mandatory engines' verdicts, the context engines' lines, and the
    confirmation engines' numbers (the only ones the trade-outcome model gets, and it counts only once validated)."""
    from .snapshot import ENGINE_VERSION, owner

    i = f.n - 1
    g, idx = sd._intel_frame(f)  # the chart the engines are read on (intelligence_tf), at its last finished bar
    j = int(idx[i]) if len(idx) else -1
    if j >= 0:
        feats, st = features(g, j, with_status=True)
    else:
        feats, st = {}, {k: {"status": WARMING_UP, "why": "no finished bar yet"} for k in PER_BAR}
    modes = dict(sd.intelligence or {})
    failed = sd.mandatory_failed(f, side, i) if sd.mandatory else []
    ctx = [x for x in (context_line(k, g, j) for k, v in modes.items() if v == CONTEXT) if x] if j >= 0 else []
    conf_mods = {k for k, v in modes.items() if v == CONFIRMATION}
    conf = {k: v for k, v in feats.items() if owner(k) in conf_mods}
    record = {"engine_version": ENGINE_VERSION, "timeframe": sd.timeframe, "modes": modes, "intelligence_tf": sd.intelligence_tf,
              "status": {k: v["status"] for k, v in st.items()}, "mandatory_failed": failed, "context": ctx,
              "confirmation_features": sorted(conf), "features": feats}
    return {"record": record, "features": feats, "failed": failed, "context": ctx, "confirmation": conf}


def catalog() -> dict:
    return {
        "modules": [m.describe() for m in MODULES.values()],
        "modes": [{"id": k, "label": k.replace("_", " ").capitalize(), "text": MODE_TEXT[k]} for k in MODES],
        "default_mode": RESEARCH_ONLY, "research_preset": RESEARCH_PRESET,
        "detectors": [REGISTRY[d].describe() for d in DETECTORS],
        "unavailable": order_flow.UNAVAILABLE_FEATURES,
        "indicators": len(REGISTRY) - len(DETECTORS),
        "principle": "Market intelligence says what the market is doing; the strategy says when a trade is valid; the outcome model "
                     "estimates the result; the risk engine says whether it is allowed. The engines run for every strategy; "
                     "a strategy chooses how each one is used.",
    }


def modes_text(modes: Dict[str, str], tf: Optional[str] = None) -> Optional[str]:
    used = [(MODULES[k].label, v) for k, v in (modes or {}).items() if k in MODULES and v != RESEARCH_ONLY]
    if not used:
        return None
    parts = []
    for mode in (MANDATORY, CONFIRMATION, CONTEXT):
        names = [lab for lab, v in used if v == mode]
        if names:
            parts.append(f"{mode}: {', '.join(names)}")
    return "; ".join(parts) + (f" (read on the {tf} chart)" if tf else "")


def mandatory_text(modes: Dict[str, str]) -> List[Tuple[str, str, str]]:
    """(engine, long condition, short condition) for each mandatory engine."""
    return [(MODULES[k].label, MODULES[k].rule_text.get("long", ""), MODULES[k].rule_text.get("short", ""))
            for k, v in (modes or {}).items() if v == MANDATORY and k in MODULES]


__all__ = ["MODULES", "PER_BAR", "DETECTORS", "IntelError", "check_modes", "rule", "features", "agree", "catalog", "CONTEXT", "CONFIRMATION",
           "MANDATORY", "RESEARCH_ONLY", "MODES"]
