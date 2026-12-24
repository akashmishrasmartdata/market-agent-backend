"""
How the trial's trades, legs, signals, rejected signals, days and post-trade analyses are kept (the documents of
store.COLLECTIONS). The trading record itself is never changed by the analysis: trade_learning_records are separate
documents, and their factors are observations from the recorded data, never proven causes.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import date
from typing import Any, Dict, List, Optional, Sequence

from .snapshot import _num, day_of, ist

VERSION = 1
BREAKEVEN_RS = 25.0  # |net| at or under this (or 0.02% of the capital used, the larger) is a breakeven, not a win or a loss
NEUTRAL_DELTA = 0.15  # |net delta| per lot under this: a neutral structure


def result_of(net: Optional[float], capital: Optional[float]) -> Optional[str]:
    if net is None:
        return None
    band = max(BREAKEVEN_RS, 0.0002 * (capital or 0.0))
    return "BREAKEVEN" if abs(net) <= band else "WIN" if net > 0 else "LOSS"


def exit_kind(reason: Optional[str], manual: bool = False) -> Optional[str]:
    """The exit reason in one word: manual, target, stop, time, expiry, incomplete or other."""
    if manual:
        return "manual"
    r = (reason or "").lower()
    for k in ("target", "stop", "time", "expir", "incomplete", "not completed", "reversal"):
        if k in r:
            return {"expir": "expiry", "not completed": "incomplete"}.get(k, k)
    return "other" if r else None


def rules_hash(desc: dict) -> str:
    keep = {k: desc.get(k) for k in ("id", "name", "kind", "category", "verified", "rules", "published", "pending", "max_trades", "exit_time", "version")}
    return hashlib.sha1(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:10]


def version_doc(s, engine_version: str, now: float) -> dict:
    """A strategy's rules as they are now: immutable once written (strategy_versions; a change of rules is a new id)."""
    d = s.describe()
    h = rules_hash(d)
    return {"_id": f"{s.sid}:v{s.version}:{h}", "sid": s.sid, "version": s.version, "rules_hash": h, "engine": engine_version, "first_seen": now,
            "name": d.get("name"), "kind": d.get("kind"), "category": d.get("category"), "verified": d.get("verified"),
            "source_status": d.get("source_status"), "source": d.get("source"), "source_url": d.get("source_url"), "rules": d.get("rules"),
            "pending": d.get("pending"), "published": d.get("published"), "max_trades": d.get("max_trades"), "exit_time": d.get("exit_time")}


def version_id(s) -> str:
    return f"{s.sid}:v{s.version}:{rules_hash(s.describe())}"


def net_delta(legs: Sequence[dict]) -> Optional[float]:
    """The structure's delta per unit of quantity at entry (Upstox's leg deltas): + bullish, - bearish."""
    ds = []
    for l in legs:
        d = _num(l.get("delta"))
        if d is None:
            return None
        ds.append((1 if l.get("side") == "buy" else -1) * d)
    return round(sum(ds), 3)


def direction_of(legs: Sequence[dict]) -> Optional[str]:
    d = net_delta(legs)
    if d is None:
        sides = {(l.get("side"), str(l.get("type") or "").upper()) for l in legs}
        if sides == {("buy", "CE")}:
            return "bullish"
        if sides == {("buy", "PE")}:
            return "bearish"
        return None
    return "neutral" if abs(d) < NEUTRAL_DELTA else "bullish" if d > 0 else "bearish"


def moneyness(typ: str, strike: Optional[float], under: Optional[float], step: float = 50.0) -> Optional[str]:
    if strike is None or not under:
        return None
    if abs(strike - under) <= step / 2:
        return "ATM"
    itm = strike < under if str(typ).upper() == "CE" else strike > under
    return "ITM" if itm else "OTM"


def leg_docs(trade_id: str, sid: str, t: dict, exit_mids: Optional[Dict[str, float]] = None) -> List[dict]:
    out = []
    under = _num(t.get("under_entry"))
    for i, l in enumerate(t.get("legs") or []):
        qty = _num(l.get("qty")) or 0.0
        sign = 1 if l.get("side") == "buy" else -1
        entry, ex = _num(l.get("entry")), _num(l.get("exit"))
        emid = _num(l.get("entry_mid"))
        xmid = (exit_mids or {}).get(l.get("key") or "")
        out.append({
            "_id": f"{trade_id}:{i}", "trade_id": trade_id, "leg": i, "sid": sid, "day": t.get("day"), "symbol": l.get("symbol"), "key": l.get("key"),
            "instrument": "NIFTY", "option_type": str(l.get("type") or "").upper() or None, "direction": "BUY" if sign > 0 else "SELL", "strike": l.get("strike"),
            "expiry": t.get("expiry"), "lot_size": t.get("lot_size"), "quantity": qty, "moneyness": moneyness(l.get("type"), _num(l.get("strike")), under),
            "delta_at_entry": l.get("delta"), "iv_at_entry": l.get("iv"),
            "entry_premium": entry, "entry_mid": emid, "entry_bid": l.get("entry_bid"), "entry_ask": l.get("entry_ask"), "entry_at": l.get("entry_at"),
            "entry_slippage_rs": None if entry is None or emid is None else round(abs(entry - emid) * qty, 2),
            "exit_premium": ex, "exit_mid": xmid, "exit_at": l.get("exit_at"), "exit_reason": l.get("exit_reason"),
            "exit_slippage_rs": None if ex is None or xmid is None else round(abs(ex - xmid) * qty, 2),
            "initial_stop": l.get("initial_stop", l.get("stop")), "final_stop": l.get("stop"), "charges": l.get("charges"), "brokerage": l.get("brokerage"),
            "gross": None if entry is None or ex is None else round(sign * (ex - entry) * qty, 2),
        })
    return out


def trade_doc(s, sid: str, t: dict, open_: bool, book_id: Optional[str], engine_version: str, refs: dict, marks: Optional[dict] = None,
              exit_mids: Optional[Dict[str, float]] = None) -> dict:
    """One trade (or the open position) as strategy_trade_history keeps it."""
    day = t.get("day")
    try:
        dte = (date.fromisoformat(t["expiry"]) - date.fromisoformat(day)).days if t.get("expiry") and day else None
    except ValueError:
        dte = None
    legs = t.get("legs") or []
    opened, closed = t.get("opened_at"), (None if open_ else t.get("closed_at"))
    net, margin = (None if open_ else t.get("net")), t.get("margin")
    manual = bool(t.get("manual") or t.get("manual_exit"))
    entry_slip = sum(abs((_num(l.get("entry")) or 0) - (_num(l.get("entry_mid")) or _num(l.get("entry")) or 0)) * (_num(l.get("qty")) or 0) for l in legs)
    exit_slip = None
    if not open_ and exit_mids:
        xs = [abs((_num(l.get("exit")) or 0) - exit_mids[l["key"]]) * (_num(l.get("qty")) or 0) for l in legs if l.get("key") in exit_mids and l.get("exit") is not None]
        exit_slip = round(sum(xs), 2) if xs else None
    stop_rs, target_rs = _num(t.get("stop_rs")), _num(t.get("target_rs"))
    m = marks or {}
    d = {
        "_id": t["id"], "v": VERSION, "trade_id": t["id"], "strategy_id": sid, "sid": sid, "strategy_name": getattr(s, "name", sid),
        "short": getattr(s, "short", None), "strategy_version": getattr(s, "version", None), "version_id": version_id(s) if s is not None else None,
        "configuration_id": sid, "book_id": book_id, "engine_version": engine_version, "kind": getattr(s, "kind", None),
        "category": getattr(s, "category", None), "verified": getattr(s, "verified", None),
        "source_status": s.source_status() if s is not None and hasattr(s, "source_status") else None,
        "open": open_, "day": day, "weekday": ist(opened).strftime("%A") if opened else None,
        "signal_at": t.get("signal_at", opened), "entry_at": opened, "entry_time": ist(opened).strftime("%H:%M:%S") if opened else None,
        "entry_minute": (ist(opened).hour * 60 + ist(opened).minute) if opened else None,
        "exit_at": closed, "exit_time": ist(closed).strftime("%H:%M:%S") if closed else None,
        "held_s": round(closed - opened, 1) if closed and opened else None, "held_min": None if open_ else t.get("held_min"),
        "instrument": "NIFTY", "expiry": t.get("expiry"), "days_to_expiry": dte, "expiry_day": dte == 0 if dte is not None else None,
        "lot_size": t.get("lot_size"), "lots": t.get("lots"), "quantity": (_num(legs[0].get("qty")) if legs else None),
        "structure": " + ".join(f"{(l.get('side') or '?').upper()} {str(l.get('type') or '').upper()} {l.get('strike')}".strip() for l in legs),
        "legs_n": len(legs), "option_types": sorted({str(l.get("type") or "").upper() for l in legs}), "directions": sorted({(l.get("side") or "").upper() for l in legs}),
        "legs": [{"symbol": l.get("symbol"), "type": l.get("type"), "side": l.get("side"), "strike": l.get("strike"), "qty": l.get("qty"),
                  "entry": l.get("entry"), "exit": l.get("exit"), "stop": l.get("stop"), "exit_reason": l.get("exit_reason")} for l in legs],
        "trade_direction": direction_of(legs), "net_delta": net_delta(legs),
        "entry_reason": t.get("why"), "plan": t.get("plan"), "meta": t.get("meta"),
        "under_entry": t.get("under_entry"), "initial_stop": {"under": t.get("under_stop"), "rs": t.get("stop_rs_initial", stop_rs),
                                                              "legs": [l.get("initial_stop", l.get("stop")) for l in legs]},
        "final_stop": {"under": t.get("under_stop"), "rs": stop_rs, "legs": [l.get("stop") for l in legs]},
        "target": {"under": t.get("under_target"), "rs": target_rs},
        "rr_planned": round(target_rs / stop_rs, 3) if target_rs and stop_rs else None,
        "rr_realized": round(net / stop_rs, 3) if net is not None and stop_rs else None,
        "credit": t.get("credit"), "max_loss": t.get("max_loss"), "max_gain": t.get("max_gain"),
        "capital_used": margin, "margin_basis": t.get("margin_basis"), "margin_how": t.get("margin_how"), "upstox_margin": t.get("upstox_margin"),
        "gross": None if open_ else t.get("gross"), "charges": None if open_ else t.get("charges"), "brokerage": None if open_ else t.get("brokerage"),
        "net": net, "return_pct": None if net is None or not margin else round(100.0 * net / margin, 3),
        "result": None if open_ else result_of(net, margin), "won": None if net is None else net > 0,
        "exit_reason": None if open_ else t.get("exit_reason"), "exit_kind": None if open_ else exit_kind(t.get("exit_reason"), manual),
        "manual": manual, "incomplete": t.get("incomplete"),
        "entry_slippage_rs": round(entry_slip, 2), "exit_slippage_rs": exit_slip,
        "mfe_rs": m.get("mfe"), "mae_rs": m.get("mae"), "mfe_at": m.get("mfe_at"), "mae_at": m.get("mae_at"), "marks": m.get("n"),
        "signal_id": refs.get("signal_id"), "signal_snapshot_id": refs.get("signal_snapshot_id"), "decision_snapshot_id": refs.get("decision_snapshot_id"),
        "entry_snapshot_id": refs.get("entry_snapshot_id"), "exit_decision_snapshot_id": refs.get("exit_decision_snapshot_id"),
        "exit_snapshot_id": refs.get("exit_snapshot_id"), "recorded_at": time.time(),
    }
    return d


# --- signals ---------------------------------------------------------------------------------------------------------------

FLAGS = {
    "insufficient_margin": r"insufficient capital|margin",
    "low_liquidity": r"order book's 5 levels hold less|book holds less|no bid|no offer",
    "high_spread": r"spread",
    "missing_data": r"no quote|could not be read|stale|seconds? old|s old|unknown|no expiry|not listed|no contract",
    "risk_limit": r"would not take in a credit|risk|limit",
    "incomplete": r"not completed",
    "strategy_disabled": r"switched off|disabled",
}


def flags_of(why: Optional[str]) -> Dict[str, bool]:
    w = (why or "").lower()
    return {k: bool(re.search(p, w)) for k, p in FLAGS.items()}


def signal_doc(sig_id: str, s, sid: str, sig: dict, now: float, snap_id: Optional[str], st_before: dict, fut_ltp: Optional[float]) -> dict:
    legs = sig.get("legs") or []
    return {"_id": sig_id, "v": VERSION, "signal_id": sig_id, "sid": sid, "strategy_name": getattr(s, "name", sid), "strategy_version": getattr(s, "version", None),
            "version_id": version_id(s), "day": day_of(now), "at": now, "time": ist(now).strftime("%H:%M:%S"), "weekday": ist(now).strftime("%A"),
            "why": sig.get("why"), "plan": sig.get("plan"), "dir": sig.get("dir"), "expiry_rule": sig.get("expiry", "nearest"),
            "legs_spec": json.loads(json.dumps(legs, default=str)) if legs else ("picked from the chain by the strategy's own rule" if sig.get("pick") else None),
            "meta": json.loads(json.dumps(sig.get("meta") or {}, default=str)),
            "conditions": {"passed": sig.get("why"), "failed": None, "note": "the strategy reports why it signalled; its failed conditions are not reported by its rules"},
            "trades_before": st_before.get("trades", 0), "fut_ltp": fut_ltp, "snapshot_id": snap_id,
            "outcome": "pending", "attempts": 0, "trade_id": None, "rejection": None}


def rejected_doc(sig: dict, why: str, final: bool, now: float) -> dict:
    return {"_id": sig["_id"], "v": VERSION, "signal_id": sig["_id"], "sid": sig["sid"], "strategy_name": sig.get("strategy_name"), "day": sig["day"],
            "at": sig["at"], "rejected_at": now, "time": sig.get("time"), "why_signalled": sig.get("why"), "reason": why, "final": final,
            "flags": flags_of(why), "snapshot_id": sig.get("snapshot_id"), "fut_ltp": sig.get("fut_ltp"), "attempts": sig.get("attempts"),
            "subsequent": None, "hypothetical": {"status": "not computed", "why": "a rejected signal's would-be P&L needs its legs' premium path; kept "
                                                                                  "apart from the paper P&L when computed"}}


def subsequent_move(rows: List[list], at: float, ref: Optional[float]) -> Optional[dict]:
    """NIFTY futures after a signal: the change at +5 / 15 / 30 / 60 minutes and to the close, and the largest rise and
    fall in the next 60 minutes (finished 1-minute bars after the signal)."""
    after = [r for r in rows if r[0] >= at and day_of(r[0]) == day_of(at)]
    if not after or not ref:
        return None
    out: Dict[str, Any] = {}
    for n in (5, 15, 30, 60):
        hit = [r for r in after if r[0] <= at + n * 60]
        out[f"chg_{n}m_pct"] = round(100 * (hit[-1][4] / ref - 1), 3) if hit and hit[-1][0] >= at + (n - 1) * 60 else None
    out["chg_close_pct"] = round(100 * (after[-1][4] / ref - 1), 3)
    h = [r for r in after if r[0] <= at + 3600]
    out["max_up_60m_pct"] = round(100 * (max(r[2] for r in h) / ref - 1), 3) if h else None
    out["max_down_60m_pct"] = round(100 * (min(r[3] for r in h) / ref - 1), 3) if h else None
    return out


# --- after a trade ---------------------------------------------------------------------------------------------------------


def _chain_leg(chain: Optional[dict], l: dict) -> Optional[dict]:
    if not chain or not chain.get("strikes"):
        return None
    try:
        i = chain["strikes"].index(float(l.get("strike")))
    except (ValueError, TypeError):
        return None
    side = "ce" if str(l.get("type") or "").upper() == "CE" else "pe"
    return {f: (chain.get(side) or {}).get(f, [None] * (i + 1))[i] for f in ("iv", "vega", "theta", "delta", "ltp")}


def learning_doc(t: dict, entry: Optional[dict], exit_: Optional[dict], chain_in: Optional[dict], chain_out: Optional[dict]) -> dict:
    """The post-trade analysis: what the record shows. Factors are observations from the recorded data, never proven
    causes; nothing here changes the trade or a strategy."""
    net, mfe, mae = t.get("net"), t.get("mfe_rs"), t.get("mae_rs")
    d = t.get("trade_direction")
    ek = t.get("exit_kind")
    rg_in = ((entry or {}).get("regime") or {}).get("direction")
    br_in = ((entry or {}).get("breadth") or {}).get("pct_up")
    se_in = ((entry or {}).get("sentiment") or {}).get("overall")

    def aligned(direction: Optional[str], market: Any, kind: str) -> Optional[bool]:
        if direction is None or market is None:
            return None
        if kind == "trend":
            return market == direction if direction != "neutral" else market == "neutral"
        x = (market - 0.5) * 2 if kind == "breadth" else market
        if direction == "neutral":
            return abs(x) < 0.3
        return x > 0 if direction == "bullish" else x < 0

    iv_rs = theta_rs = None
    held_days = (t.get("held_s") or 0) / 86400.0
    parts_iv, parts_th = [], []
    for l in t.get("legs") or []:
        a, b = _chain_leg(chain_in, l), _chain_leg(chain_out, l)
        sign = 1 if l.get("side") == "buy" else -1
        q = _num(l.get("qty")) or 0
        if a and b and _num(a.get("vega")) is not None and _num(a.get("iv")) is not None and _num(b.get("iv")) is not None:
            parts_iv.append(sign * a["vega"] * (b["iv"] - a["iv"]) * q)
        if a and _num(a.get("theta")) is not None:
            parts_th.append(sign * a["theta"] * held_days * q)
    if parts_iv and len(parts_iv) == len(t.get("legs") or []):
        iv_rs = round(sum(parts_iv), 2)
    if parts_th and len(parts_th) == len(t.get("legs") or []):
        theta_rs = round(sum(parts_th), 2)
    costs = (t.get("charges") or 0) + (t.get("entry_slippage_rs") or 0) + (t.get("exit_slippage_rs") or 0)
    gross = t.get("gross")
    obs_for, obs_against = [], []
    ta, ba, sa = aligned(d, rg_in, "trend"), aligned(d, br_in, "breadth"), aligned(d, se_in, "sentiment")

    def note(ok: Optional[bool], text: str) -> None:
        if ok is not None:
            (obs_for if ok else obs_against).append(text)

    if ta is not None:
        note(ta, f"the trade ({d}) was {'with' if ta else 'against'} the 5-minute trend at entry ({rg_in})")
    if ba is not None:
        note(ba, f"NIFTY 50 breadth at entry ({br_in:.0%} up) {'agreed' if ba else 'disagreed'} with a {d} trade")
    if sa is not None:
        note(sa, f"the overall sentiment at entry ({se_in:+.2f}) {'agreed' if sa else 'disagreed'} with a {d} trade")
    if iv_rs is not None and abs(iv_rs) >= 1:  # an estimate under a rupee says nothing either way
        (obs_for if iv_rs > 0 else obs_against).append(f"the change of IV is estimated at Rs {iv_rs:,.0f} on the position")
    if theta_rs is not None and abs(theta_rs) >= 1:
        (obs_for if theta_rs > 0 else obs_against).append(f"time decay is estimated at Rs {theta_rs:,.0f}")
    if gross is not None and gross > 0 and costs >= gross:
        obs_against.append(f"costs (Rs {costs:,.0f} charges and slippage) took the whole gross profit (Rs {gross:,.0f})")
    captured = round(net / mfe, 3) if net is not None and mfe and mfe > 0 else None
    if captured is not None and captured < 0.3 and mfe > 500:
        obs_against.append(f"it kept {captured:.0%} of its best open profit (Rs {mfe:,.0f})")
    ideas = []
    if captured is not None and captured < 0.3 and mfe and mfe > 500:
        ideas.append("study a trailing or partial exit on this strategy's trades (research only; the published rules are not changed)")
    if ta is False:
        ideas.append("study this strategy's results by the trend at entry (the By market view) before drawing any conclusion")
    return {
        "_id": t["trade_id"], "v": VERSION, "trade_id": t["trade_id"], "sid": t.get("sid"), "day": t.get("day"), "result": t.get("result"),
        "entry_quality": None, "exit_quality": None,
        "quality_note": "entry and exit quality scores are not defined yet (no validated definition): not computed",
        "trend_alignment": ta, "breadth_alignment": ba, "sentiment_alignment": sa, "trade_direction": d,
        "regime_at_entry": ((entry or {}).get("regime") or {}).get("labels"), "regime_at_exit": ((exit_ or {}).get("regime") or {}).get("labels"),
        "sl_hit": ek == "stop", "target_hit": ek == "target", "time_exit": ek == "time", "exit_kind": ek,
        "false_breakout": "unknown", "mfe_rs": mfe, "mae_rs": mae, "profit_captured": captured,
        "iv_impact_rs": iv_rs, "theta_impact_rs": theta_rs, "cost_impact_rs": round(costs, 2),
        "cost_pct_of_gross": round(100 * costs / gross, 1) if gross and gross > 0 else None,  # of a gross profit only
        "possible_success_factors": obs_for, "possible_failure_factors": obs_against, "improvement_opportunities": ideas,
        "note": "observations from the recorded data, not proven causes; the trade record is not changed by this analysis",
        "method": "rules (records.learning_doc): no LLM", "created_at": time.time(),
    }


# --- a day ----------------------------------------------------------------------------------------------------------------


def day_metrics(day: str, sid: str, s, trades: List[dict], signals: int, rejected: int, state: Optional[dict], close_snap_id: Optional[str]) -> dict:
    closed = [t for t in trades if not t.get("open") and t.get("net") is not None]
    nets = [t["net"] for t in closed]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x < 0]
    eq = peak = dd = 0.0
    for x in nets:
        eq += x
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    return {"_id": f"{day}:{sid}", "v": VERSION, "day": day, "sid": sid, "strategy_name": getattr(s, "name", sid), "version_id": version_id(s) if s else None,
            "trades": len(closed), "wins": len(wins), "losses": len(losses), "breakeven": sum(1 for t in closed if t.get("result") == "BREAKEVEN"),
            "win_rate": round(100 * len(wins) / len(closed), 1) if closed else None, "gross": round(sum(t.get("gross") or 0 for t in closed), 2),
            "charges": round(sum(t.get("charges") or 0 for t in closed), 2), "net": round(sum(nets), 2),
            "profit_factor": round(sum(wins) / -sum(losses), 3) if losses else None, "avg_win": round(sum(wins) / len(wins), 2) if wins else None,
            "avg_loss": round(sum(losses) / len(losses), 2) if losses else None, "max_drawdown_rs": round(dd, 2), "signals": signals, "rejected": rejected,
            "skipped": (state or {}).get("skipped"), "blocked": (state or {}).get("blocked"), "close_snapshot_id": close_snap_id, "recorded_at": time.time()}
