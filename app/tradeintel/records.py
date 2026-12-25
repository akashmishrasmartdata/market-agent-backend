"""
How the trial's trades, legs, signals, rejected signals, days and post-trade analyses are kept (the documents of
store.COLLECTIONS). The trading record itself is never changed by the analysis: trade_learning_records are separate
documents, and their factors are observations from the recorded data, never proven causes.
"""

from __future__ import annotations

import copy

import hashlib
import json
import re
import time
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
            # observed times (Phase 3.1): the paper fill as seen by the trial's clock and the exchange's time of the quote it filled on;
            # entry_at / exit_at stay the look's (logical) time the strategy's rules use
            "entry_filled_at": l.get("filled_at"), "entry_quote_at": l.get("quote_at"),
            "exit_decided_at": l.get("exit_decided_at"), "exit_filled_at": l.get("exit_filled_at"), "exit_quote_at": l.get("exit_quote_at"),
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
    tm = timing(t, legs, opened, closed)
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
        "manual": manual, "incomplete": t.get("incomplete"), "unresolved_exit": t.get("unresolved_exit") if not open_ else None,
        "entry_slippage_rs": round(entry_slip, 2), "exit_slippage_rs": exit_slip,
        "mfe_rs": m.get("mfe"), "mae_rs": m.get("mae"), "mfe_at": m.get("mfe_at"), "mae_at": m.get("mae_at"), "marks": m.get("n"),
        "signal_id": refs.get("signal_id"), "signal_snapshot_id": refs.get("signal_snapshot_id"), "decision_snapshot_id": refs.get("decision_snapshot_id"),
        "entry_snapshot_id": refs.get("entry_snapshot_id"), "exit_decision_snapshot_id": refs.get("exit_decision_snapshot_id"),
        "exit_snapshot_id": refs.get("exit_snapshot_id"), "recorded_at": time.time(),
        **tm,
    }
    return d


def _obs(legs: Sequence[dict], key: str, fn) -> Optional[float]:
    v = [_num(l.get(key)) for l in legs if (_num(l.get(key)) or 0) > 0]  # epoch times: 0 or none is unknown (a quote with no exchange time)
    return round(fn(v), 3) if v else None


def timing(t: dict, legs: Sequence[dict], opened: Optional[float], closed: Optional[float]) -> dict:
    """A trade's times (Phase 3.1). Logical: entry_at / exit_at, the trial's look that opened / closed it (the strategy's
    own timing; its rules and the books use these, unchanged). Observed, from the trial's clock at the moment: decision_at
    (the strategy's decide() returned the signal: the signal and the decision are that one moment; the contracts and the
    margin follow), fill_at (the last leg's paper fill), quote_at (the oldest exchange time of the quotes the legs filled
    on), exit_decision_at (the exit rule fired), exit_fill_at, exit_quote_at. A time the trial did not record (a trade
    from before 25 Dec 2026, a rebuilt one) falls back to the logical time and its *_source says "look"; persisted_at and
    outcome_available_at are set when the record is written (recorder)."""
    decided = _num(t.get("decided_at"))
    fill = _obs(legs, "filled_at", max)
    x_dec = _num(t.get("exit_decided_at")) if t.get("exit_decided_at") is not None else _obs(legs, "exit_decided_at", min)
    x_fill = _obs(legs, "exit_filled_at", max)
    return {
        "decision_at": decided if decided is not None else opened, "decision_at_source": "observed" if decided is not None else "look",
        "signal_observed_at": decided,
        "fill_at": fill if fill is not None else (max((_num(l.get("entry_at")) or 0 for l in legs), default=0) or None),
        "fill_at_source": "observed" if fill is not None else "look",
        "quote_at": _obs(legs, "quote_at", min),
        "exit_decision_at": None if closed is None else (x_dec if x_dec is not None else closed),
        "exit_decision_at_source": None if closed is None else ("observed" if x_dec is not None else "look"),
        "exit_fill_at": None if closed is None else (x_fill if x_fill is not None else closed),
        "exit_fill_at_source": None if closed is None else ("observed" if x_fill is not None else "look"),
        "exit_quote_at": None if closed is None else _obs(legs, "exit_quote_at", min),
        "fill_delay_s": round(fill - decided, 3) if fill is not None and decided is not None else None,
        "logical_entry_at": opened, "logical_exit_at": closed,
    }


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


# --- one opportunity (Phase 3 P0 6) ----------------------------------------------------------------------------------------

EPISODE_GAP_S = 120.0  # a setup not seen for this long, or decided (traded / finally refused), is over: seen again, it is a new opportunity


OPPORTUNITY_RULE = 2  # 2 (Phase 3.1): the reason's and the plan's numbers are not part of a setup's identity


def _shape(x: Any) -> str:
    """A reason or plan without its numbers: "a 5-minute close 24012.35 above the opening range" and "... 24018.10 ..."
    are one setup seen at two looks (the price moved), not two."""
    return re.sub(r"-?\d+(?:[.,]\d+)*", "#", json.dumps(x, sort_keys=True, default=str) if isinstance(x, (dict, list)) else str(x))


def opportunity_base(s, sid: str, book: str, day: str, st_before: dict, sig: dict) -> str:
    """What makes two sightings the same setup: the strategy and its rules version, the paper book, the day, the
    book's trades before it, the direction, the expiry rule, the legs (or the chain-picking rule), and the reason and
    plan as the strategy writes them WITHOUT their numbers (Phase 3.1: the numbers are the look's prices, the close or
    the level reached, and moved at every look, so one setup seen for three minutes counted as three opportunities; the
    strategies' signals carry no trigger id of their own and their rules are not changed to add one). Two sightings
    with the same base are one opportunity only while it is continuously seen (Episodes: within EPISODE_GAP_S, not
    decided yet): the same setup later in the day, or after a trade, is a new one. Each sighting's own words are kept
    on the record (why, last_why)."""
    legs = sig.get("legs") or []
    spec = json.dumps(legs, sort_keys=True, default=str) if legs else ("pick" if sig.get("pick") else "")
    return "|".join([sid, str(version_id(s) if s is not None else ""), str(book), day, str(st_before.get("trades", 0)), str(sig.get("dir")),
                     str(sig.get("expiry", "nearest")), spec, _shape(sig.get("why")), _shape(sig.get("plan"))])


class Episodes:
    """Each setup's current opportunity: a sighting within EPISODE_GAP_S of the last one, before the opportunity was
    decided, is a retry of it; otherwise a new opportunity starts (its id has its first sighting's time, so a later one
    never takes an earlier one's id, after a restart neither)."""

    def __init__(self) -> None:
        self.by: Dict[str, dict] = {}

    def current(self, base: str, now: float) -> Optional[str]:
        ep = self.by.get(base)
        if ep and not ep["ended"] and now - ep["last_at"] <= EPISODE_GAP_S:
            return ep["key"]
        return None

    def start(self, base: str, key: str, now: float) -> Optional[dict]:
        prev = self.by.get(base)
        self.by[base] = {"key": key, "first_at": now, "last_at": now, "ended": False}
        return prev

    def seen(self, base: Optional[str], now: float) -> None:
        if base in self.by:
            self.by[base]["last_at"] = now

    def end(self, base: Optional[str]) -> None:
        if base in self.by:
            self.by[base]["ended"] = True

    def resume(self, base: str, key: str, last_at: float) -> bool:
        """After a restart: an opportunity recorded open by an earlier run (its last write within EPISODE_GAP_S) is
        continued under its id, unless this run already started one for the setup."""
        if base in self.by:
            return False
        self.by[base] = {"key": key, "first_at": last_at, "last_at": last_at, "ended": False}
        return True


def rejected_doc(sig: dict, why: str, final: bool, now: float) -> dict:
    return {"_id": sig["_id"], "v": VERSION, "signal_id": sig["_id"], "sid": sig["sid"], "strategy_name": sig.get("strategy_name"), "day": sig["day"],
            "at": sig["at"], "rejected_at": now, "time": sig.get("time"), "why_signalled": sig.get("why"), "reason": why, "final": final,
            "flags": flags_of(why), "snapshot_id": sig.get("snapshot_id"), "fut_ltp": sig.get("fut_ltp"), "attempts": sig.get("attempts"),
            "occurrence": sig.get("occurrence"), "book_id": sig.get("book_id"), "version_id": sig.get("version_id"),
            "strategy_version": sig.get("strategy_version"), "opportunity_id": sig.get("opportunity_id"),
            "subsequent": None, "hypothetical": {"status": "not computed", "why": "a rejected signal's would-be P&L needs its legs' premium path; kept "
                                                                                  "apart from the paper P&L when computed"}}


TRADED = ("traded", "traded (hypothetical)")
FIRST_SEEN = ("at", "time", "weekday", "snapshot_id", "event_snapshot_id", "fut_ltp")
# a signal's state, in the only order it can move (Phase 3.1): PENDING -> RETRYING -> REJECTED | TRADED | LAPSED.
# A final state is never moved back by an older or replayed event (a retry written late, a WAL replayed).
STATE_FIELDS = ("outcome", "rejection", "rejected_at", "final", "reason", "flags", "ended", "ended_at", "trade_id", "traded_at", "later")


def signal_state(d: Optional[dict]) -> Tuple[int, str]:
    """(rank, state) of a signal or rejected-signal record: 0 pending, 1 retrying, 2 rejected / lapsed / settled at the
    day's close, 3 traded."""
    if not d:
        return -1, "none"
    if d.get("outcome") in TRADED or d.get("later") == "traded":
        return 3, "traded"
    if d.get("ended") == "lapsed":
        return 2, "lapsed"
    if str(d.get("outcome") or "").startswith("not entered") or d.get("outcome") == "not resolved":
        return 2, "day_closed"  # still open at the day's close: settled then (Recorder.close_day)
    if d.get("outcome") == "rejected" or d.get("final") is True:
        return 2, "rejected"
    if d.get("outcome") == "retrying" or d.get("final") is False:
        return 1, "retrying"
    return 0, "pending"


def signal_merged(doc: dict, cur: Optional[dict]) -> dict:
    """A signal (or rejected signal) record over the one already written for the same signal: its attempts are added
    per sighting (attempts_by_run: one run's sighting -> its attempts, so the same write twice counts once and a
    restart adds, never resets), the first sighting's time and snapshot stay. Its state moves only forward
    (signal_state): an event of a lower state, or an older revision of the same state, never replaces the stored
    state (a REJECTED signal never goes back to RETRYING, a traded one stays traded, two final states never flip);
    `_srev` is the revision of the state kept."""
    occ = doc.get("occurrence") or "unknown"
    if not cur:
        return {**doc, "attempts_by_run": {occ: doc.get("attempts") or 0}, "occurrences": 1, "_srev": doc.get("_rev")}
    by = dict(cur.get("attempts_by_run") or {})
    if not by and cur.get("attempts"):
        by["before"] = cur["attempts"]  # written before attempts_by_run
    by[occ] = max(by.get(occ, 0), doc.get("attempts") or 0)
    out = {**doc, "attempts_by_run": by, "attempts": sum(by.values()), "occurrences": len(by)}
    if cur.get("at") is not None and (doc.get("at") is None or cur["at"] <= doc["at"]):
        for k in FIRST_SEEN:
            if cur.get(k) is not None:
                out[k] = cur[k]
    (rd, sd), (rc, sc) = signal_state(doc), signal_state(cur)
    cur_rev = cur.get("_srev", cur.get("_rev"))
    older = doc.get("_rev") is not None and cur_rev is not None and doc["_rev"] < cur_rev
    if rc > rd or (rc == rd and (older or (rc >= 2 and sc != sd))):
        for k in STATE_FIELDS:  # the stored state stays, whole
            if k in cur:
                out[k] = cur[k]
            else:
                out.pop(k, None)
        out["_srev"] = cur_rev
        out["state_kept"] = {"stored": sc, "ignored": sd, "older": older}
    else:
        out["_srev"] = doc.get("_rev")
        out.pop("state_kept", None)
    if cur.get("last_at") is not None and (out.get("last_at") is None or cur["last_at"] > out["last_at"]):
        out["last_at"] = cur["last_at"]
    for k in ("later", "trade_id", "traded_at", "subsequent"):
        if out.get(k) is None and cur.get(k) is not None:
            out[k] = cur[k]
    return out


def _frev_key(path: str) -> str:
    return path.replace(".", "|").replace("$", "_")  # MongoDB field names: no dots in a key of _frev


def fields_merged(cur: Optional[dict], _id: str, fields: dict, rev: Optional[int]) -> Optional[dict]:
    """A merge of some fields ("a.b" sets a nested one) over the stored record, each field kept with the revision of its
    last write (_frev): an older write of a field (a retry written late, a WAL replayed) never replaces a newer one,
    and a merge from before revisions existed (rev None) sets only a field never written with one. A newer write of the
    same value moves the field's revision (Phase 3.2: it stayed at the older one, so an older write replayed after it
    replaced the value). None: nothing to change."""
    out = copy.deepcopy(cur) if cur else {"_id": _id}
    frev = dict(out.get("_frev") or {})
    changed = False
    for k, v in fields.items():
        fk = _frev_key(k)
        have = frev.get(fk)
        if have is not None and (rev is None or int(rev) < int(have)):
            continue
        node = out
        parts = k.split(".")
        for p_ in parts[:-1]:
            if not isinstance(node.get(p_), dict):
                node[p_] = {}
            node = node[p_]
        if node.get(parts[-1]) != v or have is None:
            node[parts[-1]] = copy.deepcopy(v)
            changed = True
        if rev is not None:
            if have is None or int(rev) > int(have):
                changed = True  # the same value, newer: its revision moves (stored)
            frev[fk] = int(rev)
    if not changed:
        return None
    out["_frev"] = frev
    return out


_MISSING = object()


def _path_get(d: Any, path: str) -> Any:
    node = d
    for p_ in path.split("."):
        if not isinstance(node, dict) or p_ not in node:
            return _MISSING
        node = node[p_]
    return node


def _path_set(d: dict, path: str, v: Any) -> None:
    parts = path.split(".")
    node = d
    for p_ in parts[:-1]:
        if not isinstance(node.get(p_), dict):
            node[p_] = {}
        node = node[p_]
    node[parts[-1]] = copy.deepcopy(v)


def revision_kept(doc: dict, cur: Optional[dict], rev: Optional[int]) -> dict:
    """A whole record (a trade's or a hypothetical trade's) written over one whose fields were merged with their own
    revisions (_frev; fields_merged): a field merged at a newer revision than the record's own (or by any merge, the
    record carrying no revision) keeps the stored value; a field the record leaves empty keeps it too; a field the record
    sets at a newer revision is the record's, its revision moved. doc is changed in place; the record's _frev is
    returned (Phase 3.2: a full write replaced every merged reference with its own, older copy)."""
    frev = dict((cur or {}).get("_frev") or {})
    if not cur:
        return frev
    for fk, have in list(frev.items()):
        path = fk.replace("|", ".")
        theirs = _path_get(cur, path)
        mine = _path_get(doc, path)
        if rev is None or have is None or int(have) > int(rev) or mine is _MISSING or mine is None:
            if theirs is not _MISSING:
                _path_set(doc, path, theirs)
        elif int(rev) > int(have):
            frev[fk] = int(rev)
    return frev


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


# --- the day's evaluations, availability and book check (Phase 3 D) -------------------------------------------------


def eval_totals(docs: List[dict]) -> dict:
    """strategy_evaluations (kind evaluations) of one strategy and day, every run added up: looks, signals and
    executions apart (Phase 3.1), each look status's count, what came of the signals (outcomes), the most frequent
    reasons, and how many changes were kept. A run recorded before 3.1 (format 1) counted each signal's outcome as a
    second look: its looks are corrected (each signal had exactly one outcome in its look) and its outcomes by status
    are not known apart from its look statuses (outcomes_unknown_runs)."""
    looks, counts, reasons, changes, dropped = 0, {}, {}, 0, 0
    signals = executions = old_runs = 0
    outcomes: Dict[str, int] = {}
    for d in docs:
        for part in (d.get("runs") or {}).values():
            c = part.get("counts") or {}
            sig = int(part.get("signals") if part.get("signals") is not None else c.get("SIGNAL_GENERATED") or 0)
            if part.get("format") == 2:
                looks += int(part.get("looks") or 0)
                executions += int(part.get("executions") or 0)
                for k, v in (part.get("outcomes") or {}).items():
                    outcomes[k] = outcomes.get(k, 0) + int(v)
            else:  # format 1: looks and counts held the outcomes too
                old_runs += 1
                looks += max(0, int(part.get("looks") or 0) - sig)
                executions += int(c.get("TRADE_EXECUTED") or 0)
            signals += sig
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + int(v)
            for k, v in (part.get("reasons") or {}).items():
                reasons[k] = reasons.get(k, 0) + int(v)
            changes += len(part.get("changes") or [])
            dropped += int(part.get("changes_dropped") or 0)
    top = sorted(reasons.items(), key=lambda kv: -kv[1])[:10]
    return {"looks": looks, "signals": signals, "executions": executions, "outcomes": outcomes, "counts": counts,
            "top_reasons": [{"reason": k, "looks": v} for k, v in top], "changes_kept": changes, "changes_not_kept": dropped,
            "runs": sum(len(d.get("runs") or {}) for d in docs), "outcomes_unknown_runs": old_runs}


SESSION_MINUTES = 375  # 09:15-15:30


def avail_totals(docs: List[dict], session_minutes: Optional[int] = None) -> dict:
    """strategy_evaluations (kind availability) of one strategy and day: minutes switched on / off, as sampled once a
    minute by the recorder (every run added up). session_minutes (the session's minutes so far): the minutes nobody
    sampled are unobserved (the recorder down or not holding the lease): never counted as on, off or no-trade time.
    Records since 3.1 are one a strategy version and book (version_id, book_id); by_book splits them."""
    on = off = 0
    first = last = None
    switches: List[dict] = []
    books: Dict[str, dict] = {}
    for d in docs:
        bk = f"{d.get('version_id') or '?'}|{d.get('book_id') or '?'}"
        b = books.setdefault(bk, {"version_id": d.get("version_id"), "book_id": d.get("book_id"), "minutes_on": 0, "minutes_off": 0})
        for part in (d.get("runs") or {}).values():
            b["minutes_on"] += int(part.get("minutes_on") or 0)
            b["minutes_off"] += int(part.get("minutes_off") or 0)
        for part in (d.get("runs") or {}).values():
            on += int(part.get("minutes_on") or 0)
            off += int(part.get("minutes_off") or 0)
            if part.get("first_on_at") is not None:
                first = part["first_on_at"] if first is None else min(first, part["first_on_at"])
            if part.get("last_on_at") is not None:
                last = part["last_on_at"] if last is None else max(last, part["last_on_at"])
            switches += part.get("switches") or []
    sampled = on + off  # each sampled minute is under one version and book (a book reset that day: its minutes under each)
    return {"minutes_on": on, "minutes_off": off, "minutes_sampled": on + off, "first_on_at": first, "last_on_at": last,
            "minutes_unobserved": max(0, session_minutes - sampled) if session_minutes is not None else None, "session_minutes": session_minutes,
            "by_book": sorted(books.values(), key=lambda b: (str(b["version_id"]), str(b["book_id"]))),
            "switches": sorted(switches, key=lambda x: x.get("at") or 0)[:100], "basis": "sampled once a minute by the recorder"}


def by_book(trades: List[dict]) -> Dict[str, dict]:
    """One strategy's closed trades of a day by paper book and rules version (a book reset the same day is apart)."""
    out: Dict[str, dict] = {}
    for t in trades:
        if t.get("open") or t.get("net") is None:
            continue
        ver = t.get("version_id") or t.get("strategy_version")
        k = f"{t.get('book_id') or t.get('sid')}|{ver if ver is not None else '?'}"
        b = out.setdefault(k, {"book_id": t.get("book_id"), "version_id": t.get("version_id"), "strategy_version": t.get("strategy_version"),
                               "trades": 0, "wins": 0, "net": 0.0})
        b["trades"] += 1
        b["wins"] += 1 if t["net"] > 0 else 0
        b["net"] = round(b["net"] + t["net"], 2)
    return out


RECON_TOL = 0.01  # rupees (net, gross, charges) and premium points (a leg's entry and exit): a paisa


def figures_differ(book_t: dict, rec_t: dict) -> List[dict]:
    """A closed trade's figures in its book against its record (Phase 3.2: only the count and the total net were
    compared): net, gross, charges and each leg's entry and exit price. A figure the book does not hold is not
    compared (the book is the source of truth); one the record lacks while the book has it differs."""
    out: List[dict] = []

    def cmp(field: str, b: Any, r: Any) -> None:
        b, r = _num(b), _num(r)
        if b is None:
            return
        if r is None or abs(b - r) >= RECON_TOL:
            out.append({"field": field, "book": b, "recorded": r})

    for k in ("net", "gross", "charges"):
        cmp(k, book_t.get(k), rec_t.get(k))
    bl, rl = book_t.get("legs") or [], rec_t.get("legs") or []
    if bl and len(bl) != len(rl):
        out.append({"field": "legs", "book": len(bl), "recorded": len(rl)})
    else:
        for i, (b, r) in enumerate(zip(bl, rl)):
            for k in ("entry", "exit"):
                cmp(f"legs.{i}.{k}", (b or {}).get(k), (r or {}).get(k))
    return out


def reconcile_book(book_trades: List[dict], recorded: List[dict], book_id: Optional[str]) -> dict:
    """The day's closed trades in the trial's book against those recorded for it: ids, the total net, and each trade's
    own figures (figures_differ: net, gross, charges, each leg's entry and exit)."""
    mine = [t for t in recorded if not t.get("open") and (book_id is None or t.get("book_id") in (book_id, None))]
    ids_b = {t["id"] for t in book_trades}
    ids_r = {t["_id"] for t in mine}
    net_b = round(sum(float(t.get("net") or 0) for t in book_trades), 2)
    net_r = round(sum(float(t.get("net") or 0) for t in mine if t["_id"] in ids_b), 2)
    missing = sorted(ids_b - ids_r)
    extra = sorted(ids_r - ids_b)
    by_id = {t["_id"]: t for t in mine}
    differs = [{"trade_id": t["id"], **d} for t in book_trades if t["id"] in by_id for d in figures_differ(t, by_id[t["id"]])]
    ok = not missing and abs(net_b - net_r) < 0.01 and not differs
    return {"ok": ok, "book_id": book_id, "book_trades": len(ids_b), "recorded_trades": len(ids_r), "book_net": net_b, "recorded_net_of_book_trades": net_r,
            "missing_in_records": missing[:20], "recorded_not_in_book": extra[:20], "differs": differs[:50],
            "trades_differing": len({d["trade_id"] for d in differs}),
            "note": None if ok else "the trial's book is the source of truth: reconcile rebuilds a missing trade from it and writes again a record "
                                    "whose figures differ (marked corrected, the earlier figures kept as an earlier outcome version)"}
