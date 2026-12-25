"""
The SHADOW mode's records (opt_trial.ShadowTrial): every signal of a strategy in shadow mode and the hypothetical trade
its own rules would have made, in shadow_signals and shadow_trades, apart from everything else. These are HYPOTHETICAL
outcomes (the same simulated fills and charges as the paper trial, but no paper trade): never in a paper book's, the
trial's or any portfolio's P&L, never in the trades' analytics or the research dataset of paper trades.

The trial calls these like the recorder's notes (synchronous, never raising); the records go through the recorder's
queue (critical collections: kept while the database is down, spooled at a stop).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from . import records as R, snapshot as S
from .recorder import _sid8, book_of

logger = logging.getLogger("tradeintel.shadow")
LABEL = {"hypothetical": True, "mode": "shadow",
         "note": "SHADOW mode: what the strategy's own rules would have done; no paper trade was made; kept apart from every P&L"}


class ShadowNotes:
    def __init__(self, recorder, trial=None) -> None:
        self.rec = recorder
        self.trial = trial  # the shadow trial (its books' ids in the signals' ids); main.py sets it
        self._sig: Dict[str, dict] = {}
        self._eps = R.Episodes()
        self._day: Optional[str] = None
        self._n: Dict[str, int] = {}
        self._marks: Dict[str, dict] = {}
        self._open: Dict[str, dict] = {}
        self.errors = 0

    def _push(self, op: str, coll: str, doc: Any) -> None:
        self.rec._push(op, coll, doc)

    def _err(self, where: str, exc: Exception) -> None:
        self.errors += 1
        self.rec._note_error(f"shadow {where}", exc)

    def note_versions(self, *a, **kw) -> None:
        return None  # the strategies' versions are the paper trial's (strategy_versions)

    def note_signal(self, sid: str, s, sig: dict, now: float, st_before: dict, fut_ltp: Optional[float]) -> Optional[str]:
        try:
            d = S.day_of(now)
            book = book_of(self.trial, sid)
            if self._day != d:
                self._day, self._eps = d, R.Episodes()
            base = _sid8(R.opportunity_base(s, sid, book, d, st_before, sig))
            key = self._eps.current(base, now)
            doc = self._sig.get(key) if key else None
            if doc is None:  # a new opportunity (records.opportunity_base / Episodes): never an earlier one's id
                sig_id = f"shsig:{sid}:{d}:{base}:{int(now * 1000)}"
                prev = self._eps.start(base, sig_id, now)
                old = self._sig.pop(prev["key"], None) if prev and not prev["ended"] else None
                if old is not None and old.get("outcome") in ("pending", "retrying"):
                    old.update({"ended": "lapsed", "ended_at": prev["last_at"]})
                    self._push("signal", "shadow_signals", dict(old))
                doc = R.signal_doc(sig_id, s, sid, sig, now, self.rec.decision_snapshot(now), st_before, fut_ltp) | LABEL
                doc.update({"book_id": book if book != sid else None, "occurrence": f"{self.rec.owner}:{int(now * 1000)}", "opportunity_id": sig_id,
                            "opportunity_base": base, "episode_start": now, "previous_id": prev["key"] if prev else None})
                self._sig[sig_id] = doc
            self._eps.seen(base, now)
            doc["attempts"] += 1
            doc["last_at"] = now
            if doc["attempts"] == 1:
                self._push("signal", "shadow_signals", dict(doc))
            return doc["_id"]
        except Exception as exc:  # noqa: BLE001
            self._err("signal", exc)
            return None

    def note_signal_result(self, key: Optional[str], trade_id: Optional[str], why: Optional[str], final: bool, now: float) -> None:
        doc = self._sig.get(key or "")
        if doc is None:
            return
        try:
            before = (doc.get("outcome"), doc.get("rejection"))
            if trade_id or final:
                self._eps.end(doc.get("opportunity_base"))
            if trade_id:
                doc.update({"outcome": "traded (hypothetical)", "trade_id": f"shadow:{trade_id}", "rejection": None})
                self._sig.pop(key, None)
            else:
                doc.update({"outcome": "rejected" if final else "retrying", "rejection": why, "rejected_at": now})
                if final:
                    self._sig.pop(key, None)
            n = doc["attempts"]
            if trade_id or final or before != (doc.get("outcome"), doc.get("rejection")) or n <= 2 or (n & (n - 1)) == 0 or n % 60 == 0:
                self._push("signal", "shadow_signals", dict(doc))
        except Exception as exc:  # noqa: BLE001
            self._err("signal result", exc)

    def note_trade_open(self, sid: str, s, pos: dict, now: float, book_id: Optional[str], engine_version: str) -> None:
        try:
            doc = R.trade_doc(s, sid, pos, True, book_id, engine_version, {"decision_snapshot_id": self.rec.decision_snapshot(now)}) | LABEL
            doc["_id"] = f"shadow:{pos['id']}"
            self._open[pos["id"]] = {"decision_snapshot_id": doc["decision_snapshot_id"]}
            self._push("shadow_trade", "shadow_trades", doc)
        except Exception as exc:  # noqa: BLE001
            self._err("trade open", exc)

    def note_mark(self, sid: str, pos: dict, pnl: Optional[float], quotes, fut_ltp, now: float) -> None:
        if pnl is None:
            return
        m = self._marks.setdefault(pos["id"], {"mfe": None, "mae": None, "mfe_at": None, "mae_at": None, "n": 0})
        m["n"] += 1
        if m["mfe"] is None or pnl > m["mfe"]:
            m["mfe"], m["mfe_at"] = round(pnl, 2), now
        if m["mae"] is None or pnl < m["mae"]:
            m["mae"], m["mae_at"] = round(pnl, 2), now

    def note_trade_close(self, sid: str, s, trade: dict, quotes, now: float, book_id: Optional[str], engine_version: str) -> None:
        try:
            m = self._marks.pop(trade["id"], None) or {}
            refs = {"exit_decision_snapshot_id": self.rec.decision_snapshot(now), **(self._open.pop(trade["id"], None) or {})}
            doc = R.trade_doc(s, sid, trade, False, book_id, engine_version, refs, marks=m) | LABEL
            doc["_id"] = f"shadow:{trade['id']}"
            self._push("shadow_trade", "shadow_trades", doc)
        except Exception as exc:  # noqa: BLE001
            self._err("trade close", exc)

    def note_evaluation(self, sid: str, book_id: Optional[str], status: str, reason: str, now: float, detail: Optional[dict] = None) -> None:
        """A shadow look's outcome: counted apart (mode "shadow"), never mixed with the paper books' evaluations."""
        try:
            self.rec.note_evaluation(sid, book_id, status, reason, now, detail, mode="shadow")
        except Exception as exc:  # noqa: BLE001
            self._err("evaluation", exc)

    def note_unresolved(self, *a, **kw) -> None:
        return None  # a hypothetical position: nothing to resolve in any book

    def note_event(self, *a, **kw) -> None:
        return None
