"""
Keeping the recorder's records when something fails (P0 of the owner's review of 24 Dec 2026).

The market snapshots are written straight from the recorder's loop: while the database cannot take them they are not
taken, and the hole is a `gap` row (Recorder.snapshot). The trial's records (trades, legs, events, signals, rejected
signals, premium marks, analyses) go through the recorder's queue in memory. What can happen to them:

- The database unreachable or slow: they wait in the queue, in order (a failed write stays at its head). The critical
  ones (CRITICAL) are never dropped for room; the high-frequency premium marks are, past MARKS_MAX, and the hole is
  a `gap` row. While it lasts the queue is copied to a local spool file every SPOOL_EVERY_S.
- The storage quota reached (Atlas refuses every write): handled as the database unreachable; the raw series stop.
- A stop (a deploy): the queue is written (stop() has 10 s); what could not be written is spooled.
- A restart on the same disk: the spool files are claimed (an atomic rename: one instance only) and their records
  go first in the queue.
- A restart on a new disk (Render gives a deploy a new disk, and a crash may too): the spool is gone. Then
  - the trades are rebuilt from the trial's own books, which the trial saves on MongoDB itself (Recorder.reconcile);
  - each recorder run writes its counts every minute (dq:recorder_run:<owner>); a run that ended without its last
    write had at least `pending` records unwritten: a `records_lost` row says so (never silent).
- A record the database refuses (not an outage): tried 3 times; a critical one is then kept whole, as JSON text, in a
  `write_failed` row (a dead letter).

Every record has a stable _id, so a record written twice (a retry, the spool replayed, a rebuild) is the same record.
"""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
from typing import Iterable, List, Optional, Tuple

logger = logging.getLogger("tradeintel.durable")

# records that are never dropped for room and kept whole when the database refuses them
CRITICAL = frozenset({"strategy_trade_history", "trade_legs", "trade_events", "strategy_signals", "rejected_signals", "trade_learning_records",
                      "daily_strategy_metrics", "strategy_versions", "data_quality_events", "shadow_signals", "shadow_trades"})
QUEUE_MAX = 20000  # the whole queue (critical records only past it, up to CRITICAL_MAX)
CRITICAL_MAX = 60000  # a few days of the trial's records; past it they are spooled and counted as dropped
MARKS_MAX = 3000  # premium marks waiting (a minute of one trade each): about 3 hours of 16 open trades
SPOOL_EVERY_S = 60.0
DEAD_LETTER_MAX = 1_000_000  # characters of a refused record kept in its write_failed row


def is_quota_full(exc: BaseException) -> bool:
    """MongoDB Atlas refusing a write because the cluster is over its storage quota ("you are over your space quota",
    code 8000 on the shared tiers)."""
    text = str(exc).lower()
    return "space quota" in text or "over your quota" in text or (getattr(exc, "code", None) == 8000 and "quota" in text)


def is_transient(exc: BaseException) -> bool:
    """The database unreachable or slow (waited out), as against a record it refuses (tried 3 times)."""
    if isinstance(exc, (ConnectionError, TimeoutError, asyncio.TimeoutError)):
        return True
    try:
        from pymongo.errors import ConnectionFailure, ExecutionTimeout, WTimeoutError
    except ImportError:  # pragma: no cover
        return False
    return isinstance(exc, (ConnectionFailure, ExecutionTimeout, WTimeoutError))


def dead_letter(op: str, coll: str, doc) -> dict:
    text = json.dumps(doc, default=str)
    return {"op": op, "collection": coll, "id": doc.get("_id") if isinstance(doc, dict) else (doc[0] if isinstance(doc, (list, tuple)) and doc else None),
            "doc_json": text[:DEAD_LETTER_MAX], "truncated": len(text) > DEAD_LETTER_MAX}


class Spool:
    """The queue copied to a local file (one per recorder run: <folder>/<owner>.jsonl). folder None: off."""

    def __init__(self, folder: Optional[str], owner: str) -> None:
        self.folder, self.owner = folder, owner

    @property
    def path(self) -> Optional[str]:
        return os.path.join(self.folder, f"{self.owner}.jsonl") if self.folder else None

    def save(self, items: Iterable[tuple]) -> int:
        """Writes `items` (op, collection, record, tries) in order, atomically (a temporary file renamed)."""
        if not self.folder:
            return 0
        os.makedirs(self.folder, exist_ok=True)
        tmp = self.path + ".tmp"
        n = 0
        with open(tmp, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(list(it), default=str) + "\n")
                n += 1
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        return n

    def clear(self) -> None:
        if self.path and os.path.exists(self.path):
            try:
                os.remove(self.path)
            except OSError:  # pragma: no cover
                pass

    def claim(self) -> List[Tuple[str, List[tuple]]]:
        """Every other run's spool file in the folder, oldest first: (its owner, its records). Each file is first
        renamed to this run's name (only one instance can), then read and removed."""
        if not self.folder or not os.path.isdir(self.folder):
            return []
        out: List[Tuple[str, List[tuple]]] = []
        files = sorted(glob.glob(os.path.join(self.folder, "*.jsonl")), key=lambda p: os.path.getmtime(p))
        for p in files:
            owner = os.path.basename(p)[: -len(".jsonl")]
            if owner == self.owner:
                continue
            mine = f"{p}.claimed-{self.owner}"
            try:
                os.rename(p, mine)
            except OSError:
                continue  # another instance claimed it
            items: List[tuple] = []
            try:
                with open(mine, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                op, coll, doc, tries = json.loads(line)
                                items.append((op, coll, doc, int(tries)))
                            except (ValueError, TypeError):
                                logger.warning("trade intelligence: a spool line could not be read (%s)", p)
                os.remove(mine)
            except OSError as exc:  # pragma: no cover
                logger.warning("trade intelligence: spool %s: %s", p, exc)
            out.append((owner, items))
        return out
