"""
Keeping the recorder's records when something fails (P0 of the owner's reviews of 24 Dec 2026, and Phase 3 A).

The market snapshots are written straight from the recorder's loop: while the database cannot take them they are not
taken, and the hole is a `gap` row (Recorder.snapshot). The trial's records (trades, legs, events, signals, rejected
signals, evaluations, analyses, the day's numbers) go through the recorder's queue. Each critical record (CRITICAL) is
first put in this run's write-ahead log (WAL) on the local disk, and is removed from it only once the database has
acknowledged its write:

    the trial's note -> the WAL (a record line: event id, sequence, created time) -> the queue -> the database write
    -> the database's acknowledgement -> an ack line in the WAL -> the log file removed once all of its records are acked

- The trial's path does no disk or network write: a note is serialised and handed to the WAL's own writer thread
  (a queue in memory); that thread writes the line to the OS at once and fsyncs at most every WAL_FSYNC_S. A process
  killed in the few milliseconds before the thread wrote its line can lose that line; nothing else is lost by a crash.
- A write cancelled half-way (a stop, a deploy, a task cancelled) or refused leaves the record at the head of the queue
  and un-acked in the WAL: it is written again (by this run, or by the next one from the WAL). Every write is keyed by
  a stable _id and carries the record's revision (_rev, its creation time in microseconds), so a record written twice is
  the same record, and an older revision never replaces a newer one (store.put).
- The database unreachable, slow or over its quota: the records wait in the queue, in order (a failed write stays at
  its head). Past CRITICAL_MAX in memory the critical records stay in the WAL only ("spilled") and are read back from it
  in order once the queue has room (none is dropped while the WAL can be written). The premium marks (high-frequency,
  not critical) are kept in memory only, past MARKS_MAX they are dropped and the hole is a `gap` row.
- A stop (a deploy): the queue is written for 10 s; the marks still waiting go into the WAL too, it is fsynced and
  marked `closed`, so the next start on this disk takes it at once.
- A restart on the same disk: every dead run's WAL directory (closed, or its heartbeat older than WAL_STALE_S) is
  claimed by an atomic rename that carries the claimer and the claim time (only one instance can), its un-acked
  records are read, put in this run's own WAL (fsynced), and only then is the claimed directory removed. A claimer
  that dies half-way leaves its claim, taken again by a later run once the claim's own heartbeat is stale. If a
  claim is taken over (a fencing check on the claimed name), both runs may write the same records: same _id, same
  revision, so nothing is counted twice.
- A restart on a new disk (Render gives a deploy a new disk unless a persistent disk is attached): the WAL is gone.
  Then the trades are rebuilt from the trial's own books, which the trial saves on MongoDB itself (Recorder.reconcile),
  and each run writes its counts every minute (dq:recorder_run:<owner>): a run that ended without its last write had at
  least `pending` records unwritten, and a `records_lost` row says so (never silent). Durable choices for Render are in
  the architecture document (a persistent disk mounted at TI_SPOOL_DIR, or an external log); none is bought or set up
  by the code.
- The WAL itself failing (the disk full or read-only): a record line that could not be written is HELD in memory, in
  order, and written again every second until the disk takes it (Phase 3.1: before, it was dropped and only counted).
  sync() answers True only when every record handed to the WAL so far is written and fsynced (no line held, the fsync
  succeeded): a claimed log is released only then. After a failed write the file is reopened and a fresh line begun,
  so a piece of a line cut by the full disk never joins the next record. The recorder goes on in memory meanwhile, a
  `wal_unavailable` row says so and the status shows it (`held`); records past the memory's room are then dropped and
  counted (never silently). What stays at risk, said and not hidden: a record held in memory (its disk full) when the
  process dies, with the database down at the same time, is lost; the next run finds the dead run (no clean stop) and
  says it in a records_lost row from the run's last counts.
- A record the database refuses (not an outage): tried 3 times; a critical one is then kept whole, as JSON text, in a
  `write_failed` row (a dead letter), and acked in the WAL only once that row is written.

Files kept by version 1 of this module (<owner>.jsonl spool files and <owner>.overflow.jsonl) are read once (claimed
the same way) and their records go into the WAL.
"""

from __future__ import annotations

import asyncio
import bisect
import glob
import json
import logging
import os
import queue
import shutil
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("tradeintel.durable")

# records that are never dropped for room and kept whole when the database refuses them
CRITICAL = frozenset({"strategy_trade_history", "trade_legs", "trade_events", "strategy_signals", "rejected_signals", "trade_learning_records",
                      "daily_strategy_metrics", "strategy_versions", "data_quality_events", "shadow_signals", "shadow_trades",
                      "strategy_evaluations"})
QUEUE_MAX = 20000  # the whole queue (critical records only past it, up to CRITICAL_MAX)
CRITICAL_MAX = 60000  # a few days of the trial's records in memory; past it they stay in the WAL only (dropped and counted only without one)
MARKS_MAX = 3000  # premium marks waiting (a minute of one trade each): about 3 hours of 16 open trades
REFILL_AT = QUEUE_MAX // 2  # the queue under this: spilled records are read back from the WAL
WAL_HELD_MAX = 50000  # record lines held in memory while the disk refuses them (past it a line is not kept in the WAL: counted in `lost`)
WAL_RECLAIM_S = 60.0  # how often a running recorder looks for dead runs' logs on its disk (not only at its start)
DEAD_LETTER_MAX = 1_000_000  # characters of a refused record kept in its write_failed row
WAL_STALE_S = 120.0  # a run's WAL (or a claim) whose heartbeat is older than this belongs to a dead run
WAL_HEARTBEAT_S = 10.0
WAL_FSYNC_S = 1.0
WAL_SEG_RECORDS = 4000  # record lines per log file
WAL_VERSION = 2
LEGACY_OVERFLOW = ".overflow"  # version 1: <owner>.overflow.jsonl
SPOOL_EVERY_S = 60.0  # version 1 (kept for the names other modules read)
STALE_CLAIM_S = WAL_STALE_S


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


def _clean(x: Any) -> Any:
    from .store import clean

    return clean(x)


class WalRecord:
    """One record of a WAL: its sequence in its run, its event id (kept across runs), when it was made, and the queue
    item (op, collection, document, tries)."""

    __slots__ = ("seq", "ev", "t", "item")

    def __init__(self, seq: int, ev: str, t: float, item: tuple) -> None:
        self.seq, self.ev, self.t, self.item = seq, ev, t, item


def _parse(line: str) -> Tuple[str, Any]:
    """("rec", WalRecord) | ("ack", [seq]) | ("retry", (seq, tries)) | ("torn", None) | ("blank", None)."""
    line = line.strip()
    if not line:
        return "blank", None
    try:
        x = json.loads(line)
    except ValueError:
        return "torn", None  # a line cut by a crash mid-write
    if not isinstance(x, dict):
        return "torn", None
    if "a" in x:
        return "ack", [int(s) for s in x["a"]]
    if "r" in x:
        return "retry", (int(x["r"]), int(x.get("n", 0)))
    try:
        op, coll, doc, tries = x["i"]
        return "rec", WalRecord(int(x["s"]), str(x["e"]), float(x["t"]), (op, coll, doc, int(tries)))
    except (KeyError, TypeError, ValueError):
        return "torn", None


def read_run(path: str) -> Tuple[List[WalRecord], dict]:
    """A WAL directory's records not acked, in their order, and what was found (records, acked, torn lines, files)."""
    recs: Dict[int, WalRecord] = {}
    acked: set = set()
    tries: Dict[int, int] = {}
    torn = 0
    files = sorted(glob.glob(os.path.join(path, "seg-*.log")))
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    kind, v = _parse(line)
                    if kind == "rec":
                        recs[v.seq] = v
                    elif kind == "ack":
                        acked.update(v)
                    elif kind == "retry":
                        tries[v[0]] = v[1]
                    elif kind == "torn":
                        torn += 1
        except OSError as exc:  # pragma: no cover
            logger.warning("trade intelligence: WAL %s: %s", f, exc)
    out = []
    for s in sorted(recs):
        if s in acked:
            continue
        r = recs[s]
        if s in tries:
            op, coll, doc, _ = r.item
            r.item = (op, coll, doc, tries[s])
        out.append(r)
    return out, {"records": len(recs), "acked": len(acked & set(recs)), "torn": torn, "files": len(files)}


class WAL:
    """This run's write-ahead log: <folder>/<owner>/seg-NNNNNN.log (record and ack lines), `alive` (its heartbeat),
    `closed` (a clean stop). Written by its own thread; folder None: off."""

    def __init__(self, folder: Optional[str], owner: str) -> None:
        self.folder, self.owner = folder, owner
        self.dir = os.path.join(folder, owner) if folder else None
        self._lock = threading.Lock()
        self._cmds: "queue.SimpleQueue[tuple]" = queue.SimpleQueue()
        self._segs: List[List[int]] = []  # [file number, first seq, last seq, records not acked] (oldest first)
        self._lo: List[int] = []  # first seq of each segment (bisect)
        self._f = None
        self._seg_records = 0
        self._dirty = False
        self._fsync_at = 0.0
        self._hb_at = 0.0
        self._thread: Optional[threading.Thread] = None
        self._held: "Dict[int, Tuple[str, bool]]" = {}  # record lines the disk refused, in order: (line, already counted in a log file)
        self._unsynced: "Dict[int, str]" = {}  # record lines written to the OS since the last successful fsync (held again if it fails)
        self._broken = False  # the last write failed: the file is reopened and a fresh line begun before the next one
        self._claims: List[str] = []  # claimed logs held by this run until their records are safe (their claim-alive heartbeat)
        self._missing: set = set()  # records handed to the WAL that it had no room for (WAL_HELD_MAX): durable only once the database acks them
        self.stats: Dict[str, Any] = {"on": False, "dir": self.dir, "written": 0, "acked": 0, "unacked": 0, "segments": 0, "bytes": 0,
                                      "errors": 0, "last_error": None, "failed_since": None, "fsync_at": None, "lost": 0, "held": 0, "missing": 0}
        if not self.dir:
            return
        try:
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({"owner": owner, "started_at": time.time(), "version": WAL_VERSION}, f)
            self._touch("alive")
            self._open(1)
        except OSError as exc:
            self._failed(exc)
            return
        self.stats["on"] = True
        self._thread = threading.Thread(target=self._loop, name=f"tradeintel-wal-{owner}", daemon=True)
        self._thread.start()

    # --- the caller's side (the event loop): never blocks on the disk ----------------------------------------------------

    @property
    def on(self) -> bool:
        return bool(self.stats["on"]) and self._thread is not None and self._thread.is_alive()

    @property
    def ok(self) -> bool:
        """On, its last write succeeded, no record line is held and none it had no room for is still outside the
        database (Phase 3.2: a record past WAL_HELD_MAX keeps it not durable until the database acks it)."""
        return self.on and self.stats["failed_since"] is None and not self._held and not self._missing

    def append(self, seq: int, ev: str, t: float, item: tuple) -> None:
        """Hands the record to the writer thread (serialised here, so the line is the record as it was noted)."""
        op, coll, doc, tries = item[:4]
        line = json.dumps({"s": seq, "e": ev, "t": t, "i": [op, coll, _clean(doc), tries]}, default=str, separators=(",", ":"))
        self._cmds.put(("rec", seq, line))

    def ack(self, seqs: Iterable[int]) -> None:
        seqs = [int(s) for s in seqs]
        if seqs:
            self._cmds.put(("ack", seqs))

    def retried(self, seq: int, tries: int) -> None:
        self._cmds.put(("retry", seq, tries))

    def sync(self, timeout: float = 10.0) -> bool:
        """Waits (in a thread: asyncio.to_thread) until every command so far is handled; True only if every record line
        handed to the WAL so far is written and fsynced (none held because the disk refused it, the fsync succeeded).
        A claimed log is released only on True (Phase 3.1: it answered True after a failed write before). Phase 3.2: a
        record it had no room for (WAL_HELD_MAX) keeps it False until the database acks that record."""
        if not self.on:
            return False
        done, box = threading.Event(), {"ok": False}
        self._cmds.put(("sync", done, box))
        return done.wait(timeout) and box["ok"] is True

    def close(self, clean: bool = True, timeout: float = 5.0) -> bool:
        """Writes what is waiting, fsyncs, and (clean) marks the log `closed` so the next start takes it at once. True
        only if every record line is on the disk (False: some were held, the disk refusing them: the caller says so)."""
        if self._thread is None:
            return False
        done, box = threading.Event(), {"ok": False}
        self._cmds.put(("close", clean, done, box))
        ok = done.wait(timeout)
        self._thread.join(timeout=1.0)
        return ok and box["ok"] is True

    def hold_claim(self, path: str) -> None:
        """A claimed log kept until its records are safe in this run's own log: its claim-alive file is touched with this
        run's heartbeat, so another run never takes over a claim whose claimer is alive."""
        with self._lock:
            if path not in self._claims:
                self._claims.append(path)

    def release_claim(self, path: str) -> bool:
        """release(), and the claim's heartbeat stops."""
        with self._lock:
            if path in self._claims:
                self._claims.remove(path)
        return self.release(path)

    def status(self) -> dict:
        with self._lock:
            out = dict(self.stats)
            out["unacked"] = sum(s[3] for s in self._segs)
            out["segments"] = len(self._segs)
            out["claims_held"] = len(self._claims)
        out["held"] = len(self._held)
        out["missing"] = len(self._missing)
        out["on"] = self.on
        out["durable"] = self.ok
        return out

    def read_back(self, from_seq: int, limit: int) -> Tuple[List[WalRecord], set]:
        """read_from, plus the record lines still held in memory (the disk refused them: not lost while this process
        runs), and the sequences in [from_seq, from_seq + limit) the WAL had no room for (lost unless the database has
        them). A spilled record found in neither is not there yet: the caller waits for it (never counts it lost)."""
        got = {r.seq: r for r in self.read_from(from_seq, limit)}
        for seq, (line, _c) in list(self._held.items()):
            if from_seq <= seq < from_seq + limit and seq not in got:
                kind, v = _parse(line)
                if kind == "rec":
                    got[seq] = v
        lost = {s for s in list(self._missing) if from_seq <= s < from_seq + limit}
        return [got[k] for k in sorted(got)], lost

    def read_from(self, from_seq: int, limit: int) -> List[WalRecord]:
        """Up to `limit` of this run's records from sequence `from_seq` on, in order (spilled records read back)."""
        self.sync()
        with self._lock:
            segs = [list(s) for s in self._segs]
        out: List[WalRecord] = []
        for n, lo, hi, _ in segs:
            if hi < from_seq:
                continue
            try:
                with open(self._seg_path(n), encoding="utf-8") as fh:
                    for line in fh:
                        kind, v = _parse(line)
                        if kind == "rec" and v.seq >= from_seq:
                            out.append(v)
                            if len(out) >= limit:
                                return out
            except OSError as exc:  # pragma: no cover
                logger.warning("trade intelligence: WAL read %s: %s", n, exc)
        return out

    # --- the writer thread -----------------------------------------------------------------------------------------------

    def _seg_path(self, n: int) -> str:
        return os.path.join(self.dir, f"seg-{n:06d}.log")

    def _touch(self, name: str) -> None:
        p = os.path.join(self.dir, name)
        with open(p, "a", encoding="utf-8"):
            pass
        os.utime(p, None)

    def _open_file(self, path: str):
        return open(path, "a", encoding="utf-8")

    def _open(self, n: int) -> None:
        if self._f is not None:
            self._f.flush()
            os.fsync(self._f.fileno())
            self._f.close()
        self._f = self._open_file(self._seg_path(n))
        self._seg_records = 0
        self._cur = n

    def _drop_file(self) -> None:
        """After a refused write: the file object is dropped (its buffer may hold a piece of a line) and reopened at the
        next write with a fresh line first."""
        f, self._f = self._f, None
        self._broken = True
        if f is not None:
            try:
                f.close()
            except Exception:  # noqa: BLE001 - the disk is refusing: nothing more to do with this handle
                pass

    def _write_line(self, line: str) -> None:
        if self._f is None:
            self._f = self._open_file(self._seg_path(self._cur))
            if self._broken:
                self._f.write("\n")  # a piece of a line cut by the full disk ends here: the next record is a line of its own
        elif self._seg_records >= WAL_SEG_RECORDS:
            self._open(self._cur + 1)
            self._compact()
        self._f.write(line + "\n")
        self._f.flush()  # to the OS now: a crash of this process no longer loses it
        self._broken = False

    def _drain_held(self) -> bool:
        """Writes the held record lines in order (oldest first); stops at the first the disk refuses (kept held, the file
        dropped). True when none is held."""
        while self._held:
            seq = next(iter(self._held))
            line, counted = self._held[seq]
            try:
                self._write_line(line)
            except Exception as exc:  # noqa: BLE001 - the disk refused it: held, said in the status
                self._drop_file()
                self._failed(exc)
                return False
            del self._held[seq]
            self._unsynced[seq] = line
            self._seg_records += 1
            self._dirty = True
            if counted:  # written before and lost with a failed fsync: its log file already counts it (a second copy is harmless)
                with self._lock:
                    self.stats["held"] = len(self._held)
                    if not self._held:
                        self.stats["failed_since"] = None
                continue
            with self._lock:
                if self._segs and self._segs[-1][0] == self._cur:
                    self._segs[-1][2] = seq
                    self._segs[-1][3] += 1
                else:
                    self._segs.append([self._cur, seq, seq, 1])
                    self._lo.append(seq)
                self.stats["written"] += 1
                self.stats["bytes"] += len(line) + 1
                self.stats["held"] = len(self._held)
                if not self._held:
                    self.stats["failed_since"] = None
        return True

    def _failed(self, exc: BaseException) -> None:
        with self._lock:
            self.stats["errors"] += 1
            self.stats["last_error"] = f"{type(exc).__name__}: {exc}"[:240]
            if self.stats["failed_since"] is None:
                self.stats["failed_since"] = time.time()
        logger.error("trade intelligence: the WAL could not be written: %s", exc)

    def _loop(self) -> None:
        while True:
            try:
                cmd = self._cmds.get(timeout=WAL_FSYNC_S)
            except queue.Empty:
                cmd = None
            try:
                if cmd is not None and not self._do(cmd):
                    return
                if self._held:
                    self._drain_held()  # the disk refused them: tried again (every WAL_FSYNC_S at least)
                now = time.time()
                if self._dirty and self._f is not None and now - self._fsync_at >= WAL_FSYNC_S:
                    self._fsync()
                if now - self._hb_at >= WAL_HEARTBEAT_S:
                    self._hb_at = now
                    self._touch("alive")
                    with self._lock:
                        claims = list(self._claims)
                    for c in claims:  # the claims this run holds are alive too
                        try:
                            os.utime(os.path.join(c, "claim-alive"), None)
                        except OSError:
                            pass
            except Exception as exc:  # noqa: BLE001 - the disk refused it: said in the status, the thread goes on
                self._failed(exc)
                if cmd is not None and cmd[0] in ("sync", "close"):
                    (cmd[1] if cmd[0] == "sync" else cmd[2]).set()  # its box["ok"] stays False: not durable
                    if cmd[0] == "close":
                        return

    def _fsync(self) -> None:
        if self._f is not None:
            try:
                self._f.flush()
                os.fsync(self._f.fileno())
            except Exception:
                # the lines written since the last fsync may not be on the disk: held again (before every newer line)
                back = {k: (v, True) for k, v in self._unsynced.items()}
                self._unsynced = {}
                self._held = {**back, **{k: v for k, v in self._held.items() if k not in back}}
                with self._lock:
                    self.stats["held"] = len(self._held)
                self._drop_file()
                raise
        self._unsynced = {}
        self._dirty = False
        self._fsync_at = time.time()
        with self._lock:
            self.stats["fsync_at"] = self._fsync_at

    def _do(self, cmd: tuple) -> bool:
        kind = cmd[0]
        if kind == "rec":
            _, seq, line = cmd
            if len(self._held) >= WAL_HELD_MAX:  # the disk has refused lines for long: this one is not kept in the WAL (it stays in the queue)
                self._missing.add(seq)  # not durable until the database acks it (sync, close and ok say so; a claim is kept)
                with self._lock:
                    self.stats["lost"] += 1
                    self.stats["missing"] = len(self._missing)
                return True
            self._held[seq] = (line, False)  # held until written, in order behind any line the disk refused before
            with self._lock:
                self.stats["held"] = len(self._held)
            self._drain_held()
        elif kind == "ack":
            seqs = cmd[1]
            for s_ in seqs:  # in the database already: a held line of it need not be written (or fsynced) any more
                self._held.pop(s_, None)
                self._unsynced.pop(s_, None)
                self._missing.discard(s_)
            with self._lock:
                self.stats["held"] = len(self._held)
                self.stats["missing"] = len(self._missing)
                if not self._held and self.stats["failed_since"] is not None and not self._broken:
                    self.stats["failed_since"] = None
            self._write_line(json.dumps({"a": seqs}, separators=(",", ":")))
            self._dirty = True
            with self._lock:
                for s in seqs:
                    i = bisect.bisect_right(self._lo, s) - 1
                    if 0 <= i < len(self._segs) and self._segs[i][1] <= s <= self._segs[i][2] and self._segs[i][3] > 0:
                        self._segs[i][3] -= 1
                        self.stats["acked"] += 1
            self._compact()
        elif kind == "retry":
            self._write_line(json.dumps({"r": cmd[1], "n": cmd[2]}, separators=(",", ":")))
            self._dirty = True
        elif kind == "sync":
            _, done, box = cmd
            drained = self._drain_held()
            if drained and self._f is None:  # dropped after a refused ack or retry line: reopened to fsync
                self._f = self._open_file(self._seg_path(self._cur))
                if self._broken:
                    self._f.write("\n")
                    self._broken = False
            if self._f is not None:
                self._fsync()
            box["ok"] = drained and not self._held and not self._unsynced and not self._missing and self._f is not None
            done.set()
        elif kind == "close":
            _, clean, done, box = cmd
            drained = self._drain_held()
            if self._f is not None:
                self._fsync()
                self._f.close()
                self._f = None
            box["ok"] = drained and not self._held and not self._missing
            if clean:
                self._touch("closed")
            with self._lock:
                self.stats["on"] = False
            done.set()
            return False
        return True

    def _compact(self) -> None:
        """Removes, oldest first, the log files all of whose records (and every older file's) are acked; the file being
        written is kept (its acks may be for records of older files)."""
        while True:
            with self._lock:
                if len(self._segs) < 2 or self._segs[0][3] > 0 or self._segs[0][0] == self._cur:
                    return
                n = self._segs.pop(0)[0]
                self._lo.pop(0)
            try:
                os.remove(self._seg_path(n))
            except OSError as exc:  # pragma: no cover
                logger.warning("trade intelligence: WAL file %s not removed: %s", n, exc)

    # --- other runs' logs on this disk ------------------------------------------------------------------------------------

    def claim(self, stale_s: float = WAL_STALE_S) -> List[Tuple[str, List[WalRecord], str, dict]]:
        """Every dead run's WAL in the folder, oldest first: (its owner, its records not acked, the claimed path, what was
        found). A run is dead when its log is `closed` or its heartbeat is older than `stale_s`; a claim another run
        made is taken again once its claim time and its own heartbeat are both older than `stale_s`. Each claim is an
        atomic rename to <run>.claimed-<this run>-<ms>. Nothing is removed here (release does, once the records are
        safe in this run's own log). Version 1 spool files are claimed the same way."""
        if not self.folder or not os.path.isdir(self.folder):
            return []
        now = time.time()
        out: List[Tuple[str, List[WalRecord], str, dict]] = []
        for p in glob.glob(os.path.join(self.folder, "*")):
            name = os.path.basename(p)
            if name == self.owner or name.endswith(".tmp"):
                continue
            base, _, claim = name.partition(".claimed-")
            if claim:
                claimer, _, ms = claim.rpartition("-")
                if claimer == self.owner:
                    continue
                try:
                    claimed_at = int(ms) / 1000.0
                except ValueError:  # a version-1 claim (no time in its name)
                    claimer, claimed_at = claim, 0.0
                hb = os.path.join(p, "claim-alive") if os.path.isdir(p) else p
                try:
                    last = max(claimed_at, os.path.getmtime(hb) if os.path.exists(hb) else 0.0)
                except OSError:
                    continue
                if now - last < stale_s:
                    continue  # another run is reading it now
            elif os.path.isdir(p):
                if not os.path.exists(os.path.join(p, "meta.json")):
                    continue
                closed = os.path.exists(os.path.join(p, "closed"))
                try:
                    alive = os.path.getmtime(os.path.join(p, "alive"))
                except OSError:
                    alive = 0.0
                if not closed and now - alive < stale_s:
                    continue  # a live run (this or another process)
            elif not name.endswith(".jsonl"):
                continue
            mine = os.path.join(self.folder, f"{base}.claimed-{self.owner}-{int(time.time() * 1000)}")
            try:
                os.rename(p, mine)
            except OSError:
                continue  # another instance claimed it first
            if os.path.isdir(mine):
                try:
                    with open(os.path.join(mine, "claim-alive"), "a", encoding="utf-8"):
                        pass
                    os.utime(os.path.join(mine, "claim-alive"), None)
                except OSError:  # pragma: no cover
                    pass
                recs, info = read_run(mine)
                run = base
            else:
                recs, info = _read_v1(mine)
                stem = base[: -len(".jsonl")]
                run = stem[: -len(LEGACY_OVERFLOW)] if stem.endswith(LEGACY_OVERFLOW) else stem
                info["v1"] = True
            out.append((run, recs, mine, info))

        def first(c) -> float:
            return min((r.t for r in c[1]), default=now)

        out.sort(key=first)
        return out

    @staticmethod
    def release(path: str) -> bool:
        """Removes a claimed log once its records are in this run's own (fsynced). False if the claim is no longer this
        run's (another run took it over: the fencing check), in which case nothing is removed."""
        if not os.path.exists(path):
            return False
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            else:
                os.remove(path)
            return True
        except OSError:  # pragma: no cover
            return False


def _read_v1(path: str) -> Tuple[List[WalRecord], dict]:
    """A version-1 spool or overflow file: (op, collection, document, tries) lines."""
    out: List[WalRecord] = []
    torn = 0
    mtime = os.path.getmtime(path) if os.path.exists(path) else time.time()
    try:
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    op, coll, doc, tries = json.loads(line)
                except (ValueError, TypeError):
                    torn += 1
                    continue
                out.append(WalRecord(i, f"v1:{os.path.basename(path)}:{i}", mtime, (op, coll, doc, int(tries))))
    except OSError as exc:  # pragma: no cover
        logger.warning("trade intelligence: spool %s: %s", path, exc)
    return out, {"records": len(out) + torn, "acked": 0, "torn": torn, "files": 1}
