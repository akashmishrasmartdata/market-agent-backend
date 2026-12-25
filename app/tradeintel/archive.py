"""
The archive of the large market series (P1 of the owner's review of 24 Dec 2026).

Each recorded day's records of an archivable collection, once the day is older than TI_ARCHIVE_AFTER_DAYS, become one
zstd-compressed Parquet file: every record whole (its JSON, with its _id and time), the file's metadata naming the
collection, the day, the row count and the SHA-256 of the records. The file is written to the target, read back and
checked (rows and SHA-256) and listed in archive_manifests.

Targets (TI_ARCHIVE):
- off (the default): nothing is archived;
- dir:/a/path: a local or mounted disk (Render's own disk is replaced at each deploy: only a mounted persistent disk
  keeps the files);
- s3://bucket/prefix: an S3-compatible object store (TI_ARCHIVE_S3_ENDPOINT for one that is not AWS, the keys in
  AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY); needs boto3, which is not in requirements.txt;
- atlas: archive_files in the same database: the series compressed several times over, but not a second copy.

A file is never overwritten (Phase 3, P0 5): its name has the SHA-256 of its records
(<collection>/<day>/<sha256[:16]>.parquet), so the same records are the same file and different records a new file
beside it. Each written file is a version of its own in archive_manifests (arc:<collection>:<day>:<sha16>, written
once); arc:<collection>:<day> points at the latest VERIFIED version and lists every version: a write that fails its
check never replaces a verified one. Every record has its own SHA-256 in the file (version 2). A deletion keeps a
checkpoint (started, how many done) in its manifest, so an interrupted one is seen and carried on by record id only.
restore() puts a day's archived records back (only the ones missing from the database, never over one there) and
checks the day against the manifest.

Deleting from the database never happens by default. Only with TI_RETENTION_DAYS set (the owner's retention policy),
only the collections in TI_RETENTION_COLLECTIONS (by default the raw series; never trades, signals, events, versions,
days or analyses), only days older than it, and only when the day's file was verified when written and is read back
and checked again right before the deletion. Each deletion is a data_quality_events row.

Phase 3.1 (P0 7):
- a record leaves the database only while it is stored exactly as it was archived: it is compared with its archived
  copy, then deleted with a condition on its whole stored content (store.delete_exact), so one changed or rewritten
  between the check and the deletion stays;
- one archive run at a time across processes: a lease (archive_manifests lease:archiver, compare-and-swap, renewed
  before each pointer move and each deletion chunk); a run that loses it stops writing;
- every write of a day's pointer is a compare-and-swap (a failed try listed too), and a pointer another run wrote
  first is never written over;
- objects are created only if absent: S3 with If-None-Match: * (an object store that cannot do it is refused, not
  written to), archive_files chunks with insert-only writes (a chunk holding other bytes is an error, never replaced),
  a folder with a hard link from a temporary file of this run's own name.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import time
import uuid
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from . import snapshot as S
from .durable import CRITICAL
from .store import MISSING, RAW, clean

logger = logging.getLogger("tradeintel.archive")
VERSION = 2  # 2: one SHA-256 a record (column sha256); version 1 files are read and checked without it
ARCHIVABLE = RAW + ("market_snapshots",)
# what a retention policy may delete when it names no collections: the raw market series, never a trade's own marks
# (option_quote_history) or the market snapshots the trades' decision records point to
RETENTION_DEFAULT = tuple(c for c in RAW if c != "option_quote_history")
CHUNK = 8 * 1024 * 1024  # archive_files: one document a chunk (MongoDB documents hold at most 16 MB)
MAX_PER_RUN = 12  # (collection, day) files a run, so the recorder's loop is never held long
DELETE_CHUNK = 500  # record ids per delete (retention)
LEASE_ID = "lease:archiver"  # in archive_manifests: one archive run at a time (Phase 3.1, P0 7)
LEASE_S = 900.0


def _env_int(name: str) -> Optional[int]:
    v = os.environ.get(name, "").strip()
    try:
        return int(v) if v else None
    except ValueError:
        return None


class ArchiveSettings:
    def __init__(self) -> None:
        self.spec = os.environ.get("TI_ARCHIVE", "off").strip() or "off"
        self.after_days = _env_int("TI_ARCHIVE_AFTER_DAYS") or 2
        self.retention_days = _env_int("TI_RETENTION_DAYS")  # None: never delete (the default)
        cols = os.environ.get("TI_RETENTION_COLLECTIONS", ",".join(RETENTION_DEFAULT))
        self.retention_collections = tuple(c.strip() for c in cols.split(",") if c.strip() and c.strip() in ARCHIVABLE and c.strip() not in CRITICAL)
        self.s3_endpoint = os.environ.get("TI_ARCHIVE_S3_ENDPOINT") or None

    def out(self) -> dict:
        return {"target": self.spec, "after_days": self.after_days, "retention_days": self.retention_days,
                "retention_collections": list(self.retention_collections) if self.retention_days else [],
                "deletes": bool(self.retention_days), "archivable": list(ARCHIVABLE)}


# --- the file ---------------------------------------------------------------------------------------------------------


def canonical(doc: dict) -> str:
    return json.dumps(clean(doc), sort_keys=True, default=str, separators=(",", ":"))


def digest(docs: List[dict]) -> str:
    h = hashlib.sha256()
    for d in sorted(docs, key=lambda x: str(x.get("_id"))):
        h.update(canonical(d).encode())
        h.update(b"\n")
    return h.hexdigest()


def pack(coll: str, day: str, docs: List[dict]) -> Tuple[bytes, dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    docs = sorted(docs, key=lambda x: str(x.get("_id")))
    meta = {"version": VERSION, "collection": coll, "day": day, "rows": len(docs), "sha256": digest(docs), "created_at": time.time(),
            "format": "one row a record: _id, at, doc (the record's JSON), sha256 (of doc)"}
    texts = [canonical(d) for d in docs]
    table = pa.table({"_id": pa.array([str(d.get("_id")) for d in docs], pa.string()),
                      "at": pa.array([float(d["at"]) if isinstance(d.get("at"), (int, float)) else None for d in docs], pa.float64()),
                      "doc": pa.array(texts, pa.string()),
                      "sha256": pa.array([hashlib.sha256(x.encode()).hexdigest() for x in texts], pa.string())})
    table = table.replace_schema_metadata({b"tradeintel_archive": json.dumps(meta).encode()})
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=9)
    return buf.getvalue(), meta


def unpack(body: bytes) -> Tuple[List[dict], dict]:
    import pyarrow.parquet as pq

    t = pq.read_table(io.BytesIO(body))
    meta = json.loads((t.schema.metadata or {}).get(b"tradeintel_archive", b"{}"))
    texts = t.column("doc").to_pylist()
    if "sha256" in t.column_names:  # version 2: each record's own SHA-256
        bad = [i for i, (x, h) in enumerate(zip(texts, t.column("sha256").to_pylist())) if hashlib.sha256(x.encode()).hexdigest() != h]
        meta["bad_records"] = len(bad)
    return [json.loads(x) for x in texts], meta


def check(body: bytes, rows: int, sha: str) -> Tuple[bool, str]:
    try:
        docs, meta = unpack(body)
    except Exception as exc:  # noqa: BLE001
        return False, f"the file could not be read: {type(exc).__name__}: {exc}"[:200]
    if len(docs) != rows or meta.get("rows") != rows:
        return False, f"{len(docs)} rows read, {rows} written"
    if meta.get("bad_records"):
        return False, f"{meta['bad_records']} records differ from their own SHA-256"
    got = digest(docs)
    if got != sha:
        return False, "the records' SHA-256 differs from the one written"
    return True, "rows, every record's and the whole SHA-256 match" if meta.get("version", 1) >= 2 else "rows and SHA-256 match"


# --- targets ----------------------------------------------------------------------------------------------------------


class DirTarget:
    kind = "dir"

    def __init__(self, path: str) -> None:
        self.path = path

    def _p(self, key: str) -> str:
        return os.path.join(self.path, key)

    async def put(self, key: str, body: bytes) -> str:
        """Written once: a file already there under its name (the same records) is never replaced (exists())."""
        def w() -> None:
            p = self._p(key)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if os.path.exists(p):
                return
            tmp = f"{p}.{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp"  # this write's own: two writers never share one
            try:
                with open(tmp, "wb") as f:
                    f.write(body)
                    f.flush()
                    os.fsync(f.fileno())
                try:
                    os.link(tmp, p)  # fails if the name appeared meanwhile: never replaces a file
                except FileExistsError:
                    pass  # another run wrote that name first (the same records): its file is read back and checked
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

        await asyncio.to_thread(w)
        return self._p(key)

    async def get(self, key: str) -> bytes:
        def r() -> bytes:
            with open(self._p(key), "rb") as f:
                return f.read()

        return await asyncio.to_thread(r)

    async def exists(self, key: str) -> bool:
        return await asyncio.to_thread(os.path.exists, self._p(key))

    def describe(self) -> str:
        return f"the folder {self.path}"


class S3Target:
    kind = "s3"

    def __init__(self, bucket: str, prefix: str, endpoint: Optional[str]) -> None:
        self.bucket, self.prefix, self.endpoint = bucket, prefix.strip("/"), endpoint
        self._client = None

    def client(self):
        if self._client is None:
            import boto3  # not in requirements.txt: the owner installs it with an object store

            self._client = boto3.client("s3", endpoint_url=self.endpoint) if self.endpoint else boto3.client("s3")
        return self._client

    def _k(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    async def put(self, key: str, body: bytes) -> str:
        """Created only if absent (If-None-Match: *, Phase 3.1): an object already under that name (the same records'
        SHA-256) is kept as it is and read back and checked by the caller; never overwritten. An object store that
        cannot create conditionally is refused (an error), not written to unconditionally."""
        def w() -> None:
            for attempt in range(3):
                try:
                    self.client().put_object(Bucket=self.bucket, Key=self._k(key), Body=body, IfNoneMatch="*",
                                             Metadata={"sha256-file": hashlib.sha256(body).hexdigest()})
                    return
                except Exception as exc:  # noqa: BLE001
                    code, status = _s3_error(exc)
                    if code == "PreconditionFailed" or status == 412:
                        return  # already there: kept
                    if code == "ConditionalRequestConflict" or status == 409:
                        time.sleep(0.2 * (attempt + 1))  # another conditional write of that name at the same moment
                        continue
                    if code in ("NotImplemented", "InvalidArgument") or status == 501 or "IfNoneMatch" in str(exc):
                        raise RuntimeError(f"{self.describe()} cannot create an object only if it is absent (If-None-Match: *; "
                                           f"{type(exc).__name__}: {exc}); the archive is not written there, so no file can ever be "
                                           "overwritten: use an object store (or a boto3) that supports conditional writes") from exc
                    raise
            raise RuntimeError(f"{self._k(key)}: conditional writes kept conflicting; nothing written")

        await asyncio.to_thread(w)
        return f"s3://{self.bucket}/{self._k(key)}"

    async def get(self, key: str) -> bytes:
        r = await asyncio.to_thread(self.client().get_object, Bucket=self.bucket, Key=self._k(key))
        return await asyncio.to_thread(r["Body"].read)

    async def exists(self, key: str) -> bool:
        try:
            await asyncio.to_thread(self.client().head_object, Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception:  # noqa: BLE001 - not found (or not readable: then written again under the same name, the same bytes)
            return False

    def describe(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}" + (f" at {self.endpoint}" if self.endpoint else "")


def _s3_error(exc: Exception) -> Tuple[Optional[str], Optional[int]]:
    r = getattr(exc, "response", None) or {}
    return (r.get("Error") or {}).get("Code"), (r.get("ResponseMetadata") or {}).get("HTTPStatusCode")


class AtlasTarget:
    kind = "atlas"

    def __init__(self, store) -> None:
        self.store = store

    async def put(self, key: str, body: bytes) -> str:
        """Its chunks under its own name (the records' SHA-256): another version of the day is beside it, never deleted
        first. A name already complete is the same records: kept as it is."""
        if await self.exists(key):
            return f"archive_files:{key}"
        parts = [body[i: i + CHUNK] for i in range(0, len(body), CHUNK)] or [b""]
        for i, p in enumerate(parts):  # insert-only (Phase 3.1): a chunk already there is never replaced
            doc = {"_id": f"{key}#{i}", "key": key, "i": i, "n": len(parts), "data": p}
            if not await self.store.add_new("archive_files", doc):
                old = await self.store.get("archive_files", doc["_id"])
                if not old or bytes(old.get("data") or b"") != p or old.get("n") != len(parts):
                    raise FileExistsError(f"archive_files {doc['_id']} holds other bytes (an earlier write of {key}): kept as it is, "
                                          "never replaced; this version is not written")
        return f"archive_files:{key}"

    async def exists(self, key: str) -> bool:
        rows = await self.store.find("archive_files", {"key": key}, fields=("i", "n"))
        return bool(rows) and len(rows) == rows[0].get("n")

    async def get(self, key: str) -> bytes:
        rows = await self.store.find("archive_files", {"key": key}, sort=[("i", 1)])
        if not rows or len(rows) != rows[0].get("n"):
            raise FileNotFoundError(f"{key}: {len(rows)} of {rows[0].get('n') if rows else '?'} chunks")
        return b"".join(bytes(r["data"]) for r in rows)

    def describe(self) -> str:
        return "archive_files in the same database (compressed, not a second copy)"


def target_from(spec: str, store, endpoint: Optional[str] = None):
    spec = (spec or "off").strip()
    if spec.lower() in ("", "off", "none"):
        return None
    if spec.startswith("dir:"):
        return DirTarget(spec[4:])
    if spec.startswith("s3://"):
        rest = spec[5:]
        bucket, _, prefix = rest.partition("/")
        return S3Target(bucket, prefix or "tradeintel", endpoint)
    if spec == "atlas":
        return AtlasTarget(store)
    raise ValueError(f"TI_ARCHIVE is off, dir:/path, s3://bucket/prefix or atlas (not {spec!r})")


# --- the archiver -------------------------------------------------------------------------------------------------------


class Archiver:
    def __init__(self, store, settings: Optional[ArchiveSettings] = None, target=None) -> None:
        self.store = store
        self.cfg = settings or ArchiveSettings()
        self.target = target if target is not None else target_from(self.cfg.spec, store, self.cfg.s3_endpoint)
        self.status: Dict[str, Any] = {"last_run": None, "written": 0, "failed": 0, "deleted_days": 0, "last_error": None, "lease": None}
        self.owner = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._lease_rev: Optional[int] = None  # this archiver holds lease:archiver at this revision
        self._lease_t0 = (0.0, 0.0)  # (now given, monotonic) when taken: renewals count on from there

    # --- one run at a time (Phase 3.1, P0 7) ---------------------------------------------------------------------------

    def _t(self, now: float) -> float:
        n0, m0 = self._lease_t0
        return max(now, n0 + (time.monotonic() - m0)) if m0 else now

    async def _acquire(self, now: float) -> Optional[bool]:
        """True: taken now (release it after); False: this archiver holds it already; None: another run holds it."""
        if self._lease_rev is not None and await self._renew(now):
            return False
        cur = await self.store.get("archive_manifests", LEASE_ID)
        if cur and cur.get("owner") != self.owner and float(cur.get("until") or 0) > now:
            self.status["lease"] = f"another archive run ({cur.get('owner')}) holds it until {S.ist(float(cur['until'])).strftime('%H:%M:%S')}"
            return None
        rev = int((cur or {}).get("_rev") or 0) + 1
        doc = {"_id": LEASE_ID, "kind": "lease", "owner": self.owner, "until": now + LEASE_S, "at": now, "_rev": rev}
        if not await self.store.cas_put("archive_manifests", doc, cur.get("_rev") if cur else MISSING):
            self.status["lease"] = "another archive run took it at the same moment"
            return None
        self._lease_rev, self._lease_t0 = rev, (now, time.monotonic())
        self.status["lease"] = "held"
        return True

    async def _renew(self, now: float) -> bool:
        """The fence before a pointer move or a deletion: the lease renewed only if it is still this run's (its revision
        unchanged); False (and nothing more written) once another run took it."""
        if self._lease_rev is None:
            return False
        t = self._t(now)
        doc = {"_id": LEASE_ID, "kind": "lease", "owner": self.owner, "until": t + LEASE_S, "at": t, "_rev": self._lease_rev + 1}
        try:
            ok = await self.store.cas_put("archive_manifests", doc, self._lease_rev)
        except Exception as exc:  # noqa: BLE001 - cannot tell: treated as lost (nothing deleted or moved)
            self.status["last_error"] = f"the archive lease could not be renewed: {type(exc).__name__}: {exc}"[:300]
            ok = False
        if ok:
            self._lease_rev += 1
        else:
            self._lease_rev = None
            self.status["lease"] = "lost: another archive run took it; this run wrote nothing more"
        return ok

    async def _release(self) -> None:
        rev, self._lease_rev = self._lease_rev, None
        if rev is None:
            return
        try:
            await self.store.cas_put("archive_manifests", {"_id": LEASE_ID, "kind": "lease", "owner": None, "until": 0, "at": time.time(),
                                                           "_rev": rev + 1}, rev)
        except Exception:  # noqa: BLE001 - it runs out by itself
            pass
        self.status["lease"] = None

    @staticmethod
    def key(coll: str, day: str, sha: Optional[str] = None) -> str:
        """A file's name: version 2 has its records' SHA-256 in it (never overwritten); version 1 was <coll>/<day>."""
        return f"{coll}/{day}/{sha[:16]}.parquet" if sha else f"{coll}/{day}.parquet"

    @staticmethod
    def file_of(man: dict) -> str:
        return man.get("file_key") or Archiver.key(man["collection"], man["day"])

    async def _days(self, today: str) -> List[str]:
        """The recorded days (their day_summary rows) older than after_days."""
        cut = (date.fromisoformat(today) - timedelta(days=self.cfg.after_days)).isoformat()
        rows = await self.store.find("data_quality_events", {"kind": "day_summary", "day": {"$lt": cut}}, fields=("day",))
        return sorted({r["day"] for r in rows})

    async def run(self, now: float, limit: int = MAX_PER_RUN) -> List[dict]:
        """Archives up to `limit` (collection, day) files not archived yet, then applies the retention (if set)."""
        if self.target is None:
            return []
        mine = await self._acquire(now)
        if mine is None:
            return []  # another run archives now (status["lease"] says which)
        try:
            self.status["last_run"] = now
            done: List[dict] = []
            have = {m["_id"] for m in await self.store.find("archive_manifests", {"verified": True}, fields=("_id",))}  # the days' pointers among them
            for day in await self._days(S.day_of(now)):
                for coll in ARCHIVABLE:
                    if len(done) >= limit or self._lease_rev is None:
                        break
                    if f"arc:{coll}:{day}" in have:
                        continue
                    done.append(await self._archive(coll, day, now))
            if self.cfg.retention_days and self._lease_rev is not None:
                await self._retention(now)
            return done
        finally:
            if mine:
                await self._release()

    async def archive(self, coll: str, day: str, now: float) -> dict:
        """One (collection, day) archived, under the archive lease."""
        mine = await self._acquire(now)
        if mine is None:
            return {"_id": f"arc:{coll}:{day}", "collection": coll, "day": day, "verified": False, "error": self.status["lease"]}
        try:
            return await self._archive(coll, day, now)
        finally:
            if mine:
                await self._release()

    async def _archive(self, coll: str, day: str, now: float) -> dict:
        """The day's records as a new file version (its name from their SHA-256: never over another file), read back
        and checked; its own manifest written once; the day's pointer (arc:<coll>:<day>) moved to it only when it is
        verified (a failed write never replaces a verified version)."""
        mid = f"arc:{coll}:{day}"
        docs = await self.store.find(coll, {"day": day})
        raw_bytes = sum(len(canonical(d)) for d in docs)
        sha = digest(docs)
        cur = await self.store.get("archive_manifests", mid)
        if cur and cur.get("verified") and cur.get("sha256") == sha:
            return cur  # the same records are archived and verified already
        vid = f"{mid}:{sha[:16]}"
        man: Dict[str, Any] = {"_id": vid, "collection": coll, "day": day, "rows": len(docs), "raw_mb": round(raw_bytes / 1e6, 3), "created_at": now,
                               "target": self.target.kind, "verified": False, "sha256": sha, "file_key": self.key(coll, day, sha), "format_version": VERSION,
                               "kind": "version"}
        try:
            body, meta = await asyncio.to_thread(pack, coll, day, docs)
            where = await self.target.put(man["file_key"], body)
            back = await self.target.get(man["file_key"])
            ok, why = await asyncio.to_thread(check, back, len(docs), meta["sha256"])
            man.update({"bytes": len(back), "file_sha256": hashlib.sha256(back).hexdigest(), "where": where,
                        "verified": ok, "check": why, "ratio": round(raw_bytes / len(back), 2) if back else None})
            self.status["written" if ok else "failed"] += 1
        except Exception as exc:  # noqa: BLE001
            man.update({"error": f"{type(exc).__name__}: {exc}"[:300]})
            self.status["failed"] += 1
            self.status["last_error"] = man["error"]
            logger.warning("trade intelligence archive %s %s: %s", coll, day, exc)
        if not await self.store.add_new("archive_manifests", man):  # this version was written before (an earlier failed check): kept, this try apart
            man["_id"] = f"{vid}:{int(now * 1000)}"
            await self.store.add_new("archive_manifests", man)
        if not await self._renew(now):  # the fence: a run that lost the lease moves no pointer (its version stays listed apart)
            self.status["last_error"] = f"{mid}: the archive lease was lost; this version kept apart ({man['_id']})"
            return man
        for _ in range(3):  # every pointer write a compare-and-swap over the pointer read (Phase 3.1): never over another run's
            versions = list((cur or {}).get("versions") or ([cur["_id"]] if cur and cur.get("verified") else []))
            if man["_id"] not in versions:
                versions.append(man["_id"])
            rev = int((cur or {}).get("_rev") or 0) + 1
            if man["verified"]:
                new = {**man, "_id": mid, "kind": "day", "version_id": man["_id"], "versions": versions, "_rev": rev,
                       "previous": (cur.get("version_id") or cur["_id"]) if cur and cur.get("verified") else None}
            elif cur:  # the verified version (if any) stays the day's; this failed try is listed
                new = {**cur, "versions": versions, "last_failed": man["_id"], "_rev": rev}
            else:
                new = {"_id": mid, "kind": "day", "collection": coll, "day": day, "verified": False, "versions": versions, "_rev": rev,
                       "last_failed": man["_id"], "created_at": now, "rows": len(docs), "target": self.target.kind}
            if await self.store.cas_put("archive_manifests", new, cur.get("_rev") if cur else MISSING):
                return new if man["verified"] else man
            cur = await self.store.get("archive_manifests", mid)  # another writer moved it meanwhile: read again
            if man["verified"] and cur and cur.get("verified") and cur.get("sha256") == sha:
                return cur  # the same records verified by the other writer
            if man["verified"] and cur and cur.get("verified"):
                # another run moved it to a verified version meanwhile: that stays the day's; this one is listed in its own manifest
                self.status["last_error"] = f"{mid}: moved by another run meanwhile; this version kept apart ({man['_id']})"
                return man
        self.status["last_error"] = f"{mid}: the day's pointer kept changing; this version kept apart ({man['_id']})"
        return man

    async def read(self, coll: str, day: str) -> Tuple[List[dict], dict]:
        """A day's archived records, checked against their manifest."""
        man = await self.store.get("archive_manifests", f"arc:{coll}:{day}")
        if not man or not man.get("verified"):
            raise FileNotFoundError(f"no verified archive of {coll} on {day}")
        body = await self.target.get(self.file_of(man))
        ok, why = check(body, man["rows"], man["sha256"])
        if not ok:
            raise ValueError(f"the archive of {coll} on {day} fails its check: {why}")
        docs, _ = unpack(body)
        return docs, man

    async def retention(self, now: float) -> List[dict]:
        """Deletes from the database the retention collections' records of days older than retention_days, only for a
        day whose archive was verified and reads back and checks again now (under the archive lease)."""
        if not self.cfg.retention_days or self.target is None:
            return []
        mine = await self._acquire(now)
        if mine is None:
            return []
        try:
            return await self._retention(now)
        finally:
            if mine:
                await self._release()

    async def _retention(self, now: float) -> List[dict]:
        if not self.cfg.retention_days or self.target is None:
            return []
        cut = (date.fromisoformat(S.day_of(now)) - timedelta(days=self.cfg.retention_days)).isoformat()
        out: List[dict] = []
        mans = await self.store.find("archive_manifests", {"verified": True, "day": {"$lt": cut}})
        for man in mans:
            if man.get("kind") == "version" or man["collection"] not in self.cfg.retention_collections or man.get("deleted_at"):
                continue  # only a day's pointer (its latest verified version) is acted on
            try:
                body = await self.target.get(self.file_of(man))
                ok, why = await asyncio.to_thread(check, body, man["rows"], man["sha256"])
                if not ok:
                    await self._dq(now, "archive_check_failed", f"{man['collection']} {man['day']}: {why}; nothing deleted", {"manifest": man["_id"]})
                    continue
                archived, _ = await asyncio.to_thread(unpack, body)
                ids = [d.get("_id") for d in archived if d.get("_id") is not None]
                if len(ids) != man["rows"] or len(set(ids)) != len(ids):
                    await self._dq(now, "archive_check_failed", f"{man['collection']} {man['day']}: the file's record ids do not match its rows; nothing deleted",
                                   {"manifest": man["_id"]})
                    continue
                now_docs = await self.store.find(man["collection"], {"day": man["day"]})
                # only the records still in the database exactly as archived (by id and whole content, Phase 3.1): one
                # written or changed since stays, and each is deleted with a condition on the content read here
                arch = {d.get("_id"): canonical(d) for d in archived}
                same = [d for d in now_docs if d.get("_id") in arch and canonical(d) == arch[d["_id"]]]
                ids = [d["_id"] for d in same]
                if man.get("deleting") and not man.get("deleted_at"):
                    why = f"{why}; an interrupted deletion carried on ({len(ids)} archived records were still in the database)"
                elif len(now_docs) != man["rows"] or digest(now_docs) != man["sha256"]:
                    # the database holds records the file does not (written after it): archived again, deleted on a later run
                    await self._dq(now, "archive_stale", f"{man['collection']} {man['day']}: {len(now_docs)} records in the database, {man['rows']} "
                                   "in the archive; archived again, nothing deleted", {"manifest": man["_id"]})
                    await self._archive(man["collection"], man["day"], now)
                    continue
                # only the records in the verified file, by their ids (never "the whole day": a record written after the
                # check stays), in chunks
                # the checkpoint first: an interrupted deletion is seen (deleting without deleted_at) and carried on by id
                done_before = int((man.get("deleting") or {}).get("deleted") or 0)
                if not await self._renew(now):  # the fence: a run that lost the lease deletes nothing
                    break
                await self.store.merge("archive_manifests", man["_id"], {"deleting": {"started_at": (man.get("deleting") or {}).get("started_at") or now,
                                                                                      "ids": len(ids), "deleted": done_before, "version_id": man.get("version_id")}})
                n = 0
                lost = False
                for i in range(0, len(same), DELETE_CHUNK):
                    if i and not await self._renew(now):
                        lost = True
                        break
                    n += await self.store.delete_exact(man["collection"], same[i: i + DELETE_CHUNK])
                    await self.store.merge("archive_manifests", man["_id"], {"deleting.deleted": done_before + n, "deleting.at": time.time()})
                if lost:  # the checkpoint stays (deleting without deleted_at): the run holding the lease carries it on
                    self.status["last_error"] = f"retention {man['_id']}: the archive lease was lost after {n} records; carried on by the next run"
                    break
                n += done_before
                left = await self.store.count(man["collection"], {"day": man["day"]})
                await self.store.merge("archive_manifests", man["_id"], {"deleted_at": now, "deleted_rows": n, "recheck": why, "left_in_db": left})
                if n - done_before != len(ids) or left:
                    await self._dq(now, "archive_delete_partial", f"{man['collection']} {man['day']}: {n - done_before} of the {len(ids)} archived records deleted; "
                                   f"{left} records of that day are still in the database (written after the archive, or changed): kept",
                                   {"manifest": man["_id"], "deleted": n, "archived": len(ids), "left": left})
                await self._dq(now, "archive_deleted", f"{n} {man['collection']} records of {man['day']} deleted from the database after their archive "
                               f"was read back and checked ({why}); the retention is {self.cfg.retention_days} days", {"manifest": man["_id"], "rows": n})
                self.status["deleted_days"] += 1
                out.append({"collection": man["collection"], "day": man["day"], "deleted": n})
            except Exception as exc:  # noqa: BLE001
                self.status["last_error"] = f"retention {man['_id']}: {type(exc).__name__}: {exc}"[:300]
        return out

    async def restore(self, coll: str, day: str, now: float, apply: bool = False) -> dict:
        """A day's archived records back into the database: the verified file read and checked, then (apply=True) only
        the records missing from the database are added (never over one there), then the day in the database checked
        against the manifest (the same records, the same SHA-256). apply=False says what it would do."""
        docs, man = await self.read(coll, day)
        have = {d["_id"] for d in await self.store.find(coll, {"day": day}, fields=("_id",))}
        missing = [d for d in docs if d.get("_id") not in have]
        added = 0
        if apply:
            mine = await self._acquire(now)  # never while a retention run deletes that day
            if mine is None:
                raise ValueError(f"an archive run holds the archive now ({self.status['lease']}): restore again after it")
            try:
                for d in missing:
                    added += 1 if await self.store.add_new(coll, d) else 0
            finally:
                if mine:
                    await self._release()
        now_docs = await self.store.find(coll, {"day": day})
        same = len(now_docs) == man["rows"] and digest(now_docs) == man["sha256"]
        out = {"collection": coll, "day": day, "archived": len(docs), "in_db_before": len(have), "missing": len(missing), "added": added,
               "applied": apply, "matches_manifest": same, "version_id": man.get("version_id") or man["_id"],
               "note": None if same else "the database's records of that day differ from the archive (more records, or ones changed since): "
                                          "nothing was overwritten"}
        if apply:
            await self._dq(now, "archive_restored", f"{added} {coll} records of {day} restored from the archive; the day "
                           + ("matches its manifest" if same else "differs from its manifest (nothing overwritten)"), {"manifest": man["_id"], **out})
        return out

    async def _dq(self, now: float, kind: str, text: str, data: dict) -> None:
        try:
            await self.store.put("data_quality_events", {"_id": f"dq:{kind}:{data.get('manifest')}:{int(now)}", "day": S.day_of(now), "at": now,
                                                         "time": S.ist(now).strftime("%H:%M:%S"), "kind": kind, "text": text, "data": data})
        except Exception:  # noqa: BLE001
            pass

    def out(self) -> dict:
        return {**self.cfg.out(), "where": self.target.describe() if self.target else None, **self.status}
