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

Deleting from the database never happens by default. Only with TI_RETENTION_DAYS set (the owner's retention policy),
only the collections in TI_RETENTION_COLLECTIONS (by default the raw series; never trades, signals, events, versions,
days or analyses), only days older than it, and only when the day's file was verified when written and is read back
and checked again right before the deletion. Each deletion is a data_quality_events row.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import time
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from . import snapshot as S
from .durable import CRITICAL
from .store import RAW, clean

logger = logging.getLogger("tradeintel.archive")
VERSION = 1
ARCHIVABLE = RAW + ("market_snapshots",)
# what a retention policy may delete when it names no collections: the raw market series, never a trade's own marks
# (option_quote_history) or the market snapshots the trades' decision records point to
RETENTION_DEFAULT = tuple(c for c in RAW if c != "option_quote_history")
CHUNK = 8 * 1024 * 1024  # archive_files: one document a chunk (MongoDB documents hold at most 16 MB)
MAX_PER_RUN = 12  # (collection, day) files a run, so the recorder's loop is never held long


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
            "format": "one row a record: _id, at, doc (the record's JSON)"}
    table = pa.table({"_id": pa.array([str(d.get("_id")) for d in docs], pa.string()),
                      "at": pa.array([float(d["at"]) if isinstance(d.get("at"), (int, float)) else None for d in docs], pa.float64()),
                      "doc": pa.array([canonical(d) for d in docs], pa.string())})
    table = table.replace_schema_metadata({b"tradeintel_archive": json.dumps(meta).encode()})
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=9)
    return buf.getvalue(), meta


def unpack(body: bytes) -> Tuple[List[dict], dict]:
    import pyarrow.parquet as pq

    t = pq.read_table(io.BytesIO(body))
    meta = json.loads((t.schema.metadata or {}).get(b"tradeintel_archive", b"{}"))
    return [json.loads(x) for x in t.column("doc").to_pylist()], meta


def check(body: bytes, rows: int, sha: str) -> Tuple[bool, str]:
    try:
        docs, meta = unpack(body)
    except Exception as exc:  # noqa: BLE001
        return False, f"the file could not be read: {type(exc).__name__}: {exc}"[:200]
    if len(docs) != rows or meta.get("rows") != rows:
        return False, f"{len(docs)} rows read, {rows} written"
    got = digest(docs)
    if got != sha:
        return False, "the records' SHA-256 differs from the one written"
    return True, "rows and SHA-256 match"


# --- targets ----------------------------------------------------------------------------------------------------------


class DirTarget:
    kind = "dir"

    def __init__(self, path: str) -> None:
        self.path = path

    def _p(self, key: str) -> str:
        return os.path.join(self.path, key)

    async def put(self, key: str, body: bytes) -> str:
        def w() -> None:
            p = self._p(key)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p + ".tmp", "wb") as f:
                f.write(body)
                f.flush()
                os.fsync(f.fileno())
            os.replace(p + ".tmp", p)

        await asyncio.to_thread(w)
        return self._p(key)

    async def get(self, key: str) -> bytes:
        def r() -> bytes:
            with open(self._p(key), "rb") as f:
                return f.read()

        return await asyncio.to_thread(r)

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
        await asyncio.to_thread(self.client().put_object, Bucket=self.bucket, Key=self._k(key), Body=body,
                                Metadata={"sha256-file": hashlib.sha256(body).hexdigest()})
        return f"s3://{self.bucket}/{self._k(key)}"

    async def get(self, key: str) -> bytes:
        r = await asyncio.to_thread(self.client().get_object, Bucket=self.bucket, Key=self._k(key))
        return await asyncio.to_thread(r["Body"].read)

    def describe(self) -> str:
        return f"s3://{self.bucket}/{self.prefix}" + (f" at {self.endpoint}" if self.endpoint else "")


class AtlasTarget:
    kind = "atlas"

    def __init__(self, store) -> None:
        self.store = store

    async def put(self, key: str, body: bytes) -> str:
        parts = [body[i: i + CHUNK] for i in range(0, len(body), CHUNK)] or [b""]
        await self.store.delete_many("archive_files", {"key": key})  # an earlier file of the same day: its chunks go first
        await self.store.put_many("archive_files", [{"_id": f"{key}#{i}", "key": key, "i": i, "n": len(parts), "data": p} for i, p in enumerate(parts)])
        return f"archive_files:{key}"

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
        self.status: Dict[str, Any] = {"last_run": None, "written": 0, "failed": 0, "deleted_days": 0, "last_error": None}

    @staticmethod
    def key(coll: str, day: str) -> str:
        return f"{coll}/{day}.parquet"

    async def _days(self, today: str) -> List[str]:
        """The recorded days (their day_summary rows) older than after_days."""
        cut = (date.fromisoformat(today) - timedelta(days=self.cfg.after_days)).isoformat()
        rows = await self.store.find("data_quality_events", {"kind": "day_summary", "day": {"$lt": cut}}, fields=("day",))
        return sorted({r["day"] for r in rows})

    async def run(self, now: float, limit: int = MAX_PER_RUN) -> List[dict]:
        """Archives up to `limit` (collection, day) files not archived yet, then applies the retention (if set)."""
        if self.target is None:
            return []
        self.status["last_run"] = now
        done: List[dict] = []
        have = {m["_id"] for m in await self.store.find("archive_manifests", {"verified": True}, fields=("_id",))}
        for day in await self._days(S.day_of(now)):
            for coll in ARCHIVABLE:
                if len(done) >= limit:
                    break
                if f"arc:{coll}:{day}" in have:
                    continue
                done.append(await self.archive(coll, day, now))
        if self.cfg.retention_days:
            await self.retention(now)
        return done

    async def archive(self, coll: str, day: str, now: float) -> dict:
        mid = f"arc:{coll}:{day}"
        docs = await self.store.find(coll, {"day": day})
        raw_bytes = sum(len(canonical(d)) for d in docs)
        man: Dict[str, Any] = {"_id": mid, "collection": coll, "day": day, "rows": len(docs), "raw_mb": round(raw_bytes / 1e6, 3), "created_at": now,
                               "target": self.target.kind, "verified": False}
        try:
            body, meta = await asyncio.to_thread(pack, coll, day, docs)
            where = await self.target.put(self.key(coll, day), body)
            back = await self.target.get(self.key(coll, day))
            ok, why = await asyncio.to_thread(check, back, len(docs), meta["sha256"])
            man.update({"bytes": len(body), "sha256": meta["sha256"], "file_sha256": hashlib.sha256(body).hexdigest(), "where": where,
                        "verified": ok, "check": why, "ratio": round(raw_bytes / len(body), 2) if body else None})
            self.status["written" if ok else "failed"] += 1
        except Exception as exc:  # noqa: BLE001
            man.update({"error": f"{type(exc).__name__}: {exc}"[:300]})
            self.status["failed"] += 1
            self.status["last_error"] = man["error"]
            logger.warning("trade intelligence archive %s %s: %s", coll, day, exc)
        await self.store.put("archive_manifests", man)
        return man

    async def read(self, coll: str, day: str) -> Tuple[List[dict], dict]:
        """A day's archived records, checked against their manifest."""
        man = await self.store.get("archive_manifests", f"arc:{coll}:{day}")
        if not man or not man.get("verified"):
            raise FileNotFoundError(f"no verified archive of {coll} on {day}")
        body = await self.target.get(self.key(coll, day))
        ok, why = check(body, man["rows"], man["sha256"])
        if not ok:
            raise ValueError(f"the archive of {coll} on {day} fails its check: {why}")
        docs, _ = unpack(body)
        return docs, man

    async def retention(self, now: float) -> List[dict]:
        """Deletes from the database the retention collections' records of days older than retention_days, only for a
        day whose archive was verified and reads back and checks again now."""
        if not self.cfg.retention_days or self.target is None:
            return []
        cut = (date.fromisoformat(S.day_of(now)) - timedelta(days=self.cfg.retention_days)).isoformat()
        out: List[dict] = []
        mans = await self.store.find("archive_manifests", {"verified": True, "day": {"$lt": cut}})
        for man in mans:
            if man["collection"] not in self.cfg.retention_collections or man.get("deleted_at"):
                continue
            try:
                body = await self.target.get(self.key(man["collection"], man["day"]))
                ok, why = await asyncio.to_thread(check, body, man["rows"], man["sha256"])
                if not ok:
                    await self._dq(now, "archive_check_failed", f"{man['collection']} {man['day']}: {why}; nothing deleted", {"manifest": man["_id"]})
                    continue
                now_docs = await self.store.find(man["collection"], {"day": man["day"]})
                if len(now_docs) != man["rows"] or digest(now_docs) != man["sha256"]:
                    # the database holds records the file does not (written after it): archived again, deleted on a later run
                    await self._dq(now, "archive_stale", f"{man['collection']} {man['day']}: {len(now_docs)} records in the database, {man['rows']} "
                                   "in the archive; archived again, nothing deleted", {"manifest": man["_id"]})
                    await self.archive(man["collection"], man["day"], now)
                    continue
                n = await self.store.delete_many(man["collection"], {"day": man["day"]})
                await self.store.merge("archive_manifests", man["_id"], {"deleted_at": now, "deleted_rows": n, "recheck": why})
                await self._dq(now, "archive_deleted", f"{n} {man['collection']} records of {man['day']} deleted from the database after their archive "
                               f"was read back and checked ({why}); the retention is {self.cfg.retention_days} days", {"manifest": man["_id"], "rows": n})
                self.status["deleted_days"] += 1
                out.append({"collection": man["collection"], "day": man["day"], "deleted": n})
            except Exception as exc:  # noqa: BLE001
                self.status["last_error"] = f"retention {man['_id']}: {type(exc).__name__}: {exc}"[:300]
        return out

    async def _dq(self, now: float, kind: str, text: str, data: dict) -> None:
        try:
            await self.store.put("data_quality_events", {"_id": f"dq:{kind}:{data.get('manifest')}:{int(now)}", "day": S.day_of(now), "at": now,
                                                         "time": S.ist(now).strftime("%H:%M:%S"), "kind": kind, "text": text, "data": data})
        except Exception:  # noqa: BLE001
            pass

    def out(self) -> dict:
        return {**self.cfg.out(), "where": self.target.describe() if self.target else None, **self.status}
