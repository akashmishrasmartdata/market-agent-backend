"""
Where trade intelligence is kept: MongoDB Atlas (the server's database), one collection a kind of record, with the
indexes its reads use. Every write is keyed by a stable _id (an upsert), so a retry, a restart or a second instance
writes the same document again instead of a duplicate. Nothing here deletes a record: trade history, decisions,
strategy versions and training features are kept for good (the owner's rule); only the raw high-frequency series
may be deleted, by archive.py, after a verified archive and only with the owner's retention setting (TI_RETENTION_DAYS,
off by default).

MemoryStore is the same interface in memory, for tests.
"""

from __future__ import annotations

import copy
import logging
import math
import re
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger("tradeintel.store")

# collection -> the indexes beyond _id: [(fields, unique)]
COLLECTIONS: Dict[str, List[Tuple[Tuple[Tuple[str, int], ...], bool]]] = {
    "strategy_versions": [((("sid", 1), ("version", 1)), False)],
    "strategy_trade_history": [((("day", 1), ("sid", 1)), False), ((("sid", 1), ("entry_at", 1)), False), ((("entry_at", 1),), False)],
    "trade_legs": [((("trade_id", 1),), False), ((("day", 1), ("sid", 1)), False)],
    "trade_events": [((("trade_id", 1), ("at", 1)), False), ((("day", 1), ("sid", 1)), False)],
    "strategy_signals": [((("day", 1), ("sid", 1)), False), ((("at", 1),), False)],
    "rejected_signals": [((("day", 1), ("sid", 1)), False), ((("at", 1),), False)],
    "market_snapshots": [((("at", 1),), False), ((("day", 1), ("at", 1)), False)],
    "market_breadth_snapshots": [((("day", 1), ("at", 1)), False)],
    "constituent_snapshots": [((("day", 1), ("at", 1)), False)],
    "sector_snapshots": [((("day", 1), ("at", 1)), False)],
    "indicator_snapshots": [((("day", 1), ("at", 1)), False)],
    "intelligence_snapshots": [((("day", 1), ("at", 1)), False)],
    "option_chain_history": [((("day", 1), ("kind", 1), ("at", 1)), False), ((("expiry", 1), ("at", 1)), False)],
    "option_quote_history": [((("trade_id", 1), ("at", 1)), False), ((("day", 1),), False)],
    "market_regime_history": [((("day", 1), ("at", 1)), False)],
    "news_sentiment_history": [((("day", 1), ("at", 1)), False), ((("kind", 1), ("at", 1)), False)],
    "global_market_history": [((("day", 1), ("at", 1)), False)],
    "trade_learning_records": [((("day", 1), ("sid", 1)), False)],
    "daily_strategy_metrics": [((("day", 1), ("sid", 1)), False), ((("sid", 1), ("day", 1)), False)],
    "strategy_evaluations": [((("day", 1), ("sid", 1)), False), ((("kind", 1), ("day", 1)), False)],  # each look's outcome, counted (note_evaluation)
    "dataset_rows": [((("dataset_id", 1), ("part", 1)), False)],  # a frozen dataset's exact rows (analytics.freeze)
    "strategy_predictions": [((("day", 1), ("sid", 1)), False)],
    "ml_dataset_versions": [((("created_at", 1),), False)],
    "ml_model_versions": [((("created_at", 1),), False)],
    "data_quality_events": [((("day", 1), ("at", 1)), False), ((("kind", 1), ("at", 1)), False)],
    "shadow_signals": [((("day", 1), ("sid", 1)), False)],  # SHADOW mode (hypothetical: never a paper trade or in any book's P&L)
    "shadow_trades": [((("day", 1), ("sid", 1)), False), ((("sid", 1), ("entry_at", 1)), False)],
    "archive_manifests": [((("collection", 1), ("day", 1)), False), ((("day", 1),), False)],  # archive.py
    "archive_files": [((("key", 1), ("i", 1)), False)],
}
RAW = ("constituent_snapshots", "option_chain_history", "option_quote_history", "indicator_snapshots", "intelligence_snapshots",
       "market_regime_history", "global_market_history", "news_sentiment_history", "market_breadth_snapshots", "sector_snapshots")


MISSING = object()  # cas_put: no record stored yet


def _rev_filter(doc: dict) -> dict:
    if "_rev" not in doc:
        return {"_id": doc["_id"]}
    return {"_id": doc["_id"], "$or": [{"_rev": {"$exists": False}}, {"_rev": {"$lte": doc["_rev"]}}]}


def rev_of(doc: Optional[dict]) -> Any:
    """The stored revision to expect in cas_put (MISSING when there is no record)."""
    if doc is None:
        return MISSING
    return doc.get("_rev")


def clean(x: Any) -> Any:
    """A value MongoDB keeps as it is: finite floats (NaN / inf -> None), dates as ISO text, tuples as lists."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (date, datetime)):
        return x.isoformat()
    if hasattr(x, "item") and callable(x.item):  # a numpy scalar
        try:
            return clean(x.item())
        except Exception:  # noqa: BLE001
            return None
    return x


class MongoStore:
    """The collections on the server's MongoDB (app/db.py)."""

    def __init__(self) -> None:
        self._ready = False

    def coll(self, name: str):
        from .. import db

        if name not in COLLECTIONS:
            raise KeyError(f"no trade intelligence collection {name!r}")
        return db.mongo().coll(name)

    async def ensure(self) -> None:
        """The indexes (once a process)."""
        if self._ready:
            return
        for name, idx in COLLECTIONS.items():
            for fields, unique in idx:
                await self.coll(name).create_index(list(fields), unique=unique, name="_".join(f for f, _ in fields))
        self._ready = True

    async def put(self, name: str, doc: dict) -> bool:
        """Writes the whole record. A record with a revision (_rev) never replaces a newer revision of itself (a late
        retry or a log replayed): False then, and nothing is written."""
        from pymongo.errors import DuplicateKeyError

        try:
            await self.coll(name).replace_one(_rev_filter(doc), clean(doc), upsert=True)
            return True
        except DuplicateKeyError:
            if "_rev" in doc:
                return False  # a newer revision is there
            raise

    async def put_many(self, name: str, docs: Sequence[dict]) -> int:
        if not docs:
            return 0
        from pymongo import ReplaceOne
        from pymongo.errors import BulkWriteError

        try:
            res = await self.coll(name).bulk_write([ReplaceOne(_rev_filter(d), clean(d), upsert=True) for d in docs], ordered=False)
            return res.upserted_count + res.modified_count
        except BulkWriteError as exc:
            errs = exc.details.get("writeErrors") or []
            if any(e.get("code") != 11000 for e in errs):
                raise
            d = exc.details
            return int(d.get("nUpserted", 0)) + int(d.get("nModified", 0))  # the rest: newer revisions there

    async def cas_put(self, name: str, doc: dict, expect: Any) -> bool:
        """Writes the whole record only if the stored one is still the one read (its _rev == expect; MISSING: none
        stored): a read-merge-write that another writer changed in between is not lost (the caller reads again)."""
        from pymongo.errors import DuplicateKeyError

        c = self.coll(name)
        if expect is MISSING:
            try:
                await c.insert_one(clean(doc))
                return True
            except DuplicateKeyError:
                return False
        filt = {"_id": doc["_id"], "_rev": expect} if expect is not None else {"_id": doc["_id"], "_rev": {"$exists": False}}
        res = await c.replace_one(filt, clean(doc))
        return res.matched_count == 1

    async def add_new(self, name: str, doc: dict) -> bool:
        """Writes `doc` only when its _id is not there yet (an immutable record): True when written."""
        res = await self.coll(name).update_one({"_id": doc["_id"]}, {"$setOnInsert": clean(doc)}, upsert=True)
        return res.upserted_id is not None

    async def merge(self, name: str, _id: str, fields: dict) -> None:
        await self.coll(name).update_one({"_id": _id}, {"$set": clean(fields)}, upsert=True)

    async def get(self, name: str, _id: str) -> Optional[dict]:
        return await self.coll(name).find_one({"_id": _id})

    async def delete_many(self, name: str, filt: dict) -> int:
        """archive.py only (a verified archive and the owner's retention setting)."""
        if not filt:
            raise ValueError("delete_many needs a filter")
        res = await self.coll(name).delete_many(filt)
        return res.deleted_count

    async def delete_exact(self, name: str, docs: Sequence[dict]) -> int:
        """Deletes each record only while it is stored exactly as given (as read: every field the same, in the same
        order, none added or removed): one changed, rewritten or replaced since it was read stays (Phase 3.1, P0 7).
        archive.py's retention only."""
        if not docs:
            return 0
        from pymongo import DeleteOne

        ops = [DeleteOne({"_id": d["_id"], "$expr": {"$eq": ["$$ROOT", {"$literal": d}]}}) for d in docs if d.get("_id") is not None]
        if not ops:
            return 0
        res = await self.coll(name).bulk_write(ops, ordered=False)
        return res.deleted_count

    async def find(self, name: str, filt: Optional[dict] = None, sort: Optional[List[Tuple[str, int]]] = None, limit: int = 0,
                   fields: Optional[Sequence[str]] = None) -> List[dict]:
        cur = self.coll(name).find(filt or {}, projection=({f: 1 for f in fields} if fields else None))
        if sort:
            cur = cur.sort(sort)
        if limit:
            cur = cur.limit(limit)
        return [d async for d in cur]

    async def count(self, name: str, filt: Optional[dict] = None) -> int:
        return await self.coll(name).count_documents(filt or {})

    async def stats(self) -> dict:
        """The database's size and each collection's (MB), for the storage report."""
        from .. import db

        d = db.mongo().db
        s = await d.command("dbStats", scale=1)
        out = {"data_mb": round(s.get("dataSize", 0) / 1e6, 2), "storage_mb": round(s.get("storageSize", 0) / 1e6, 2),
               "index_mb": round(s.get("indexSize", 0) / 1e6, 2), "collections": {}}
        have = set(await d.list_collection_names())
        for name in COLLECTIONS:
            if name in have:
                c = await d.command("collStats", name, scale=1)
                out["collections"][name] = {"count": c.get("count", 0), "data_mb": round(c.get("size", 0) / 1e6, 3),
                                            "storage_mb": round(c.get("storageSize", 0) / 1e6, 3)}
        return out

    async def drop_all(self) -> None:
        """Tests only (the test database): every collection of this store."""
        for name in COLLECTIONS:
            await self.coll(name).drop()
        self._ready = False


def _get(doc: dict, path: str) -> Any:
    cur: Any = doc
    for p in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(p)
    return cur


def _match(doc: dict, filt: dict) -> bool:
    for k, cond in filt.items():
        v = _get(doc, k)
        if isinstance(cond, dict) and any(str(x).startswith("$") for x in cond):
            for op, arg in cond.items():
                if op == "$gte" and not (v is not None and v >= arg):
                    return False
                if op == "$gt" and not (v is not None and v > arg):
                    return False
                if op == "$lte" and not (v is not None and v <= arg):
                    return False
                if op == "$lt" and not (v is not None and v < arg):
                    return False
                if op == "$in" and v not in arg:
                    return False
                if op == "$ne" and v == arg:
                    return False
                if op == "$exists" and (v is not None) != bool(arg):
                    return False
                if op == "$regex" and not (isinstance(v, str) and re.search(arg, v)):
                    return False
        elif v != cond:
            return False
    return True


class MemoryStore:
    """The same interface in memory (tests)."""

    def __init__(self) -> None:
        self.d: Dict[str, Dict[str, dict]] = {n: {} for n in COLLECTIONS}
        self.fail: Optional[str] = None  # a collection whose writes raise (a failing database)
        self.writes = 0

    def _w(self, name: str) -> None:
        if name not in self.d:
            raise KeyError(f"no trade intelligence collection {name!r}")
        if self.fail in (name, "*"):
            raise RuntimeError(f"the database refused the write to {name}")
        self.writes += 1

    async def ensure(self) -> None:
        return None

    async def put(self, name: str, doc: dict) -> bool:
        self._w(name)
        cur = self.d[name].get(doc["_id"])
        if cur is not None and "_rev" in doc and cur.get("_rev") is not None and cur["_rev"] > doc["_rev"]:
            return False  # a newer revision is there
        self.d[name][doc["_id"]] = copy.deepcopy(clean(doc))
        return True

    async def put_many(self, name: str, docs: Sequence[dict]) -> int:
        n = 0
        for d in docs:
            n += 1 if await self.put(name, d) else 0
        return n

    async def cas_put(self, name: str, doc: dict, expect: Any) -> bool:
        self._w(name)
        cur = self.d[name].get(doc["_id"])
        if expect is MISSING:
            if cur is not None:
                return False
        elif cur is None or cur.get("_rev") != expect:
            return False
        self.d[name][doc["_id"]] = copy.deepcopy(clean(doc))
        return True

    async def add_new(self, name: str, doc: dict) -> bool:
        self._w(name)
        if doc["_id"] in self.d[name]:
            return False
        self.d[name][doc["_id"]] = copy.deepcopy(clean(doc))
        return True

    async def merge(self, name: str, _id: str, fields: dict) -> None:
        self._w(name)
        cur = self.d[name].setdefault(_id, {"_id": _id})
        for k, v in copy.deepcopy(clean(fields)).items():  # "a.b" sets a nested field, as MongoDB's $set does
            parts = k.split(".")
            node = cur
            for p_ in parts[:-1]:
                if not isinstance(node.get(p_), dict):
                    node[p_] = {}
                node = node[p_]
            node[parts[-1]] = v

    async def get(self, name: str, _id: str) -> Optional[dict]:
        return copy.deepcopy(self.d[name].get(_id))

    async def delete_many(self, name: str, filt: dict) -> int:
        if not filt:
            raise ValueError("delete_many needs a filter")
        self._w(name)
        gone = [k for k, v in self.d[name].items() if _match(v, filt)]
        for k in gone:
            del self.d[name][k]
        return len(gone)

    async def delete_exact(self, name: str, docs: Sequence[dict]) -> int:
        self._w(name)
        n = 0
        for d in docs:
            if d.get("_id") is not None and d["_id"] in self.d[name] and self.d[name][d["_id"]] == clean(d):
                del self.d[name][d["_id"]]
                n += 1
        return n

    async def find(self, name: str, filt: Optional[dict] = None, sort: Optional[List[Tuple[str, int]]] = None, limit: int = 0,
                   fields: Optional[Sequence[str]] = None) -> List[dict]:
        rows = [copy.deepcopy(v) for v in self.d[name].values() if _match(v, filt or {})]
        for k, direction in reversed(sort or []):
            rows.sort(key=lambda r: (_get(r, k) is None, _get(r, k) if _get(r, k) is not None else 0), reverse=direction < 0)
        if fields:
            rows = [{k: r.get(k) for k in ("_id", *fields) if k in r} for r in rows]
        return rows[:limit] if limit else rows

    async def count(self, name: str, filt: Optional[dict] = None) -> int:
        return len(await self.find(name, filt))

    async def stats(self) -> dict:
        import json

        cols = {n: {"count": len(v), "data_mb": round(len(json.dumps(list(v.values()), default=str)) / 1e6, 3)} for n, v in self.d.items() if v}
        return {"data_mb": round(sum(c["data_mb"] for c in cols.values()), 3), "storage_mb": None, "index_mb": None, "collections": cols}

    async def drop_all(self) -> None:
        self.d = {n: {} for n in COLLECTIONS}


def sizes(docs: Iterable[dict]) -> int:
    """The bytes these documents take as JSON (an estimate of their stored size before compression)."""
    import json

    return sum(len(json.dumps(clean(d), default=str, separators=(",", ":"))) for d in docs)
