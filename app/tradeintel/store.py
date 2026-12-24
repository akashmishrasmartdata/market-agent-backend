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

    async def put(self, name: str, doc: dict) -> None:
        await self.coll(name).replace_one({"_id": doc["_id"]}, clean(doc), upsert=True)

    async def put_many(self, name: str, docs: Sequence[dict]) -> int:
        if not docs:
            return 0
        from pymongo import ReplaceOne

        res = await self.coll(name).bulk_write([ReplaceOne({"_id": d["_id"]}, clean(d), upsert=True) for d in docs], ordered=False)
        return res.upserted_count + res.modified_count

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

    async def put(self, name: str, doc: dict) -> None:
        self._w(name)
        self.d[name][doc["_id"]] = copy.deepcopy(clean(doc))

    async def put_many(self, name: str, docs: Sequence[dict]) -> int:
        for d in docs:
            await self.put(name, d)
        return len(docs)

    async def add_new(self, name: str, doc: dict) -> bool:
        self._w(name)
        if doc["_id"] in self.d[name]:
            return False
        self.d[name][doc["_id"]] = copy.deepcopy(clean(doc))
        return True

    async def merge(self, name: str, _id: str, fields: dict) -> None:
        self._w(name)
        cur = self.d[name].setdefault(_id, {"_id": _id})
        cur.update(copy.deepcopy(clean(fields)))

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
