"""
Copies every table of a SQL database (the laptop's PostgreSQL, a Render PostgreSQL or a SQLite file) into MongoDB
(e.g. Atlas): one collection per table, same ids, same values as the backend itself would store them. Run it once
before the backend is switched to MONGODB_URL. The SQL database is only read, never changed.

    COPY_FROM      the SQL database to read (default: DATABASE_URL)
    MONGODB_URL    the MongoDB to write to; MONGODB_DB names the database when the URL does not (default market_agent)

    python -m app.copy_to_mongo            # stops if the MongoDB database already holds data
    python -m app.copy_to_mongo --merge    # into a database that holds data: same id = replaced, others kept
    python -m app.copy_to_mongo --check    # only counts what would be copied, writes nothing

With docker compose (the backend's container reads DATABASE_URL from compose and MONGODB_URL from .env):

    docker compose run --rm --no-deps market-agent python -m app.copy_to_mongo
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from typing import Dict, List, Optional

from pymongo import ReplaceOne
from sqlalchemy import inspect, select
from sqlalchemy.ext.asyncio import create_async_engine

from . import config, db
from .mongo import MongoStore, field, to_bson

BATCH = 500


def _default(col):
    """The value a column gets when the SQL database is older than it (a scalar default, else NULL)."""
    d = col.default
    if d is not None and getattr(d, "is_scalar", False):
        return d.arg
    return None


async def copy(source_url: str, mongo_url: str, mongo_db: str, merge: bool = False, check: bool = False, out=print) -> Dict[str, int]:
    """Copies the tables; returns {table: rows copied}. Raises SystemExit with a plain message when it must not run."""
    if not mongo_url:
        raise SystemExit("MONGODB_URL is not set: put the MongoDB (Atlas) connection string in Backend/.env first.")
    if not source_url or source_url.startswith("mongodb"):
        raise SystemExit("Nothing to copy from: set COPY_FROM (or DATABASE_URL) to the SQL database to read.")
    store = MongoStore(mongo_url, mongo_db, db.Base)
    engine = create_async_engine(config.database_url(source_url))
    tables = list(db.Base.metadata.sorted_tables)  # parents before children
    copied: Dict[str, int] = {}
    try:
        try:
            await store.ping()
        except Exception as exc:  # noqa: BLE001 - the reason is shown as it is
            raise SystemExit(
                f"MongoDB did not answer ({type(exc).__name__}). Check MONGODB_URL, the database user's password, and "
                "that Atlas Network Access allows this computer's address."
            ) from exc
        async with engine.connect() as conn:
            have: Dict[str, List[str]] = await conn.run_sync(
                lambda c: {t: [col["name"] for col in inspect(c).get_columns(t)] for t in inspect(c).get_table_names()}
            )
        held = {t.name: await store.coll(t.name).count_documents({}, limit=1) for t in tables}
        if any(held.values()) and not merge and not check:
            names = ", ".join(n for n, k in held.items() if k)
            raise SystemExit(
                f"The MongoDB database '{store.db.name}' already holds data ({names}). Nothing was copied. "
                "Run again with --merge to add to it (same id = replaced), or use an empty database."
            )
        if not check:
            await store.init()
        out(f"{'table':<28}{'rows':>8}")
        for table in tables:
            if table.name not in have:
                out(f"{table.name:<28}{'-':>8}  (not in the SQL database)")
                continue
            present = [c for c in table.columns if c.name in have[table.name]]
            missing = [c for c in table.columns if c.name not in have[table.name]]
            n = 0
            async with engine.connect() as conn:
                result = await conn.stream(select(*present))
                async for part in result.partitions(BATCH):
                    docs = []
                    for row in part:
                        m = row._mapping
                        doc = {field(c): to_bson(c, m[c]) for c in present}
                        doc.update({field(c): to_bson(c, _default(c)) for c in missing})
                        docs.append(doc)
                    if not check:
                        await store.coll(table.name).bulk_write([ReplaceOne({"_id": d["_id"]}, d, upsert=True) for d in docs], ordered=False)
                    n += len(docs)
            copied[table.name] = n
            out(f"{table.name:<28}{n:>8}")
        if not check:
            short = [t for t, n in copied.items() if await store.coll(t).count_documents({}) < n]
            if short:
                raise SystemExit(f"Copied, but these collections hold fewer documents than the SQL tables have rows: {', '.join(short)}.")
        verb = "would be copied (nothing written)" if check else f"copied into MongoDB database '{store.db.name}'"
        out(f"{sum(copied.values())} rows in {len(copied)} tables {verb}.")
        return copied
    finally:
        await engine.dispose()
        await store.close()


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m app.copy_to_mongo", description="Copy the SQL database into MongoDB.")
    ap.add_argument("--merge", action="store_true", help="copy into a MongoDB database that already holds data")
    ap.add_argument("--check", action="store_true", help="only count, write nothing")
    args = ap.parse_args(argv)
    source = os.getenv("COPY_FROM", "").strip() or config.DATABASE_URL
    try:
        asyncio.run(copy(source, config.MONGODB_URL, config.MONGODB_DB, merge=args.merge, check=args.check))
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            raise SystemExit(1) from None
        raise


if __name__ == "__main__":
    main()
