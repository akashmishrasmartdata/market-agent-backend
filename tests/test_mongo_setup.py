"""The startup check of the MongoDB database (app/mongo.py MongoStore.init): made when missing."""

from __future__ import annotations

import asyncio

from app import db
from app.mongo import MongoStore

from .conftest import TEST_MONGODB_URL


def test_startup_makes_the_database_when_it_is_missing():
    """A new MongoDB database (e.g. a fresh Atlas cluster) is made at startup, with every collection and index; a
    second start finds it and makes nothing."""
    target = "market_agent_ensure_test"

    async def go():
        store = MongoStore(TEST_MONGODB_URL, target, db.Base)
        try:
            await store.client.drop_database(target)
            assert target not in await store.client.list_database_names()
            first = await store.init()
            assert target in await store.client.list_database_names()
            assert first["database"] == target and first["existed"] is False
            assert sorted(first["made_now"]) == sorted(db.Base.metadata.tables)
            assert sorted(await store.db.list_collection_names()) == sorted(db.Base.metadata.tables)
            await store.coll("agents").drop()  # one collection lost: only that one is made again
            again = await store.init()
            assert again["existed"] is True and again["made_now"] == ["agents"]
            assert store.setup == again
        finally:
            await store.client.drop_database(target)
            await store.close()

    asyncio.run(go())
