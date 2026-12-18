"""The copy of a SQL database into MongoDB (app/copy_to_mongo.py). Runs only with TEST_MONGODB_URL set."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app import db
from app.copy_to_mongo import copy
from app.mongo import MongoStore

from .conftest import TEST_MONGODB_URL, _DIR

pytestmark = pytest.mark.skipif(not TEST_MONGODB_URL, reason="needs TEST_MONGODB_URL")


def test_a_sql_database_is_copied_with_its_ids_dates_and_json(tmp_path):
    src = f"sqlite+aiosqlite:///{_DIR / 'copy-source.db'}"
    target = "market_agent_copy_test"
    at = datetime(2026, 12, 15, 4, 0, 1, 123000, tzinfo=timezone.utc)

    async def go():
        engine = create_async_engine(src)
        async with engine.begin() as conn:
            await conn.run_sync(db.Base.metadata.drop_all)
            await conn.run_sync(db.Base.metadata.create_all)
        async with AsyncSession(engine) as s:
            a = db.Agent(name="Copied", definition={"tools": ["quote"], "n": 1})
            s.add(a)
            await s.flush()
            agent_id = a.id
            s.add(db.Conversation(agent_id=a.id, title="hello", created_at=at))
            s.add(
                db.Prediction(
                    symbol="RELIANCE.NS", made_at=at, as_of=date(2026, 12, 15), horizon_days=5, target_date=date(2026, 12, 22),
                    last_close=1500.0, likely=1510.0, low=1480.0, high=1540.0, prob_up=0.61, direction="bullish",
                    confidence="medium", signal="buy", models={"chronos": {"p": 0.61}},
                )
            )
            await s.commit()
        await engine.dispose()

        lines = []
        store = MongoStore(TEST_MONGODB_URL, target, db.Base)
        await store.drop_all()
        await store.close()
        first = await copy(src, TEST_MONGODB_URL, target, out=lines.append)
        with pytest.raises(SystemExit) as again:  # a database that holds data is left alone without --merge
            await copy(src, TEST_MONGODB_URL, target, out=lines.append)
        merged = await copy(src, TEST_MONGODB_URL, target, merge=True, out=lines.append)

        store = MongoStore(TEST_MONGODB_URL, target, db.Base)
        try:
            async with store.session() as s:
                agent = (await s.execute(select(db.Agent))).scalars().one()
                conv = (await s.execute(select(db.Conversation))).scalars().one()
                pred = (await s.execute(select(db.Prediction))).scalars().one()
                n_agents = await store.coll("agents").count_documents({})
            await store.drop_all()
        finally:
            await store.close()
        return agent_id, first, str(again.value.code), merged, agent, conv, pred, n_agents, lines

    agent_id, first, refused, merged, agent, conv, pred, n_agents, lines = asyncio.run(go())
    assert first["agents"] == 1 and first["conversations"] == 1 and first["predictions"] == 1
    assert "already holds data" in refused and "--merge" in refused
    assert merged == first and n_agents == 1  # merging again replaces by id, never doubles
    assert agent.id == agent_id and agent.definition == {"tools": ["quote"], "n": 1}
    assert conv.agent_id == agent_id and conv.created_at == at
    assert pred.target_date == date(2026, 12, 22) and pred.models == {"chronos": {"p": 0.61}} and pred.outcome is None
    assert any("copied into MongoDB database 'market_agent_copy_test'" in line for line in lines)


def test_without_mongodb_url_it_says_what_to_set():
    with pytest.raises(SystemExit) as e:
        asyncio.run(copy("sqlite+aiosqlite:///x.db", "", "x"))
    assert "MONGODB_URL" in str(e.value.code)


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
