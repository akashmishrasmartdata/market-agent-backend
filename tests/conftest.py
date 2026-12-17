"""Settings for the tests (before the app is imported), a fresh database per test, and helpers."""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

_DIR = Path(tempfile.mkdtemp(prefix="market-agent-tests-"))
DB_FILE = _DIR / "test.db"
# TEST_DATABASE_URL=postgresql+asyncpg://... runs every test on PostgreSQL instead (its tables are dropped per test).
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "")
# TEST_MONGODB_URL=mongodb://host:port runs every test on MongoDB (a database of its own, dropped per test).
TEST_MONGODB_URL = os.environ.get("TEST_MONGODB_URL", "")
os.environ.update(
    {
        "DATABASE_URL": TEST_DATABASE_URL or f"sqlite+aiosqlite:///{DB_FILE}",
        "MONGODB_URL": TEST_MONGODB_URL,
        "MONGODB_DB": f"market_agent_test_{os.getpid()}",
        "BACKEND_API_KEY": "test-key",
        "SCHEDULER_ENABLED": "off",
        "SEED_DEFAULT_AGENT": "on",
        "ML_FINANCE_TOKEN": "finance-test-token",
        "LLM_PROVIDER": "anthropic",
        "SINGLE_STRATEGY": "off",  # the tests of the other strategies; tests/test_atps.py switches it on
        "REQUIRE_VALIDATED_STRATEGY": "off",  # the validated-version gate: tests/test_discovery.py switches it on
    }
)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import db  # noqa: E402
from app.main import create_app  # noqa: E402

from . import fakes  # noqa: E402

KEY = {"X-API-Key": "test-key"}


def run(coro):
    """Runs a coroutine on a fresh event loop with the database ready, and closes the database after."""

    async def wrapped():
        await db.init_db()
        try:
            return await coro
        finally:
            await db.dispose()

    return asyncio.run(wrapped())


async def _drop_all() -> None:
    if db.is_mongo():
        await db.mongo().drop_all()
    else:
        async with db.engine().begin() as conn:
            await conn.run_sync(db.Base.metadata.drop_all)
    await db.dispose()


sql_only = pytest.mark.skipif(bool(TEST_MONGODB_URL), reason="SQL only (raw SQL on the engine)")


@pytest.fixture(scope="session", autouse=True)
def _drop_mongo_test_database():
    yield
    if TEST_MONGODB_URL:
        from pymongo import MongoClient

        with MongoClient(TEST_MONGODB_URL) as c:
            c.drop_database(os.environ["MONGODB_DB"])


@pytest.fixture(autouse=True)
def fresh_db():
    asyncio.run(db.dispose())
    if TEST_DATABASE_URL or TEST_MONGODB_URL:
        asyncio.run(_drop_all())
    elif DB_FILE.exists():
        DB_FILE.unlink()
    yield
    asyncio.run(db.dispose())


@pytest.fixture
def llm():
    return fakes.ScriptLLM()


@pytest.fixture
def ml():
    return fakes.FakeML()


@pytest.fixture
def client(llm, ml):
    app = create_app(services=fakes.services(llm=llm, ml=ml), run_scheduler=False)
    with TestClient(app) as c:
        c.llm = llm
        c.ml = ml
        yield c
