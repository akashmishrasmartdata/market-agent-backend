"""Settings for the tests (before the app is imported), a fresh MongoDB database per test, and helpers."""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path

import pytest

_DIR = Path(tempfile.mkdtemp(prefix="market-agent-tests-"))
# The tests need a MongoDB server of their own (a database of its own per run, emptied per test, dropped at the end):
# TEST_MONGODB_URL=mongodb://127.0.0.1:27018 (docker run -d -p 127.0.0.1:27018:27017 mongo:8). Never the real Atlas.
TEST_MONGODB_URL = os.environ.get("TEST_MONGODB_URL", "")
if not TEST_MONGODB_URL:
    pytest.exit("Set TEST_MONGODB_URL to a MongoDB server for the tests, e.g. docker run -d --name market-agent-mongo-test "
                "-p 127.0.0.1:27018:27017 mongo:8, then TEST_MONGODB_URL=mongodb://127.0.0.1:27018 (README, Tests).", 2)
for _name in ("MONGODB_URI", "MONGODB_DB_NAME"):  # a real Atlas URL in the shell never reaches the tests
    os.environ.pop(_name, None)
os.environ.update(
    {
        "MONGODB_URL": TEST_MONGODB_URL,
        "MONGODB_DB": f"market_agent_test_{os.getpid()}",
        "BACKEND_API_KEY": "test-key",
        "SCHEDULER_ENABLED": "off",
        "SEED_DEFAULT_AGENT": "on",
        "ML_FINANCE_TOKEN": "finance-test-token",
        "LLM_PROVIDER": "anthropic",
        "SINGLE_STRATEGY": "off",  # the tests of the other strategies; tests/test_atps.py switches it on
        "REQUIRE_VALIDATED_STRATEGY": "off",  # the validated-version gate: tests/test_discovery.py switches it on
        "RETIRE_OLD_STRATEGIES": "off",  # the 23 Dec 2026 retiring of the old strategies: tests/test_trial.py switches it on
    }
)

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


def confirmed(r: dict, at=None) -> dict:
    """A fixture trade row whose outcome is one version confirmed in the database (Phase 3.2: a strict dataset leaves
    out a row whose outcome availability is not confirmed). at: when it was confirmed (default: the row's
    outcome_available_at, its exit, or a minute after its entry)."""
    av = at if at is not None else (r.get("outcome_available_at") or r.get("exit_at") or ((r.get("entry_at") or 0) + 60))
    r["outcome_versions"] = {"1": {"v": 1, "net": r.get("net"), "exit_at": r.get("exit_at"), "available_at": av, "written_at": av,
                                   **{k: r.get(k) for k in ("manual", "unresolved_exit", "incomplete")}, "rebuilt": bool(r.get("rebuilt"))}}
    return r


async def _drop_all() -> None:
    await db.mongo().drop_all()
    await db.dispose()


@pytest.fixture(scope="session", autouse=True)
def _drop_mongo_test_database():
    yield
    from pymongo import MongoClient

    with MongoClient(TEST_MONGODB_URL) as c:
        c.drop_database(os.environ["MONGODB_DB"])


@pytest.fixture(autouse=True)
def fresh_db():
    asyncio.run(db.dispose())
    asyncio.run(_drop_all())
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
