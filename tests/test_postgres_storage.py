"""PostgreSQL-only storage contracts; TEST_DATABASE_URL must be disposable."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from pydantic_ai import CancellationToken
from pydantic_ai.models.function import FunctionModel
from sqlalchemy import delete, update
from sqlalchemy.engine import make_url

from corvid_harness.agent import build_agent
from corvid_harness.config import settings
from corvid_harness.deps import make_deps
from corvid_harness.events import MemoryWritten
from corvid_harness.storage import SqlEventStore
from corvid_harness.storage.db import make_sessionmaker
from corvid_harness.storage.models import EventLogPositionRow, EventRow
from corvid_harness.tui import CorvidHarnessTUI

DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
if DATABASE_URL and not (make_url(DATABASE_URL).database or "").endswith("_test"):
    raise RuntimeError("TEST_DATABASE_URL database name must end with '_test'")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="TEST_DATABASE_URL is not set")
ALEMBIC_INI = Path(__file__).parents[1] / "src/corvid_harness/storage/migrations/alembic.ini"


def alembic_config() -> Config:
    config = Config(str(ALEMBIC_INI))
    config.set_main_option("sqlalchemy.url", DATABASE_URL or "")
    return config


@pytest.fixture(scope="module", autouse=True)
def migrated_database():
    previous_database_url = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = DATABASE_URL or ""
    config = alembic_config()
    try:
        command.downgrade(config, "base")
        command.upgrade(config, "head")
        yield
        command.downgrade(config, "base")
    finally:
        if previous_database_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = previous_database_url


@pytest.fixture
async def sessionmaker(migrated_database):
    sm = make_sessionmaker(DATABASE_URL or "")
    async with sm() as session:
        await session.execute(delete(EventRow))
        await session.execute(
            update(EventLogPositionRow).where(EventLogPositionRow.id == 1).values(last_offset=-1)
        )
        await session.commit()
    yield sm
    await sm.kw["bind"].dispose()


def test_postgres_migration_matches_models(migrated_database):
    command.check(alembic_config())


async def test_postgres_concurrent_appends_are_contiguous(sessionmaker):
    stores = [SqlEventStore(sessionmaker) for _ in range(20)]
    envelopes = await asyncio.gather(
        *(
            store.append(MemoryWritten(session_id="s", key=str(i), payload="v"))
            for i, store in enumerate(stores)
        )
    )
    assert sorted(envelope.offset for envelope in envelopes) == list(range(20))
    assert [envelope.offset for envelope in await stores[0].read()] == list(range(20))


async def test_postgres_uuid_timezone_and_jsonb_roundtrip(sessionmaker):
    store = SqlEventStore(sessionmaker)
    original = MemoryWritten(session_id="s", key="payload", payload='{"ok": true}')
    await store.append(original)

    [stored] = await store.read()

    assert isinstance(stored.event, MemoryWritten)
    assert stored.event.event_id == original.event_id
    assert stored.event.timestamp == original.timestamp
    assert stored.event.payload == original.payload


async def test_tui_turn_persists_events(sessionmaker, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_url", DATABASE_URL)
    deps = make_deps(tmp_path)

    async def stream(messages, info) -> AsyncIterator[str]:
        yield "persisted"

    agent = build_agent(deps, model=FunctionModel(stream_function=stream))
    app = CorvidHarnessTUI(agent, deps, label="test")
    try:
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await app._run_turn("write this event", CancellationToken())
            await pilot.pause()

        stored = await SqlEventStore(sessionmaker).read()
        assert [envelope.event.type for envelope in stored] == [
            "session_started",
            "assistant_responded",
        ]
    finally:
        await deps.bus.store._sm.kw["bind"].dispose()
