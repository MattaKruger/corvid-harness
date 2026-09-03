"""Tests for the SQL event store against SQLite (no Docker/Postgres needed).

The same ``SqlEventStore`` runs against SQLite here and PostgreSQL in production.
Tables are created with ``Base.metadata.create_all``; production uses Alembic.

These exercise append/read offsets and full-log replay through the shared
blackboard projection code.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from corvid_harness.blackboard import Blackboard, MemorySearchRequest, MemoryWriteRequest
from corvid_harness.events import (
    ContextMapDistilled,
    ContextObservation,
    EventBus,
    EventStore,
    FactSet,
    MemoryWritten,
)
from corvid_harness.events.base import BaseEvent
from corvid_harness.storage import Base, SqlEventStore
from corvid_harness.storage.models import EventLogPositionRow


async def _sqlite_sm(tmp_path: Path) -> async_sessionmaker[AsyncSession]:
    # A single-connection in-memory DB (StaticPool) so every sessionmaker session
    # sees the same database with a consistent view. Plain ``:memory:`` is
    # per-connection; StaticPool pins one connection shared across sessions, which
    # is the canonical SQLAlchemy async SQLite test setup. Prod uses Postgres
    # (docker) where cross-connection visibility is handled by MVCC.
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    sm = async_sessionmaker(engine, expire_on_commit=False)
    async with sm() as session:
        session.add(EventLogPositionRow(id=1, last_offset=-1))
        await session.commit()
    return sm


# --- SqlEventStore -----------------------------------------------------------


async def test_sql_store_append_assigns_monotonic_offsets(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    e0 = await store.append(BaseEvent(type="x", session_id="s"))  # type: ignore[call-arg]
    e1 = await store.append(BaseEvent(type="x", session_id="s"))  # type: ignore[call-arg]
    assert e0.offset == 0
    assert e1.offset == 1
    assert store.last_offset == 1


async def test_sql_store_read_replays_in_order_from_offset(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    await store.append(MemoryWritten(session_id="s", key="a", payload="1"))
    await store.append(MemoryWritten(session_id="s", key="b", payload="2"))
    await store.append(MemoryWritten(session_id="s", key="c", payload="3"))
    envelopes = await store.read(from_offset=1)
    assert [e.offset for e in envelopes] == [1, 2]
    assert all(isinstance(e, MemoryWritten) for e in (e.event for e in envelopes))


async def test_sql_store_roundtrip_preserves_event_fields(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    original = FactSet(session_id="s", key="env", value="prod")
    await store.append(original)
    [envelope] = await store.read()
    assert isinstance(envelope.event, FactSet)
    assert envelope.event.key == "env"
    assert envelope.event.value == "prod"
    assert envelope.event.session_id == "s"


async def test_sql_store_roundtrip_preserves_nested_context_observation_uuids(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    source_id = uuid.uuid4()
    original = ContextMapDistilled(
        session_id="s",
        workspace_key="/workspace",
        observations=[
            ContextObservation(
                key="architecture",
                kind="architecture",
                summary="The event spine is authoritative.",
                source_event_ids=[source_id],
            )
        ],
        processed_through_offset=7,
    )

    await store.append(original)
    [envelope] = await store.read()

    assert isinstance(envelope.event, ContextMapDistilled)
    assert envelope.event == original
    assert envelope.event.observations[0].source_event_ids == (source_id,)
    payload = original.model_dump(mode="json")
    assert isinstance(payload["observations"], list)
    assert payload["observations"][0]["source_event_ids"] == [str(source_id)]


async def test_sql_store_last_offset_async_reads_persisted_value(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    await store.append(MemoryWritten(session_id="s", key="k", payload="v"))
    # A fresh store over the same DB sees the persisted offset.
    fresh = SqlEventStore(sm)
    assert await fresh.last_offset_async() == 0
    assert fresh.last_offset == 0


async def test_sql_store_duplicate_event_id_rolls_back_offset(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    duplicate = MemoryWritten(session_id="s", key="k", payload="v")

    assert (await store.append(duplicate)).offset == 0
    with pytest.raises(IntegrityError):
        await store.append(duplicate)

    next_event = MemoryWritten(session_id="s", key="next", payload="v")
    assert (await store.append(next_event)).offset == 1


# --- Blackboard replay over the SQL log -------------------------------------


async def test_sql_blackboard_replays_log_into_repos_on_startup(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    bus = EventBus(store, "/workspace")
    bb = Blackboard(bus=bus)
    bb.set_session("conv1")

    # Publish some blackboard events (projections derive in memory as usual).
    await bb.memory.write("k", "v1")
    await bb.state.append("notes", "first")
    await bb.state.set_fact("env", "dev")
    assert await bb.memory.read("k") == "v1"
    payload = await bb.state.load()
    assert payload.notes == ["first"]
    assert payload.facts == {"env": "dev"}

    # A fresh blackboard over the same SQL log rebuilds its read models.
    bus2 = EventBus(store, "/workspace")
    fresh = Blackboard(bus=bus2)
    fresh.set_session("conv1")
    await bus2.replay()
    assert await fresh.memory.read("k") == "v1"
    fresh_payload = await fresh.state.load()
    assert fresh_payload.notes == ["first"]
    assert fresh_payload.facts == {"env": "dev"}


async def test_sql_blackboard_multi_session_isolation(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    bus = EventBus(store, "/workspace")
    bb = Blackboard(bus=bus)

    bb.set_session("conv1")
    await bb.memory.write("k", "from-conv1")
    bb.set_session("conv2")
    await bb.memory.write("k", "from-conv2")

    # Rebuild and read each conversation.
    bus2 = EventBus(store, "/workspace")
    fresh = Blackboard(bus=bus2)
    await bus2.replay()
    fresh.set_session("conv1")
    assert await fresh.memory.read("k") == "from-conv1"
    fresh.set_session("conv2")
    assert await fresh.memory.read("k") == "from-conv2"


async def test_sql_agent_memory_rebuilds_the_same_state_as_in_memory(tmp_path: Path):
    """The definition of done: identical projections from an in-memory and a SQL log."""
    sm = await _sqlite_sm(tmp_path)
    sql_bb = Blackboard(bus=EventBus(SqlEventStore(sm), "/workspace"))
    memory_bb = Blackboard(bus=EventBus(EventStore(), "/workspace"))
    writes = [
        MemoryWriteRequest(kind="decision", content="use uv", stable_key="build-tool"),
        MemoryWriteRequest(kind="constraint", content="tests run offline"),
        MemoryWriteRequest(kind="decision", content="use uv 0.9", stable_key="build-tool"),
    ]
    for bb in (sql_bb, memory_bb):
        bb.set_session("conv1")
        for request in writes:
            await bb.agent_memory.write(request)

    rebuilt = Blackboard(bus=EventBus(SqlEventStore(sm), "/workspace"))
    rebuilt.set_session("conv1")
    await rebuilt.bus.replay()

    def shape(bb: Blackboard) -> list[tuple]:
        return sorted(
            (record.stable_key or "", record.kind, record.content, record.status)
            for record in bb.agent_memory._records.values()
        )

    assert shape(rebuilt) == shape(memory_bb)
    assert [
        hit.memory.content for hit in await rebuilt.agent_memory.search(MemorySearchRequest())
    ] == [
        "tests run offline",
        "use uv 0.9",
    ]
