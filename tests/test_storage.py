"""Tests for the SQL-backed blackboard against SQLite (no Docker/Postgres needed).

The storage layer is dialect-portable: the same ``SqlEventStore`` /
``SqlSnapshotStore`` / ``SqlBlackboard`` run against SQLite here and Postgres in
prod (via docker). Tables are created with ``Base.metadata.create_all`` (the
models emit SQLite-appropriate DDL from the dialect-variant JSON type); prod uses
the Alembic migration instead.

These exercise the *adapter* (append/read offsets, snapshot save/load, the
blackboard rebuild-over-SQL path) on top of the in-memory repo projection logic
already covered by ``test_blackboard.py``.
"""

from __future__ import annotations

from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from deverino_v2.events import EventBus, FactSet, MemoryWritten
from deverino_v2.events.base import BaseEvent
from deverino_v2.storage import Base, SqlBlackboard, SqlEventStore, SqlSnapshotStore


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
    return async_sessionmaker(engine, expire_on_commit=False)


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


async def test_sql_store_last_offset_async_reads_persisted_value(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    await store.append(MemoryWritten(session_id="s", key="k", payload="v"))
    # A fresh store over the same DB sees the persisted offset.
    fresh = SqlEventStore(sm)
    assert await fresh.last_offset_async() == 0
    assert fresh.last_offset == 0


# --- SqlSnapshotStore --------------------------------------------------------


async def test_sql_snapshot_save_load_roundtrip(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    snapshots = SqlSnapshotStore(sm)
    assert await snapshots.load("durable_state") is None
    await snapshots.save("durable_state", 7, {"notes": ["a"], "facts": {"env": "dev"}})
    loaded = await snapshots.load("durable_state")
    assert loaded == (7, {"notes": ["a"], "facts": {"env": "dev"}})


async def test_sql_snapshot_save_overwrites_existing(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    snapshots = SqlSnapshotStore(sm)
    await snapshots.save("memory", 1, {"k": "v1"})
    await snapshots.save("memory", 2, {"k": "v2"})
    offset, snapshot = await snapshots.load("memory")  # type: ignore[misc]
    assert offset == 2
    assert snapshot == {"k": "v2"}


# --- SqlBlackboard (rebuild over the SQL log) --------------------------------


async def test_sql_blackboard_replays_log_into_repos_on_startup(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    bus = EventBus(store)
    bb = SqlBlackboard(bus=bus, sessionmaker=sm)
    bb.set_session("conv1")

    # Publish some blackboard events (projections derive in memory as usual).
    await bb.memory.write("k", "v1")
    await bb.state.append("notes", "first")
    await bb.state.set_fact("env", "dev")
    assert await bb.memory.read("k") == "v1"
    payload = await bb.state.load()
    assert payload.notes == ["first"]
    assert payload.facts == {"env": "dev"}

    # A fresh blackboard over the SAME SQL log + snapshots rebuilds its read models.
    bus2 = EventBus(store)
    fresh = SqlBlackboard(bus=bus2, sessionmaker=sm)
    fresh.set_session("conv1")
    await fresh.load_or_rebuild(store)
    assert await fresh.memory.read("k") == "v1"
    fresh_payload = await fresh.state.load()
    assert fresh_payload.notes == ["first"]
    assert fresh_payload.facts == {"env": "dev"}


async def test_sql_blackboard_snapshot_then_restart_replays_tail(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    bus = EventBus(store)
    bb = SqlBlackboard(bus=bus, sessionmaker=sm)
    bb.set_session("conv1")

    await bb.memory.write("k", "v1")
    await bb.state.append("notes", "n1")
    await bb.snapshot_all()
    # Events after the snapshot boundary.
    await bb.memory.write("k2", "v2")
    await bb.state.set_fact("env", "dev")

    bus2 = EventBus(store)
    fresh = SqlBlackboard(bus=bus2, sessionmaker=sm)
    fresh.set_session("conv1")
    await fresh.load_or_rebuild(store)
    assert await fresh.memory.read("k") == "v1"
    assert await fresh.memory.read("k2") == "v2"
    p = await fresh.state.load()
    assert p.notes == ["n1"]
    assert p.facts == {"env": "dev"}


async def test_sql_blackboard_multi_session_isolation(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    bus = EventBus(store)
    bb = SqlBlackboard(bus=bus, sessionmaker=sm)

    bb.set_session("conv1")
    await bb.memory.write("k", "from-conv1")
    bb.set_session("conv2")
    await bb.memory.write("k", "from-conv2")

    # Rebuild and read each conversation.
    bus2 = EventBus(store)
    fresh = SqlBlackboard(bus=bus2, sessionmaker=sm)
    await fresh.load_or_rebuild(store)
    fresh.set_session("conv1")
    assert await fresh.memory.read("k") == "from-conv1"
    fresh.set_session("conv2")
    assert await fresh.memory.read("k") == "from-conv2"
