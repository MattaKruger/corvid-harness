# SQL Blackboard Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the broken SQL blackboard path with one storage-agnostic blackboard projection module and a SQLite/PostgreSQL `SqlEventStore` whose transactional offset allocation is safe for future multi-process writers.

**Architecture:** `EventBus` keeps one persistence seam: an in-memory `EventStore` or SQLAlchemy-backed `SqlEventStore`. A single concrete `Blackboard` derives process-local projections by replaying that store; snapshots and unused SQL read-model tables are removed until measured need or the future shared-projector phase. SQL offset allocation uses a singleton counter row updated in the same transaction as each event insert, giving PostgreSQL writers a committed, gap-free order that a future projector can checkpoint safely.

**Tech Stack:** Python 3.14, asyncio, SQLAlchemy 2.0 async, Alembic, asyncpg, aiosqlite, Pydantic, pytest, pytest-asyncio, Ruff.

## Global Constraints

- The append-only event log remains the source of truth; publish events only through `EventBus`.
- PostgreSQL is the production database; SQLite is a fast storage contract test dialect only.
- Preserve the existing `EventStore` interface: `append(event)`, `read(from_offset=0)`, and `last_offset`.
- Preserve blackboard event types, per-repository permissions, conversation scoping, and `StatePayload` semantics.
- Current process-local projections provide read-your-writes only inside the writing process; cross-process projection freshness remains deferred.
- Do not add snapshots, SQL read-model tables, `LISTEN/NOTIFY`, a projector, or a new dependency.
- Do not auto-create or migrate production schema during application startup.
- The current repository has no initial commit and all source files are untracked. Before execution, establish or obtain approval for a baseline commit; do not create a document-only or partial root commit.
- This plan assumes migration `0001_feature_2a` has not been deployed. If deployment evidence exists, preserve `0001_feature_2a` and implement the schema correction as `0002`; do not rewrite applied migration history.

---

## File map

| Path | Responsibility after implementation |
|---|---|
| `src/corvid_harness/blackboard/facade.py` | The one concrete, storage-agnostic `Blackboard` projection group |
| `src/corvid_harness/blackboard/memory.py` | Memory projection and writer behavior |
| `src/corvid_harness/blackboard/state_repo.py` | Durable-state projection and writer behavior |
| `src/corvid_harness/blackboard/session.py` | Session projection behavior |
| `src/corvid_harness/storage/models.py` | `events` and singleton `event_log_position` ORM mappings only |
| `src/corvid_harness/storage/event_store.py` | Portable SQL append/replay adapter with transactional offset allocation |
| `src/corvid_harness/storage/db.py` | Async engine/sessionmaker construction |
| `src/corvid_harness/storage/migrations/env.py` | Async Alembic online/offline execution |
| `src/corvid_harness/storage/migrations/versions/0001_feature_2a.py` | PostgreSQL source-of-truth event schema |
| `src/corvid_harness/events/bus.py` | Serialized append and idempotent replay to every projection |
| `src/corvid_harness/deps.py` | Select the event store before constructing one bus and blackboard |
| `src/corvid_harness/agent.py` | Invoke idempotent replay before every run without a second guard |
| `tests/test_blackboard.py` | Database-free projection and replay lifecycle tests |
| `tests/test_storage.py` | Fast SQLite `SqlEventStore` contract tests |
| `tests/test_postgres_storage.py` | PostgreSQL migration and concurrent-writer contract tests |

Delete after their behavior has moved into `Blackboard`:

- `src/corvid_harness/blackboard/in_memory.py`
- `src/corvid_harness/storage/sql_blackboard.py`
- `src/corvid_harness/storage/snapshot.py`

---

### Task 1: Consolidate blackboard projections and remove snapshots

**Files:**
- Modify: `src/corvid_harness/blackboard/facade.py`
- Modify: `src/corvid_harness/blackboard/memory.py`
- Modify: `src/corvid_harness/blackboard/state_repo.py`
- Modify: `src/corvid_harness/blackboard/protocols.py`
- Modify: `src/corvid_harness/blackboard/state.py`
- Modify: `src/corvid_harness/blackboard/__init__.py`
- Modify: `src/corvid_harness/events/bus.py`
- Modify: `src/corvid_harness/events/base.py`
- Modify: `src/corvid_harness/events/projections.py`
- Modify: `src/corvid_harness/control/pause.py`
- Modify: `src/corvid_harness/storage/__init__.py`
- Delete: `src/corvid_harness/blackboard/in_memory.py`
- Delete: `src/corvid_harness/storage/sql_blackboard.py`
- Delete: `src/corvid_harness/storage/snapshot.py`
- Modify: `tests/test_blackboard.py`
- Modify: `tests/test_events.py`
- Modify: `tests/test_storage.py`

**Interfaces:**
- Consumes: `EventBus.subscribe(handler)` and any store with `async read(from_offset: int = 0) -> list[EventEnvelope]`.
- Produces: `Blackboard(bus: EventBus)`, `set_session(session_id: str) -> None`, `projections -> tuple[MemoryRepo, StateRepo, SessionProjection]`, and `async EventBus.replay() -> None`.

- [ ] **Step 1: Replace snapshot tests with bus replay tests**

In `tests/test_blackboard.py`, use `Blackboard` instead of
`InMemoryBlackboard`, delete snapshot save/restore assertions, and change every
fresh-process rebuild from `fresh.load_or_rebuild(store)` to:

```python
await fresh.bus.replay()
```

In `tests/test_events.py`, import `asyncio`, `Blackboard`, `MemoryWritten`, and
add these test doubles and tests:

```python
class CountingStore(EventStore):
    def __init__(self) -> None:
        super().__init__()
        self.read_count = 0

    async def read(self, from_offset: int = 0):
        self.read_count += 1
        await asyncio.sleep(0)
        return await super().read(from_offset)


class FlakyStore(EventStore):
    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    async def read(self, from_offset: int = 0):
        if self.fail:
            self.fail = False
            raise ConnectionError("database unavailable")
        return await super().read(from_offset)


async def test_bus_replays_only_once_for_concurrent_callers():
    store = CountingStore()
    await store.append(MemoryWritten(session_id="s1", key="k", payload="v"))
    bus = EventBus(store)
    bb = Blackboard(bus)
    bb.set_session("s1")

    await asyncio.gather(bus.replay(), bus.replay())

    assert store.read_count == 1
    assert await bb.memory.read("k") == "v"


async def test_bus_retries_after_failed_replay_read():
    store = FlakyStore()
    await store.append(MemoryWritten(session_id="s1", key="k", payload="v"))
    bus = EventBus(store)
    bb = Blackboard(bus)
    bb.set_session("s1")

    with pytest.raises(ConnectionError, match="database unavailable"):
        await bus.replay()
    await bus.replay()

    assert await bb.memory.read("k") == "v"


async def test_bus_does_not_redispatch_after_subscriber_failure():
    store = EventStore()
    await store.append(MemoryWritten(session_id="s1", key="k", payload="v"))
    bus = EventBus(store)
    calls = 0

    async def fail(_envelope):
        nonlocal calls
        calls += 1
        raise ValueError("broken projection")

    bus.subscribe(fail)
    with pytest.raises(ValueError, match="broken projection"):
        await bus.replay()
    with pytest.raises(RuntimeError, match="previous event replay failed"):
        await bus.replay()
    assert calls == 1
```

Add one coverage test proving replay is not blackboard-specific:

```python
async def test_bus_replays_every_projection():
    store = EventStore()
    await store.append(MemoryWritten(session_id="s1", key="k", payload="v"))
    bus = EventBus(store)
    bb = Blackboard(bus)
    state = SessionState()
    bus.subscribe(state.apply)
    bb.set_session("s1")

    await bus.replay()

    assert await bb.memory.read("k") == "v"
    assert state.last_offset == 0
```

Update the existing helper annotation and construction:

```python
async def _blackboard(
    session_id: str = "s1",
) -> tuple[EventStore, EventBus, Blackboard]:
    store = EventStore()
    bus = EventBus(store)
    bb = Blackboard(bus)
    bb.set_session(session_id)
    return store, bus, bb
```

In `tests/test_storage.py`, replace `SqlBlackboard(bus, sessionmaker)` with
`Blackboard(bus)` and remove both `SqlSnapshotStore` tests.

- [ ] **Step 2: Run the replay tests and verify they fail**

Run:

```bash
uv run pytest tests/test_events.py::test_bus_replays_only_once_for_concurrent_callers tests/test_events.py::test_bus_retries_after_failed_replay_read tests/test_events.py::test_bus_does_not_redispatch_after_subscriber_failure tests/test_events.py::test_bus_replays_every_projection -q
```

Expected: FAIL because the concrete `Blackboard` and `EventBus.replay()` do not exist yet.

- [ ] **Step 3: Replace the facade protocol with the concrete blackboard**

Replace `src/corvid_harness/blackboard/facade.py` with this implementation:

```python
"""Storage-agnostic blackboard projections derived from the event log."""

from __future__ import annotations

from ..events.bus import EventBus
from .memory import MemoryRepo
from .session import SessionProjection
from .state_repo import StateRepo


class Blackboard:
    """Blackboard repositories subscribed to the event bus."""

    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.current_session_id = ""
        self.memory = MemoryRepo(bus)
        self.state = StateRepo(bus)
        self.session = SessionProjection()
        bus.subscribe(self.memory.apply)
        bus.subscribe(self.state.apply)
        bus.subscribe(self.session.apply)

    def set_session(self, session_id: str) -> None:
        self.current_session_id = session_id
        self.memory.session_id = session_id
        self.state.session_id = session_id

    @property
    def projections(self) -> tuple[MemoryRepo, StateRepo, SessionProjection]:
        return (self.memory, self.state, self.session)


__all__ = ["Blackboard"]
```

Delete `MemoryRepo.to_snapshot()`, `MemoryRepo.from_snapshot()`,
`StateRepo.to_snapshot()`, and `StateRepo.from_snapshot()`.

- [ ] **Step 4: Put replay at the event bus seam**

In `EventBus.__init__()`, add:

```python
self._replayed = False
self._replay_error: BaseException | None = None
```

Extract subscriber dispatch from `publish()` and add replay under the existing
lock:

```python
async def _dispatch(self, envelope: EventEnvelope) -> None:
    for handler in self._subscribers:
        result = handler(envelope)
        if asyncio.iscoroutine(result):
            await result


async def publish(self, event: BaseEvent) -> EventEnvelope:
    async with self._lock:
        envelope = await self._store.append(event)
        await self._dispatch(envelope)
    return envelope


async def replay(self) -> None:
    if self._replayed:
        return
    if self._replay_error is not None:
        raise RuntimeError("previous event replay failed") from self._replay_error
    async with self._lock:
        if self._replayed:
            return
        if self._replay_error is not None:
            raise RuntimeError("previous event replay failed") from self._replay_error
        envelopes = await self._store.read()
        try:
            for envelope in envelopes:
                await self._dispatch(envelope)
        except BaseException as exc:
            self._replay_error = exc
            raise
        self._replayed = True
```

The store materializes and deserializes the complete result before dispatch, so
a database read or invalid persisted event fails before any projection is
changed and remains retryable. A subscriber failure after dispatch starts
poisons that bus instance so a later call cannot duplicate already-applied
events; it requires a process restart after correction.

- [ ] **Step 5: Remove the duplicate implementations and snapshot exports**

Delete the three files listed above. Update package exports so callers import:

```python
from .facade import Blackboard

__all__ = [
    "Blackboard",
    "EventStoreProtocol",
    "MemoryReader",
    "MemoryWriter",
    "StateReader",
    "StateWriter",
    "Projection",
    "RepoPermission",
    "SkillBlackboard",
    "SkillPermissions",
    "StatePayload",
    "StateSection",
    "SessionProjection",
    "SessionReader",
    "MemoryProjection",
    "MemoryRepo",
    "StateRepo",
]
```

In `storage/__init__.py`, export exactly `Base` and `SqlEventStore`.

Remove `InMemoryBlackboard`, `SqlBlackboard`, `SqlSnapshotStore`, and
`SnapshotStoreLike` imports and exports everywhere. Use `rg` to prove none remain:

```bash
rg -n 'InMemoryBlackboard|SqlBlackboard|SqlSnapshotStore|SnapshotStoreLike|snapshot_all' src tests
```

Expected: no matches.

Update the module descriptions in `blackboard/__init__.py` and
`blackboard/protocols.py` to describe one projection implementation over either
event-store adapter. Do not leave claims that a separate PostgreSQL blackboard
implementation satisfies those protocols. Remove `SnapshotStore` from
`protocols.py`, its `__all__`, and the package exports. In `state.py`, replace
the statement that `StatePayload` is snapshotted with the fact that it is rebuilt
from the event log. Make the same snapshot-language correction in
`events/base.py`, `events/projections.py`, and `control/pause.py`.

- [ ] **Step 6: Run focused projection tests**

Run:

```bash
uv run pytest tests/test_blackboard.py -q
uv run pytest tests/test_events.py -q
uv run pytest tests/test_storage.py::test_sql_store_roundtrip_preserves_event_fields -q
```

Expected: PASS. Other multi-append SQLite tests still fail until Task 2.

- [ ] **Step 7: Commit the consolidated blackboard**

```bash
git add src/corvid_harness/blackboard src/corvid_harness/events src/corvid_harness/storage tests/test_blackboard.py tests/test_events.py tests/test_storage.py
git commit -m "Consolidate blackboard projections"
```

---

### Task 2: Make SQL event ordering transactional and portable

**Files:**
- Modify: `src/corvid_harness/storage/models.py`
- Modify: `src/corvid_harness/storage/event_store.py`
- Modify: `src/corvid_harness/storage/migrations/versions/0001_feature_2a.py`
- Modify: `tests/test_storage.py`

**Interfaces:**
- Consumes: `BaseEvent.model_dump(mode="json")` and SQLAlchemy `async_sessionmaker[AsyncSession]`.
- Produces: `EventLogPositionRow(id: int, last_offset: int)` and unchanged `SqlEventStore.append/read/last_offset` behavior with database-owned offsets.

- [ ] **Step 1: Extend the SQLite contract tests**

Update `_sqlite_sm()` to seed the singleton row after `Base.metadata.create_all`:

```python
async with async_sessionmaker(engine, expire_on_commit=False)() as session:
    session.add(EventLogPositionRow(id=1, last_offset=-1))
    await session.commit()
```

Import `IntegrityError`, `EventLogPositionRow`, and add:

```python
async def test_sql_store_duplicate_event_id_rolls_back_offset(tmp_path: Path):
    sm = await _sqlite_sm(tmp_path)
    store = SqlEventStore(sm)
    duplicate = MemoryWritten(session_id="s", key="k", payload="v")

    assert (await store.append(duplicate)).offset == 0
    with pytest.raises(IntegrityError):
        await store.append(duplicate)

    next_event = MemoryWritten(session_id="s", key="next", payload="v")
    assert (await store.append(next_event)).offset == 1
```

- [ ] **Step 2: Run the SQL store tests and verify failure**

Run:

```bash
uv run pytest tests/test_storage.py -q
```

Expected: FAIL on the second append and because `EventLogPositionRow` is not defined.

- [ ] **Step 3: Reduce the ORM schema to the owned runtime tables**

In `models.py`, use portable SQLAlchemy UUID/JSON types and retain the
PostgreSQL JSONB variant:

```python
from uuid import UUID

from sqlalchemy import BigInteger, CheckConstraint, DateTime, Integer, JSON, String, Uuid
from sqlalchemy.dialects.postgresql import JSONB

_Json = JSON().with_variant(JSONB(), "postgresql")


class EventLogPositionRow(Base):
    __tablename__ = "event_log_position"
    __table_args__ = (CheckConstraint("id = 1", name="ck_event_log_position_singleton"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    last_offset: Mapped[int] = mapped_column(BigInteger, nullable=False)


class EventRow(Base):
    __tablename__ = "events"

    offset: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=False)
    type: Mapped[str] = mapped_column(String(64), index=True)
    event_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), unique=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict] = mapped_column(_Json)
```

Delete `ProjectionSnapshotRow`, `SessionRow`, `DurableStateRow`,
`SharedMemoryRow`, unused imports, and `_utcnow()`.

- [ ] **Step 4: Allocate and insert offsets in one transaction**

Replace the `max(offset) + 1` query in `SqlEventStore.append()`:

```python
from sqlalchemy import select, update

from .models import EventLogPositionRow, EventRow


async def append(self, event: BaseEvent) -> EventEnvelope:
    payload = event.model_dump(mode="json")
    async with self._sm() as session:
        stmt = (
            update(EventLogPositionRow)
            .where(EventLogPositionRow.id == 1)
            .values(last_offset=EventLogPositionRow.last_offset + 1)
            .returning(EventLogPositionRow.last_offset)
        )
        offset = await session.scalar(stmt)
        if offset is None:
            raise RuntimeError("event_log_position row is missing; run Alembic migrations")
        session.add(
            EventRow(
                offset=offset,
                type=event.type,
                event_id=event.event_id,
                session_id=event.session_id,
                timestamp=event.timestamp,
                payload=payload,
            )
        )
        await session.commit()
    self._last_offset = offset
    return EventEnvelope(offset=offset, event=event)
```

Do not catch `IntegrityError`: duplicate `event_id` is a contract violation and
must fail visibly. Transaction rollback preserves the counter value.

- [ ] **Step 5: Rewrite the unapplied initial migration**

Make `upgrade()` create only the counter and event tables, then seed the counter:

```python
def upgrade() -> None:
    position = op.create_table(
        "event_log_position",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("last_offset", sa.BigInteger(), nullable=False),
        sa.CheckConstraint("id = 1", name="ck_event_log_position_singleton"),
    )
    op.bulk_insert(position, [{"id": 1, "last_offset": -1}])
    op.create_table(
        "events",
        sa.Column("offset", sa.BigInteger(), primary_key=True, autoincrement=False),
        sa.Column("type", sa.String(length=64), nullable=False),
        sa.Column("event_id", postgresql.UUID(as_uuid=True), nullable=False, unique=True),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
    )
    op.create_index("ix_events_type", "events", ["type"])
    op.create_index("ix_events_session_id", "events", ["session_id"])


def downgrade() -> None:
    op.drop_index("ix_events_session_id", table_name="events")
    op.drop_index("ix_events_type", table_name="events")
    op.drop_table("events")
    op.drop_table("event_log_position")
```

- [ ] **Step 6: Run SQLite storage and style checks**

Run:

```bash
uv run pytest tests/test_storage.py -q
uv run ruff check src/corvid_harness/storage tests/test_storage.py
```

Expected: all SQLite storage tests PASS and Ruff reports no errors.

- [ ] **Step 7: Commit transactional SQL ordering**

```bash
git add src/corvid_harness/storage tests/test_storage.py
git commit -m "Make SQL event ordering transactional"
```

---

### Task 3: Fix async migrations and prove PostgreSQL behavior

**Files:**
- Modify: `src/corvid_harness/storage/migrations/env.py`
- Create: `tests/test_postgres_storage.py`

**Interfaces:**
- Consumes: `TEST_DATABASE_URL`, Alembic revision `0001_feature_2a`, `SqlEventStore`, and `make_sessionmaker(database_url)`.
- Produces: an optional local but CI-required PostgreSQL contract suite; no production interface changes.

- [ ] **Step 1: Add the disposable PostgreSQL contract module**

Create `tests/test_postgres_storage.py`:

```python
"""PostgreSQL-only storage contracts; TEST_DATABASE_URL must be disposable."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import delete, update
from sqlalchemy.engine import make_url

from corvid_harness.events import MemoryWritten
from corvid_harness.storage import SqlEventStore
from corvid_harness.storage.db import make_sessionmaker
from corvid_harness.storage.models import EventLogPositionRow, EventRow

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

    assert stored.event.event_id == original.event_id
    assert stored.event.timestamp == original.timestamp
    assert stored.event.payload == original.payload
```

The database named by `TEST_DATABASE_URL` is destroyed to Alembic base before
and after this module. Never point it at a shared or production database.

- [ ] **Step 2: Run the PostgreSQL test and confirm the async migration fails**

Run:

```bash
TEST_DATABASE_URL=postgresql+asyncpg://corvid-harness:corvid-harness@localhost:5432/corvid_harness_test uv run pytest tests/test_postgres_storage.py -q
```

Expected before the fix: FAIL while Alembic's synchronous engine tries to use the `asyncpg` dialect. If `TEST_DATABASE_URL` is unavailable, record SKIP and rely on CI for this red/green cycle.

- [ ] **Step 3: Convert Alembic online execution to the async pattern**

Replace the online migration path in `env.py` while keeping offline generation synchronous:

```python
import asyncio

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config


def do_run_migrations(connection: Connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())
```

Remove `engine_from_config`. Keep `run_migrations_offline()` and the final
offline/online branch unchanged.

- [ ] **Step 4: Run migration and PostgreSQL contracts**

Run:

```bash
TEST_DATABASE_URL=postgresql+asyncpg://corvid-harness:corvid-harness@localhost:5432/corvid_harness_test uv run pytest tests/test_postgres_storage.py -q
uv run ruff check src/corvid_harness/storage/migrations tests/test_postgres_storage.py
```

Expected: 3 PASS with PostgreSQL available; the test module may SKIP locally only when the URL is absent. Ruff must pass in either case.

- [ ] **Step 5: Commit PostgreSQL contract coverage**

```bash
git add src/corvid_harness/storage/migrations/env.py tests/test_postgres_storage.py
git commit -m "Add PostgreSQL storage contracts"
```

---

### Task 4: Construct one store, bus, and replay-first startup path

**Files:**
- Modify: `src/corvid_harness/deps.py`
- Modify: `src/corvid_harness/events/bus.py`
- Modify: `src/corvid_harness/agent.py`
- Modify: `tests/test_smoke.py`

**Interfaces:**
- Consumes: `Blackboard(bus)`, `EventStore()`, `SqlEventStore(sessionmaker)`, and `settings.database_url`.
- Produces: `make_deps(workspace)` with one immutable event-store choice and a first `before_run` hook that calls `EventBus.replay()`.

- [ ] **Step 1: Add construction-path smoke coverage**

In `tests/test_smoke.py`, add:

```python
from corvid_harness.blackboard import Blackboard
from corvid_harness.config import settings
from corvid_harness.events import EventStore
from corvid_harness.storage import SqlEventStore


def test_make_deps_uses_one_in_memory_store_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_url", "")

    deps = make_deps(tmp_path)

    assert isinstance(deps.bus.store, EventStore)
    assert isinstance(deps.blackboard, Blackboard)
    assert deps.blackboard.bus is deps.bus


def test_make_deps_selects_sql_store_before_bus_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_url", "sqlite+aiosqlite:///:memory:")

    deps = make_deps(tmp_path)

    assert isinstance(deps.bus.store, SqlEventStore)
    assert deps.blackboard.bus is deps.bus
```

These tests construct an engine but do not connect or treat SQLite as a
production configuration.

- [ ] **Step 2: Run the construction tests and verify failure**

Run:

```bash
uv run pytest tests/test_smoke.py::test_make_deps_uses_one_in_memory_store_by_default tests/test_smoke.py::test_make_deps_selects_sql_store_before_bus_construction -q
```

Expected: FAIL because `make_deps()` still constructs and then replaces the store and still imports removed blackboard classes.

- [ ] **Step 3: Select the store before constructing the bus**

Replace `_make_store_and_blackboard()` with:

```python
def _make_event_store():
    from .config import settings  # noqa: PLC0415

    if not settings.database_url:
        return EventStore()
    from .storage import SqlEventStore  # noqa: PLC0415
    from .storage.db import make_sessionmaker  # noqa: PLC0415

    return SqlEventStore(make_sessionmaker(settings.database_url))
```

Then construct dependencies in this order:

```python
from .blackboard import Blackboard

store = _make_event_store()
bus = EventBus(store)
state = SessionState()
run_control = _make_run_control()
skills = _make_skills(workspace)
blackboard = Blackboard(bus)
```

Keep subscriber order and the returned `Deps` fields unchanged.

- [ ] **Step 4: Remove store replacement and replay before new run events**

Delete `EventBus.replace_store()` and update its module comments to describe the
in-memory and SQL adapters without naming a PostgreSQL-only adapter.

Replace `_blackboard_startup_hooks()` with:

```python
def _event_replay_hooks() -> Hooks:
    hooks = Hooks()

    @hooks.on.before_run
    async def startup(ctx: RunContext[Deps]) -> None:
        await ctx.deps.bus.replay()

    return hooks
```

Place `_event_replay_hooks()` before `_event_hooks()` in the capability list so
the persisted log is dispatched before `SessionStarted` for the new run is
published. `EventBus` is the single owner of replay idempotence, serialization,
and retry-after-read-failure behavior.

- [ ] **Step 5: Prove the old construction path is gone**

Run:

```bash
rg -n 'replace_store|_make_store_and_blackboard|_blackboard_startup_hooks|InMemoryBlackboard|SqlBlackboard' src tests
```

Expected: no matches.

- [ ] **Step 6: Run focused and full verification**

Run:

```bash
uv run pytest tests/test_smoke.py tests/test_blackboard.py tests/test_storage.py -q
uv run pytest -q
uv run ruff check .
```

Expected: all tests PASS and Ruff reports no errors. The PostgreSQL module may be skipped when `TEST_DATABASE_URL` is absent.

- [ ] **Step 7: Commit the single construction path**

```bash
git add src/corvid_harness/deps.py src/corvid_harness/events/bus.py src/corvid_harness/agent.py tests/test_smoke.py
git commit -m "Replay one event bus at startup"
```

---

### Task 5: Align operator and feature documentation

**Files:**
- Modify: `.env.example`
- Modify: `docs/20260809-feature-2-blackboard-postgres.md`
- Modify: `docs/20260809-sql-blackboard-redesign.md`

**Interfaces:**
- Consumes: the verified commands and final names from Tasks 1-4.
- Produces: accurate setup, status, and limitation documentation; no runtime interface.

- [ ] **Step 1: Document the production database setting**

Add this block to `.env.example` without real credentials:

```dotenv
# --- Blackboard persistence (PostgreSQL production only) ---
# Apply migrations before starting Corvid Harness:
# DATABASE_URL=postgresql+asyncpg://corvid-harness:password@localhost/corvid-harness
DATABASE_URL=
```

- [ ] **Step 2: Replace stale Feature 2 implementation claims**

In `docs/20260809-feature-2-blackboard-postgres.md`, replace the contradictory
2a landed/status material with a short pointer containing these exact facts:

```markdown
> **Storage redesign:** The authoritative SQL storage and rollout design is
> [`20260809-sql-blackboard-redesign.md`](20260809-sql-blackboard-redesign.md).
> PostgreSQL persists the event log; SQLite is a fast adapter-test dialect.
> Blackboard projections are process-local in this phase, and cross-process
> projection freshness is deferred to the shared-projector phase.
```

Do not duplicate the redesign's schema or delivery plan in the older document.
Retain its event, repository, permission, session, and `StatePayload` domain
contracts.

- [ ] **Step 3: Mark the redesign implemented only after verification**

After Tasks 1-4 pass, change the redesign header from:

```markdown
**Status:** Approved design
```

to:

```markdown
**Status:** Implemented
```

Keep `5 failed, 107 passed` as the labeled review-time evidence. Add a short
implementation-result note with the actual final `uv run pytest -q` count so
historical findings are not presented as current runtime status.

- [ ] **Step 4: Check documentation for stale names and claims**

Run:

```bash
rg -n 'PostgresEventStore|PostgresBlackboard|sequence-backed|no SQLite|snapshot_all|SqlBlackboard' README.md docs src tests
```

Expected: no stale implementation claims. Historical discussion may remain only
when explicitly labeled as superseded.

- [ ] **Step 5: Run the final gate**

Run:

```bash
uv run pytest -q
uv run ruff check .
```

With PostgreSQL available, also run:

```bash
TEST_DATABASE_URL=postgresql+asyncpg://corvid-harness:corvid-harness@localhost:5432/corvid_harness_test uv run pytest tests/test_postgres_storage.py -q
```

Expected: all available tests PASS, Ruff passes, and PostgreSQL contracts are 3 PASS rather than skipped before merge.

- [ ] **Step 6: Commit documentation alignment**

```bash
git add .env.example docs/20260809-feature-2-blackboard-postgres.md docs/20260809-sql-blackboard-redesign.md
git commit -m "Document SQL blackboard operation"
```

---

## Completion checklist

- [ ] `SqlEventStore` never queries `max(offset)` during append.
- [ ] Counter allocation and event insertion commit or roll back together.
- [ ] Duplicate `event_id` insertion rolls back without consuming an offset.
- [ ] The SQLite storage suite passes through the production adapter code.
- [ ] The PostgreSQL suite proves migrations and concurrent writers.
- [ ] One concrete `Blackboard` owns all process-local projections.
- [ ] Failed replay reads remain retryable; concurrent first loads replay once.
- [ ] Snapshot code and unused SQL read-model tables are absent.
- [ ] `make_deps()` constructs one selected store and one bus.
- [ ] Cross-process projection freshness is documented as deferred.
- [ ] Full pytest and Ruff gates pass.
