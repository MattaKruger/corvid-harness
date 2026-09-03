# SQL Blackboard redesign

**Status:** Implemented

## 1. Purpose

Persist the append-only event log in PostgreSQL for production while keeping
SQLite as a fast test dialect. The design must not prevent multiple Corvid Harness
processes from sharing one PostgreSQL database in the future.

The event log remains the source of truth. Blackboard memory, durable state,
and session data are projections derived from that log.

## 2. Current implementation review

**Verdict: IMPLEMENTATION FIX REQUIRED.**

The review-time assessment compared the pre-redesign tree with
`docs/20260809-feature-2-blackboard-postgres.md`. There is no Git history or
deterministic changelist, so the evidence is the current source, schema, and
test suite. At review time, `uv run pytest -q` reported **5 failed, 107 passed**;
all five failures were in `tests/test_storage.py`.

**Implementation result:** the standard suite now reports **116 passed, 3
skipped**; the three PostgreSQL contracts pass against the disposable test
database when `TEST_DATABASE_URL` is configured.

**Summary:** the projection domain model is reusable, but the SQL append,
recovery, migration, and test contracts do not yet support the stated feature.

### Blocking findings

1. **Offset allocation fails on the second event.**
   `SqlEventStore.append()` uses `(current_max or -1) + 1`. Offset `0` is
   falsey, so the next event also receives `0` and violates the primary key.

2. **`max(offset) + 1` cannot support multiple processes.**
   `EventBus` serializes appends only within one process. Two processes can
   read the same maximum and attempt the same offset. PostgreSQL must own
   offset allocation.

3. **Process-local projections become stale with multiple writers.**
   A process dispatches only events published through its own `EventBus`.
   Events appended by another process are durable but invisible to its local
   blackboard until replay. The current implementation must not claim
   multi-process read consistency.

4. **Snapshot recovery can silently skip events.**
   `load_or_rebuild()` resumes from the maximum projection offset. If one
   projection has an older or missing snapshot, events needed by that
   projection are skipped.

### Major findings

1. **Session snapshots cannot be restored.**
   `snapshot_all()` saves session rows, but `SessionProjection` has no
   `from_snapshot()` method. The data is ignored during recovery.

2. **Snapshots have no runtime persistence boundary.**
   `snapshot_all()` is called only by tests. There is no run-end, interval, or
   shutdown path, so production always relies on full event replay anyway.

3. **The Alembic online path is incompatible with the configured async URL.**
   The migration environment uses synchronous `engine_from_config()` while the
   documented URL uses `postgresql+asyncpg`.

4. **SQLite tests do not exercise the production migration.**
   Tests create tables from ORM metadata. This is useful adapter coverage, but
   it cannot prove that the PostgreSQL migration applies or matches the ORM.

5. **Startup failure is remembered as success.**
   The `before_run` hook sets its `done` flag before replay completes. A
   transient database failure prevents every later run from retrying startup.

6. **The schema contains unused read-model tables.**
   `sessions`, `durable_state`, and `shared_memory` are migrated and mapped but
   no production code reads or writes them. They imply durability and
   cross-process visibility that the implementation does not provide.

### Documentation drift

The existing Feature 2 document simultaneously says tests use no SQLite and
claims a sequence-backed PostgreSQL store has landed. The current code instead
uses SQLite tests and application-assigned offsets. This document supersedes
those storage and rollout claims; the domain contracts in the earlier document
remain unchanged.

### Minor findings

- Storage names alternate between `PostgresEventStore`, `SqlEventStore`,
  `PostgresBlackboard`, and `SqlBlackboard`. Use `SqlEventStore` for the portable
  adapter and one storage-agnostic `Blackboard` for projections.
- Comments describe snapshot and table behavior that no runtime path performs.

### Spec patch recommendations

- Replace the earlier sequence, snapshot, and landed-status claims with the
  decisions and delivery phases in this document.
- Preserve the earlier event types, repository semantics, permission model,
  session scoping, and `StatePayload` contract.

### Implementation fix recommendations

- Implement the delivery sequence in section 8 before calling Feature 2a
  production-ready.
- Do not patch only the falsey-zero expression; that would leave offset
  allocation unsafe across processes.

### Open decisions

None for this phase. Snapshot performance thresholds and shared projector
deployment belong to later, measured work.

### Reviewer confidence

High for code and SQLite runtime findings; medium for PostgreSQL behavior
because no live PostgreSQL contract test exists yet.

## 3. Design decisions

### 3.1 One durable seam: `EventStore`

Only event persistence varies by environment:

- `EventStore` is the in-memory adapter for unit tests and no-database mode.
- `SqlEventStore` is the SQLAlchemy adapter used with SQLite and PostgreSQL.

Both satisfy the existing `append()`, `read()`, and `last_offset` interface.
Callers publish only through `EventBus`.

There is no separate SQL blackboard implementation. The current
`InMemoryBlackboard` and `SqlBlackboard` construction paths become one concrete,
storage-agnostic `Blackboard` projection module. It receives an `EventBus`,
subscribes its projections, and knows nothing about SQLAlchemy or replay
lifecycle.

This places the seam at the event log, where behavior actually varies, and
keeps projection behavior local to one implementation.

### 3.2 Database-owned offsets

Offset allocation uses a singleton `event_log_position` row seeded with
`last_offset = -1`. In the same transaction as the event insert,
`SqlEventStore` atomically increments `last_offset` with
`UPDATE ... RETURNING`, uses the returned value as `events.offset`, and commits
both changes together.

- PostgreSQL's row lock serializes concurrent allocators until commit.
- SQLite's write transaction provides the equivalent behavior for tests.
- A rollback also rolls back the counter, so committed events form a contiguous
  prefix that a future projector can checkpoint safely.

No code queries `max(offset)` during append. This makes concurrent PostgreSQL
writers safe without an application-level distributed lock. A database identity
or sequence alone is insufficient: a higher offset may commit before an earlier
transaction, causing a checkpointing projector to skip the late commit.

`event_id` is unique. A duplicated logical event fails visibly instead of
being recorded twice. Automatic retry/idempotent-return behavior is deferred
until an actual retrying caller exists.

### 3.3 Replay instead of snapshots in this phase

Startup calls `EventBus.replay()` to dispatch the event log from offset `0` to
every process-local subscriber, including blackboard repositories,
`SessionState`, and `RunControl`. Snapshot storage, snapshot lifecycle methods,
and the `projection_snapshots` table are removed from this phase.

This is the behavior production already depends on, without the partial
snapshot correctness hazards. Add snapshots only after measured startup time
shows full replay is a problem. A later snapshot design must restore every
projection independently and replay each from its own offset; it must never use
the maximum offset across projections.

### 3.4 Startup lifecycle

The agent's first `before_run` hook calls the idempotent `EventBus.replay()`
operation before any hook publishes a new run event. Replay uses the bus's
existing async lock so concurrent first runs cannot replay twice or interleave a
new publish. The replayed flag is set only after successful dispatch. A failed
database read is reported and may be retried by the next run.

A subscriber failure after dispatch begins poisons that bus instance: later
replay attempts re-raise without dispatching duplicates. Fix the projection or
event and restart with fresh projections. Persisted-event deserialization is
completed before dispatch begins.

An event is committed before local subscribers run. If a subscriber fails, the
publish call fails, but the durable event remains recoverable by replay. Unknown
or invalid persisted events fail startup loudly rather than producing a partial
projection.

### 3.5 Configuration and migrations

`make_deps()` chooses the event-store adapter first and constructs `EventBus`
once. It does not build an in-memory store and replace it afterward.

- Blank `DATABASE_URL`: in-memory `EventStore`.
- PostgreSQL `DATABASE_URL`: `SqlEventStore` using the shared async
  sessionmaker.
- SQLite is supported for storage contract tests, not as a production mode.

Alembic uses SQLAlchemy's async migration pattern with
`async_engine_from_config()` and `connection.run_sync()`. Application startup
does not create or migrate schema; deployment applies `alembic upgrade head`
before starting writers.

Because the repository currently has no commit or deployment history, the
initial migration may be corrected in place. If any environment has already
applied revision `0001_feature_2a`, preserve it and add a new corrective
migration instead.

## 4. Data model for this phase

The source-of-truth event table and its owned position row are required:

| Column | PostgreSQL type | Contract |
|---|---|---|
| `offset` | `BIGINT` | Primary key; database-owned committed order |
| `event_id` | `UUID` | Unique logical event identity |
| `type` | `VARCHAR(64)` | Registered event discriminator |
| `session_id` | `VARCHAR(64)` | Indexed conversation identity |
| `timestamp` | `TIMESTAMPTZ` | Event creation time |
| `payload` | `JSONB` | Complete serialized event |

The ORM uses portable UUID and JSON types with PostgreSQL variants. SQLite's
representation is an implementation detail of the test adapter.

`event_log_position` contains exactly one seeded row with the last allocated
offset. It is updated only by `SqlEventStore.append()` in the event insert
transaction.

`sessions`, `durable_state`, `shared_memory`, and `projection_snapshots` do not
belong in this migration because nothing uses them in this phase.

## 5. Runtime data flow

### Write

1. A repository writer creates a typed event and calls `EventBus.publish()`.
2. `SqlEventStore` reserves the next offset and inserts the event in one
   transaction.
3. After commit, `EventBus` dispatches the envelope to local projections in
   subscription order.
4. When `publish()` returns, the writing process has read-your-writes
   consistency.

### Startup

1. The first run acquires the event bus lock before new run events are published.
2. The store reads events in ascending offset order.
3. The bus dispatches every envelope to every subscriber.
4. The bus marks replay complete and releases the lock.

### Current multi-process boundary

Concurrent processes may append safely and replay the same total order. Local
projections do **not** automatically observe events appended after their startup
by another process. Running multiple reader/writer processes against one
database therefore remains unsupported until the next phase.

## 6. Future multi-process projection phase

When multiple active processes are required, add one durable projector rather
than synchronization logic to every caller:

1. A projector reads events after its durable checkpoint in offset order.
2. In one transaction, it applies a batch to SQL read-model tables and advances
   the checkpoint.
3. Blackboard readers query those shared tables instead of process-local state.
4. A writer that requires read-your-writes waits until the projector checkpoint
   reaches its returned event offset.

Start with bounded polling. PostgreSQL `LISTEN/NOTIFY` is only a wake-up
optimization; replay from the durable offset remains the correctness mechanism.
Projector ownership may use a PostgreSQL advisory lock when more than one
projector process is deployed.

The future tables are introduced with the projector that owns them, not before.

## 7. Verification strategy

### Unit tests

Use the in-memory store to verify blackboard projection semantics, permissions,
session isolation, and complete replay. These tests remain database-free.

### SQLite storage contract tests

Run the same `SqlEventStore` code against SQLite to verify:

- database-owned monotonic offsets;
- ordered `read(from_offset)` behavior;
- typed event serialization round trips;
- uniqueness of `event_id`;
- replay through the concrete blackboard module.

SQLite tests are fast adapter tests, not evidence of PostgreSQL compatibility.

### PostgreSQL contract tests

Production and CI target the current stable major, PostgreSQL 18. CI should use
the official `postgres:18-alpine` image and provide it through
`TEST_DATABASE_URL`; no new testcontainers dependency is required. The focused
suite must:

- apply Alembic from an empty database;
- append concurrently through separate store/sessionmaker instances;
- assert unique, contiguous offsets and ordered replay;
- verify UUID, timezone, and JSONB round trips;
- compare Alembic head with ORM metadata.

The regular unit suite may run without PostgreSQL. The PostgreSQL contract suite
is required before merging storage or migration changes.

### Required commands

```text
uv run pytest tests/test_blackboard.py tests/test_storage.py -q
TEST_DATABASE_URL=postgresql+asyncpg://... uv run pytest tests/test_postgres_storage.py -q
uv run pytest -q
uv run ruff check .
```

## 8. Delivery sequence

1. Correct the SQL event schema and async Alembic environment.
2. Make `SqlEventStore` use transactional database-owned offset allocation.
3. Consolidate blackboard construction and move full-log replay to `EventBus`.
4. Remove snapshot code and unused read-model tables from this phase.
5. Make startup loading retryable and concurrency-safe.
6. Keep SQLite contract tests and add the PostgreSQL contract suite.
7. Update the earlier Feature 2 status section to reference this design.

Each step preserves the event and repository interfaces used by callers.

## 9. Explicit non-goals

- No production SQLite mode.
- No process-local distributed lock.
- No `max(offset) + 1` allocation.
- No snapshot system without a measured replay problem.
- No unused materialized read-model tables.
- No `LISTEN/NOTIFY`, projector fleet, or cross-process read consistency in the
  current implementation phase.
- No new storage abstraction above SQLAlchemy.

## 10. Acceptance criteria

- Two PostgreSQL connections can append concurrently without duplicate offsets
  or failed primary-key allocation.
- SQLite and PostgreSQL execute the same `SqlEventStore` append/read code.
- A fresh process rebuilds all event-bus projections from the complete log.
- A failed first load can succeed on a later run.
- The initial PostgreSQL migration runs through the async Alembic environment.
- The schema contains no tables without an owning runtime path.
- Documentation states that cross-process projection freshness is deferred,
  while the event-log foundation is safe for that future phase.
