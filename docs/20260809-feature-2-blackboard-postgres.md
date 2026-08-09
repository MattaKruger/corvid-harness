# Feature 2 — Blackboard (Postgres)

**Status:** 2a implemented (in-memory + Postgres storage seam); 2b (PEEK storage) pending
**Date:** 2026-08-09 (drafted) · 2026-08-09 (decisions resolved) · 2026-08-09 (2a landed)
**Lives in:** `deverino-v2` (package `deverino_v2`).
**Depends on:**
- `deverino_v2/events/` — the event spine. Feature 2 backs `EventStore` with
  Postgres and adds blackboard event types to the single `BaseEvent` hierarchy.
- `deverino_v2/deps.py` — `Deps` is the single injection seam; the blackboard is
  assembled here alongside the existing store/bus/projections.
- `deverino_v2/skills/context.py` — `SkillContext` grows a permitted blackboard
  view (unblocks the deferred `delegate_task` memory write).
- `deverino_v2/skills/manifest.py` — `SkillPermissions` is parsed today but
  unenforced until Feature 2.
**Feeds:**
- Feature 3 (PEEK) — `ContextMapRepo` and `DocsRepo` storage seams land here; the
  Distiller/Cartographer/ingest *logic* lands in Feature 3 and writes through
  these repos.
- The `state` dynamic prompt block (`prompts/blocks.py`) — grows to render the
  durable `StatePayload` (notes/decisions/facts) once `StateRepo` exists.

---

## 1. What this is

A **Postgres-backed blackboard** that is the durable home for everything the
agent run leaves behind: session metadata, durable context (notes/decisions/facts),
shared memory, document corpus, and the context map. The event log is the source
of truth; the blackboard's tables are **derived read models** (populated by
projections) plus **bulk-content side tables** (chunks/embeddings) that bypass the
log by design.

It replaces the old harness's `BlackboardDatabase` — a 1,296-line SQLModel
monolith spanning 6+ domains, with in-place state mutation (`version++`, `dirty`)
and side-effect events, a `__getattr__` permission proxy keyed off a hardcoded
`_WRITE_METHODS` set, a parallel `ContextMapEvent` stream, `state_proposals`
ceremony, and `session_messages` snapshots.

### Goals
- Back `EventStore` with Postgres; the event log becomes the **durable** source
  of truth (today it is in-memory).
- Split the monolith into focused repositories — `Session`, `State`, `Memory`,
  `Docs`, `ContextMap` — each owning its tables and exposing **explicit typed
  read/write interfaces**. No `__getattr__` proxy, no `_WRITE_METHODS` set.
- Persist each projection's `last_offset` + snapshot so restart is cheap (replay
  from `last_offset + 1`). The `rebuild_from(store)` seam already anticipates this.
- Keep the `StatePayload` / `build_state_context` idea (durable, readable
  context); drop the `state_proposals` ceremony (resolved Open Q5 — the event log
  plays the role proposals played).
- Enforce skill permissions via per-repo typed views, not a single coarse
  `blackboard: read|read_write|none` flag.
- Unblocks the deferred `delegate_task` memory write and the `SkillPermissions`
  field on the manifest (parsed today, unenforced until Feature 2).

### Non-Goals
- The PEEK *logic* (Distiller, Cartographer, embedder, materializer poller) —
  Feature 3. Feature 2 lands the **storage seam** those write through.
- A second event stream. Context-map events merge into the single `BaseEvent`
  hierarchy (no `ContextMapEvent` family, no `ContextEventBridge`).
- Two-phase approval / `state_proposals`. YAGNI until a consumer asks; if ever
  needed, model as distinct event types (`StateChangeProposed` →
  `Accepted`/`Rejected`) + a pending-state projection.
- Reintroducing `session_messages` snapshots. Prefer pydantic-ai message history
  (the TUI already threads `message_history` across turns).
- In-place state mutation with side-effect events. Writes append events;
  projections derive. No `version++`, no `dirty`.

---

## 2. Old → New mapping

| Old (`harness_poc/core/storage/`) | New | Disposition |
|---|---|---|
| `BlackboardDatabase` (1,296 lines, 6 domains) | 5 repos behind Protocols | Split |
| `blackboard_proxy.py` (`__getattr__` + `_WRITE_METHODS`) | Per-repo `Reader`/`Writer` Protocol views | Replaced |
| `permissions.py` `SkillPermissions(blackboard: one flag)` | Per-repo permissions on the manifest | Replaced |
| `DbStateEvent` + `DbContextMapEvent` (two streams) | Single `BaseEvent` hierarchy | Merged |
| `DbSessionState` / `DbProjectState` (in-place `version++`/`dirty`) | `StateRepo` projection (snapshot at `last_offset`) | Derived |
| `DbStateProposal` | — | **Cut** (Open Q5) |
| `DbSessionMessage` (messages blob snapshots) | — | **Cut** (framework owns history) |
| `DbSharedMemory` (in-place overwrite) | `MemoryRepo` projection (append events) | Derived |
| `DbDocumentSource` / `DbDocumentChunk` | `DocsRepo` (bulk side tables) | Kept (storage seam) |
| `DbContextMap` / `DbContextMapCycle` / `DbMaterializedContextMap` | `ContextMapRepo` | Kept (storage seam; logic = Feature 3) |
| `DbContextMapEmbedding` / `DbContextMapRetrievalEmbedding` (pgvector) | `ContextMapRepo` embeddings tables | Kept (Feature 3 populates) |
| `DbSessionSnapshot` (per-session `last_offset` + `state_payload`) | Generic `ProjectionSnapshot` table | Generalized |

---

## 3. Architecture

```mermaid
graph TD
    Writers["Writers<br/>agent hooks · skills (permitted views)<br/>PEEK ingest (Feature 3)"]
    Bus["EventBus.publish<br/>bus.py — the only write path"]
    Store["EventStore<br/>PostgresEventStore (prod)<br/>InMemoryEventStore (tests)"]
    Log[("events table<br/>append-only · monotonic offset")]
    Subs["Projections (subscribed, in order)"]
    Sess["SessionState<br/>(existing live projection)"]
    Ctrl["RunControl<br/>(existing live projection)"]
    BB["Blackboard projections<br/>(new, durable)"]
    Snap[("projection_snapshots table<br/>name · last_offset · snapshot_json")]

    Writers -->|publish event| Bus
    Bus -->|append| Store
    Store --> Log
    Bus -->|dispatch envelope| Subs
    Subs --> Sess
    Subs --> Ctrl
    Subs --> BB
    BB -->|persist snapshot| Snap
    BB -.->|on restart: load snapshot,<br/>replay from last_offset+1| Store

    Bulk["PEEK ingest (Feature 3)<br/>chunks + embeddings"]
    Side[("docs / context_map / embeddings tables<br/>(bulk — bypass the log)")]
    Bulk -->|write bulk directly| Side
    Bulk -->|publish thin signal event| Bus
```

### The two kinds of tables

The blackboard is **not** a CRUD store you mutate. Two table families:

1. **Event log** — `events` (the source of truth, owned by `EventStore`). One
   write path: `EventBus.publish`. Small payloads only (`_MAX_PAYLOAD = 2000`
   already in `events/base.py`: "large payloads belong in the blackboard, not the
   log").
2. **Read models + bulk content** — owned by repos. Populated by projections
   (read models) or by the ingest pipeline (bulk content). A bulk write publishes
   a **thin signal event** (`DocIngested`) on the log; the chunks/embeddings live
   in side tables keyed by `source_id`. This is the deliberate seam: the log
   carries signals, the blackboard carries bulk.

### Why event-sourced read models

The old harness mutated state in place (`version++`, `dirty`) and appended events
as a side effect — so the log was not the source of truth. Here, writes **are**
event appends; `MemoryRepo.read(key)` and `StateRepo.load()` query a
projection-derived table. The projection folds events incrementally and persists
`last_offset`; on restart it loads its snapshot and replays `store.read(last_offset
+ 1)`. This is exactly the `rebuild_from(store)` + `last_offset` seam
`SessionState` already implements — generalized to durable projections.

---

## 4. Schema

Driver/migration stack (resolved): **SQLAlchemy 2.0 async + Alembic** — one
driver, versioned migrations, `pgvector.sqlalchemy` for Feature 3. Unit tests use
**in-memory fakes** behind the same Protocols (no SQLite). `asyncpg` is the
underlying Postgres dialect driver. The shapes below are driver-agnostic.

### 4.1 `events` — the durable log (owned by `EventStore`)

| Column | Type | Notes |
|---|---|---|
| `offset` | `BIGINT` PK | monotonic, assigned on append |
| `type` | `TEXT` | discriminator (`EVENT_REGISTRY` key) |
| `event_id` | `UUID` | `BaseEvent.event_id` |
| `session_id` | `TEXT` | indexed |
| `timestamp` | `TIMESTAMPTZ` | |
| `payload` | `JSONB` | the serialized event |

Append must be atomic and monotonic under concurrency — a `SERIAL`/`IDENTITY`
column or an explicit `nextval`, inside the same transaction as the dispatch the
bus already serializes with its `asyncio.Lock`. `read(from_offset)` is a single
indexed range scan.

### 4.2 `projection_snapshots` — the restart seam (generic)

One table for **all** durable projections (generalizes the old
`DbSessionSnapshot`).

| Column | Type | Notes |
|---|---|---|
| `name` | `TEXT` PK | e.g. `session_state`, `durable_state`, `memory` |
| `last_offset` | `BIGINT` | replay from `last_offset + 1` |
| `snapshot` | `JSONB` | the projection's materialized state |

### 4.3 Repository tables

**SessionRepo** — `sessions(session_id PK, status, objective, created_at)`.
Populated by `SessionStarted`. (No `session_messages`.)

**StateRepo** — durable context. `durable_state(session_id PK, payload JSONB)`,
derived from `StateAppended`/`FactSet`/`SummarySet` events. This is the kept
`StatePayload` (summary/notes/decisions/next_actions/open_questions/constraints/
changelog/facts) as a projection, not a mutated blob. The **typed sections are
kept** (resolved) — the `build_state_context` rendering and the SOUL "STATE is
compact durable context" framing assume them.

**MemoryRepo** — `shared_memory(session_id, key, payload, created_at)`, latest
per `(session_id, key)` derived from `MemoryWritten` events. **Latest-wins**
semantics: every write appends to the log (history preserved); the projection
keeps the newest value per `(session_id, key)`. Read returns latest.

**DocsRepo** (storage seam; bulk) — `document_sources(source_id PK, uri, title,
kind, content_hash, status, chunk_count, metadata, …)` and
`document_chunks(chunk_id PK, source_id FK, chunk_index, content_hash, …)`.
Written directly by ingest (bulk); signaled on the log by `DocSourceRegistered` /
`DocIngested`.

**ContextMapRepo** (storage seam; Feature 3 fills logic) —
`context_map_cycles(corpus_key PK, cycle_n)`, `context_map(corpus_key PK, map_json,
token_count, …)`, `materialized_context_maps(project_id PK, …)`, and the pgvector
embedding tables. Context-map events live on the single log (no second stream).

---

## 5. `EventStore` Postgres adapter

`events/store.py` already declares the async interface (`append`, `read`,
`last_offset`) and notes it is "the stable seam for a future `PostgresEventStore`".
Feature 2 lands it:

- `PostgresEventStore` implements the same interface. `append` runs `INSERT …
  RETURNING offset` inside the bus's serialized dispatch; `read(from_offset)` is
  an indexed range scan returning envelopes.
- `make_deps` selects the store by config: in-memory for tests / no-DB mode,
  Postgres when `DATABASE_URL` is set. The bus is unchanged — it already takes a
  `store`.
- `EventEnvelope(offset, event)` shape is unchanged; the offset just comes from
  Postgres instead of an in-memory counter.

---

## 6. New event types (single hierarchy)

All on the existing `BaseEvent` (pydantic, `frozen=True`, `type` discriminator +
`register_event`, `_truncate`d payloads). Feature 2 lands the live ones; the
context-map types are sketched but populated by Feature 3.

- `MemoryWritten(session_id, key, payload)` — memory write.
- `StateAppended(session_id, section, text)` — append to a `StatePayload` section.
- `FactSet(session_id, key, value)` — set a durable fact.
- `SummarySet(session_id, summary)` — set the summary.
- `DocSourceRegistered(source_id, uri, title, kind, content_hash)` — thin signal.
- `DocIngested(source_id, chunk_count, status)` — thin signal (bulk in side table).
- `ContextMapUpdated(corpus_key)` — thin signal (Feature 3; merges the old
  `ContextMapEvent` family — no second stream, no `ContextEventBridge`).

No `state_proposals` events. Two-phase approval is YAGNI (Open Q5).

---

## 7. Repositories & the permission seam

Each repo exposes two **typed Protocol interfaces** — a `Reader` and a `Writer`.
A skill receives whichever views its `SkillPermissions` grants. There is no
`__getattr__` magic: a new write method must be added to the `Writer` Protocol,
so it cannot silently leak through a hardcoded set.

```python
class MemoryReader(Protocol):
    async def read(self, key: str) -> str | None: ...
    async def list_keys(self) -> list[str]: ...

class MemoryWriter(Protocol):
    async def write(self, key: str, payload: str | dict) -> None: ...  # publishes MemoryWritten
```

Crucially, a `Writer` does **not** mutate a table. `MemoryWriter.write` publishes
a `MemoryWritten` event via `ctx.deps.bus.publish`; the `MemoryRepo` projection
subscribes and materializes `shared_memory`. The log stays the only write path.

**Bulk exception:** `DocsWriter.ingest_chunks(...)` writes the bulk side tables
directly (chunks/embeddings are too large for the log) and then publishes the
thin `DocIngested` signal. This is the one, documented, direct-write path; it is
narrow and lives in the ingest pipeline (Feature 3), not in skill-facing code.

### Permissions (per-repo, not one flag)

The old `SkillPermissions` had one coarse `blackboard: read|read_write|none`.
The new model is per-repo, parsed from frontmatter:

```yaml
permissions:
  memory: read_write
  state: read
  docs: read
  context_map: none
```

`SkillPermissions.from_yaml` returns a frozen dataclass; each repo's
`for_permissions(perms)` returns the `Reader`, the `Reader+Writer`, or raises
`PermissionError` on a denied call. Safe-by-default: unknown/missing → `none`.

---

## 8. `Deps` & `SkillContext` wiring

`Deps` grows one field — a `Blackboard` facade — not five. The facade exposes the
repos; the live in-memory projections (`state`, `run_control`) stay where they
are.

```python
@dataclass(frozen=True, slots=True)
class Deps:
    workspace: Path
    bus: EventBus
    state: SessionState          # live run projection (unchanged)
    tool_policy: ToolPolicy
    run_control: RunControl
    skills: SkillRegistry
    blackboard: Blackboard       # NEW — holds the 5 repos + snapshot store
```

`Blackboard` is assembled in `make_deps` after the store is chosen, and its
durable projections subscribe to the bus (alongside `SessionState`/`RunControl`).
On startup each durable projection loads its snapshot from
`projection_snapshots`, then `rebuild_from(store, last_offset+1)`.

**Snapshot cadence (resolved): batched.** Projections do not persist a snapshot
on every applied event. Instead they track `last_offset` in memory and persist a
`projection_snapshots` row on a batch boundary — at run end, on a configurable
N-event interval, and before a clean shutdown. Restart replays from the last
persisted `last_offset + 1`, so a crash costs at most one batch of replay (cheap).
This trades a bounded amount of replay for far fewer snapshot writes than per-event.

**Naming (resolved):** `deps.state` is the live `SessionState`; the durable
repo is `deps.blackboard.state` (`StateRepo`). The qualifier disambiguates.

`SkillContext` grows one field — a permitted view of the blackboard, built from
`Deps.blackboard` + the skill's `SkillPermissions`. This unblocks the deferred
`delegate_task` memory write (Feature 4c explicitly deferred it to Feature 2).

```python
@dataclass(frozen=True, slots=True)
class SkillContext:
    workspace: Path
    bus: EventBus
    state: SessionState
    skills: SkillRegistry
    run_id: str
    skill_name: str
    arguments: Mapping[str, Any]
    blackboard: SkillBlackboard   # NEW — permitted Reader/Writer views
```

`SkillBlackboard` carries only what the skill may touch; `delegate_task` calls
`ctx.blackboard.memory.write(...)` and gets `PermissionError` if not granted.

---

## 9. Phased delivery

- **2a — Durable log + live repos.** `PostgresEventStore`; `SessionRepo`,
  `StateRepo`, `MemoryRepo` (logic + storage); generic `projection_snapshots`;
  `MemoryWritten`/`StateAppended`/`FactSet`/`SummarySet` events; `Deps.blackboard`
  + `SkillContext.blackboard`; per-repo permissions; the `state` prompt block
  grows to render `StatePayload`. Unblocks `delegate_task` memory write. Tests via
  in-memory fakes behind the same Protocols.
- **2b — PEEK storage seam.** `DocsRepo` + `ContextMapRepo` tables, repo
  interfaces, projection skeletons, and the pgvector schema (driver dep lands
  here). Context-map event types defined on the single hierarchy. **No PEEK
  logic** — Feature 3 fills the Distiller/Cartographer/ingest/materializer that
  write through these repos.

Each phase is independently shippable: 2a makes the blackboard real and usable
by skills; 2b hands Feature 3 its storage primitives.

---

## 10. Resolved decisions

1. **Driver/migration stack → SQLAlchemy 2.0 async + Alembic.** One driver,
   versioned migrations, `pgvector.sqlalchemy` for Feature 3. In-memory fakes
   for unit tests (no SQLite); `asyncpg` as the Postgres dialect driver.
2. **Projection snapshot cadence → batched.** Persist `last_offset` + snapshot on
   a batch boundary (run end, an N-event interval, clean shutdown), not on every
   applied event. Restart replays from `last_offset + 1` — bounded, cheap replay.
3. **Naming → `deps.blackboard.state`.** `deps.state` stays the live
   `SessionState`; the durable repo is `deps.blackboard.state` (`StateRepo`).
4. **Memory semantics → latest-wins.** Every write appends to the log (history
   preserved); the projection keeps the newest value per `(session_id, key)`.
5. **`StatePayload` → keep typed sections.** summary/notes/decisions/next_actions/
   open_questions/constraints/changelog/facts stay as structured sections, not a
   collapsed free-form blob. Matches `build_state_context` + the SOUL STATE framing.

---

## 11. What we explicitly do NOT reintroduce

- A second event stream (`ContextMapEvent` family / `ContextEventBridge`).
- The `__getattr__` permission proxy + `_WRITE_METHODS` set.
- In-place state mutation with `version++`/`dirty` + side-effect events.
- `state_proposals` / two-phase approval (YAGNI).
- `session_messages` blob snapshots (the framework owns history).
- A god-object `BlackboardDatabase` on `Deps`/`SkillContext` — repos are behind a
  facade + permitted typed views.

---

## 12. 2a — landed

**2a — Durable log + live repos.** Implemented in `src/deverino_v2/blackboard/` (seams
+ in-memory) and `src/deverino_v2/storage/` (Postgres backed):

- **New event types** on the single `BaseEvent` hierarchy (`events/base.py`):
  `MemoryWritten`, `StateAppended`, `FactSet`, `SummarySet`.
- **Repos** (Protocol `Reader`/`Writer` seams, no `__getattr__`): `MemoryRepo`
  (latest-wins, multi-session internally, keyed by `event.session_id`), `StateRepo`
  (folds events into a frozen `StatePayload` — the kept typed sections),
  `SessionProjection`. A `Writer` publishes an event via the bus; it never mutates a
table directly.
- **`StatePayload`** (`blackboard/state.py`): the kept typed sections (summary/notes/
  decisions/next_actions/open_questions/constraints/changelog/facts) as a *projection*,
  not a mutated blob — frozen, structurally composed (no `version++`/`dirty`).
- **Per-repo permissions** (`blackboard/permissions.py`): `SkillPermissions.from_mapping`
  parses the manifest's per-repo `permissions:` mapping (the legacy coarse
  `blackboard:`/`workspace:` keys are ignored, not treated as grants). `SkillBlackboard`
  is the permitted view carried on `SkillContext`; a denied repo raises
  `PermissionError` on access; write permission is enforced at each repo's `Writer`.
- **`InMemoryBlackboard`** facade + `InMemorySnapshotStore` (the test/default impl);
  durable projections subscribe to the bus, batched snapshots at `last_offset`.
- **Postgres backed** (`storage/`): `PostgresEventStore` (sequence-backed monotonic
  offsets), `SqlSnapshotStore`, `PostgresBlackboard` (reuses the in-memory projection
  code path, swaps the snapshot store), SQLAlchemy 2.0 async ORM models, Alembic
  migration `0001_feature_2a` (events / projection_snapshots / sessions /
  durable_state / shared_memory + the `events_offset_seq`). Selected by `DATABASE_URL`;
  the no-DB path stays free of the SQLAlchemy dependency.
- **Wiring**: `Deps.blackboard` (one facade field); `SkillContext.blackboard`
  (permitted view, built from the manifest permissions); the `state` prompt block
  grows to render the durable `StatePayload`; the `delegate_task` memory write is
  wired (persists to `delegate_task:<persona>`, best-effort on permission denial) and
  its `SKILL.md` permissions migrated to per-repo (`{memory: read_write, state: read}`).
  A one-shot `before_run` hook runs `blackboard.load_or_rebuild(store)` on the first
  run (the startup snapshot restore + log tail replay).
- **Session scoping**: the blackboard uses a *conversation* id (set once by the REPL/TUI
  via `blackboard.set_session`), not the per-run `ctx.run_id` (which changes each turn) —
  so durable memory/state persist across a conversation. The event log itself is not
  session-scoped; repos index by `event.session_id` and `read`/`write` use the current
  conversation.
- **Tests**: 16 blackboard tests (repos, latest-wins, batched snapshots/restart replay,
  per-repo permissions, `SkillBlackboard` denied/granted views) + 2 `delegate_task`
  memory tests (write persists; denied still returns a result). 103 tests pass; ruff
  clean on the new modules; pyrefly clean on the new code (3 pre-existing errors in
  `test_logging.py` unchanged). The Postgres path is exercised by the Alembic
  offline-SQL generation (valid Postgres DDL); a live-Postgres integration test waits
  on a testcontainers/postgres harness.

### Still to do (2b)

`DocsRepo` + `ContextMapRepo` tables + repo interfaces + projection skeletons + the
pgvector schema (driver dep lands here). Context-map event types defined on the single
hierarchy. **No PEEK logic** — Feature 3 fills the Distiller/Cartographer/ingest that
write through these repos. A live-Postgres integration test (testcontainers) for the
Postgres `EventStore`/`SqlSnapshotStore` round-trip.
