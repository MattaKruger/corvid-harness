# Test Setup Review: Gaps & Architectural Flaws

*A structured analysis of the `corvid-harness` test suite — 398 tests across 24 test files.*

---

## 1. Coverage Overview

| Domain | Tests | Lines | Key Files |
|---|---|---|---|
| Events (store/bus/projections) | 25 | 240 | `test_events.py` |
| Blackboard (state, memory, permissions) | 18 | 237 | `test_blackboard.py` |
| Agent memory (typed, supersession, ranking) | 18 | 253 | `test_agent_memory.py` |
| Paper memory | 10 | 221 | `test_paper_memory.py` |
| Control plane (breaker, stop-signal, REPL) | 13 | 275 | `test_control.py` |
| Compaction | 12 | 301 | `test_compaction.py` |
| Context map | 28 | 788 | `test_context_map.py` |
| Delegation | 25 | 803 | `test_delegation.py` |
| Skills (discovery, execution, personas, paper search) | **86** | **2,041** | `test_skills.py` |
| Documents / Ingest | 12 + 12 | 287 + 283 | `test_documents.py`, `test_ingest.py` |
| Vespa (queries, feed, deploy) | 18 | 340 | `test_vespa.py` |
| Retrieval | 6 | 93 | `test_retrieval.py` |
| Embeddings | 5 | 96 | `test_embeddings.py` |
| Storage — SQLite | 8 | 222 | `test_storage.py` |
| Storage — Postgres | **4** | 123 | `test_postgres_storage.py` |
| Config | 5 | 55 | `test_config.py` |
| Logging | 3 | 69 | `test_logging.py` |
| Agent wiring / smoke | 1 + 11 | 22 + 254 | `test_agent.py`, `test_smoke.py` |
| TUI | 27 + 10 | 1,031 + 201 | `test_tui.py`, `test_tui_turn.py` |
| Workspace events | 5 | 125 | `test_workspace_events.py` |

The suite is **well-structured overall** — strong in core domains (events, skills, TUI), thin in some edges (Postgres, pipeline integration, state-block rendering).

---

## 2. Critical Gaps (High Priority)

### 2.1 Postgres Store Coverage is Dangerously Thin

`test_postgres_storage.py` has **4 tests**, all conditional on `TEST_DATABASE_URL` being set. The in-memory `EventStore` and SQLite-backed `SqlEventStore` are well-tested (~33 tests combined), but Postgres-specific behaviours are untested:

- **Alembic migration up/down per revision** — the module fixture does a full downgrade-to-base → upgrade-to-head cycle, but only `check()` is called via `test_postgres_migration_matches_models`. Individual revision contracts (data type changes, column additions) are never verified.
- **Concurrent writes across connections** — one test exists (`test_postgres_concurrent_appends_are_contiguous`) at 20 concurrent appends. No test with higher concurrency or with mixed reads and writes.
- **`EventLogPositionRow` last_offset tracking** — never asserted after replay.
- **Rollback on integrity error** — tested against SQLite, but Postgres serialization errors differ from SQLite's constraint violations.

**Risk:** The production event store is PostgreSQL. Every other path — replay, projection rebuild, blackboard operation — is tested against in-memory or SQLite. A Postgres-specific serialization bug would pass CI and fail in production.

**Recommendation:** Add 10-15 Postgres-specific tests covering migration per-revision, concurrent read/write, replay from offset with concurrent appends, and offset tracking across connection failures. These should run unconditionally when `TEST_DATABASE_URL` is set, and `pytest.mark.skipif` when absent.

---

### 2.2 No Full Pipeline Integration Test

The pipeline `arXiv feed → fetch → parse → chunk → embed → Vespa feed` is tested only in isolated pieces. No test chains:

1. A fixture PDF through `parse_pdf` → `chunk_document` → `FakeEmbedder.embed_documents` → `CollectingIndex.feed_chunks`
2. Verifies the resulting `FeedReport` fields (fed count, no failed)
3. Verifies a subsequent `search` returns the expected chunks

The `test_ingest.py` `CollectingIndex` simulates the last hop with `FakeEmbedder(4)`, but it never asserts that the chunk-to-vector mapping is correct or that the document-id derivation in `HttpVespaIndex.feed_chunks` matches what `build_query_body` expects.

**Risk:** A refactor that breaks the agreed document-id format (used at feed-time and assumed at query-time) would pass all unit tests but silently return zero results in the TUI.

**Recommendation:** Add a test in `test_ingest.py` that runs `ingest()` with a stubbed acquisition layer, the real parse/chunk pipeline, `FakeEmbedder`, and `CollectingIndex`. Assert the feed report + that searching for the fixture title returns the chunk.

---

### 2.3 Tests Couple to Private Internals

Multiple tests reach into private attributes that are implementation details, not API:

| File | Line | What it accesses |
|---|---|---|
| `test_control.py` | 133 | `deps.bus.store._events` |
| `test_smoke.py` | 112 | `deps.bus.store._events` |
| `test_blackboard.py` | 224-226 | `bb.agent_memory._records`, `bb.agent_memory._can_write` |
| `test_compaction.py` | 69-70 | `agent.root_capability.capabilities` via `_capabilities()` helper |

These create **brittle coupling**: any internal rename, refactor, or visibility change breaks tests without changing public behaviour. The private `_events` access especially — it's the only way tests today assert event sequences, but it assumes the in-memory store (doesn't work with `SqlEventStore`).

**Recommendation:** Add public accessors:

- `EventStore.events() -> list[EventEnvelope]` (or freeze a snapshot method)
- `AgentMemory.record_count() -> int`

Then migrate assertions to use these.

---

## 3. Moderate Gaps

### 3.1 `test_skills.py` is a Monolith (86 Tests, 2,041 Lines)

This file is 2.4x larger than the next largest (`test_tui.py` at 1,031 lines). It covers 7 distinct concerns:

| Concern | Approx. test count |
|---|---|
| Frontmatter parsing | 6 |
| Discovery / dedup | 4 |
| Tool building / catalog | 5 |
| Skill execution (tool + knowledge) | 8 |
| Delegation + personas | 18 |
| `read_skill` | 5 |
| `search_papers` / `read_paper` | 22 |
| `paper_memory` / `record_finding` / `remember` | 8 |

A split into dedicated modules would improve findability and reduce merge conflicts:

- `test_skills_parsing.py`
- `test_skills_discovery.py`
- `test_skills_execution.py`
- `test_skills_personas.py` (or fold into delegation)
- `test_paper_search.py`
- `test_paper_read.py`

The delegation tests in `test_skills.py` also overlap conceptually with `test_delegation.py` — the boundary (unit vs integration through the agent tool seam) is unclear.

---

### 3.2 Thin `conftest.py` — Every Test Reinvents Setup

The single conftest (11 lines) only patches `database_url`. There are no shared fixtures for:

```python
# Every test file writes something like this, slightly differently:
store = EventStore()
bus = EventBus(store, "workspace")
bb = Blackboard(bus=bus)
bb.set_session("s1")
```

Some pass `workspace_key="workspace"`, others `"/workspace"`, some omit it. Some tests construct `Blackboard` directly, others through `make_deps`. This **duplication is a maintenance drag** and a source of subtle divergence (e.g. `test_events.py:105-126` defines `CountingStore` and `FlakyStore` as local subclasses — every test file that needs a custom store reinvents it).

**Recommendation:** Move to `conftest.py`:

```python
@pytest.fixture
def event_store() -> InMemoryEventStore: ...


@pytest.fixture
def event_bus(event_store) -> EventBus: ...


@pytest.fixture
def blackboard(event_bus) -> Blackboard: ...
```

And provide a `make_test_deps(tmp_path)` fixture so individual tests don't call `make_deps` with varying argument patterns.

---

### 3.3 `state_block` Dynamic Rendering is Untested

`state_block` in `prompts/blocks.py` reads `ctx.deps.blackboard.state.current_payload` (a sync bypass) and formats it as markdown. The only test (`test_prompts.py:68-80`) checks for the string `"Runtime STATE"` — it never verifies that:

- A `StatePayload` with notes/facts renders correctly in the system prompt
- An empty `StatePayload` omits the "Durable State" section
- `last_output` truncation at 200 chars works
- A `StatePayload` with `summary` includes it

The longest-rendered text in the agent's identity comes from this block — it should have explicit assertions.

---

### 3.4 Sync State Block Reads an Async Path

```python
# prompts/blocks.py:103
durable = ctx.deps.blackboard.state.current_payload
```

This is a sync property that reads from an in-memory repo. It's registered as `dynamic=True` (pydantic-ai calls it synchronously per run). This works today because the projection is always materialized, but:

- If `Blackboard.state` ever becomes lazy (loads from SQL on `current_payload`), this breaks silently
- If the repo transitions to an async-only read path, the entire system prompt breaks at runtime
- There is **no test** that the sync contract is enforced (it's an emergent property of the current implementation, not a documented contract)

---

### 3.5 No Incremental Replay

`EventBus.replay()` calls `EventStore.read()` with no `from_offset` argument — it always replays the **entire log** from offset 0. Every agent run replays every event ever recorded. This is O(n) in total session events per run and will degrade for long-lived sessions. No test documents or mandates incremental replay.

**Workaround:** The in-memory store is fast enough for development, but a 10,000-event session on Postgres will feel it.

---

### 3.6 No Network-Isolation Marker

Every external dependency (Vespa, vLLM, Postgres, Anthropic/Azure) has a fake seam, but there is **no pytest marker or fixture** that enforces "no real network calls." Currently it's convention: `FunctionModel` + `make_deps` avoids them. A future contributor adding an integration test that accidentally hits `localhost:8000` would silently fail (or worse, pass against a running dev server and fail in CI).

**Recommendation:** Add a `pytest.mark.unit` marker and a conftest that patches `httpx.AsyncClient` to refuse connections unless explicitly opted in with `pytest.mark.network`.

---

## 4. Minor Gaps

### 4.1 No Tests for Edge Cases in the Delegation `record_finding` Skill

`test_record_finding_manifest_resolves` only checks the manifest resolves. No test exercises the actual tool invocation through the agent.

### 4.2 TUI Tool-Result Truncation Boundary

`_truncate` in `events/base.py` limits to 2000 chars. The TUI test `test_tui_collapses_large_tool_result_with_unicode_byte_size` tests the TUI's own rendering truncation but not the interaction between event-layer truncation and TUI rendering.

### 4.3 No Performance/Regression Benchmarks

No test asserts:

- Event replay speed (important for long sessions)
- Compaction speed
- Search latency

These are absence-of-regression gaps, acceptable today but will become significant.

### 4.4 Agent Memory `method` Field Untested

`MemoryRecorded` has a `method: Literal["explicit", "extracted"]` field. Only `"explicit"` is published today. No test verifies that the field survives serialization round-trip or that extraction-mode records (when implemented) are distinguishable in search rankings.

---

## 5. Summary of Recommendations

| Priority | Gap | Action |
|---|---|---|
| **H** | 2.1 — Postgres coverage dangerously thin (4 tests) | Add 10-15 tests: migration per-revision, concurrent read/write, offset tracking, rollback on serialization failure |
| **H** | 2.2 — No full pipeline integration test | Chain fixture PDF → parse → chunk → FakeEmbedder → CollectingIndex, assert feed + search |
| **H** | 2.3 — Tests reach into `_events` and `_records` | Add public accessors, migrate assertions |
| **M** | 3.1 — `test_skills.py` monolith (86 tests, 2,041 lines) | Split into 5-6 focused test modules |
| **M** | 3.2 — Thin `conftest.py`, duplicated setup in every file | Add shared fixtures for `EventStore`, `EventBus`, `Blackboard`, `make_test_deps` |
| **M** | 3.3 — `state_block` dynamic rendering untested | Add explicit assertions for markdown output with populated + empty state |
| **M** | 3.4 — Sync state_block reads async path, no contract test | Document the sync contract or add a guard that fails loudly if violated |
| **L** | 3.5 — No incremental replay (always O(n) full replay) | Add `from_offset` support to replay or document the limitation + cost |
| **L** | 3.6 — No network-isolation marker | Add `pytest.mark.unit` + httpx transport that refuses real connections |
| **L** | 4.1 — `record_finding` skill untested at agent level | Add integration test through the agent tool seam |
| **L** | 4.4 — `method` field on `MemoryRecorded` untested | Add round-trip test for `"extracted"` value |