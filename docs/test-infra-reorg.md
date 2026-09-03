# Test Infrastructure Review: Module Alignment & Reusability

---

## 1. Current Mapping: Tests vs Source Modules

Every test file maps to one or more source modules. Below is the as-is layout with the source module(s) each tests.

| Test File | Tests | Lines | Tests Source Module(s) |
|---|---|---|---|
| `test_events.py` | 25 | 240 | `events/` (store, bus, projections, base) |
| `test_blackboard.py` | 18 | 237 | `blackboard/` (facade, permissions, state) |
| `test_agent_memory.py` | 18 | 253 | `blackboard/agent_memory.py` |
| `test_paper_memory.py` | 10 | 221 | `blackboard/paper_memory.py` |
| `test_workspace_events.py` | 5 | 125 | `events/base.py`, `events/bus.py` |
| `test_control.py` | 13 | 275 | `control/` (circuit_breaker, pause, stop_signal) |
| `test_compaction.py` | 12 | 301 | `prompts/blocks.py` + `config.py` + harness compaction |
| `test_context_map.py` | 28 | 788 | `context_map.py` + `events/` |
| `test_delegation.py` | 25 | 803 | `skills/delegation.py`, `skills/delegated_repo.py` |
| `test_skills.py` | **86** | **2,041** | `skills/` (registry, manifest, catalog, context, personas, 5 system skills) |
| `test_prompts.py` | ~10 | 200+ | `prompts/` (blocks, enforcement) |
| `test_documents.py` | 12 | 287 | `documents/` (arxiv, parsing, chunking, manifest, models) |
| `test_ingest.py` | 12 | 283 | `documents/ingest.py` + `retrieval.py` + `vespa/models.py` |
| `test_vespa.py` | 18 | 340 | `vespa/` (client, deploy, models) |
| `test_embeddings.py` | 5 | 96 | `embeddings/` (base, fake, vllm) |
| `test_retrieval.py` | 6 | 93 | `retrieval.py` + `embeddings/` + `vespa/models.py` |
| `test_storage.py` | 8 | 222 | `storage/` (SqlEventStore, models, db) + `events/` |
| `test_postgres_storage.py` | **4** | 123 | `storage/` (SqlEventStore + migrations) |
| `test_config.py` | 5 | 55 | `config.py` |
| `test_logging.py` | 3 | 69 | `log.py` |
| `test_agent.py` | 1 | 22 | `agent.py` + `config.py` |
| `test_smoke.py` | 11 | 254 | `agent.py`, `deps.py`, `events/`, `blackboard/`, `storage/` |
| `test_tui.py` | 27 | 1,031 | `tui.py` + `agent.py` + `deps.py` |
| `test_tui_turn.py` | 10 | 201 | `tui_turn.py` + `agent.py` + `deps.py` |

---

## 2. Proposed Source-Mirror Layout

Align `tests/` to mirror `src/corvid_harness/`. Each source sub-package gets its own test sub-package. Integration tests stay flat.

```
src/corvid_harness/
    __init__.py
    agent.py
    config.py
    context_map.py
    deps.py
    log.py
    retrieval.py
    tui.py
    tui_turn.py
    blackboard/
        __init__.py
        agent_memory.py
        facade.py
        memory.py
        paper_memory.py
        permissions.py
        state.py
        state_repo.py
    control/
        __init__.py
        circuit_breaker.py
        pause.py
        stop_signal.py
    documents/
        __init__.py
        arxiv.py
        chunking.py
        ingest.py
        manifest.py
        models.py
        parsing.py
    embeddings/
        __init__.py
        base.py
        fake.py
        vllm.py
    events/
        __init__.py
        base.py
        bus.py
        projections.py
        store.py
    prompts/
        __init__.py
        blocks.py
        enforcement.py
    skills/
        __init__.py
        capability.py
        catalog.py
        context.py
        delegated_repo.py
        delegation.py
        manifest.py
        personas.py
        registry.py
        system_skills/
            delegate_task/skill.py
            paper_memory/skill.py
            read_paper/skill.py
            record_finding/__init__.py
            record_finding/skill.py
            search_papers/skill.py
    storage/
        __init__.py
        db.py
        event_store.py
        models.py
        migrations/
            env.py
            versions/
                0001_feature_2a.py
    vespa/
        __init__.py
        client.py
        deploy.py
        models.py

tests/
    conftest.py                          # shared fixtures (event_store, event_bus, blackboard, test_deps)
    test_agent.py                        # agent.py (build_model, build_agent)
    test_config.py                       # config.py
    test_context_map.py                  # context_map.py
    test_deps.py                         # deps.py (make_deps, Deps construction)
    test_log.py                          # log.py
    test_retrieval.py                    # retrieval.py
    test_tui.py                          # tui.py
    test_tui_turn.py                     # tui_turn.py
    test_smoke.py                        # integration smoke tests
    test_compaction.py                   # harness-level compaction integration
    blackboard/
        __init__.py
        test_facade.py                   # Blackboard (18 tests)
        test_agent_memory.py             # AgentMemory (18 tests)
        test_paper_memory.py             # PaperMemoryService (10 tests)
        test_state.py                    # StateRepo, StatePayload
        test_permissions.py              # RepoPermission, SkillPermissions
    control/
        __init__.py
        test_circuit_breaker.py          # circuit_breaker_hooks
        test_pause.py                    # RunPaused, RunControl
        test_stop_signal.py              # stop_signal_hooks
    documents/
        __init__.py
        test_arxiv.py                    # fetch_metadata, download_pdf, parse_feed
        test_parsing.py                  # parse_pdf
        test_chunking.py                 # chunk_document, embedding_input
        test_manifest.py                 # CorpusManifest
        test_ingest.py                   # ingest() pipeline (12 tests)
    embeddings/
        __init__.py
        test_base.py                     # Embedder interface
        test_fake.py                     # FakeEmbedder (determinism, dimension)
        test_vllm.py                     # VllmEmbedder
    events/
        __init__.py
        test_base.py                     # BaseEvent, concrete events, registry, serialization
        test_bus.py                      # EventBus replay, publish
        test_store.py                    # EventStore append/read
        test_projections.py              # SessionState
        test_workspace_events.py         # ContextObservation, workspace events
    prompts/
        __init__.py
        test_blocks.py                   # StaticBlock, DynamicBlock, registration, state_block rendering
        test_enforcement.py              # Enforcement hooks
    skills/
        __init__.py
        test_manifest.py                 # parse_skill_frontmatter, SkillManifest (6 tests)
        test_registry.py                 # SkillRegistry discover/resolve (4 tests)
        test_catalog.py                  # SkillCatalog capability (5 tests)
        test_execution.py                # Tool + knowledge skill execution (8 tests)
        test_personas.py                 # Persona resolution, delegation (folded with delegation)
        test_delegation.py               # Delegation policies (moved from flat)
        test_delegated_repo.py           # Repo read tools
        test_read_skill.py               # read_skill knowledge skill (5 tests)
        test_search_papers.py            # search_papers skill (11 tests)
        test_read_paper.py               # read_paper skill (11 tests)
        test_paper_memory_skill.py       # paper_memory skill (5 tests)
        test_record_finding.py           # record_finding skill
        test_remember.py                 # remember skill
    storage/
        __init__.py
        test_sqlite.py                   # SqlEventStore against SQLite (8 tests)
        test_postgres.py                 # SqlEventStore against PostgreSQL (10-15 tests)
        test_migrations.py               # Alembic migration up/down per revision
    vespa/
        __init__.py
        test_client.py                   # HttpVespaIndex, build_query_body
        test_deploy.py                   # Deployment package
        test_models.py                   # PaperResult, QueryFilters, serialization
```

### Rationale

- **1:1 mirror** — every `src/corvid_harness/<pkg>/<module>.py` has a corresponding `tests/<pkg>/test_<module>.py`. No ambiguity about where a test belongs.
- **Integration stays flat** — cross-cutting concerns (compaction, smoke, TUI agent wiring) stay in `tests/`. They test the composed system, not a single module.
- **Discoverable** — `pytest tests/blackboard/` runs all blackboard tests. `pytest tests/` runs everything.
- **No `__init__.py` in test packages** — keeps them out of `sys.modules` and avoids import side-effects.
- **Conftest hierarchy** — shared fixtures live in `tests/conftest.py`. Package-specific helpers live in `tests/<pkg>/__init__.py` (e.g. a `_write_skill` helper shared across `tests/skills/`).

---

## 3. Reusability Audit — What Can Be Shared

### 3.1 Highly Reusable — Move to `tests/conftest.py`

These fixtures are defined in every test file that uses them, with slight variations. A single conftest eliminates the duplication.

| Pattern | Current Location | Frequency | Variation |
|---|---|---|---|
| `EventStore()` — fresh in-memory store | ~15 files | Defined inline or via `EventStore()` directly | None meaningful |
| `EventBus(store, workspace_key)` | ~12 files | Defined inline | `workspace_key="workspace"` vs `"workspace"` vs `"/workspace"` vs `"test_workspace"` |
| `Blackboard(bus=..., session_id=...)` | ~10 files | Defined inline | `session_id` varies (`"s1"` vs `uuid` vs `"test"`) |
| `make_deps(tmp_path)` | 11 files | Imported from `deps.py` | Consistent, already shared |
| `FunctionModel(...)` for deterministic model responses | 12 files | Defined inline per test | Varies by response content |
| `_write_skill(root, name, ...)` | Only `test_skills.py` | Private helper, 20 lines | Only used in skills tests |

**Recommendation:**

```python
# tests/conftest.py
@pytest.fixture
def event_store() -> InMemoryEventStore:
    """Shared in-memory store for unit tests."""
    return EventStore()


@pytest.fixture
def workspace_key() -> str:
    return "workspace"


@pytest.fixture
def event_bus(event_store, workspace_key) -> EventBus:
    return EventBus(event_store, workspace_key)


@pytest.fixture
def blackboard(event_bus) -> Blackboard:
    bb = Blackboard(bus=event_bus)
    bb.set_session("test")
    return bb


@pytest.fixture
def deps(tmp_path, blackboard) -> Deps:
    return make_deps(tmp_path)
```

### 3.2 Package-Level Helpers — Move to `tests/<pkg>/__init__.py`

These helpers are used only within one domain but across multiple test modules in that domain.

- **`tests/skills/__init__.py`**: `_write_skill`, `_write_knowledge_skill`, `_StubRetrieval`, `_paper_result`, `_search_ctx`, `_read_paper_ctx`, `_corpus`, `_deps_with_skills`
- **`tests/events/__init__.py`**: `CountingStore`, `FlakyStore` (currently in `test_events.py`, also used by other event tests)
- **`tests/documents/__init__.py`**: `_paper`, `_stub_acquisition`, `CollectingIndex`, `RejectingIndex`, `_deps`, `_event_types`
- **`tests/control/__init__.py`**: `_tool_execute_wrap`, `_no_tool_model` (currently in `test_control.py` and `test_prompts.py`)

### 3.3 Low Reusability — Keep Local

These helpers are specific to a single test module and used only by tests within it:

- `_message_text` in `test_compaction.py` — only needed by compaction tests
- `_observation` in `test_context_map.py` — only needed by context map tests
- `_repo_deps` in `test_delegation.py` — only needed by delegation tests
- `_server` in `test_embeddings.py` — only needed by embedding tests
- `_stream_from`, `_transcript_text`, `_app_with_held_stream` in `test_tui.py` — only needed by TUI tests

### 3.4 Duplicated Patterns — Consolidation Targets

These patterns appear independently in multiple files with near-identical logic:

| Pattern | Files | Variation |
|---|---|---|
| `EventStore()` + `EventBus(store, ...)` + `Blackboard(bus=...)` | Most test files | Minor keyword differences |
| Counting function model (`FunctionModel(...)`) | `test_compaction.py`, `test_context_map.py`, `test_control.py`, `test_prompts.py`, `test_tui.py` | Response content differs per test |
| `from pydantic_ai.models.function import FunctionModel` | 12 files | — |
| `make_deps(tmp_path)` with `blackboard.set_session(...)` | 11 files | Some pass a session string, some generate UUIDs |

**Consolidation plan:**

1. **Conftest fixtures** absorb the `EventStore` + `EventBus` + `Blackboard` triple (see 3.1).
2. **`make_deps`** already provides a shared seam — no change needed, but a fixture wrapper removes the `tmp_path` repetition.
3. **`FunctionModel` helpers** can be standardized as a factory in `tests/__init__.py`:

```python
# tests/__init__.py
from pydantic_ai import ModelResponse
from pydantic_ai.models.function import FunctionModel


def no_tool_model(text: str = "done") -> FunctionModel:
    """Returns a FunctionModel that produces a single text response."""
    ...


def tool_call_model(tool_calls: list[tuple[str, str, dict]]) -> FunctionModel:
    """Returns a FunctionModel that produces tool calls."""
    ...
```

---

## 4. Cross-Cutting Concerns — Where the "Pervasive" Pattern Belongs

Some domains are tested across many test files because they are dependencies of the rest of the system. These should not all be bundled into one test file, but the test infrastructure for them *should* be shared.

| Concern | Tests In | Proposal |
|---|---|---|
| Event store append/read | ~12 files, each constructing its own `EventStore` | Shared `event_store` fixture in conftest |
| In-memory event deserialization | `test_events.py`, `test_smoke.py`, `test_storage.py` | Keep in `test_events.py` (module-level) |
| `make_deps` construction | 11 files | Promote to `deps` fixture in conftest |
| `FunctionModel` response shaping | 12 files | Standardize via `tests/__init__.py` |
| `workspace_key` string | ~10 files, inconsistent | `test_workspace_key` fixture in conftest |

---

## 5. Benefits of the Mirror Layout

| Concern | Current State | Proposed State |
|---|---|---|
| Finding the test for `src/events/bus.py` | Guess or grep; could be `test_events.py`, `test_control.py`, or `test_smoke.py` | `tests/events/test_bus.py` |
| Adding a test for `blackboard/permissions.py` | Appends to `test_blackboard.py` (18 tests, still focused) | `tests/blackboard/test_permissions.py` (clear module target) |
| Shared fixture for `EventStore` | Each file: `store = EventStore()` | `tests/conftest.py: event_store` fixture |
| Adding a new system skill | Append to `test_skills.py` (86 tests, 2,041 lines) | `tests/skills/test_<skill>.py` (focused, ~10 tests) |
| Postgres-specific tests | `test_postgres_storage.py` (4 tests, mixed with migration and store tests) | `tests/storage/test_postgres.py` + `tests/storage/test_migrations.py` |
| Running all blackboard tests | `pytest tests/test_blackboard.py tests/test_agent_memory.py tests/test_paper_memory.py` | `pytest tests/blackboard/` |
| Test discovery time | One file per domain, but `test_skills.py` is 2,041 lines | Balanced files, max ~300 lines |

---

## 6. Migration Path

The move is mechanical — flat renames with no test logic changes.

```
Phase 1 — conftest
  Move shared fixtures to tests/conftest.py.
  Verify all tests still pass with conftest fixtures (they use the same pattern).

Phase 2 — split test_skills.py
  Split into 7 smaller files under tests/skills/.
  Move _write_skill and friends to tests/skills/__init__.py.

Phase 3 — extract package test dirs
  mkdir tests/events/ tests/blackboard/ tests/control/ tests/documents/
  tests/embeddings/ tests/prompts/ tests/skills/ tests/storage/ tests/vespa/
  Move existing flat tests into them.

Phase 4 — split oversized flat files
  test_events.py → tests/events/test_base.py + test_bus.py + test_store.py
  test_control.py → tests/control/test_circuit_breaker.py + test_pause.py + test_stop_signal.py
  test_documents.py → tests/documents/test_arxiv.py + test_parsing.py + test_chunking.py
  test_storage.py → tests/storage/test_sqlite.py (+ test_postgres.py already exists)

Phase 5 — clean up
  Remove the original flat files.
  Update CI pytest paths.
  Add conftest hierarchy docstring.
```

No test logic changes are needed during the migration — only file moves, import adjustments, and conftest extraction. Each phase is independently testable.