# Repository Ponytail Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Apply every finding from the full-level repository Ponytail audit while preserving current runtime behavior and the SQL blackboard contracts.

**Architecture:** Keep the existing runtime seams that carry real behavior: `EventBus` owns replay, `Blackboard` owns memory and durable-state projections, `SkillRegistry` owns discovery and tool construction, and CLI entry points own crash reporting. Delete duplicate projection lifecycle APIs, inert compatibility shapes, and one-use wrappers. Consolidate tests by removing duplicate scenarios rather than adding a new test framework.

**Tech Stack:** Python 3.14, Pydantic AI, pydantic-ai-harness, SQLAlchemy 2 async, Alembic, Textual, pytest, Ruff.

## Global Constraints

- Preserve the public CLI commands `corvid-harness` and `corvid-harness-tui`.
- Preserve PostgreSQL production storage and SQLite storage-contract testing.
- Preserve `EventBus.replay()` as the only startup replay path.
- Preserve event types, SQL schema, database-owned offset allocation, blackboard memory/state semantics, skill permissions, and progressive capability loading.
- Preserve `SessionState.last_offset`; the REPL and TUI display it.
- Add no dependencies and no replacement abstractions.
- Delete compatibility aliases and methods instead of deprecating them; this repository has no released compatibility contract.
- Keep tests at public behavior boundaries. Delete tests whose only purpose is a deleted private seam.
- Run the focused test named in each task, then `uv run pytest -q` and `uv run ruff check .` before completion.
- Baseline before cleanup: `116 passed, 3 skipped`; live PostgreSQL contracts: `3 passed`.

---

## File map

### Delete

- `src/corvid_harness/blackboard/protocols.py` — unused structural interfaces.
- `src/corvid_harness/blackboard/session.py` — session projection with no production reader.

### Modify

- `src/corvid_harness/blackboard/__init__.py` — export only concrete, used blackboard types.
- `src/corvid_harness/blackboard/facade.py` — own only memory and state projections.
- `src/corvid_harness/blackboard/memory.py` — remove replay-era alias, offset, and rebuild API.
- `src/corvid_harness/blackboard/permissions.py` — remove the unused session repository grant.
- `src/corvid_harness/blackboard/state.py` — use `dataclasses.replace()` for immutable updates.
- `src/corvid_harness/blackboard/state_repo.py` — remove replay-era offset/rebuild API and use `StatePayload()` directly.
- `src/corvid_harness/control/pause.py` — keep only live event application state.
- `src/corvid_harness/events/projections.py` — remove the duplicate direct-store rebuild method.
- `src/corvid_harness/storage/event_store.py` — remove the obsolete protocol reference.
- `src/corvid_harness/skills/context.py` — remove `SkillResult` and `SkillStatus`.
- `src/corvid_harness/skills/manifest.py` — stop storing inert version metadata.
- `src/corvid_harness/skills/personas.py` — stop storing inert version metadata.
- `src/corvid_harness/skills/registry.py` — remove the fake async discovery façade and `SkillResult` adapter.
- `src/corvid_harness/skills/capability.py` — inline two one-line `Tool` factories.
- `src/corvid_harness/skills/system_skills/delegate_task/SKILL.md` — describe the direct return contract.
- `src/corvid_harness/skills/system_skills/delegate_task/skill.py` — return its JSON string directly.
- `src/corvid_harness/skills/__init__.py` — remove deleted exports and stale API prose.
- `src/corvid_harness/deps.py` — inline one-use composition helpers.
- `src/corvid_harness/log.py` — keep one crash-logging path.
- `src/corvid_harness/__init__.py` — stop installing the duplicate exception hook.
- `src/corvid_harness/tui.py` — remove the duplicate exception hook and unused `tui()` wrapper.
- `tests/test_blackboard.py`, `tests/test_control.py`, `tests/test_events.py` — assert replay through `EventBus`, not per-projection rebuild APIs.
- `tests/test_logging.py` — cover the retained logger only.
- `tests/test_skills.py` — use the smaller skill contract and remove duplicate scenarios.
- Relevant README and design documents — describe the resulting surface, not deleted compatibility seams.

---

### Task 1: Delete duplicate projection lifecycle and unused session projection

**Files:**

- Delete: `src/corvid_harness/blackboard/protocols.py`
- Delete: `src/corvid_harness/blackboard/session.py`
- Modify: `src/corvid_harness/blackboard/__init__.py`
- Modify: `src/corvid_harness/blackboard/facade.py`
- Modify: `src/corvid_harness/blackboard/memory.py`
- Modify: `src/corvid_harness/blackboard/permissions.py`
- Modify: `src/corvid_harness/blackboard/state_repo.py`
- Modify: `src/corvid_harness/control/pause.py`
- Modify: `src/corvid_harness/events/projections.py`
- Modify: `src/corvid_harness/storage/event_store.py`
- Modify: `tests/test_blackboard.py`
- Modify: `tests/test_control.py`
- Modify: `tests/test_events.py`

**Interfaces:**

- Consumes: `EventBus.subscribe(handler)` and `EventBus.replay()`.
- Produces: `Blackboard(bus)` exposing only `bus`, `memory`, `state`, and `set_session(session_id)`.
- Preserves: `MemoryRepo.apply()`, `StateRepo.apply()`, `SessionState.apply()`, and `RunControl.apply()` as bus subscribers.

- [ ] **Step 1: Record the focused baseline**

Run:

```bash
uv run pytest tests/test_events.py tests/test_blackboard.py tests/test_control.py -q
```

Expected: PASS before edits.

The committed implementation spec is the cleanup base used by the final line-count comparison.

- [ ] **Step 2: Move the RunControl replay assertion to the bus boundary**

Replace the direct `control.rebuild_from(store)` setup in `test_run_control_counts_consecutive_failures_from_log` with:

```python
bus = EventBus(store)
control = RunControl(max_retries=3)
bus.subscribe(control.apply)
await bus.replay()

assert control.consecutive_failures == 3
```

Import `EventBus` with `EventStore` at module scope. Remove the `last_offset` assertion because that field is deleted.

- [ ] **Step 3: Remove tests for deleted private lifecycle state**

Apply these exact test changes:

- Delete `test_session_state_rebuild_replays_log` from `tests/test_events.py`; `test_bus_replays_every_projection` already proves public startup replay.
- Keep `test_state_repo_rebuild_replays_log`, but rename it to `test_event_bus_replays_log_into_state_repo`; it already calls `fresh.bus.replay()` and therefore protects the retained boundary.
- Remove assertions for `bb.state.last_offset` and any blackboard repository offset.
- Keep `SessionState.last_offset` assertions because that value is displayed by the clients.

- [ ] **Step 4: Delete the unused session projection and blackboard surface**

Change `Blackboard` to:

```python
class Blackboard:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self.memory = MemoryRepo(bus)
        self.state = StateRepo(bus)
        bus.subscribe(self.memory.apply)
        bus.subscribe(self.state.apply)

    def set_session(self, session_id: str) -> None:
        self.memory.session_id = session_id
        self.state.session_id = session_id
```

Delete `current_session_id`, `session`, and `projections`. Delete `session.py`.

- [ ] **Step 5: Delete inert permissions and compatibility exports**

In `SkillPermissions`:

- remove the `session` field;
- remove `session` from `_KNOWN_REPOS`;
- remove `SkillBlackboard.session`.

Delete `protocols.py`. From `blackboard/__init__.py`, remove exports for:

```text
EventStoreProtocol
MemoryReader
MemoryWriter
StateReader
StateWriter
SessionReader
Projection
SessionProjection
MemoryProjection
```

Keep exports for the concrete facade, repositories, state value, and permissions.

- [ ] **Step 6: Delete per-projection replay state**

From `MemoryRepo`, `StateRepo`, `RunControl`, and `SessionState`, delete every `rebuild_from()` method. From the first three, also delete `last_offset` and assignments to it. Preserve `SessionState.last_offset` and its assignment in `apply()`.

Delete imports of `EventStore` made unused by these removals. Change the SQL store module docstring from “implements `EventStoreProtocol`” to “implements the same async append/read interface as `EventStore`.”

- [ ] **Step 7: Verify the retained replay path and stale-name absence**

Run:

```bash
uv run pytest tests/test_events.py tests/test_blackboard.py tests/test_control.py tests/test_storage.py -q
rg -n 'EventStoreProtocol|MemoryProjection|SessionProjection|SessionReader|rebuild_from|current_session_id|\.projections\b' src tests
```

Expected: tests PASS; `rg` returns no source or test matches.

- [ ] **Step 8: Commit**

```bash
git add src/corvid_harness/blackboard src/corvid_harness/control/pause.py src/corvid_harness/events/projections.py src/corvid_harness/storage/event_store.py tests/test_blackboard.py tests/test_control.py tests/test_events.py
git commit -m "Remove duplicate projection lifecycle"
```

---

### Task 2: Shrink immutable state updates with the standard library

**Files:**

- Modify: `src/corvid_harness/blackboard/state.py`
- Modify: `src/corvid_harness/blackboard/state_repo.py`
- Modify: `tests/test_blackboard.py`

**Interfaces:**

- Consumes: the existing `StatePayload` fields and `StateSection` literal.
- Produces: unchanged `append()`, `set_fact()`, `set_summary()`, `is_empty()`, and `to_markdown()` behavior.

- [ ] **Step 1: Tighten tests around the retained constructor and immutable result**

Replace `StatePayload.empty()` with `StatePayload()` throughout tests. Add identity assertions to the existing append/fact test:

```python
original = StatePayload()
updated = original.append("notes", "n1")

assert original.notes == []
assert updated.notes == ["n1"]
assert updated is not original
```

- [ ] **Step 2: Run the focused characterization test**

Run:

```bash
uv run pytest tests/test_blackboard.py -q
```

Expected: PASS. This deletion refactor changes implementation, not behavior; the existing public assertions are the characterization boundary.

- [ ] **Step 3: Replace dictionary round-trips with `dataclasses.replace()`**

Import `replace` alongside `dataclass` and `field`. Implement the three update methods as:

```python
def append(self, section: StateSection, text: str) -> StatePayload:
    if section not in _LIST_SECTIONS:
        raise ValueError(f"unknown state section: {section!r}")
    return replace(self, **{section: [*getattr(self, section), text]})


def set_fact(self, key: str, value: str) -> StatePayload:
    return replace(self, facts={**self.facts, key: value})


def set_summary(self, summary: str) -> StatePayload:
    return replace(self, summary=summary)
```

Delete `empty()`, `from_dict()`, `to_dict()`, `_str_list()`, and `_str_dict()`. Remove the now-unused `Iterable` and `Any` imports.

- [ ] **Step 4: Use the normal constructor in the repository**

Replace every `StatePayload.empty()` in `state_repo.py` with `StatePayload()`.

- [ ] **Step 5: Verify**

Run:

```bash
uv run pytest tests/test_blackboard.py tests/test_prompts.py tests/test_storage.py -q
uv run ruff check src/corvid_harness/blackboard/state.py src/corvid_harness/blackboard/state_repo.py tests/test_blackboard.py
rg -n 'StatePayload\.(empty|from_dict)|\.to_dict\(\)|_str_list|_str_dict' src tests
```

Expected: tests and Ruff PASS; `rg` returns no matches.

- [ ] **Step 6: Commit**

```bash
git add src/corvid_harness/blackboard/state.py src/corvid_harness/blackboard/state_repo.py tests/test_blackboard.py
git commit -m "Simplify durable state updates"
```

---

### Task 3: Remove the discarded structured skill-result compatibility shell

**Files:**

- Modify: `src/corvid_harness/skills/context.py`
- Modify: `src/corvid_harness/skills/registry.py`
- Modify: `src/corvid_harness/skills/__init__.py`
- Modify: `src/corvid_harness/skills/system_skills/delegate_task/SKILL.md`
- Modify: `src/corvid_harness/skills/system_skills/delegate_task/skill.py`
- Modify: `tests/test_skills.py`

**Interfaces:**

- Consumes: a skill entrypoint may be sync or async and may return any value.
- Produces: registry tool calls return `str(result)`; `delegate_task.execute()` returns its JSON string directly.
- Preserves: the model-visible result and the memory payload written by `delegate_task`.

- [ ] **Step 1: Change skill fixtures to return their model-visible strings**

In generated `skill.py` fixtures, remove `SkillResult` imports and return strings directly. For example:

```python
async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    message = arguments.get("message", "")
    return f"echo:{message} (skill={ctx.skill_name}, run={ctx.run_id})"
```

Update the sync fixture equivalently. Rename `test_delegate_task_execute_returns_skill_result_in_mock_mode` to `test_delegate_task_execute_returns_json_in_mock_mode`, parse the returned string with `json.loads(result)`, and remove assertions against `result.status` and `result.artifacts`.

For `test_delegate_task_memory_write_denied_still_returns_result` and `test_delegate_task_loads_persona_from_workspace`, replace `result.status == "success"` with `json.loads(result)["status"] == "completed"`. Remove every test import of `SkillResult`.

- [ ] **Step 2: Run the skill suite to prove the old adapter is still required**

Run:

```bash
uv run pytest tests/test_skills.py -q
```

Expected: FAIL where the bundled skill still returns `SkillResult` and direct tests expect `.content`.

- [ ] **Step 3: Make the registry use one return rule**

Remove the `SkillResult` import. Replace:

```python
result = await _maybe_await(fn(skill_ctx, arguments))
if isinstance(result, SkillResult):
    return result.content
return str(result)
```

with:

```python
return str(await _maybe_await(fn(skill_ctx, arguments)))
```

- [ ] **Step 4: Make delegate_task return JSON directly**

Remove `SkillResult` from its imports. Change the return annotation to `str`, keep the existing `result` dictionary and memory write, then return:

```python
return json.dumps(result, indent=2, sort_keys=True)
```

The returned JSON remains identical to the previous `.content` value.

In `delegate_task/SKILL.md`, replace the instruction to return `SkillResult` with an instruction to return the JSON string produced by `execute()`.

- [ ] **Step 5: Delete the compatibility types**

Delete `SkillStatus` and `SkillResult` from `skills/context.py`, remove imports used only by them, and remove both exports from `skills/__init__.py`.

- [ ] **Step 6: Verify**

Run:

```bash
uv run pytest tests/test_skills.py tests/test_smoke.py -q
uv run ruff check src/corvid_harness/skills tests/test_skills.py
rg -n 'SkillResult|SkillStatus|result\.(content|status|artifacts)' src tests
```

Expected: tests and Ruff PASS; `rg` returns no matches.

- [ ] **Step 7: Commit**

```bash
git add src/corvid_harness/skills tests/test_skills.py
git commit -m "Return skill results directly"
```

---

### Task 4: Remove fake async discovery, inert version fields, and one-line tool factories

**Files:**

- Modify: `src/corvid_harness/skills/manifest.py`
- Modify: `src/corvid_harness/skills/personas.py`
- Modify: `src/corvid_harness/skills/registry.py`
- Modify: `src/corvid_harness/skills/capability.py`
- Modify: `tests/test_skills.py`

**Interfaces:**

- Consumes: synchronous local-filesystem discovery through `SkillRegistry.discover()`.
- Produces: unchanged manifest parsing, aliases, callable/knowledge separation, and capability tools.

- [ ] **Step 1: Move tests to the real discovery API**

For every test using:

```python
await registry.discover_async()
```

replace it with:

```python
registry.discover()
```

Remove `async` from test functions that no longer await anything. Remove assertions for `SkillManifest.version`; retain `version:` in fixture frontmatter to prove unknown metadata remains harmless.

- [ ] **Step 2: Run the focused suite before deleting production APIs**

Run:

```bash
uv run pytest tests/test_skills.py -q
```

Expected: PASS; this is a deletion refactor whose replacement API already exists.

- [ ] **Step 3: Delete fake async and inert metadata**

- Delete `SkillRegistry.discover_async()` and references to it in docstrings.
- Delete `version` from `SkillManifest` and stop passing it from `parse_skill_frontmatter()`.
- Delete `version` from `PersonaManifest` and stop passing it from `_parse()`.
- Continue accepting frontmatter containing `version`; `extra` metadata is already ignored by construction.

- [ ] **Step 4: Inline the tool wrappers**

Delete `_read_skill_tool()` and `_list_personas_tool()`. Build the capability with:

```python
tools = [*registry.build_tools(), Tool(read_skill), Tool(list_personas)]
```

- [ ] **Step 5: Verify**

Run:

```bash
uv run pytest tests/test_skills.py -q
uv run ruff check src/corvid_harness/skills tests/test_skills.py
rg -n 'discover_async|_read_skill_tool|_list_personas_tool|manifest\.version|version: str' src tests
```

Expected: tests and Ruff PASS; `rg` returns no implementation matches. YAML fixture files may still contain `version:` metadata.

- [ ] **Step 6: Commit**

```bash
git add src/corvid_harness/skills tests/test_skills.py
git commit -m "Trim skill registry compatibility seams"
```

---

### Task 5: Flatten dependency construction and keep one crash-reporting path

**Files:**

- Modify: `src/corvid_harness/deps.py`
- Modify: `src/corvid_harness/log.py`
- Modify: `src/corvid_harness/__init__.py`
- Modify: `src/corvid_harness/tui.py`
- Modify: `tests/test_logging.py`
- Modify: `tests/test_smoke.py`
- Modify: `tests/test_tui.py`

**Interfaces:**

- Consumes: `make_deps(workspace)`, `configure_logging(workspace)`, `run_tui(model)`.
- Produces: the same `Deps`, REPL, TUI, logging file, and provider-error behavior.

- [ ] **Step 1: Record focused behavior**

Run:

```bash
uv run pytest tests/test_smoke.py tests/test_logging.py tests/test_tui.py -q
```

Expected: PASS before edits.

- [ ] **Step 2: Inline one-use dependency factories**

Keep late imports inside `make_deps()` to avoid circular imports, but delete `_make_tool_policy()`, `_make_run_control()`, `_make_skills()`, `_make_event_store()`, and `_skill_roots()`.

The construction body must follow this order:

```python
from .blackboard import Blackboard
from .config import settings
from .control import RunControl
from .prompts import ToolPolicy
from .skills import SkillRegistry

if settings.database_url:
    from .storage import SqlEventStore
    from .storage.db import make_sessionmaker

    store = SqlEventStore(make_sessionmaker(settings.database_url))
else:
    store = EventStore()

bus = EventBus(store)
state = SessionState()
run_control = RunControl()
skills = SkillRegistry(
    roots=[
        Path(__file__).parent / "skills" / "system_skills",
        workspace / "corvid-harness" / "skills",
    ]
)
skills.discover()
blackboard = Blackboard(bus)
bus.subscribe(state.apply)
bus.subscribe(run_control.apply)
```

Construct `ToolPolicy()` directly in the returned `Deps`. Preserve store-before-bus construction.

- [ ] **Step 3: Keep explicit CLI-boundary crash logging**

Delete `install_excepthook()` from `log.py`, its `sys` import, its exports, and its two tests. Remove calls and imports from both CLI `main()` functions. Keep the existing `get_logger(...).exception(...)` calls inside their `except Exception` blocks; those are the single crash-reporting path and preserve the provider-specific user message.

- [ ] **Step 4: Delete the unused TUI wrapper**

Delete:

```python
def tui(inputs: Iterable[str] | None = None) -> None:
    run_tui()
```

Remove `Iterable` if no other use remains and remove `tui` from `__all__`. Keep `run_tui()` and the `corvid-harness-tui` entry point unchanged.

- [ ] **Step 5: Verify**

Run:

```bash
uv run pytest tests/test_smoke.py tests/test_logging.py tests/test_tui.py -q
uv run ruff check src/corvid_harness/deps.py src/corvid_harness/log.py src/corvid_harness/__init__.py src/corvid_harness/tui.py tests/test_logging.py
rg -n '_make_tool_policy|_make_run_control|_make_skills|_make_event_store|_skill_roots|install_excepthook|def tui\(' src tests
```

Expected: tests and Ruff PASS; `rg` returns no matches.

- [ ] **Step 6: Commit**

```bash
git add src/corvid_harness/deps.py src/corvid_harness/log.py src/corvid_harness/__init__.py src/corvid_harness/tui.py tests/test_logging.py tests/test_smoke.py tests/test_tui.py
git commit -m "Flatten runtime composition"
```

---

### Task 6: Remove duplicate skill scenarios and align documentation

**Files:**

- Modify: `tests/test_skills.py`
- Modify: `README.md`
- Modify: `docs/20260808-harness-rewrite-on-pydantic-ai.md`
- Modify: `docs/20260809-control-plane.md`
- Modify: `docs/20260809-feature-2-blackboard-postgres.md`
- Modify: `docs/20260809-feature-4-skill-registry.md`
- Modify: `docs/20260809-feature-4-phase-4d-knowledge-serving.md`
- Modify: `docs/20260809-sql-blackboard-redesign.md`
- Modify: `docs/diagrams.md`

**Interfaces:**

- Consumes: all behavior retained by Tasks 1–5.
- Produces: one test per distinct skill contract and documentation with no deleted names.

- [ ] **Step 1: Delete skill tests already covered at a stronger boundary**

Delete these exact tests:

- `test_resolve_by_name` — covered by discovery plus `test_resolve_by_frontmatter_alias`, which also resolves the canonical name.
- `test_build_tools_skips_knowledge` — covered by `test_discover_knowledge_skills_not_in_tools`.
- `test_read_skill_end_to_end_carries_body` — covered by `test_read_skill_returns_body`, which already drives the full agent and asserts the `ToolReturned` body.
- `test_read_skill_rides_catalog_not_eager` — callable progressive disclosure is covered by `test_skill_catalog_hides_tools_until_loaded`; knowledge-only disclosure is covered by `test_knowledge_only_workspace_offers_read_skill`.

Do not introduce a generic model-script helper. The remaining scenarios have materially different assertions and should stay explicit.

- [ ] **Step 2: Remove phase-history prose from the test module**

Shorten comments and docstrings that only restate Feature 4 phase numbers or resolved-question history. Retain one sentence describing the behavior each test protects. Do not remove assertions during this prose pass.

- [ ] **Step 3: Verify the reduced skill suite**

Run:

```bash
uv run pytest tests/test_skills.py -q
```

Expected: PASS with four fewer tests and unchanged distinct behavior coverage.

- [ ] **Step 4: Align authoritative documentation**

Make these exact semantic corrections:

- Blackboard docs list only memory and state projections under `Blackboard`; `SessionState` remains the live session projection on `Deps`.
- Replay docs name only `EventBus.replay()`; remove per-projection `rebuild_from()` and offset/checkpoint claims.
- Permission docs list the currently implemented `memory` and `state` repositories; `docs` and `context_map` remain future domain names only where the Feature 2b contract needs them.
- Skill docs state discovery is synchronous local filesystem I/O through `discover()`.
- Skill entrypoints return their model-visible values directly; remove `SkillResult` compatibility claims.
- Manifest/persona `version` may appear as ignored frontmatter metadata but is not stored by runtime models.
- Logging docs describe explicit CLI-boundary traceback logging, not a global exception hook.
- TUI docs expose `run_tui()` and the console entry point, not `tui()`.

- [ ] **Step 5: Scan for stale APIs**

Run:

```bash
rg -n 'EventStoreProtocol|MemoryProjection|SessionProjection|SessionReader|rebuild_from|discover_async|SkillResult|SkillStatus|install_excepthook|def tui\(|InMemoryBlackboard|SqlBlackboard|snapshot_all' README.md docs src tests
```

Expected: no current implementation claims. Historical review findings may remain only when explicitly labeled as pre-redesign evidence; implementation-plan instructions may name deleted APIs as removal targets.

- [ ] **Step 6: Run the final local gate**

Run:

```bash
uv run pytest -q
uv run ruff check .
git diff --check
```

Expected: all available tests PASS, Ruff passes, and Git reports no whitespace errors. The total test count will be lower than the 116-test baseline because redundant tests were intentionally deleted.

- [ ] **Step 7: Run the PostgreSQL gate when `TEST_DATABASE_URL` is available**

Run:

```bash
TEST_DATABASE_URL=postgresql+asyncpg://corvid-harness:corvid-harness@localhost:55432/corvid_harness_test uv run pytest tests/test_postgres_storage.py -q
```

Expected: `3 passed`. This cleanup does not alter schema or SQL behavior, but the live gate protects the composition changes in `make_deps()`.

- [ ] **Step 8: Measure the cut**

Run:

```bash
cleanup_base=$(git rev-list --grep='Add ponytail cleanup implementation spec' --max-count=1 HEAD)
git diff --stat "$cleanup_base"..HEAD
wc -l $(rg --files src tests -g '*.py') | tail -1
```

Record actual deleted lines and compare them with the audit estimate of approximately 550 lines. The acceptance criterion is simpler behavior-equivalent code, not hitting the estimate exactly.

- [ ] **Step 9: Commit**

```bash
git add README.md docs tests/test_skills.py
git commit -m "Align docs with ponytail cleanup"
```

---

## Completion checklist

- [ ] `EventBus.replay()` is the only replay lifecycle API.
- [ ] `Blackboard` owns only memory and state projections.
- [ ] No unused protocol module, projection aliases, blackboard offsets, or session projection remains.
- [ ] `StatePayload` immutable updates use `dataclasses.replace()`.
- [ ] Skill entrypoints return values directly; no `SkillResult` adapter remains.
- [ ] Skill discovery exposes only the synchronous method it actually performs.
- [ ] Manifest and persona models do not store unused version metadata.
- [ ] Capability construction uses `Tool(read_skill)` and `Tool(list_personas)` directly.
- [ ] `make_deps()` remains the single composition root without one-use factory wrappers.
- [ ] Each CLI exception is logged once.
- [ ] The unused `tui()` wrapper is absent; both console entry points still work.
- [ ] Duplicate skill tests are removed without adding a test abstraction.
- [ ] Documentation contains no current claims for deleted APIs.
- [ ] Full pytest, Ruff, diff check, and live PostgreSQL contracts pass.
