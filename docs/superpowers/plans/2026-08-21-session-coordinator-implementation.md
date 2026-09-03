# Session Coordinator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move process-local turn ownership from the REPL and TUI into one `SessionCoordinator` that runs primary turns, then context-map refresh, before reporting completion.

**Architecture:** `SessionCoordinator` is a deep process-local module. It owns session ID, message history, usage limits, cancellation, event replay, and sequential post-run refresh. `build_agent()` retains primary model-loop behavior, lifecycle event publication, context-map injection, tool enforcement, and generic Pydantic AI capabilities. REPL and TUI consume the coordinator’s transient stream; `EventBus` remains the durable source for domain events and projections.

**Tech Stack:** Python 3.14, Pydantic AI 2.27, pydantic-ai-harness, pytest, pytest-asyncio, Textual.

**Spec:** [`docs/20260821-session-coordinator-design.md`](../../20260821-session-coordinator-design.md)

## Global Constraints

- Keep the append-only `EventBus` authoritative; subscribers remain cheap deterministic projection updates.
- Run context-map refresh outside `EventBus.publish()` dispatch and preserve the primary result when it fails.
- Keep session history process-local. Do not add transcript persistence or a graph dependency.
- Preserve `Agent[Deps, str]` as the sole primary-agent construction path.
- The coordinator owns all primary runs; REPL and TUI become adapters.
- Derived refresh runs only after a successful primary result and completes before `TurnCompleted`.
- Drive every test with `FunctionModel`; `TestModel` auto-calls every registered tool and
  would mutate the real workspace through `FileSystem`/`Shell` (CLAUDE.md testing policy).
  `build_agent(deps, model="test")` under `agent.override(model=FunctionModel(...))` is the
  existing idiom and issues no request through `TestModel`.

---

## File structure

| File | Responsibility |
|---|---|
| `src/corvid_harness/session.py` | Process-local coordinator, transient `SessionEvent` types, event replay, history, primary streaming, context-map refresh, compaction. |
| `src/corvid_harness/agent.py` | Primary-agent-only hooks: lifecycle publication and context-map request injection. Removes event replay and post-run refresh. |
| `src/corvid_harness/__init__.py` | REPL adapter over `SessionCoordinator`; preserves command-line session behavior and output wording. |
| `src/corvid_harness/tui.py` | Textual rendering adapter over coordinator events; owns widgets and selected model only. |
| `src/corvid_harness/tui_turn.py` | Delete after moving its events and streaming logic to `session.py`. |
| `tests/test_session.py` | Public coordinator contract tests. |
| `tests/test_smoke.py` | Update replay and context-map integration tests to use the coordinator. |
| `tests/test_control.py` | Update REPL pause and budget tests through the coordinator-backed REPL. |
| `tests/test_tui.py` | Replace `TurnRunner` fakes and direct history assertions with coordinator behavior. |
| `tests/test_tui_turn.py` | Rename to the streaming section of `tests/test_session.py`; it constructs `TurnRunner` directly and cannot survive the delete. |
| `tests/test_context_map.py` | Re-point the `test_runtime_*` cases that assert post-run refresh; refresh no longer fires from `build_agent()` hooks. |

## Interfaces

```python
# src/corvid_harness/session.py
class SessionCoordinator:
    def __init__(
        self,
        agent: Agent[Deps, str],
        deps: Deps,
        *,
        session_id: str | None = None,
        limits: UsageLimits | None = None,
    ) -> None: ...

    async def run_turn(
        self,
        prompt: str,
        *,
        model: Model | None = None,
        cancellation_token: CancellationToken | None = None,
    ) -> AsyncIterator[SessionEvent]: ...

    async def compact(
        self,
        focus: str | None,
        *,
        model: Model | str | None = None,
    ) -> CompactionResult: ...

    @property
    def history(self) -> list[ModelMessage]: ...

    @property
    def limits(self) -> UsageLimits: ...


@dataclass(frozen=True, slots=True)
class DerivedRefreshStarted:
    name: Literal["context_map"]


@dataclass(frozen=True, slots=True)
class DerivedRefreshFinished:
    name: Literal["context_map"]


@dataclass(frozen=True, slots=True)
class DerivedRefreshFailed:
    name: Literal["context_map"]
    error_type: str


@dataclass(frozen=True, slots=True)
class CompactionResult:
    history: list[ModelMessage]
    usage: RunUsage
    changed: bool
```

`SessionEvent` is the union of the current renderable turn events plus `DerivedRefreshStarted`, `DerivedRefreshFinished`, and `DerivedRefreshFailed`. `TurnCompleted` carries the committed history, primary output, and primary usage. The coordinator must update its own history before yielding that event.

`history` stays `list[ModelMessage]`, matching the existing `TurnCompleted.history`, so `coordinator.history == completed.history` holds and the `list(app.history)` idiom in `tests/test_tui.py` still works.

`compact()` takes the model per call because the frontend owns model selection. With no model supplied and no `agent.model`, it raises `RuntimeError("no active model")`, which both frontends render through their existing `history compaction failed: {exc}` string.

`limits` is exposed because `CorvidHarnessTUI._status_text()` renders `total_tokens_limit`, and `tests/test_tui.py::test_tui_status_shows_configured_total_token_limit` overrides it.

---

### Task 1: Create the coordinator and move lifecycle boundaries

**Files:**
- Create: `src/corvid_harness/session.py`
- Modify: `src/corvid_harness/agent.py`
- Create: `tests/test_session.py`
- Modify: `tests/test_smoke.py:110-140`

**Interfaces:**
- Consumes: `Agent[Deps, str]`, `Deps`, `UsageLimits`, `CancellationToken`, `ContextMap.refresh(model, session_id)`, and Pydantic AI `Agent.iter()` nodes.
- Produces: `SessionCoordinator`, `SessionEvent`, and a primary agent whose hooks no longer replay the log or invoke context-map refresh.

- [ ] **Step 1: Write failing coordinator tests**

Create `tests/test_session.py` with a coordinator factory using `make_deps(tmp_path)` and `build_agent(deps, model="test")`. Add these public-contract tests:

```python
async def test_successful_turn_replays_log_refreshes_map_then_commits_history(tmp_path):
    deps = make_deps(tmp_path)
    await deps.bus.store.append(
        SessionStarted(
            session_id="prior",
            prompt="replayed",
            workspace_key=str(tmp_path.resolve()),
        )
    )
    agent = build_agent(deps, model="test")
    coordinator = SessionCoordinator(agent, deps, session_id="s")
    calls: list[str] = []

    def model(messages, _info):
        prompt = "\n".join(str(part.content) for message in messages for part in message.parts)
        if "Distiller task:" in prompt:
            calls.append("distiller")
            return ModelResponse(parts=[TextPart(content='{"diagnosis":"none","tags":[],"candidates":[]}')])
        if "Cartographer task:" in prompt:
            calls.append("cartographer")
            return ModelResponse(parts=[TextPart(content='{"operations":[]}')])
        calls.append("primary")
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        events = [event async for event in coordinator.run_turn("go")]

    assert calls == ["primary", "distiller", "cartographer"]
    assert any(isinstance(event, DerivedRefreshStarted) for event in events)
    completed = next(event for event in events if isinstance(event, TurnCompleted))
    assert coordinator.history == completed.history
    assert [
        type(envelope.event).__name__ for envelope in await deps.bus.store.read()
    ][:2] == ["SessionStarted", "SessionStarted"]
```

Add `test_cancelled_turn_keeps_committed_history_and_skips_refresh`, using a `FunctionModel(stream_function=...)` that completes one turn and waits during the second. Cancel the second turn, assert no `DerivedRefreshStarted` occurs after cancellation, and assert `coordinator.history` still equals the first completed history.

Add `test_refresh_failure_keeps_primary_result`, monkeypatching `deps.context_map.refresh` to raise `RuntimeError("map unavailable")`. Assert the stream includes `DerivedRefreshFailed("context_map", "RuntimeError")` followed by `TurnCompleted("done", ...)`.

- [ ] **Step 2: Run the new tests and verify they fail**

Run:

```bash
uv run pytest tests/test_session.py -q
```

Expected: collection fails because `corvid_harness.session` does not exist.

- [ ] **Step 3: Implement `session.py`**

Move the renderable dataclasses and Pydantic AI node-stream traversal from `tui_turn.py` into `session.py`. Preserve `ProseStarted`, `ProseDelta`, `ThinkingChanged`, `ToolCallStarted`, `ToolResultReceived`, `TurnCompleted`, `TurnPaused`, `TurnExhausted`, `TurnCancelled`, and `TurnModelFailed`; define their union as `SessionEvent`.

Implement `SessionCoordinator` with these rules:

```python
class SessionCoordinator:
    def __init__(self, agent, deps, *, session_id=None, limits=None):
        self._agent = agent
        self._deps = deps
        self._session_id = session_id or str(uuid.uuid4())
        self._deps.blackboard.set_session(self._session_id)
        self._limits = limits or usage_limits()
        self._history: list[ModelMessage] = []
        self._started = False
        self._turn_lock = asyncio.Lock()
```

Before each `run_turn()` and `compact()` operation, await `self._deps.bus.replay()`; the bus latches `_replayed` itself, so drop the `_started` field from the sketch above rather than duplicating that flag. Within `_turn_lock`, run `self._agent.iter()` with the current history, supplied model, configured limits, and cancellation token. Stream the same Pydantic AI node events that `TurnRunner` currently maps.

When `Agent.is_end_node(node)` yields a result:

1. copy `result.all_messages()` into `_history`;
2. emit `DerivedRefreshStarted("context_map")`;
3. call `await self._deps.context_map.refresh(run.ctx.deps.model, self._session_id)` —
   `AgentRun.ctx` is a `GraphRunContext`, and the model resolved for the run (including an
   `agent.override(model=...)`) lives on `run.ctx.deps.model`, not `run.ctx.model`;
4. emit `DerivedRefreshFinished("context_map")`, or log and emit `DerivedRefreshFailed("context_map", type(error).__name__)`;
5. emit `TurnCompleted(tuple(self._history), str(result.output), result.usage)`.

Catch `RunPaused`, `UsageLimitExceeded`, `RunCancelled`, and `UnexpectedModelBehavior` with the existing event semantics. Do not call context-map refresh from those paths. Keep `_history` unchanged unless a primary result reached the end node.

Implement `compact()` with `compact_history(list(self._history), model=model, focus=focus, usage=RunUsage())`, resolving `model` as the supplied argument, else `self._agent.model`, else `RuntimeError("no active model")`. Replace `_history` only after successful compaction and return a frozen `CompactionResult(history, usage, changed=bool(usage.requests))`.

`__init__` also keeps the `UsageLimits` reachable through a `limits` property, and `history` returns a copy of `_history`.

- [ ] **Step 4: Make primary hooks primary-only**

In `src/corvid_harness/agent.py`:

- delete `_event_replay_hooks()` and remove it from the capability list;
- split `_context_map_hooks()` into `_context_map_injection_hooks()` containing only `before_model_request` injection;
- remove its `after_run` refresh handler;
- keep `_event_hooks()` unchanged so it remains the source of `SessionStarted`, tool lifecycle events, and `AssistantResponded`.

Update the `build_agent()` capability list to include `_context_map_injection_hooks()` in place of `_context_map_hooks()`.

Update `test_agent_replays_before_publishing_current_run` in `tests/test_smoke.py` to instantiate `SessionCoordinator` and consume `run_turn("ping")`. Keep the assertion that the prior stored event is observed before the current run's event.

Removing the `after_run` refresh handler also breaks `tests/test_context_map.py` cases that drive it through `agent.run_sync()`. Re-point them at `SessionCoordinator.run_turn()` in this step, so the suite is never left red across a commit:

- `test_runtime_refreshes_the_context_map_after_the_primary_response` (asserts `calls == ["primary", "distiller", "cartographer"]` and `SessionStarted` before `ContextMapDistilled`);
- `test_runtime_distillation_does_not_consume_the_primary_request_limit` (same call ordering under `UsageLimits(request_limit=1)`; pass the limit through the coordinator constructor);
- `test_runtime_refresh_failure_uses_the_last_good_map` (otherwise it passes vacuously, because nothing would attempt a refresh).

The remaining `test_runtime_*` cases only exercise `before_model_request` injection and stay on `agent.run_sync()`.

- [ ] **Step 5: Run focused tests and verify they pass**

Run:

```bash
uv run pytest tests/test_session.py tests/test_smoke.py tests/test_context_map.py -q
uv run ruff check src/corvid_harness/session.py src/corvid_harness/agent.py tests/test_session.py tests/test_smoke.py tests/test_context_map.py
uv run ty check src/corvid_harness/session.py src/corvid_harness/agent.py
```

Expected: all selected tests pass, Ruff is clean, and Ty reports no diagnostics.

- [ ] **Step 6: Commit the coordinator core**

```bash
git add src/corvid_harness/session.py src/corvid_harness/agent.py tests/test_session.py tests/test_smoke.py tests/test_context_map.py
git commit -m "Add session coordinator core"
```

### Task 2: Migrate the REPL to the coordinator

**Files:**
- Modify: `src/corvid_harness/__init__.py:38-154`
- Modify: `tests/test_smoke.py:177-281`
- Modify: `tests/test_control.py:197-255`

**Interfaces:**
- Consumes: `SessionCoordinator.run_turn()`, `SessionCoordinator.compact()`, and `SessionEvent`.
- Produces: a REPL that no longer stores local history or calls `agent.run_sync()`.

- [ ] **Step 1: Write failing REPL adapter tests**

Add a test in `tests/test_smoke.py` proving `run_repl()` delegates two prompts to one coordinator history:

```python
def test_repl_uses_one_coordinator_history_across_turns(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    seen_user_counts: list[int] = []

    def model(messages, _info):
        seen_user_counts.append(
            sum(
                1
                for message in messages
                if any(getattr(part, "part_kind", None) == "user-prompt" for part in message.parts)
            )
        )
        return ModelResponse(parts=[TextPart(content="ok")])

    with agent.override(model=FunctionModel(model)):
        run_repl(agent, deps, inputs=["first", "second"])

    assert seen_user_counts == [1, 2]
```

`tests/test_smoke.py::test_repl_threads_history_across_turns` already asserts the same behavior from the model's side. Replace it with the test above rather than keeping both — CLAUDE.md's testing policy rules out a second test for unchanged behavior.

Keep the existing human-action and usage-limit REPL tests. Add assertions that each still renders its current user-facing wording after the coordinator migration.

- [ ] **Step 2: Run REPL tests and verify the expected failure**

Run:

```bash
uv run pytest tests/test_smoke.py::test_repl_uses_one_coordinator_history_across_turns tests/test_control.py::test_repl_surfaces_human_action_required_content_unchanged tests/test_control.py::test_repl_surfaces_usage_limit_exceeded -q
```

Expected: the new test fails until `run_repl()` routes turns through `SessionCoordinator`.

- [ ] **Step 3: Replace REPL-owned history and compaction**

In `run_repl()`:

1. instantiate one `SessionCoordinator(agent, deps, session_id=session, limits=usage_limits())` before processing inputs — pass the limits explicitly so `tests/test_control.py::test_repl_surfaces_usage_limit_exceeded`, which patches the module-level `corvid_harness.usage_limits`, keeps its seam;
2. replace the local `history` and `limits` variables with coordinator operations;
3. on `/compact`, call `asyncio.run(coordinator.compact(compact_focus(prompt)))` and print the existing changed/unchanged wording from the returned `CompactionResult`;
4. for ordinary input, consume `coordinator.run_turn(prompt)` through an async helper passed to `asyncio.run()`;
5. print prose/final output, pause, and exhaustion content from events using the current strings;
6. return `list(coordinator.history)` for the existing callable contract.

Do not retain a second `SessionState` subscription in `run_repl()`. Read status from `deps.state`, which is already subscribed in `make_deps()`.

- [ ] **Step 4: Run REPL and compaction tests**

Run:

```bash
uv run pytest tests/test_smoke.py tests/test_control.py tests/test_compaction.py -q
uv run ruff check src/corvid_harness/__init__.py tests/test_smoke.py tests/test_control.py
uv run ty check src/corvid_harness/__init__.py
```

Expected: all selected tests pass and static checks are clean.

- [ ] **Step 5: Commit the REPL migration**

```bash
git add src/corvid_harness/__init__.py tests/test_smoke.py tests/test_control.py
git commit -m "Route REPL turns through coordinator"
```

### Task 3: Migrate the TUI and remove `TurnRunner`

**Files:**
- Modify: `src/corvid_harness/tui.py:100-125,289-337,538-664`
- Delete: `src/corvid_harness/tui_turn.py`
- Modify: `tests/test_tui.py`

**Interfaces:**
- Consumes: `SessionCoordinator`, `SessionEvent`, and `CompactionResult` from `corvid_harness.session`.
- Produces: a TUI that renders coordinator events and delegates all session state to the coordinator.

- [ ] **Step 1: Write failing TUI migration tests**

Replace the fake `TurnRunner` in `test_textarea_ctrl_enter_submits_exact_multiline_prompt` with a fake coordinator exposing `run_turn()` and recording `prompt`. Assert the exact multiline prompt still reaches it.

Add this regression test beside `test_cancelled_turn_does_not_replace_completed_history`:

```python
async def test_tui_reads_history_from_coordinator_after_completion(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    app = CorvidHarnessTUI(agent, deps, label="test")

    with agent.override(model=_stream_from(["complete"])):
        async with app.run_test(size=(80, 24)) as pilot:
            await _submit(app, pilot, "first")
            assert app._coordinator.history
            assert not hasattr(app, "history")
```

Update `test_tui_history_preserves_one_marked_context_map_per_turn` so it asserts the coordinator waits for the context-map refresh before it emits completion and then uses `app._coordinator.history` for the marked-message assertions.

Four more `tests/test_tui.py` cases reach past the coordinator today and must be re-pointed in the same step:

- `test_cancelled_turn_does_not_replace_completed_history` — read `app._coordinator.history`;
- `test_tui_status_shows_configured_total_token_limit` — sets `app._limits`; construct the app's coordinator with those limits instead, since the status line now reads `self._coordinator.limits`;
- `test_tui_compacts_history_without_starting_a_primary_turn` and `test_tui_compaction_failure_preserves_history` — both assign `app.history = [...]` to seed a transcript, and the second monkeypatches `tui.compact_history`. Seed the coordinator's history and monkeypatch `session.compact_history`, which is where the call now lives.

- [ ] **Step 2: Run TUI migration tests and verify failure**

Run:

```bash
uv run pytest tests/test_tui.py::test_textarea_ctrl_enter_submits_exact_multiline_prompt tests/test_tui.py::test_tui_reads_history_from_coordinator_after_completion tests/test_tui.py::test_tui_history_preserves_one_marked_context_map_per_turn -q
```

Expected: failures reference the missing `_coordinator` attribute and the still-present `TurnRunner` path.

- [ ] **Step 3: Replace TUI run ownership**

In `CorvidHarnessTUI.__init__`:

- create `self._coordinator = SessionCoordinator(agent, deps, session_id=session, limits=usage_limits())`;
- remove `self.history`, `self._limits`, and `self._runner`; `_status_text()` reads
  `self._coordinator.limits.total_tokens_limit` in place of the removed field;
- retain `self.model` as frontend-selected model state.

In `_run_turn()`, replace `self._runner.run(...)` with `self._coordinator.run_turn(prompt, model=self.model, cancellation_token=token)`. Keep all widget rendering in `_render_turn_event()`. On `TurnCompleted`, remove the history assignment and retain usage/status updates.

In `_compact_history()`, call `await self._coordinator.compact(compact_focus(prompt))`; render its `changed`, history length, and request count with the current notice strings.

Move event dataclasses and their imports from `tui_turn.py` to `session.py`, update all imports, then delete `tui_turn.py`. Do not leave a compatibility re-export.

`tests/test_tui_turn.py` constructs `TurnRunner` directly and cannot survive that delete. Fold its cases into a streaming section of `tests/test_session.py`, driving `SessionCoordinator.run_turn()` instead of `TurnRunner.run()`, then `git rm tests/test_tui_turn.py`. The seven behaviors it covers — text and completed history, thinking before text, prose flushed before a tool call, usage-limit and cancellation terminal events, recovery after raw empty tool args, and tool-retry exhaustion mapped to a model failure — are coordinator behavior now and must all survive the move.

- [ ] **Step 4: Run the focused TUI suite and static checks**

Run:

```bash
uv run pytest tests/test_tui.py -q
uv run ruff check src/corvid_harness/tui.py src/corvid_harness/session.py tests/test_tui.py
uv run ty check src/corvid_harness/tui.py src/corvid_harness/session.py
```

Expected: the full TUI suite passes. Cancellation preserves rendered partial prose and coordinator history. One active turn remains enforced by the existing UI state guard.

- [ ] **Step 5: Commit the TUI migration**

```bash
git add src/corvid_harness/tui.py src/corvid_harness/session.py tests/test_tui.py tests/test_session.py
git rm src/corvid_harness/tui_turn.py tests/test_tui_turn.py
git commit -m "Route TUI turns through coordinator"
```

### Task 4: Verify end-to-end lifecycle ownership

**Files:**
- Modify: `tests/test_smoke.py:110-174`
- Modify: `tests/test_context_map.py`
- Modify: `docs/20260821-session-coordinator-design.md`

**Interfaces:**
- Consumes: completed `SessionCoordinator` and primary-agent hook split.
- Produces: regression coverage proving replay and derived refresh moved out of `build_agent()` without changing event provenance.

- [ ] **Step 1: Write failing lifecycle ownership tests**

Add a test that runs `build_agent(...).run_sync()` directly after seeding an unreplayed `ContextMapDistilled` event and asserts the context map remains unchanged. Then run the same prompt through `SessionCoordinator` and assert replay populates `deps.context_map` before the primary model request.

Add a test that monkeypatches `deps.context_map.refresh` and records whether it is called from inside an `EventBus` subscriber. Subscribe a sentinel that sets a flag only while its `apply()` body executes. Assert refresh observes the flag as `False` and its resulting `ContextMapDistilled` event is published after the primary `AssistantResponded` event.

- [ ] **Step 2: Run lifecycle tests and verify failure**

Run:

```bash
uv run pytest tests/test_smoke.py tests/test_context_map.py -q
```

Expected: the new tests fail until replay and refresh ownership are fully removed from primary hooks and delegated to the coordinator.

- [ ] **Step 3: Make ownership assertions pass and update the design**

Adjust only coordinator and hook code required by the failing assertions. Update the design document’s migration section to state that the implemented coordinator owns replay and context-map refresh, then remove any language describing future ownership for those completed steps.

- [ ] **Step 4: Run final verification**

Run:

```bash
uv run pytest -q
uv run ruff check .
uv run ty check src
```

Expected: the complete suite passes, Ruff reports no diagnostics, and Ty reports no diagnostics.

- [ ] **Step 5: Commit lifecycle verification and design update**

```bash
git add tests/test_smoke.py tests/test_context_map.py docs/20260821-session-coordinator-design.md
git commit -m "Verify coordinator lifecycle ownership"
```

## Plan self-review

- **Spec coverage:** Tasks 1–4 cover process-local history, serialized turns, cancellation, event replay, post-run context-map refresh, frontend adapters, derived-work waiting, EventBus ownership, and replay verification. `AdvisorReview` remains future work, as required by the approved scope.
- **Placeholder scan:** No task delegates unspecified implementation or test work. Every test seam, expected failure, file path, and verification command is named.
- **Type consistency:** `SessionCoordinator`, `SessionEvent`, `TurnCompleted`, `CompactionResult`, `run_turn()`, and `compact()` retain the same names across all tasks.
