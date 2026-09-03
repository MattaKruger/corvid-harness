# TUI Turn Lifecycle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep the Textual transcript scrollable during an agent turn and add safe user cancellation without changing completed-turn conversation semantics.

**Architecture:** `TurnRunner` in `tui_turn.py` owns Pydantic AI iteration and translates framework events into a small typed event stream. `CorvidHarnessTUI` remains the Textual adapter, runs the runner in an async worker, owns the explicit visible turn state, and renders turn events with the established markdown pacing and transcript policy.

**Tech Stack:** Python 3.14, Pydantic AI 2.27, pydantic-ai-harness, Textual 8.2.8, pytest, pytest-asyncio, Ruff, ty.

**Spec:** `docs/superpowers/specs/2026-08-16-tui-turn-lifecycle-design.md`

## Global Constraints

- Preserve `corvid-harness-tui` and the `corvid_harness.tui` import path.
- Keep the sole agent construction path in `build_agent()` and pass the existing `Agent[Deps, str]` and `Deps` into the TUI turn runner.
- Retain `Agent.iter()` because the TUI needs Pydantic AI node and stream events.
- Import cancellation primitives as `from pydantic_ai import CancellationToken, RunCancelled`.
- Create one `CancellationToken` for each turn; Escape and the cancel button call `token.cancel()`.
- Never use `Worker.cancel()` or `asyncio.Task.cancel()` for a user-requested model cancellation.
- Keep one active turn. Do not queue prompts or start concurrent turns.
- Replace conversation history only after `TurnCompleted`; cancelled, paused, and exhausted turns retain the prior completed history.
- Preserve partial cancelled prose in the local transcript and append a cancellation marker.
- Preserve existing markdown pacing, collapsed tool-result behavior, model selection, session assignment, selection safety, control-plane pauses, and usage-limit handling.
- Add no dependencies, generic UI event bus, alternate agent construction route, or changes to the non-Textual REPL.
- Run the implementation in an isolated worktree because the current checkout contains unrelated user changes.

---

## File structure

| File | Responsibility |
|---|---|
| `src/corvid_harness/tui_turn.py` | Framework-free `TurnRunner`, typed turn events, Pydantic AI node traversal, expected terminal outcomes. |
| `src/corvid_harness/tui.py` | Textual widgets, worker lifecycle, visible turn state, cancellation controls, and turn-event rendering. |
| `tests/test_tui_turn.py` | `TurnRunner` contract tests driven by `FunctionModel`; no Textual test app. |
| `tests/test_tui.py` | Public Textual interaction tests, including active-stream scrolling and cancellation. |

## Task 1: Add the framework-free turn runner

**Files:**
- Create: `src/corvid_harness/tui_turn.py`
- Create: `tests/test_tui_turn.py`

**Interfaces:**
- Consumes: `Agent[Deps, str]`, `Deps`, `UsageLimits`, selected `Model | None`, prior `Sequence[ModelMessage]`, and `CancellationToken`.
- Produces: `TurnRunner.run` as `AsyncIterator[TurnEvent]`.
- Later task dependency: `CorvidHarnessTUI` consumes every concrete `TurnEvent` through a single renderer method.

- [ ] **Step 1: Write the failing completed-stream event test**

```python
# tests/test_tui_turn.py
async def test_runner_emits_text_and_completed_history(tmp_path: Path) -> None:
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    runner = TurnRunner(agent, deps, usage_limits())

    with agent.override(model=FunctionModel(stream_function=_stream_from(["hello"]))):
        events = [
            event
            async for event in runner.run(
                prompt="hi",
                history=[],
                model=None,
                cancellation_token=CancellationToken(),
            )
        ]

    assert events[0] == ProseStarted("hello")
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert completed.output == "hello"
    assert completed.history
```

Run: `uv run pytest tests/test_tui_turn.py::test_runner_emits_text_and_completed_history -q`

Expected: FAIL because `corvid_harness.tui_turn` does not exist.

- [ ] **Step 2: Define the event vocabulary and public runner interface**

```python
# src/corvid_harness/tui_turn.py
from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import TypeAlias

from pydantic_ai import Agent, CancellationToken
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits

from .deps import Deps


@dataclass(frozen=True, slots=True)
class ProseStarted:
    content: str


@dataclass(frozen=True, slots=True)
class ProseDelta:
    content: str


@dataclass(frozen=True, slots=True)
class ThinkingChanged:
    text: str


@dataclass(frozen=True, slots=True)
class ToolCallStarted:
    name: str
    args: object


@dataclass(frozen=True, slots=True)
class ToolResultReceived:
    name: str | None
    content: object


@dataclass(frozen=True, slots=True)
class TurnCompleted:
    history: list[ModelMessage]
    output: str


@dataclass(frozen=True, slots=True)
class TurnPaused:
    pause: RunPaused


@dataclass(frozen=True, slots=True)
class TurnExhausted:
    error: UsageLimitExceeded


@dataclass(frozen=True, slots=True)
class TurnCancelled:
    pass


TurnEvent: TypeAlias = (
    ProseStarted
    | ProseDelta
    | ThinkingChanged
    | ToolCallStarted
    | ToolResultReceived
    | TurnCompleted
    | TurnPaused
    | TurnExhausted
    | TurnCancelled
)


class TurnRunner:
    def __init__(self, agent: Agent[Deps, str], deps: Deps, limits: UsageLimits) -> None:
        self._agent = agent
        self._deps = deps
        self._limits = limits
```

Implement the following exact interface in Step 3:

```python
TurnRunner.run(
    *,
    prompt: str,
    history: Sequence[ModelMessage],
    model: Model | None,
    cancellation_token: CancellationToken,
) -> AsyncIterator[TurnEvent]
```

Import `RunPaused` from `.control` and `UsageLimitExceeded` from `pydantic_ai.exceptions`. Export every concrete event, `TurnEvent`, and `TurnRunner` through `__all__`.

- [ ] **Step 3: Implement Pydantic event translation**

Inside `TurnRunner.run()`:

1. Wrap the full `async with self._agent.iter` block and its `async for node in run` loop in `try` blocks for `RunPaused`, `UsageLimitExceeded`, and `RunCancelled`.
2. Pass `prompt`, `deps=self._deps`, `message_history=list(history)`, `usage_limits=self._limits`, `model=model`, and `cancellation_token=cancellation_token` to `agent.iter()`.
3. For a model-request node, retain a local `think = ""`; consume `node.stream(run.ctx)` and translate:
   - `PartStartEvent` with `TextPart` to `ProseStarted(part.content)`;
   - `PartStartEvent` with `ThinkingPart` to `ThinkingChanged(part.content)`;
   - `PartDeltaEvent` with `TextPartDelta` to `ProseDelta(delta.content_delta or "")` only when non-empty;
   - `PartDeltaEvent` with `ThinkingPartDelta` by appending the delta to `think` and yielding `ThinkingChanged(think)`;
   - `FinalResultEvent` to no event.
4. For a tool-call node, consume `node.stream(run.ctx)` and translate `FunctionToolCallEvent` to `ToolCallStarted(part.tool_name, part.args)` and `FunctionToolResultEvent` to `ToolResultReceived(part.tool_name, part.content)`.
5. For an end node with a result, yield `TurnCompleted(result.all_messages(), str(result.output))`.
6. Catch `RunPaused`, `UsageLimitExceeded`, and `RunCancelled` around the whole iterator and yield exactly one corresponding terminal event. Do not yield `RunCancelled.all_messages()`.
7. Let every other exception propagate.

- [ ] **Step 4: Add runner contract coverage**

For each test, collect the full `TurnRunner.run()` event stream with the same `_stream_from()` helper used by the completed-stream test and assert these concrete contracts:

- `test_runner_emits_thinking_before_text`: a `DeltaThinkingPart` followed by text yields `ThinkingChanged` before `ProseStarted` and ends in `TurnCompleted`.
- `test_runner_flushes_prose_before_tool_call`: model prose followed by a `DeltaToolCall` yields `ProseStarted` before `ToolCallStarted`; the tool-result request yields `ToolResultReceived` before the final `TurnCompleted`.
- `test_runner_maps_usage_limit_to_terminal_event`: an agent configured with `UsageLimits(request_limit=0)` yields one `TurnExhausted` terminal event and no `TurnCompleted` event.
- `test_runner_maps_token_cancellation_to_terminal_event`: a held streamed model response is cancelled with `CancellationToken.cancel()` and yields `TurnCancelled` as its final event with no `TurnCompleted` event.

The cancellation test must hold a streamed model response with `asyncio.Event`, call the same `CancellationToken.cancel()` that the TUI will call, and assert the last event is `TurnCancelled`. Do not cancel the task running the runner.

Run: `uv run pytest tests/test_tui_turn.py -q`

Expected: PASS.

- [ ] **Step 5: Check static quality and commit**

Run:

```bash
uv run ruff check src/corvid_harness/tui_turn.py tests/test_tui_turn.py
uv run ty check src/corvid_harness/tui_turn.py
```

Expected: both commands exit 0.

```bash
git add src/corvid_harness/tui_turn.py tests/test_tui_turn.py
git commit -m "Extract TUI turn runner"
```

## Task 2: Move the TUI onto a worker-backed turn lifecycle

**Files:**
- Modify: `src/corvid_harness/tui.py:53-108,160-507`
- Modify: `tests/test_tui.py:82-324,424-633`

**Interfaces:**
- Consumes: `TurnRunner` and all `TurnEvent` types from `corvid_harness.tui_turn`.
- Produces: responsive public submission and cancellation behavior with one active turn.
- Later task dependency: public Textual tests drive `Ctrl+Enter`, Escape, and the cancel button instead of `_execute()`.

- [ ] **Step 1: Write the active-stream scroll regression test**

Add a held-stream helper that builds a `FunctionModel` whose stream sets `entered` then waits for `release`.

```python
async def test_transcript_scrolls_while_model_stream_is_active(tmp_path: Path) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    app = _app_with_held_stream(tmp_path, entered, release)

    async with app.run_test(size=(80, 24)) as pilot:
        column = app.query_one("#transcript", VerticalScroll)
        for line in range(80):
            await column.mount(Static(f"history {line}"))
        column.scroll_end(animate=False)
        app.query_one("#prompt", TextArea).text = "go"
        app.post_message(events.Key("ctrl+enter", None))
        await entered.wait()
        baseline = column.scroll_y
        region = app.screen.find_widget(column).region
        app.post_message(_mouse_scroll_up(region))
        await pilot.pause()
        assert column.scroll_y < baseline
        release.set()
```

Run: `uv run pytest tests/test_tui.py::test_transcript_scrolls_while_model_stream_is_active -q`

Expected: FAIL because `action_submit_prompt()` still blocks the app message pump.

- [ ] **Step 2: Add explicit visible turn state and controls**

In `tui.py`, add:

```python
from enum import Enum, auto

from pydantic_ai import CancellationToken
from textual.worker import Worker
from textual.widgets import Button

from .tui_turn import (
    ProseDelta,
    ProseStarted,
    ThinkingChanged,
    ToolCallStarted,
    ToolResultReceived,
    TurnCancelled,
    TurnCompleted,
    TurnEvent,
    TurnExhausted,
    TurnPaused,
    TurnRunner,
)


class TurnState(Enum):
    IDLE = auto()
    RUNNING = auto()
    CANCELLING = auto()
```

Add instance fields initialized in `__init__`:

```python
self._turn_state = TurnState.IDLE
self._turn_token: CancellationToken | None = None
self._turn_worker: Worker[None] | None = None
self._runner = TurnRunner(agent, deps, self._limits)
```

Add a `Button("Cancel", id="cancel", disabled=True)` beside the model selector. Use a `Horizontal` container for the selector and button, preserve a one-row control strip, and set the cancel button to a compact fixed width in CSS. Add `Binding("escape", "cancel_turn", "Cancel turn", show=False)`.

Add `_set_turn_state(state: TurnState) -> None` that sets prompt and selector disabled whenever state is not `IDLE`, enables the cancel button only during `RUNNING`, and updates status text. `_set_turn_state(IDLE)` restores focus to `#prompt`.

- [ ] **Step 3: Replace blocking submission with worker startup**

Replace the body after prompt validation in `action_submit_prompt()` with:

```python
if self._turn_state is not TurnState.IDLE:
    return

editor.text = ""
token = CancellationToken()
self._turn_token = token
self._set_turn_state(TurnState.RUNNING)
self._turn_worker = self.run_worker(
    self._run_turn(prompt, token),
    name="agent-turn",
    group="agent-turn",
    exit_on_error=True,
)
```

Do not set `exclusive=True`. Remove the old `try/finally` around `await self._execute(prompt)`.

Implement `_run_turn(prompt: str, token: CancellationToken) -> None`:

```python
async def _run_turn(self, prompt: str, token: CancellationToken) -> None:
    self._say(Text(f"> {prompt}", style="bold green"))
    self._streamed = False
    await self._live_clear()
    try:
        async for event in self._runner.run(
            prompt=prompt,
            history=self.history,
            model=self.model,
            cancellation_token=token,
        ):
            await self._render_turn_event(event)
    finally:
        await self._live_clear()
        self._turn_token = None
        self._turn_worker = None
        self._set_turn_state(TurnState.IDLE)
        self._refresh_status()
```

Implement `_render_turn_event(event: TurnEvent) -> None` as the only UI translation point:

- `ProseStarted`: close current prose, then `_write_markdown(event.content)`;
- `ProseDelta`: `_write_markdown(event.content)`;
- `ThinkingChanged`: `_render_thinking(event.text)`;
- `ToolCallStarted`: close prose, then mount the existing yellow tool-call `Text`;
- `ToolResultReceived`: mount `_tool_result_widget(event.name, event.content)`;
- `TurnCompleted`: set `self.history = event.history`; if `event.output.strip()` and `not self._streamed`, `_write_markdown(event.output)`;
- `TurnPaused`: call `_render_pause(event.pause)`;
- `TurnExhausted`: mount the current budget-exhausted message;
- `TurnCancelled`: mount `Text("[run cancelled]", style="bold yellow")`.

Delete `_execute()`, `_on_part_start()`, and `_on_part_delta()` only after `_render_turn_event()` performs all their retained behavior.

- [ ] **Step 4: Implement one cancellation path for both controls**

```python
async def action_cancel_turn(self) -> None:
    if self._turn_state is not TurnState.RUNNING or self._turn_token is None:
        return
    self._set_turn_state(TurnState.CANCELLING)
    self._turn_token.cancel()


@on(Button.Pressed, "#cancel")
async def _on_cancel_pressed(self) -> None:
    await self.action_cancel_turn()
```

The cancelling state must leave the prompt and selector disabled, disable the button, and show `cancelling` in the status. It must not call `self._turn_worker.cancel()`.

- [ ] **Step 5: Run the scroll regression test**

Run: `uv run pytest tests/test_tui.py::test_transcript_scrolls_while_model_stream_is_active -q`

Expected: PASS.

- [ ] **Step 6: Add public cancellation behavior tests**

Add these public interaction tests, each using `Ctrl+Enter` and a held `FunctionModel` stream:

- `test_escape_cancels_active_turn_and_preserves_partial_prose`: emit `"partial"`, hold the stream, press Escape, then assert transcript text contains `"partial"` and `"[run cancelled]"`, while the prompt is enabled and focused after settlement.
- `test_cancel_button_cancels_active_turn`: hold a turn, press `#cancel`, then assert the same cancellation marker and `TurnState.IDLE` state.
- `test_cancelled_turn_does_not_replace_completed_history`: complete a first turn, capture `list(app.history)`, cancel a second turn after partial prose, then assert `app.history == completed_history`.
- `test_second_submission_is_ignored_while_turn_is_active`: hold the first turn, submit a second prompt, then assert the model received only the first prompt before the held stream is released.

For history, complete a first turn, retain `list(app.history)`, cancel a second held turn after a partial delta, and assert `app.history == completed_history`. Assert transcript text includes both the partial prose and `[run cancelled]`.

Run:

```bash
uv run pytest tests/test_tui.py::test_escape_cancels_active_turn_and_preserves_partial_prose -q
uv run pytest tests/test_tui.py::test_cancel_button_cancels_active_turn -q
uv run pytest tests/test_tui.py::test_cancelled_turn_does_not_replace_completed_history -q
uv run pytest tests/test_tui.py::test_second_submission_is_ignored_while_turn_is_active -q
```

Expected: all pass.

- [ ] **Step 7: Migrate existing rendering tests to the public lifecycle**

Replace `_drive()` with a helper that sets `#prompt.text`, posts `events.Key("ctrl+enter", None)`, and waits for `app._turn_state is TurnState.IDLE`. Update every existing direct call to `_execute` to this helper. Keep assertions unchanged for final prose, pacing, tool rendering, pauses, usage exhaustion, model selection, session assignment, and selection safety.

Do not retain a private `_execute()` compatibility wrapper. The worker-backed public path is the only turn entry point.

- [ ] **Step 8: Run the focused TUI test suite and commit**

Run:

```bash
uv run pytest tests/test_tui_turn.py tests/test_tui.py -q
uv run ruff check src/corvid_harness/tui.py src/corvid_harness/tui_turn.py tests/test_tui.py tests/test_tui_turn.py
uv run ty check src/corvid_harness/tui.py src/corvid_harness/tui_turn.py
```

Expected: all commands exit 0.

```bash
git add src/corvid_harness/tui.py src/corvid_harness/tui_turn.py tests/test_tui.py tests/test_tui_turn.py
git commit -m "Keep TUI responsive during agent turns"
```

## Task 3: Verify end-to-end behavior and documentation alignment

**Files:**
- Modify: `docs/superpowers/specs/2026-08-16-tui-turn-lifecycle-design.md` only if implementation reveals a contradiction.
- Modify: `README.md` only if the cancel control needs user-facing documentation after the manual test.

**Interfaces:**
- Consumes: completed worker-backed TUI and test suites from Tasks 1 and 2.
- Produces: evidence that the interactive terminal behavior matches the spec.

- [ ] **Step 1: Run full automated verification**

Run:

```bash
uv run pytest -q
uv run ruff check .
uv run ty check src
```

Expected: all commands exit 0. If an unrelated baseline failure occurs, record its exact command, test name, and output separately. Do not change unrelated code.

- [ ] **Step 2: Run the interactive smoke scenario**

Start:

```bash
uv run corvid-harness-tui
```

Use a prompt that produces a streamed multi-paragraph response. While output is arriving:

1. Scroll the transcript upward and verify it moves before the run settles.
2. Press Escape and verify output stops, `[run cancelled]` appears, and prompt focus returns.
3. Start another turn and verify it submits normally.
4. Start a second long response, click **Cancel**, and verify the same terminal behavior.

- [ ] **Step 3: Update documentation only for observed user-facing behavior**

If the manual smoke test confirms the cancel control is discoverable and behaves as specified, add one sentence under the TUI section of `README.md`:

```markdown
During a response, press `Escape` or select **Cancel** to stop the active turn; partial output remains visible, and the next prompt starts from the last completed turn.
```

If the interaction wording changes during implementation, update the spec and README to the observed final wording. Do not add unrelated documentation.

- [ ] **Step 4: Commit the verified feature**

```bash
git add README.md docs/superpowers/specs/2026-08-16-tui-turn-lifecycle-design.md
git commit -m "Document TUI turn cancellation"
```

Skip this commit if neither file changed in Step 3.

## Plan self-review

- **Spec coverage:** Task 1 implements framework-free event translation and expected Pydantic outcomes. Task 2 implements responsive worker execution, one-turn state, scrolling, Escape/button cancellation, partial transcript retention, and completed-turn-only history. Task 3 verifies automated and interactive behavior and updates user-facing text only when warranted.
- **Placeholder scan:** Each test, interface, command, expected result, and cancellation rule is named directly. No open implementation markers remain.
- **Type consistency:** `TurnRunner.run`, `TurnEvent`, `CancellationToken`, `TurnCompleted`, and `TurnState` retain the same names from producer task through renderer and test tasks.
