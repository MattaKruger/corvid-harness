# TUI Turn Lifecycle Design

**Status:** Proposed

## Goal

Keep the Textual interface responsive while an agent turn runs, add cancellation through Escape and a visible control, and separate agent-turn execution from Textual rendering without changing the agent construction path or conversation semantics.

The immediate defect is that `CorvidHarnessTUI.action_submit_prompt()` awaits `_execute()`. Textual dispatches the `Ctrl+Enter` binding from its app message pump, so wheel events queue until the agent turn ends. A held-model probe reproduced the defect three times: a wheel event over the transcript left `scroll_y` unchanged while the stream was active.

## Decisions

- A running turn permits transcript scrolling and cancellation. The prompt and model selector remain disabled.
- Escape and a visible cancel button request cancellation.
- A cancelled turn leaves partial rendered output in the transcript and appends a cancellation marker.
- The next turn receives only history from completed turns. It does not receive the cancelled prompt, partial response, or partial tool activity.
- The TUI retains `Agent.iter()` as its Pydantic AI integration primitive because it needs model deltas, tool calls, tool results, and terminal-node handling.
- The app runs one turn at a time. There is no prompt queue and no parallel turn scheduling.

## Current shape

`src/corvid_harness/tui.py` currently combines layout, Textual input handling, agent iteration, Pydantic event translation, streaming markdown pacing, transcript rendering, status rendering, and terminal-outcome handling in `CorvidHarnessTUI`.

The layout and rendering choices remain valid:

- The transcript is a `VerticalScroll` because live `Markdown` widgets must update in place.
- One durable markdown widget is both the live stream and final transcript record.
- Fixed-height sibling widgets prevent transcript resizing during a turn.
- Markdown pacing releases buffered text at compositor cadence.
- `_SelectionSafeScreen` remains the local workaround for the Textual detached-widget selection crash.

The fault is the input action owning a long-lived agent coroutine.

## Module shape

Keep `src/corvid_harness/tui.py` as the stable import path, console entry point, and Textual adapter. Add `src/corvid_harness/tui_turn.py`.

### `TurnRunner`

`TurnRunner` is the new deep module. Its interface is an async event stream:

```python
async for event in runner.run(
    prompt=prompt,
    history=history,
    model=model,
    cancellation_token=token,
):
    ...
```

Its constructor receives the existing `Agent[Deps, str]`, `Deps`, and run usage limits. The selected model remains an argument because the TUI chooses it per turn.

`TurnRunner` owns:

- `agent.iter()` lifetime and node traversal;
- conversion of Pydantic AI stream events into TUI turn events;
- thinking accumulation;
- tool call and tool result extraction;
- conversion of `RunPaused`, `UsageLimitExceeded`, `RunCancelled`, and `UnexpectedModelBehavior` into terminal events;
- returning replacement history only for a completed turn.

It has no Textual imports and never constructs a widget.

### Turn events

The runner emits a closed set of typed event dataclasses:

- `ProseStarted(content)`
- `ProseDelta(content)`
- `ThinkingChanged(text)`
- `ToolCallStarted(name, args)`
- `ToolResultReceived(name, content)`
- `TurnCompleted(history, output)`
- `TurnPaused(pause)`
- `TurnExhausted(error)`
- `TurnCancelled()`
- `TurnModelFailed(message)`

The event vocabulary describes user-visible turn facts, not Pydantic node classes. It keeps the framework’s node/event graph inside the runner implementation.

`UnexpectedModelBehavior` (for example, tool-retry exhaustion) is translated to `TurnModelFailed(message)` so the turn ends recoverably: the TUI renders the message, restores the idle state, and keeps the last completed history. Exceptions other than `RunPaused`, `UsageLimitExceeded`, `RunCancelled`, and `UnexpectedModelBehavior` remain unhandled by the runner and fail the Textual worker. The worker uses Textual’s default `exit_on_error=True`, preserving the current process-failure and top-level logging behavior rather than silently losing an agent failure.

### `CorvidHarnessTUI`

`CorvidHarnessTUI` remains the only Textual module. It owns:

- `compose()`, CSS, bindings, focus, and widget state;
- the transcript, thinking row, status row, model selector, prompt editor, and cancel control;
- markdown stream creation, pacing, draining, and shutdown;
- rendering `TurnRunner` events into existing widgets;
- the visible turn state and its state transitions;
- committing `self.history` only for `TurnCompleted`.

It no longer owns Pydantic AI node traversal or run exception handling.

## Turn lifecycle

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Running: Ctrl+Enter accepts prompt
    Running --> Cancelling: Escape or cancel button
    Running --> Idle: completed / paused / exhausted / model failure
    Cancelling --> Idle: cancelled
    Running --> [*]: unexpected worker failure

    note right of Running
      Transcript scrolls.
      Prompt and selector disabled.
      Cancel control enabled.
    end note

    note right of Cancelling
      Cancellation token requested.
      Cancel control disabled.
      Wait for terminal runner event.
    end note
```

### Starting a turn

1. `action_submit_prompt()` validates and clears the prompt, then returns promptly.
2. The app creates a fresh `CancellationToken` and starts an async Textual worker for the turn.
3. The app records the active worker and token, switches to `Running`, disables the prompt and selector, enables the cancel control, and renders working status.
4. The worker iterates `TurnRunner.run(...)` and renders each event on the app event loop.

The worker is not `exclusive=True`. A defensive state check prevents a second turn from starting; the app must never cancel a prior worker through Textual’s worker-group cancellation.

### Cancelling a turn

The app imports cancellation primitives from the Pydantic AI package root:

```python
from pydantic_ai import CancellationToken, RunCancelled
```

Escape and the cancel-button handler both call `active_token.cancel()`. They do not call `worker.cancel()` or `asyncio.Task.cancel()`.

Pydantic AI registers the token with the active `AgentRun`, delivers cancellation, and raises `RunCancelled` when the iterator context exits. `TurnRunner` catches that outcome, emits `TurnCancelled`, and terminates. The app renders a cancellation marker, clears live thinking and prose state, restores focus and disabled controls, and sets the state to `Idle`.

Cancellation is cooperative. A blocking synchronous tool may delay the terminal event until it returns control. The app enters `Cancelling` immediately so the request is visible and cannot be issued twice.

`RunCancelled.all_messages()` is intentionally ignored. Pydantic AI provides it as a provider-valid resumption snapshot, but preserving it would conflict with this design’s completed-turn-only history policy.

### Completing a turn

On `TurnCompleted`, the app drains and stops the markdown stream, then replaces `self.history` with the event’s `history`. No other terminal event changes `self.history`.

This preserves the existing continuation contract: completed conversation history, including framework capability state, is replayed on the next turn.

## Rendering rules

`ProseStarted` closes the prior prose stream and creates one durable `Markdown` widget in the transcript. `ProseDelta` enters the existing pacing buffer. `ToolCallStarted` first drains prose, then mounts the existing tool-call line. `ToolResultReceived` uses the existing inline-or-collapsible result policy.

The renderer continues to own pacing because it is a Textual/compositor concern. The runner emits text facts immediately and knows nothing about frame rate, markdown widgets, transcript anchoring, or selection safety.

## Verification

### Turn runner tests

Use `FunctionModel` streams to verify the runner’s public event interface:

- text and thinking events preserve their order;
- prose flushes before a tool-call event;
- tool results preserve the existing display inputs;
- completed turns carry `result.all_messages()`;
- `RunPaused` and `UsageLimitExceeded` map to their terminal events;
- cancellation through a real `CancellationToken` produces `TurnCancelled`;
- a raw empty-string tool call retried into a valid payload reaches the tool and completes;
- tool-retry exhaustion (`UnexpectedModelBehavior`) maps to `TurnModelFailed` with no `TurnCompleted`.

### TUI behavior tests

Drive the public submission path through `Textual`’s test app rather than calling the old `_execute()` coroutine directly:

- post a wheel event over a populated transcript while a model stream is held and assert that scroll position changes before release;
- assert Escape and the cancel button request the same active token;
- assert a cancelling turn preserves partial transcript prose, renders the cancellation marker, and restores focus after the terminal event;
- assert the next prompt receives only the prior completed history;
- assert a second turn cannot start while a run or cancellation is active;
- assert tool-retry exhaustion renders a recoverable `[model error: ...]` marker and returns to the idle state;
- retain coverage for markdown pacing, tool result disclosure, provider selection, `RunPaused`, usage exhaustion, session assignment, and selection safety.

### Manual smoke test

Run `uv run corvid-harness-tui`, start a response long enough to stream, scroll the transcript, cancel with Escape, then submit a follow-up prompt. Verify the transcript stays responsive and the follow-up model request excludes cancelled-turn history.

## Migration plan

1. Introduce `TurnRunner` and its typed events with focused event-stream tests. Keep the existing TUI behavior unchanged.
2. Replace `_execute()` with worker-backed turn startup and event rendering. Add the explicit turn state, cancellation token, Escape binding, and button.
3. Move TUI tests from direct `_execute()` invocation to the public submission path. Add the locked-scroll regression test.
4. Delete `_execute()`, `_on_part_start()`, and `_on_part_delta()` after every caller and test uses `TurnRunner`.
5. Run focused tests, full pytest, Ruff, static types, and the manual TUI smoke scenario.

## Non-goals

- Prompt queueing or parallel agent turns.
- Changing agent construction, provider configuration, `Deps`, event-bus semantics, tool policy, capability loading, or history compaction.
- Persisting cancelled partial turns as model-visible history.
- Replacing Textual widgets, rebuilding the transcript, or adding a generic UI event bus.
- Altering the non-Textual REPL.
