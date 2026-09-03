# Manual History Compaction Command Design

## Status

Approved for implementation on 2026-08-16.

## Problem

A Corvid Harness conversation can span multiple completed primary-agent runs. The REPL stores each `result.all_messages()` result in its local history, and the Textual TUI stores the same result in `CorvidHarnessTUI.history`. Automatic `TieredCompaction` keeps the next primary request below a configured context target, yet an operator has no way to create a compact handoff at a deliberate boundary between runs.

That boundary is useful after a long investigation, before changing tasks, or when a concise record of selected evidence and decisions is more useful than a full transcript. The operation must replace the actual `ModelMessage` history that feeds the next run. It must not summarize a rendered transcript or become an ordinary agent prompt.

## Existing automatic policy

`build_agent()` creates one `TieredCompaction` capability after the context-map hook:

```python
TieredCompaction(
    tiers=[
        ClearToolResults(
            max_messages=1,
            keep_pairs=settings.history_compaction_keep_tool_pairs,
        ),
        SummarizingCompaction(
            max_messages=1,
            keep_messages=settings.history_compaction_keep_messages,
            model=None,
            incremental=True,
        ),
    ],
    target_fraction=settings.history_compaction_target_fraction,
    fallback_context_window=settings.history_compaction_fallback_context_window,
)
```

Before each primary model request, the context-map hook removes the prior transient map and adds the current one. `TieredCompaction` then estimates the request size, clears older tool results first, and summarizes older conversation only when clearing cannot reach `history_compaction_target_fraction`.

No tokenizer is configured for the capability. The harness therefore uses its approximate four-characters-per-token estimator. The 0.75 target creates headroom; provider-side token accounting and context-window resolution remain authoritative. Automatic compaction reduces the chance of an oversized request. It does not promise that every provider accepts every request.

The four existing `Settings` fields remain the only automatic-compaction settings:

| Field | Purpose |
| --- | --- |
| `history_compaction_target_fraction` | Threshold at which `TieredCompaction` begins automatic work. |
| `history_compaction_keep_messages` | Recent tail retained by summary compaction. |
| `history_compaction_keep_tool_pairs` | Recent complete tool call/result pairs retained by the cheap tier. |
| `history_compaction_fallback_context_window` | Window used when the active model cannot be resolved by the harness registry. |

## Decision

Add `/compact [focus]` to the REPL and Textual TUI. It uses `pydantic_ai_harness.compaction.compact_now()` with a direct `SummarizingCompaction`, reuses the current retained-tail setting, and replaces only the stored frontend session history after the harness returns successfully.

The command is an operator-directed handoff. Automatic `TieredCompaction` stays registered and unchanged as the primary-request safeguard.

## Command contract

The frontend reserves input only when its stripped value is exactly `/compact` or begins with `/compact `.

| Input | Result |
| --- | --- |
| `/compact` | Run manual compaction with `focus=None`. |
| `/compact preserve decisions and open questions` | Run manual compaction with the trimmed suffix as `focus`. |
| `/compact   ` | Run manual compaction with `focus=None`. |
| `/compaction` | Send the input to the primary agent unchanged. |

The command text never enters `history`, never starts the primary agent, and never publishes a user turn. It is frontend-local control input.

After a successful replacement, the frontend reports one of these exact messages:

```text
[history compacted: {before} → {after} messages]
[history unchanged: {before} messages]
```

The second message covers histories with no safe summary prefix. It does not make a summary-model request.

The REPL prints this status to its existing output stream. The TUI appends it to its transcript as normal harness chrome and retains its current editable state. `action_submit_prompt()` returns immediately unless the TUI is `IDLE`, so a command cannot overlap a primary turn.

## Compaction strategy

The command calls the installed framework API:

```python
await compact_now(
    SummarizingCompaction(
        max_messages=1,
        keep_messages=settings.history_compaction_keep_messages,
        model=None,
        incremental=True,
    ),
    history_without_context_map,
    model=active_model,
    focus=focus,
    usage=usage,
)
```

`compact_now()` operates outside `Agent.run()` and returns a replacement `list[ModelMessage]`. Corvid Harness assigns that list only after the await completes. The command does not implement a `RunContext`, token counter, transcript parser, summary agent, or tool-pair cutoff itself.

A direct `SummarizingCompaction` is required. Passing the automatic `TieredCompaction` to `compact_now()` would preserve its target-fraction trigger and leave below-target histories unchanged, which conflicts with an explicit compact request. The direct strategy summarizes whenever the harness can find a safe prefix, retains `history_compaction_keep_messages` recent messages, retains provider-valid tool-call/result structure, and incrementally updates an earlier harness summary.

`focus` is supplied only to the harness summary path. It tells the summarizer which operator-selected material must remain prominent in the handoff; it does not add an instruction or message to the next primary conversation.

## Context-map lifecycle

The live context map is transient request material. A manual summary must never retain its text as a historical decision or evidence item.

Extract the existing filtering loop in `_context_map_hooks().inject` into a narrow helper in `agent.py`. The helper returns new `ModelMessage` objects with only `TextContent` values carrying `_CONTEXT_MAP_METADATA` removed. The existing hook uses the helper before adding the freshly rendered map, and the manual command uses it before calling `compact_now()`.

The replacement history is context-map-free. The next ordinary primary run continues through the existing hook: it refreshes the map and injects exactly one current map into the active user turn. Manual compaction does not refresh or inject a map.

## Model, usage, and limits

The summary strategy sets `model=None`, so it inherits the model supplied to `compact_now()`.

- The REPL passes `agent.model`.
- The TUI passes `self.model` when the operator selected one, otherwise `self.agent.model`.
- `build_agent()` configures a concrete default model before it returns. A future dynamic-agent setup that produces no active model must retain history and report `[history compaction failed: no active model]`.

Each invocation creates a fresh `RunUsage` and passes it to `compact_now()`. If a summary request occurs, the TUI assigns it to `_last_usage` and refreshes its current input/output/total token display. The REPL keeps its compact status line and does not gain a usage display.

The request occurs outside a primary `Agent.run()`. Existing per-run `UsageLimits` therefore do not apply to the manual summary call. Its cost remains observable through the supplied `RunUsage` and the harness’s `compact_messages` tracing span.

## Failure semantics

`compact_now()` returns a new history list and does not mutate its input. The frontend keeps the prior stored list until the call succeeds.

Model, provider, or compaction errors leave history unchanged. The REPL prints this status, and the TUI appends the equivalent red chrome:

```text
[history compaction failed: {error}]
```

The next primary prompt remains usable. The command has no fallback truncation path because silently deleting decisions or evidence would invalidate the operator-directed handoff.

## Interfaces and file changes

| File | Change |
| --- | --- |
| `src/corvid_harness/agent.py` | Extract the context-map stripping helper and construct the direct manual `SummarizingCompaction` strategy from existing settings. Keep `TieredCompaction` registration unchanged. |
| `src/corvid_harness/__init__.py` | Recognize the command in `run_repl()`, resolve `agent.model`, strip transient maps, call `compact_now()`, replace history only on success, and print status. |
| `src/corvid_harness/tui.py` | Recognize the command while idle, resolve selected/default model, strip transient maps, call `compact_now()`, replace `self.history` only on success, render status, and refresh `_last_usage` after a summary request. |
| `tests/test_compaction.py` | Cover direct harness strategy, focus forwarding, context-map removal, no-op preservation, and failure preservation. |
| `tests/test_smoke.py` | Cover REPL command dispatch with `FunctionModel`, including proof that `/compact` never reaches the primary agent. |
| `tests/test_tui.py` | Cover the idle TUI command path, selected-model use, stored-history replacement, status output, and subsequent prompt usability. |

No configuration setting, provider setting, event-log behavior, durable-memory behavior, or transcript-persistence behavior changes.

## Acceptance criteria

1. `/compact [focus]` is available in the REPL and TUI only between primary runs.
2. The command replaces the real stored `ModelMessage` history after a successful `compact_now()` call and never sends its own text to the primary agent.
3. The direct `SummarizingCompaction` retains the configured recent tail, protects tool-call/result pairing, and forwards optional focus.
4. The automatic `TieredCompaction` capability and its four existing settings retain their behavior.
5. Old `_CONTEXT_MAP_METADATA` values are absent from manual-summary input and replacement history; the next primary run receives one current injected map.
6. The REPL and TUI surface exact compacted, unchanged, and failed status messages. Failed calls and no-op calls preserve usable history.
7. Manual-summary usage appears in the TUI’s existing status display when a summary request occurred.
8. Focused regression tests, the full pytest suite, Ruff, and `ty check src` pass when implementation begins.

## Alternatives rejected

### Pass `TieredCompaction` to `compact_now()`

The automatic strategy is correct before a primary request because it avoids a summary call until the target threshold requires it. An explicit command needs a deliberate handoff even below that threshold. Direct `SummarizingCompaction` provides that behavior while preserving harness-defined safe cutoffs.

### Custom transcript summarization

A local implementation would need to recreate Pydantic AI message formatting, safe tool-pair boundaries, incremental summaries, model resolution, tracing, and usage accumulation. The harness already supplies those semantics.

### A second summary-model setting

The active model already has the selected provider configuration. Adding a dedicated model expands provider, credential, cost, and selection policy without a demonstrated need.

### Silent truncation after compaction failure

A failed command leaves the operator’s working history intact. Silent deletion could discard the material the operator asked to preserve and would hide that loss behind a successful-looking status line.
