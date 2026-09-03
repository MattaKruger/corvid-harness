# History Compaction Design

## Status

Approved for implementation on 2026-08-16.

## Problem

The REPL and Textual TUI retain every `ModelMessage` returned by `result.all_messages()` and pass that list to the next primary-agent run. The live conversation therefore grows until a provider rejects a request or a run-level usage limit stops it.

`TRUNCATION_POLICY` currently says older turns are dropped beyond a token budget. No code does that. The statement must be replaced with the behavior this design introduces.

The event log already truncates captured tool arguments and results to 2,000 characters. That protects the event store only. It does not reduce the model-visible tool result or message history.

## Decision

Use the installed `pydantic-ai-harness` compaction capabilities. The primary agent receives one `TieredCompaction` capability after the existing context-map hook:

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

`TieredCompaction` owns the trigger. It calls each tier's `compact()` method directly, so the `max_messages=1` constructor values are not independent thresholds. They only satisfy the required strategy configuration.

The dependency performs compaction in `before_model_request`. Its modified messages persist in the run history, and each frontend already assigns that history from `result.all_messages()` after a successful turn.

## Runtime behavior

1. Pydantic AI prepares the next model request from the accumulated message history.
2. The existing context-map hook removes the prior map marker and injects the current bounded context map into the active user turn.
3. `TieredCompaction` estimates the outbound context with the harness's built-in estimator. It uses the active request model's context window when the dependency can resolve one. Otherwise it uses the configured fallback window.
4. History at or below `history_compaction_target_fraction` is sent unchanged.
5. Above that target, `ClearToolResults` replaces older tool-return content with the harness placeholder while retaining the latest configured number of complete tool-call/result pairs.
6. If clearing reaches the target, no summary-model request is made.
7. If history is still above target, `SummarizingCompaction` replaces the old prefix with the harness's structured summary, keeps the latest configured message tail, preserves tool-call/result integrity, and incrementally updates any prior summary.
8. The summary call inherits `ModelRequestContext.model` because `model=None`. Azure, Azure DeepSeek, Anthropic, and per-turn TUI model selection therefore require no duplicate provider configuration.
9. The compacted message list becomes the continuing conversation history. The next request receives a fresh context map, not maps accumulated from earlier turns.

The capability order is deliberate. Context-map injection happens first so compaction measures the request that will reach the provider. Existing context-map tests establish that each new request replaces the prior transient map marker.

## Dependency compatibility

`pydantic-ai-harness>=0.18.1` is required. Version 0.18.0’s context estimator dereferences
`.content` on Pydantic AI’s `ToolAvailabilityDeltaPart`, which deferred skill loading adds to
the request history. That crashes the next request before compaction runs. The 0.18.1 patch
handles that control part without counting it as message text. The existing deferred-skill
catalog test is the regression contract.

## Configuration

Add these deployment settings to `Settings`:

| Environment variable | Field | Default | Constraint | Meaning |
| --- | --- | ---: | --- | --- |
| `HISTORY_COMPACTION_TARGET_FRACTION` | `history_compaction_target_fraction` | `0.75` | `0 < value < 1` | Fraction of the model context window at which tiered compaction begins and must finish. |
| `HISTORY_COMPACTION_KEEP_MESSAGES` | `history_compaction_keep_messages` | `20` | integer `>= 0` | Recent tail retained when summarization runs. |
| `HISTORY_COMPACTION_KEEP_TOOL_PAIRS` | `history_compaction_keep_tool_pairs` | `3` | integer `>= 0` | Most-recent tool-call/result pairs whose result content remains intact during the cheap tier. |
| `HISTORY_COMPACTION_FALLBACK_CONTEXT_WINDOW` | `history_compaction_fallback_context_window` | `200000` | integer `> 0` | Context window used when the harness cannot resolve the active deployment name. |

The configured fallback matters for custom Azure deployment names and test models, which are often absent from the harness model-window registry. This is a fallback only. A resolved provider window takes precedence.

No summary-model field is introduced. Inheriting the primary request model is the smallest correct configuration surface.

## Prompt policy

Replace the false history-policy text with:

```text
## History Policy
- The harness measures each outbound conversation against the active model's context window.
- When it reaches the configured context target, the harness first clears older tool results and then summarizes older conversation if needed.
- Recent turns and recent tool results remain available, but restate details that must survive a long conversation.
```

The prompt describes actual behavior without asking the model to perform compaction.

## Failure and budget semantics

- Compaction preserves tool-call/result pairing; Pydantic AI receives provider-valid history.
- The cheap tool-result tier makes no model request.
- A summary request counts as a parent-run request under Pydantic AI's `UsageLimits`. The existing request limit stays authoritative. If that limit is too tight to permit a required summary, the run ends with the existing `UsageLimitExceeded` handling.
- Compaction does not persist transcripts, restore history across processes, extract durable memory, alter the event log, or modify tool return values before they enter history.
- This change does not add `ToolOutputLimits`, `ClampOversizedMessages`, `StepPersistence`, custom tokenizers, custom summary prompts, or a manual compact command. Each is a separate concern with different retention and operator semantics.

## Interfaces and file changes

| File | Change |
| --- | --- |
| `src/corvid_harness/config.py` | Add and validate the four history-compaction settings. |
| `src/corvid_harness/agent.py` | Build and register the one `TieredCompaction` capability after context-map injection. |
| `src/corvid_harness/prompts/blocks.py` | Replace the inaccurate `TRUNCATION_POLICY` text. |
| `.env.example` | Document the default deployment settings and fallback-window behavior. |
| `tests/test_compaction.py` | Add focused configuration and runtime contracts for the capability. |
| `tests/test_smoke.py` | Extend capability-wiring coverage to name `TieredCompaction`. |
| `docs/superpowers/plans/2026-08-16-history-compaction.md` | Record the implementation sequence and exact test cycles.

The REPL and TUI require no production changes. They already carry the returned `all_messages()` history. Their existing behavior becomes bounded because the capability rewrites that history before a provider request.

## Acceptance criteria

1. Every primary-agent construction contains exactly one `TieredCompaction` configured from `Settings`.
2. A short history reaches the model unchanged.
3. A long tool-heavy history clears stale tool results before any summary request.
4. A long conversational history produces the harness structured summary, retains the configured tail, and has no orphaned tool calls or returns.
5. A prior harness summary updates incrementally rather than forming a summary of a summary.
6. The active request model is used for the summary call when no explicit summary model is configured.
7. A named session's existing durable-state behavior remains unchanged; this feature does not claim transcript persistence.
8. `TRUNCATION_POLICY` describes the implementation truthfully.
9. Focused tests, the full pytest suite, Ruff, and static checking pass.

## Alternatives rejected

### Sliding-window trimming

`SlidingWindowCompaction` costs no model calls but drops old decisions, constraints, and evidence. The harness's incremental summarizer retains the useful portion of that material and runs only after the zero-cost tool-result tier cannot reach the target.

### A bespoke `ProcessHistory` hook

A custom hook would recreate safe tool-pair cutoffs, context-window resolution, incremental summary handling, tracing, and model handoff behavior already supplied by `pydantic-ai-harness`. It creates maintenance work with no domain-specific gain.

### A dedicated summary model setting

A second model adds cost, provider credentials, model selection rules, and cross-model handoff policy. The active primary model already has a valid provider configuration, and the dependency supports inheriting it directly.

### Transcript persistence

Persisting and restoring `ModelMessage` objects changes session semantics, database schema, and security posture. It is intentionally outside this compaction change.
