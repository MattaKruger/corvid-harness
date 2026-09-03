# Workspace Context Map Implementation Plan

## Global Constraints

- Preserve the append-only event log as the source of truth; projections change only through `EventBus` events.
- Scope every published and replayed event to `str(workspace.resolve())`; ignore historical unscoped events during replay.
- Use pinned Pydantic AI 2.27 APIs: `retries={"output": 1, "tools": 0}`, `result.usage`, `TextContent.metadata`, `UsageLimits(request_limit=2)`, and a 120-second timeout.
- Inject the rendered map as one transient delimited user-role part, never as a dynamic system prompt, and never inject source event IDs.
- Keep refresh fail-open with the last good map; do not catch cancellation.
- Do not add embeddings, a feature flag, a second stream, a context-map repository, a migration, a poller, or concurrency machinery.
- Follow strict TDD and commit each task independently.

## Task 0: Correct the design contract

Update `docs/superpowers/specs/2026-08-10-context-map-design.md` to replace `output_retries=1` with `retries={"output": 1, "tools": 0}`, describe usage as the `result.usage` property, and identify `TextContent.metadata` as the transient context marker. Commit this plan with the correction using subject `Correct context map Pydantic AI API`.

## Task 1: Add workspace-scoped events

Add `workspace_key: str = ""` to `BaseEvent`; add registered `ContextObservation` and `ContextMapDistilled` models with the approved kinds, stable-key pattern, summary/source constraints, 32-observation cap, and nonnegative processed offset. Change `EventBus` to require a workspace key, stamp copied unscoped events on publish, reject foreign events, and replay only exact workspace matches. Update every constructor/seed call site and add SQLite nested-UUID round-trip coverage. Write and observe failing tests first. Commit as `Add workspace-scoped events`.

## Task 2: Add the deterministic projection

Create `src/corvid_harness/context_map.py` with a `ContextMap` projection that inserts/replaces stable keys, removes `obsolete` keys, orders by fixed kind priority then key, greedily enforces one approximate global token budget, renders a `<context-map>` user-data block without source IDs, advances on valid empty batches, and reconstructs identically through replay. Add positive `Settings.context_map_token_budget` defaulting to 1024 plus `.env.example`. Test each behavior red-green. Commit as `Add deterministic context map projection`.

## Task 3: Add bounded context-map distillation

Extend `ContextMap` with one internal `Agent(None, name="context_map_distiller", ...)`, a strict `DistilledBatch`, and an output validator that raises `ModelRetry` for citations outside the selected batch. Select only successful nonempty `ToolReturned`, `StateAppended`, `FactSet`, and `SummarySet` evidence from `processed_through_offset + 1`, capped at 50 events and 20,000 rendered characters. Run with the resolved primary model, two-request usage limit, and 120-second timeout. Publish even a valid empty result; keep refresh exception-transparent and log separate usage. Test filtering, both caps, retry, empty success, and failure-pending behavior red-green. Commit as `Add bounded context map distillation`.

## Task 4: Wire refresh and transient injection

Construct and subscribe `ContextMap` in `make_deps()`. Order capabilities as filesystem, shell, replay, context-map, primary event hooks, then safeguards so refresh precedes `SessionStarted`. Catch only `Exception` in `before_run`, pass `ctx.model`, and continue with the last good map. Add static trusted guidance after soul and before state. In `before_model_request`, immutably remove every prior marked `TextContent` from user parts and append exactly one current marked user-role map when nonempty. Test lifecycle order, model override propagation, request budget, role/delimiters/no source IDs, empty behavior, and replacement across requests/turns. Commit as `Refresh and inject workspace context maps`.

## Task 5: Regression sweep and final verification

Update existing multi-run `FunctionModel` tests to answer nested structured-output requests. Add an end-to-end test proving Distiller then primary order with the same overridden model, distilled-event-before-session ordering, and metadata survival through the local history path. Run focused context-map/events/storage/prompts/smoke tests, then `uv run pytest -q`, `uv run ruff check .`, and `git diff --check`. Commit any test/doc-only adjustments as `Verify context map runtime integration`.
