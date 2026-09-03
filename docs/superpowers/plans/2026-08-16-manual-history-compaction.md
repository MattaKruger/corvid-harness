# Manual History Compaction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a frontend-local `/compact [focus]` command that uses the harness to replace the active REPL or TUI `ModelMessage` history between completed turns.

**Architecture:** `agent.py` owns message-shape handling and the harness call. It exposes narrow helpers for command recognition, context-map removal, and direct manual summary compaction. The REPL and TUI remain responsible for choosing their active model, owning their stored history, and rendering their local status.

**Tech Stack:** Python 3.14, Pydantic AI, `pydantic-ai-harness` compaction, pytest, pytest-asyncio, Textual.

**Spec:** `docs/superpowers/specs/2026-08-16-manual-history-compaction-design.md`

## Global Constraints

- Keep the existing `TieredCompaction` registration and all four history-compaction settings unchanged.
- Use `pydantic_ai_harness.compaction.compact_now`; do not implement a separate summarizer, token estimator, or message cutoff algorithm.
- Manual compaction receives the selected TUI model or the agent’s configured model; a missing model leaves history unchanged and produces the exact failed status.
- Remove only `TextContent` with `_CONTEXT_MAP_METADATA` before manual compaction, then let the existing hook inject the fresh map on the next primary request.
- Replace frontend history only after compaction returns successfully. The control command never becomes an agent prompt or event-log user turn.
- Preserve exact status strings from the spec and assign manual-summary `RunUsage` to the TUI only when `usage.requests > 0`.

---

### Task 1: Add shared manual-compaction helpers

**Files:**
- Modify: `src/corvid_harness/agent.py:16-40,235-365,390-396`
- Test: `tests/test_compaction.py:1-220`

**Interfaces:**
- Produces `is_compact_command(prompt: str) -> bool`, which accepts only stripped `/compact` and `/compact ` prefixes.
- Produces `compact_focus(prompt: str) -> str | None`, called only after command recognition.
- Produces `without_context_map(messages: list[ModelMessage]) -> list[ModelMessage]`, which removes only marked `TextContent` items and preserves all other message parts.
- Produces `async compact_history(messages: list[ModelMessage], *, model: Model | str, focus: str | None, usage: RunUsage) -> list[ModelMessage]`, which calls `compact_now` with a fresh direct incremental `SummarizingCompaction` configured from `settings.history_compaction_keep_messages`.
- Consumed by the REPL and TUI in later tasks.

- [ ] **Step 1: Write failing lower-level tests**

Add tests proving command recognition and focus extraction, direct summary creation with a `FunctionModel`, focus presence in the harness summary request, retained recent tail, `usage.requests == 1`, and removal of marked context-map content from both summary input and replacement history. Build model messages with `ModelRequest`, `ModelResponse`, `UserPromptPart`, `TextPart`, and `TextContent(metadata="corvid_harness.context_map")`.

- [ ] **Step 2: Run the focused lower-level tests**

Run: `uv run pytest tests/test_compaction.py -q`

Expected: FAIL because the shared command and compaction helpers are unavailable.

- [ ] **Step 3: Implement the minimal shared helpers**

Extract the map-removal loop from `_context_map_hooks().inject` into `without_context_map`. Use it in that hook and in `compact_history`. Instantiate:

```python
SummarizingCompaction(
    max_messages=1,
    keep_messages=settings.history_compaction_keep_messages,
    model=None,
    incremental=True,
)
```

Then call:

```python
return await compact_now(
    strategy,
    without_context_map(messages),
    model=model,
    focus=focus,
    usage=usage,
)
```

Keep `TieredCompaction` construction as it is. Export only helpers consumed by another module.

- [ ] **Step 4: Run the focused lower-level tests again**

Run: `uv run pytest tests/test_compaction.py -q`

Expected: PASS.

### Task 2: Route the REPL command

**Files:**
- Modify: `src/corvid_harness/__init__.py:13-90`
- Test: `tests/test_smoke.py:12-176`

**Interfaces:**
- Consumes `is_compact_command`, `compact_focus`, and `compact_history` from `corvid_harness.agent`.
- Produces REPL status output and preserves its `history: list[ModelMessage]` invariant.

- [ ] **Step 1: Write failing REPL tests**

Add a `FunctionModel` constructed directly into `build_agent`, so both the primary run and `compact_now` use the controlled model. Run several ordinary turns, invoke `/compact preserve open questions`, then run another turn. Assert that the summary request contains the focus, no primary request contains `/compact`, history contains the harness summary, and output contains `[history compacted:`. Add a missing-model test by constructing an agent with no configured model only if Pydantic AI permits that construction; otherwise cover the branch through a narrow helper test.

- [ ] **Step 2: Run the REPL regression test**

Run: `uv run pytest tests/test_smoke.py -q`

Expected: FAIL because `/compact` currently reaches `agent.run_sync()` as ordinary input.

- [ ] **Step 3: Implement REPL dispatch**

Before `agent.run_sync()`, detect `/compact`. Resolve `agent.model`; emit `[history compaction failed: no active model]` when absent. Otherwise create `RunUsage`, run `compact_history(...)` through `asyncio.run`, assign the returned history only on success, and print the compacted status when `usage.requests > 0` or unchanged status when it is zero. Catch compaction exceptions, preserve history, print the exact failed status, then continue the loop without invoking the primary agent.

- [ ] **Step 4: Run the REPL regression test again**

Run: `uv run pytest tests/test_smoke.py -q`

Expected: PASS.

### Task 3: Route the TUI command

**Files:**
- Modify: `src/corvid_harness/tui.py:53-100,344-364`
- Test: `tests/test_tui.py:98-113,672-738`

**Interfaces:**
- Consumes the shared helpers from `agent.py`.
- Uses `self.model or self.agent.model` as the manual-summary model.
- Keeps `self.history` unchanged on a failed compaction and updates `_last_usage` only after a summary request.

- [ ] **Step 1: Write failing TUI tests**

Use a `FunctionModel` with both `function` and `stream_function` callbacks. In a headless `run_test()`, seed enough stored `ModelMessage` history for a safe cutoff, submit `/compact preserve decisions`, and assert the transcript status, replacement history summary, focus in the summary-model request, and a usable idle prompt. Add coverage that `/compaction` starts an ordinary primary turn and that a failed/missing model retains history and renders the exact error chrome.

- [ ] **Step 2: Run the TUI regression tests**

Run: `uv run pytest tests/test_tui.py -q`

Expected: FAIL because submission starts a primary worker for `/compact`.

- [ ] **Step 3: Implement TUI dispatch**

In `action_submit_prompt()`, after blank/exit handling and before creating a cancellation token, detect the compact command. Resolve the active model, create `RunUsage`, await `compact_history`, replace `self.history` only after success, render the exact status through `_say`, and set `_last_usage` plus `_refresh_status()` only when `usage.requests > 0`. Catch exceptions and render the exact red failure chrome. Return without calling `_set_turn_state()` or `_run_turn()`.

- [ ] **Step 4: Run the TUI regression tests again**

Run: `uv run pytest tests/test_tui.py -q`

Expected: PASS.

### Task 4: Verify the integrated contract

**Files:**
- Verify: `tests/test_compaction.py`, `tests/test_smoke.py`, `tests/test_tui.py`
- Verify: `src/corvid_harness/agent.py`, `src/corvid_harness/__init__.py`, `src/corvid_harness/tui.py`

- [ ] **Step 1: Run the focused integration set**

Run: `uv run pytest tests/test_compaction.py tests/test_smoke.py tests/test_tui.py -q`

Expected: PASS. This proves direct compaction, both command paths, context-map stripping, ordinary-prompt bypass behavior, and Textual interaction.

- [ ] **Step 2: Run static checks**

Run:

```bash
uv run ruff check .
uv run ty check src
```

Expected: both commands exit 0.

- [ ] **Step 3: Run the full test suite**

Run: `uv run pytest -q`

Expected: PASS.

- [ ] **Step 4: Review the spec contract**

Re-read `docs/superpowers/specs/2026-08-16-manual-history-compaction-design.md` and verify the implementation preserves automatic compaction, exact command statuses, context-map removal, selected-model behavior, failure retention, and the provider-context caveat.
