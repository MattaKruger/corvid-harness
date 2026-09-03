# TUI Token Usage Breakdown Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show the last completed turn's input, output, and total token counts in the TUI status row.

**Architecture:** Keep `RunUsage` on the existing `TurnCompleted` event and retain `CorvidHarnessTUI._last_usage` as the sole display state. Change only `_status_text()` and its public Textual tests. The usage group leads the one-line status so it survives narrow terminals; the remaining run metadata follows it. (Superseded in part by the TUI restyle: the elapsed-turn clock now precedes the usage group, costing it ~9 columns. The clock is the most glanceable field and both the Codex and Hermes TUIs lead their status line with it. The usage group still precedes `tools`/`offset`/`failures`, so it is the last of the metrics to truncate.)

**Tech Stack:** Python 3.14, Pydantic AI 2.27, Textual 8.2.8, pytest, pytest-asyncio, Ruff, ty.

**Spec:** Approved in-chat token display contract, 2026-08-16.

## Global Constraints

- Preserve `TurnCompleted.usage: RunUsage` and the existing assignment in `CorvidHarnessTUI._render_turn_event()`.
- Report the final `RunUsage` for the most recently completed agent turn. Do not show partial live usage.
- Format the group as `last: input=<n> · output=<n> · total=<n>`.
- When `UsageLimits.total_tokens_limit` is configured, append `/<limit>` to `total` only.
- `RunUsage.input_tokens` is the aggregate input bucket, including prompt-cache and input-audio child buckets. `RunUsage.output_tokens` is the aggregate output bucket, including output audio. Do not render cache or audio children in this status row because those values are already included in the parent totals.
- Put the usage group before tools, offset, failure count, and the model label so a narrow terminal keeps the requested fields visible.
- Keep comma grouping for every token count.
- Add no dependencies, new widgets, configuration keys, or changes to `TurnRunner`.

---

## File structure

| File | Responsibility |
|---|---|
| `src/corvid_harness/tui.py` | Formats and orders the completed-turn usage group in the Textual status row. |
| `tests/test_tui.py` | Verifies the status state and the rendered Textual surface expose the input/output/total breakdown. |

## Task 1: Render the completed-turn usage breakdown

**Files:**
- Modify: `src/corvid_harness/tui.py:301-315`
- Modify: `tests/test_tui.py:583-612`

**Interfaces:**
- Consumes: `self._last_usage: RunUsage | None`, assigned only from `TurnCompleted.usage`.
- Consumes: `self._limits.total_tokens_limit: int | None`.
- Produces: the first status group after a completed turn, formatted as `last: input=<n> · output=<n> · total=<n>[/<limit>]`.
- Preserves: the existing `tools`, `offset`, `failures`, and model-label groups.

- [ ] **Step 1: Replace the total-only test expectations with breakdown expectations**

```python
# tests/test_tui.py
async def test_tui_status_shows_last_completed_turn_token_breakdown(tmp_path):
    deps = make_deps(tmp_path)
    app = CorvidHarnessTUI(build_agent(deps, model="test"), deps, label="test")

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await app._render_turn_event(
            tui.TurnCompleted([], "", RunUsage(input_tokens=1_234, output_tokens=5_678))
        )

        expected = "last: input=1,234 · output=5,678 · total=6,912"
        status = app.query_one("#status", Static)
        assert expected in str(status.content)
        await pilot.pause()
        assert expected in app.export_screenshot()
```

Replace the configured-limit assertion with:

```python
assert "last: input=1,234 · output=5,678 · total=6,912/10,000" in str(status.content)
```

Keep the `RunUsage(input_tokens=1_234, output_tokens=5_678)` fixture values because they prove that the three displayed values are independently derived.

- [ ] **Step 2: Run the two updated tests and verify the red state**

Run:

```bash
uv run pytest tests/test_tui.py -q -k 'status_shows_last_completed_turn_token_breakdown or status_shows_configured_total_token_limit'
```

Expected: FAIL because `_status_text()` still emits `last-tokens=6,912` and does not put a complete input/output/total group into the exported screen.

- [ ] **Step 3: Format the usage group first in `_status_text()`**

Replace the current pre-populated `parts` list with a usage-first list. Build the total string once so the optional budget suffix belongs only to `total`:

```python
# src/corvid_harness/tui.py
def _status_text(self) -> str:
    st = self.deps.state
    rc = self.deps.run_control
    parts: list[str] = []
    if self._last_usage is not None:
        total = f"total={self._last_usage.total_tokens:,}"
        if self._limits.total_tokens_limit is not None:
            total = f"{total}/{self._limits.total_tokens_limit:,}"
        parts.append(
            "last: "
            f"input={self._last_usage.input_tokens:,} · "
            f"output={self._last_usage.output_tokens:,} · {total}"
        )
    parts.extend(
        (
            f"tools={st.tool_calls}",
            f"offset={st.last_offset}",
            f"failures={rc.consecutive_failures}/{rc.max_retries}",
            self.label,
        )
    )
    return " · ".join(parts)
```

Keep `_refresh_status()` and all `TurnState` updates unchanged. They already refresh after a completed event and when the UI returns to idle.

- [ ] **Step 4: Verify the focused behavior passes**

Run:

```bash
uv run pytest tests/test_tui.py -q -k 'status_shows_last_completed_turn_token_breakdown or status_shows_configured_total_token_limit'
```

Expected: `2 passed`. The export assertion proves the breakdown appears on the Textual surface rather than only in the `Static` widget's stored content.

- [ ] **Step 5: Run regression and static checks**

Run:

```bash
uv run pytest tests/test_tui.py tests/test_tui_turn.py -q
uv run ruff check src/corvid_harness/tui.py tests/test_tui.py
uv run ty check src
```

Expected: every command exits with status 0. The first command preserves the event-to-display path and the existing status lifecycle; Ruff and ty validate the changed Python source.

- [ ] **Step 6: Commit the focused change**

```bash
git add src/corvid_harness/tui.py tests/test_tui.py
git commit -m "Show TUI input and output tokens"
```

Commit only after the verification commands in Step 5 pass.

## Self-review

- **Spec coverage:** Task 1 covers explicit input, output, and total counts; keeps the total budget suffix; places usage first; and preserves Pydantic AI's inclusive cache/audio semantics without duplicate fields.
- **Scope:** The plan changes the presentation layer and its tests only. `RunUsage` already reaches the TUI through `TurnCompleted`, so the runner and model integration remain untouched.
- **Type consistency:** `self._last_usage` remains `RunUsage | None`; `total_tokens`, `input_tokens`, `output_tokens`, and `total_tokens_limit` are existing integer fields.
- **Placeholder scan:** No placeholders or deferred implementation steps remain.
