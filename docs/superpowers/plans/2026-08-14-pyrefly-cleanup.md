# Pyrefly Cleanup — Drive the Type-Check Baseline to Zero

**Status:** ready to implement
**Date:** 2026-08-14
**Baseline:** `pyrefly check` reports 12 errors (4 already suppressed). Target: 0 errors.
**Constraint:** `uv run ruff check .` must stay clean and `uv run pytest -q` must stay at
148 passed / 4 skipped. No behavior changes.

## Why these 12 exist

Three distinct causes, and they need different treatment. Two are real typing defects in
`src/`, six are tests reading subclass attributes off a `BaseEvent`-typed field, and three
are tests deliberately passing invalid values to assert that validation rejects them. A
blanket suppression pass would be wrong: it would hide the two real defects.

## Task 1 — Fix the message-list variance defect (`src/corvid_harness/agent.py`)

**Errors:** `agent.py:180` (`ModelRequest` not assignable to `list[ModelResponse]`),
`agent.py:195` (`list[ModelResponse]` not assignable to `list[ModelMessage]`).

**Cause:** in `_context_map_hooks`'s `inject` hook, `messages = []` at line 154 has no
annotation. Pyrefly infers its element type from the first `append`, which lands on a
`ModelResponse` branch, so every later `ModelRequest` append is a type error. The list is
genuinely heterogeneous — it holds both arms of the `ModelMessage` union.

**Fix:** annotate the accumulator.

```python
messages: list[ModelMessage] = []
```

Add `ModelMessage` to the existing import at `agent.py:22`:

```python
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    TextContent,
    ToolCallPart,
    UserPromptPart,
)
```

`ModelMessage` is exported from `pydantic_ai.messages` (verified: it is an annotated
`ModelRequest | ModelResponse` discriminated union). Keep the line under 100 characters —
wrap the import in parentheses if needed, matching the file's existing style.

**Verify:** both `agent.py` errors disappear; `tests/test_context_map.py` and
`tests/test_tui.py` still pass (they exercise this hook's reinjection path).

## Task 2 — Resolve the SQLAlchemy `Uuid` overload (`src/corvid_harness/storage/models.py:34`)

**Error:** `No matching overload found for Uuid.__init__ called with (as_uuid=Literal[True])`,
despite the reported closest match being `(as_uuid: Literal[True] = ...)`. This is a
generic-resolution failure on `Uuid[_UUID_RETURN]`, not a real bug.

**Fix, in order of preference — stop at the first that works:**

1. Drop the redundant argument: `mapped_column(Uuid(), unique=True)`. In SQLAlchemy 2.0
   `as_uuid=True` is already the default, so this is behavior-identical.
2. If that still errors, parameterize explicitly: `Uuid[UUID](as_uuid=True)`.
3. If neither type-checks, restore `Uuid(as_uuid=True)` and add `# pyrefly: ignore` with a
   one-line comment naming the cause (generic overload resolution, not a real defect).

**Do not** change the column type, drop `unique=True`, or touch
`src/corvid_harness/storage/migrations/`. The mapped column must still be a UUID column
returning `uuid.UUID` values. Confirm by reading the migration at
`storage/migrations/versions/0001_feature_2a.py` and checking it still matches the model.

**Verify:** `tests/test_storage.py` passes. `tests/test_postgres_storage.py` skips without a
live database — that is expected, do not try to start one.

## Task 3 — Narrow event types in tests (6 errors)

**Errors:**

| File | Line | Attribute |
|---|---|---|
| `tests/test_postgres_storage.py` | 98 | `stored.event.payload` |
| `tests/test_storage.py` | 111 | `envelope.event.observations` |
| `tests/test_workspace_events.py` | 95, 96, 98, 100 | `published.event.observations` |

**Cause:** `EventEnvelope.event` is typed `BaseEvent`. These assertions read attributes that
only exist on a concrete subclass, so the checker is correct that the access is unsound.

**Fix:** insert an `isinstance` assertion before the first subclass-attribute access in each
test, which narrows the type for every following line in that scope.

- `tests/test_postgres_storage.py`, before line 98:
  `assert isinstance(stored.event, MemoryWritten)`
- `tests/test_storage.py`, before line 111:
  `assert isinstance(envelope.event, ContextMapDistilled)`
- `tests/test_workspace_events.py`, before line 95:
  `assert isinstance(published.event, ContextMapDistilled)` — this one narrowing covers all
  four errors (95, 96, 98, 100), including the accesses inside the `pytest.raises` blocks.

Both event classes are already imported in their respective test files — confirm before
adding an import, and only add one if it is genuinely missing.

This is a strengthening, not a workaround: the store's contract includes round-tripping the
concrete event type through the registry, and these assertions now pin that.

## Task 4 — Suppress the deliberate-invalid-value tests (3 errors)

These tests pass values that violate a Pydantic constraint on purpose, inside
`pytest.raises(ValidationError)`. The checker flagging them is correct and unhelpful — the
invalidity is the point of the test. Suppress with the repo's existing idiom, which is
`# pyrefly: ignore` (see `tests/test_events.py:202` for the established form).

| File | Line | What is deliberately invalid |
|---|---|---|
| `tests/test_context_map.py` | 737 | `context_map_token_budget=0` violates `gt=0` |
| `tests/test_workspace_events.py` | 61 | `processed_through_offset=-1` violates `ge=0` |
| `tests/test_context_map.py` | 42 | `kind=kind` — helper param is `str`, field is a 9-value `Literal` |

For the first two, put the comment on the offending argument line and add a short reason,
e.g. `# pyrefly: ignore  # invalid on purpose: asserts the gt=0 constraint fires`.

The third is different — `_observation(kind: str = "architecture")` at
`tests/test_context_map.py:35-45` is a weakly typed helper, not a deliberate violation.
Suppress it the same way for now. **Do not** introduce a named type alias for the `kind`
vocabulary: it is declared once in `events/base.py:149-159` and only string-compared in
`context_map.py:104`, so a shared alias has one real consumer and does not earn its place
yet. Note it as a future option, nothing more.

## Verification (run all three, report actual output)

```bash
pyrefly check          # must report 0 errors
uv run ruff check .    # must report "All checks passed!"
uv run pytest -q       # must report 148 passed, 4 skipped
```

If any pyrefly error survives, report which one and why rather than reaching for a broader
suppression. If a test fails, the change is wrong — revert that specific edit and report it;
do not adjust the test's assertions to make it pass.

## Out of scope

Do not reformat, reorder imports, rename anything, touch `CLAUDE.md` / `AGENTS.md`, modify
`pyproject.toml`, or fix anything not listed above. The diff should touch exactly six files:
`src/corvid_harness/agent.py`, `src/corvid_harness/storage/models.py`,
`tests/test_postgres_storage.py`, `tests/test_storage.py`, `tests/test_workspace_events.py`,
`tests/test_context_map.py`.
