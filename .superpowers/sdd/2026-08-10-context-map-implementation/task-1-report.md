# Task 1 Report: Add workspace-scoped events

## Status

Complete. The single append-only event spine now carries workspace identity and
the registered context-map event contracts.

## Changes

- Added `workspace_key: str = ""` to immutable `BaseEvent`.
- Added frozen `ContextObservation` with the approved kinds, stable-key pattern,
  summary/source bounds, and `ContextMapDistilled` with unique keys, a 32-item
  cap, and a nonnegative processed offset.
- Made `EventBus` require a workspace key, stamp copied unscoped events on
  publish, reject foreign events, and dispatch only exact workspace matches on
  replay. Historical unscoped events are ignored.
- Wired `make_deps()` to use `str(workspace.resolve())` and updated all runtime
  and test constructor/seed call sites.
- Added SQLite nested-UUID round-trip coverage for distilled observations.

## TDD evidence

### RED

Before production edits, the focused contract tests failed during collection:

```text
ImportError: cannot import name 'ContextMapDistilled' from 'deverino_v2.events'
```

Command:

```bash
uv run pytest -q tests/test_workspace_events.py
```

### GREEN

Focused event/storage/blackboard/control/smoke tests:

```text
58 passed in 0.79s
```

Full suite:

```text
117 passed, 4 skipped in 2.01s
```

Additional checks:

```text
uv run ruff check .  # All checks passed!
git diff --check       # passed
```

The sandboxed uv cache was unavailable during one parallel verification call;
the same Ruff check passed sequentially with a writable task-local cache.

## Commit

- SHA: reported in the task handoff (the report is committed with this task).
- Subject: `Add workspace-scoped events`

## Concerns

No schema migration or parallel event stream was added. Direct callers that
construct `EventBus` must now provide a nonempty workspace key; all repository
call sites are updated.
