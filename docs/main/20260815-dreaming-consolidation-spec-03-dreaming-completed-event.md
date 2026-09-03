# Dreaming Consolidation — Spec 03: DreamingCompleted Event

**Status:** ready for implementation

**Date:** 2026-08-15 (updated)

**Parent doc:** `docs/main/20260815-dreaming-consolidation-design.md`

**Implements:** §6.2 — `DreamingCompleted` event in `events/base.py`

---

## Context

The dreaming design (§10, Open Decision #1) resolves to produce an event so that consolidation is observable in the log, visible to replay, and available to future consumers from day one. This mirrors the existing `ContextMapDistilled` event which the context-map distiller publishes after each refresh.

The `DreamingCompleted` event carries only a compact summary (counts) — not the full action list. Per-action detail stays in `_log.info()`. This keeps the event small and prevents the event log from becoming a bulk data store.

---

## Scope

**In scope:**
- `DreamingCompleted` event class in `src/corvid_harness/events/base.py`
- Registration via `@register_event`
- Export from `src/corvid_harness/events/__init__.py`

**Out of scope:**
- Publishing the event — that belongs in the DreamingConsolidator orchestrator (separate spec)
- Consuming the event — no projection consumes it yet; it exists for observability and future consumers
- Any other new event types — dreaming reuses `MemoryRecorded` and `MemorySuperseded` for mutations (§3, principle #2)

---

## Design

### Changes to `src/corvid_harness/events/base.py`

Add the `DreamingCompleted` class after `ContextMapDistilled` (around line 242, before the retrieval pipeline events section). Follow the exact pattern of `ContextMapDistilled`:

```python
@register_event
class DreamingCompleted(BaseEvent):
    """Published after each dreaming consolidation pass.

    Carries a compact summary (counts only) so that consolidation is observable
    in the log, visible to replay, and available to future consumers. Full
    per-action detail stays in ``_log.info()``, not in the event.

    Mirrors ``ContextMapDistilled`` in purpose: an observability event that
    makes a background process visible in the source-of-truth log.
    """

    type: Literal["dreaming_completed"] = "dreaming_completed"
    records_scanned: int = 0
    clusters_processed: int = 0
    actions_taken: int = 0
```

Placement in file:

```python
# (existing ContextMapDistilled ends at line 241)


@register_event
class DreamingCompleted(BaseEvent):
    type: Literal["dreaming_completed"] = "dreaming_completed"
    records_scanned: int = 0
    clusters_processed: int = 0
    actions_taken: int = 0


# --- Retrieval pipeline events (arXiv → Vespa) --------------------------------
# existing comment and events follow...
```

### Changes to `src/corvid_harness/events/__init__.py`

Two additions:

1. **Import** — add `DreamingCompleted` to the import block from `.base` (alphabetical order, after `ContextObservation`):
   ```python
   from .base import (
       ...
       ContextObservation,
       CorpusSnapshotCreated,
       DreamingCompleted,     # <-- NEW
       DocumentsFetched,
       ...
   )
   ```

2. **`__all__`** — add `"DreamingCompleted"` in alphabetical order (after `ContextObservation`, before `CorpusSnapshotCreated`):
   ```python
   __all__ = [
       ...
       "ContextObservation",
       "CorpusSnapshotCreated",
       "DreamingCompleted",   # <-- NEW
       "DocumentsFetched",
       ...
   ]
   ```

### Consistency with existing pattern

| Aspect | `ContextMapDistilled` | `DreamingCompleted` |
|---|---|---|
| Registry | `@register_event` | `@register_event` |
| Base class | `BaseEvent` | `BaseEvent` |
| Type discriminator | `"context_map_distilled"` | `"dreaming_completed"` |
| Count fields | `observations`, `processed_through_offset` | `records_scanned`, `clusters_processed`, `actions_taken` |
| Validators | Unique observation keys | None needed (atomic ints) |
| Consumer | `ContextMap.apply()` projection | None yet — future |
| Publish location | `ContextMap.refresh()` | `_agent_hooks().refresh()` (future) |

---

## Changes to existing files

| File | Change |
|---|---|
| `src/corvid_harness/events/base.py` | Add `DreamingCompleted` class (after `ContextMapDistilled`, ~10 lines) |
| `src/corvid_harness/events/__init__.py` | Add import and `__all__` entry (2 lines) |

---

## Dependencies

| Dependency | Type | Rationale |
|---|---|---|
| `BaseEvent` | same file | Base class for all events |
| `@register_event` | same file | Registry decorator for serialization |
| `Literal` | stdlib (typing) | Type discriminator |
| `SessionStarted`/etc. pattern | same file | Structural template |

Zero new imports. The event depends only on things already imported in `events/base.py`.

---

## Testing

### Unit tests (in `tests/test_consolidation_events.py` or add to `tests/test_events.py`)

1. **Default construction** — `DreamingCompleted(session_id="test")` constructs with `records_scanned=0`, `clusters_processed=0`, `actions_taken=0`, `type="dreaming_completed"`
2. **Explicit counts** — `DreamingCompleted(session_id="test", records_scanned=100, clusters_processed=3, actions_taken=5)` preserves all values
3. **Type discriminator** — `DreamingCompleted(session_id="test").type == "dreaming_completed"`
4. **Event id is auto-generated** — two instances have different `event_id`
5. **Immutable** — attribute reassignment raises `ValidationError`
6. **Registry lookup** — `EVENT_REGISTRY["dreaming_completed"] is DreamingCompleted`
7. **Round-trip serialization** — `DreamingCompleted.model_validate(DreamingCompleted(session_id="test").model_dump())` produces an equivalent instance
8. **Export from package** — `from corvid_harness.events import DreamingCompleted` resolves

### Existing test impact

None. Adding a new event type does not change the behavior of existing events or their consumers.

---

## Acceptance criteria

1. `DreamingCompleted` class exists in `src/corvid_harness/events/base.py`
2. It is registered via `@register_event` with type `"dreaming_completed"`
3. It is exported from `src/corvid_harness/events/__init__.py`
4. It is importable as `from corvid_harness.events import DreamingCompleted`
5. All tests pass with `pytest` (no live provider, no fixtures)
6. `ruff check` passes on both modified files
7. No existing test regresses