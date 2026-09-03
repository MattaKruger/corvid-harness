# Dreaming Consolidation — Spec 01: Output Schemas (Dataclasses)

**Status:** superseded 2026-08-22 — the types live in the single `consolidation.py`
module, not a `consolidation/models.py`, and the two LLM output types are Pydantic models
rather than dataclasses (they are validated structured output). `ConsolidationReport` is a
frozen slotted dataclass as specified. See the parent doc §6.1 and §6.6.

**Date:** 2026-08-15 (updated)

**Parent doc:** `docs/main/20260815-dreaming-consolidation-design.md`

**Implements:** §6.1 — `DetectedIssue`, `ConsolidationAction`, `ConsolidationReport`

---

## Context

The dreaming consolidation design describes three data types that flow between the orchestration steps. The LLM detection pass produces `DetectedIssue` instances, the planning pass consumes issues and produces `ConsolidationAction` instances, and the orchestrator returns a `ConsolidationReport` for observability.

These are pure data types — no Pydantic validation, no event bus dependency, no AgentMemory import. They are the foundation that all other consolidation components depend on.

---

## Scope

**In scope:**
- `DetectedIssue` — one detected issue per LLM detection pass result
- `ConsolidationAction` — one planned mutation action
- `ConsolidationReport` — aggregate observability value returned by `consolidate()`

**Out of scope:**
- Parsing or validating LLM output into these types
- Serialization to/from JSON
- `_apply_actions()` — that is the consumer of `ConsolidationAction`
- Any module imports, filesystem paths, or orchestration

---

## Design

### File location

New file: `src/corvid_harness/consolidation/models.py`

This is a leaf module: it imports only stdlib and has no dependency on any Corvid Harness package. Every other consolidation module will import from here.

### Types

```python
"""Pure data types for the dreaming consolidation pipeline.

These define the contract between the detection, planning, and application
stages. No Pydantic, no event bus, no AgentMemory — only stdlib dataclasses.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class DetectedIssue:
    """One issue identified by the LLM detection pass for a memory cluster.

    The detection LLM examines a cluster of records sharing entity mentions and
    produces zero or more of these. The planning LLM consumes them to decide
    what actions to take.
    """

    issue_type: Literal["conflict", "duplicate", "complement", "low_value", "ambiguous"]
    affected_memory_ids: tuple[uuid.UUID, ...]
    explanation: str


@dataclass(frozen=True, slots=True)
class ConsolidationAction:
    """One mutation planned by the LLM planning pass.

    ``affected_memory_ids`` is the set of records to archive (for ``archive``),
    or the source records that should be superseded by the consolidated output
    (for ``create`` and ``merge``).

    ``consolidated_content`` is only populated for ``create`` and ``merge``
    operations. For other operations it is ``None``.
    """

    operation: Literal["archive", "create", "merge", "link", "noop"]
    affected_memory_ids: tuple[uuid.UUID, ...]
    rationale: str
    consolidated_content: str | None = None


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    """Observability value returned by ``DreamingConsolidator.consolidate()``.

    Published as a log line (via ``_log.info()``) and as a compact
    ``DreamingCompleted`` event summary.
    """

    records_scanned: int
    clusters_processed: int = 0
    actions_taken: tuple[ConsolidationAction, ...] = ()

    def summary(self) -> str:
        """Short human-readable summary for logging."""
        n_archive = sum(1 for a in self.actions_taken if a.operation == "archive")
        n_create = sum(1 for a in self.actions_taken if a.operation in ("create", "merge"))
        return (
            f"scanned {self.records_scanned} records across "
            f"{self.clusters_processed} clusters, took {len(self.actions_taken)} actions "
            f"({n_archive} archive, {n_create} create/merge)"
        )
```

---

## Changes to existing files

**None.** This is a new leaf module. No existing file imports these types yet — consumers will be added in subsequent specs.

---

## Dependencies

| Dependency | Type | Rationale |
|---|---|---|
| `uuid` | stdlib | Record identifiers |
| `dataclasses` | stdlib | `@dataclass(frozen=True, slots=True)` |
| `typing.Literal` | stdlib | Typed operation/issue discriminators |

Zero dependencies on the Corvid Harness codebase.

---

## Testing

All tests use stdlib only — no fixtures, no mocks, no event bus.

### Unit tests (in `tests/test_consolidation_models.py`)

1. **DetectedIssue constructs** — all five `issue_type` variants are accepted
2. **DetectedIssue immutable** — attribute reassignment raises `FrozenInstanceError`
3. **ConsolidationAction constructs** — all five `operation` variants are accepted
4. **ConsolidationAction with content** — `create` and `merge` carry `consolidated_content`
5. **ConsolidationAction without content** — `archive` and `noop` have `consolidated_content=None`
6. **ConsolidationReport default** — `records_scanned=0, clusters_processed=0, actions_taken=()`
7. **ConsolidationReport.summary()** — string includes counts and operation breakdown
8. **ConsolidationReport immutable** — attribute reassignment raises `FrozenInstanceError`
9. **ConsolidationAction affected_memory_ids** — accepts one or many `uuid.UUID`
10. **Unrelated types unaffected** — importing from `models` does not import any other module

---

## Acceptance criteria

1. `src/corvid_harness/consolidation/models.py` exists and exports `DetectedIssue`, `ConsolidationAction`, `ConsolidationReport`
2. All three types are frozen dataclasses with `slots=True`
3. All tests pass with `pytest` (no live provider, no fixtures)
4. `ruff check` passes on the new file
5. Importing from `models` does not transitively import AgentMemory, EventBus, or any other Corvid Harness module