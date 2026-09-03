# Dreaming Consolidation — Spec 02: Entity Extraction

**Status:** superseded 2026-08-22 — `extract_entities()` and `_entity_overlap()` live in
the single `consolidation.py` module, not a `consolidation/extraction.py`, and the regex's
inner character class is `[a-zA-Z]` so an internal capital does not split a mention. See
the parent doc §6.6.

**Date:** 2026-08-15 (updated)

**Parent doc:** `docs/main/20260815-dreaming-consolidation-design.md`

**Implements:** §5.2 — `extract_entities()`, §5.3 — `_entity_overlap()`

---

## Context

The dreaming design clusters memory records by shared entity mentions. To build these clusters, it needs a lightweight entity extraction function that identifies candidate entity mentions in memory content, and a pairwise overlap check for clustering.

The design explicitly rejects a full NER pipeline for Phase 1. The regex approach accepts false positives (non-entity capitalized phrases) — the detection LLM validates each cluster before acting, so false positives only waste LLM budget bounded by `max_cluster_size`. False negatives (missed entities) mean a conflict may survive to the next consolidation pass.

This module is a pure utility: regex in, set out. No Pydantic, no event bus, no AgentMemory.

---

## Scope

**In scope:**
- `extract_entities(text: str) -> frozenset[str]` — regex extraction of capitalized multi-word sequences
- `_entity_overlap(entities_a: frozenset[str], entities_b: frozenset[str]) -> bool` — binary overlap check

**Out of scope:**
- The cluster builder (`_build_clusters()`) — that iterates over AgentMemory records and calls these functions
- NER models, embedding-based entity resolution, coreference resolution
- Case normalization, stemming, or fuzzy matching
- Mixed-case names (e.g. "macOS", "iPhone") — accepted limitation for Phase 1

---

## Design

### File location

New file: `src/corvid_harness/consolidation/extraction.py`

A standalone utility module. Zero imports from the Corvid Harness codebase.

### Functions

```python
"""Lightweight entity extraction for dreaming consolidation clusters.

Phase 1 uses regex for capitalized noun phrases. No NER model, no embedding,
no external dependencies beyond stdlib ``re``.

False positives are acceptable — the detection LLM validates clusters before
acting. False negatives (missed entities) mean a conflict might survive to the
next consolidation pass.
"""

from __future__ import annotations

import re


# Matches capitalized multi-word sequences (candidate entity mentions).
# Accepts:  "Nobuhiro Watsuki", "The Fairly OddParents", "Alice"
# Misses:   "iPhone", "macOS", "van Gogh", "alice" (lowercase)
_ENTITY_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")


def extract_entities(text: str) -> frozenset[str]:
    """Extract candidate entity mentions from memory content.

    Returns a frozenset of capitalized multi-word sequences found in the text.
    An empty string or text with no capitalized phrases returns an empty set.
    """
    return frozenset(_ENTITY_PATTERN.findall(text))


def _entity_overlap(entities_a: frozenset[str], entities_b: frozenset[str]) -> bool:
    """Binary overlap check: do two entity sets share any mention?

    Returns ``True`` when at least one entity appears in both sets.
    Both empty sets return ``False`` — empty is not an entity.
    """
    return bool(entities_a & entities_b)
```

### Design decisions

**Why `frozenset[str]` and not `list[str]`?**
- Entity sets are compared by intersection, not by order or count
- `frozenset` is hashable and can be used as a dict key (the cluster builder caches extraction results per record id)
- `frozenset` is immutable, which is consistent with the design principle of pure, stateless utility functions

**Why binary overlap and not Jaccard?**
- Jaccard similarity (|A ∩ B| / |A ∪ B|) would require a threshold parameter. Binary overlap is simpler and matches the design doc's explicit choice: "do two entity sets share any mention". The cluster size is bounded by `max_cluster_size`, so precision tuning via a threshold buys nothing in Phase 1.

**Why `_ENTITY_PATTERN` as a module-level constant?**
- Compiling the regex once at import time avoids recompilation on every call to `extract_entities()`. The regex is invariant.

---

## Changes to existing files

**None.** This is a new leaf module. No existing file imports these functions yet — the cluster builder in `DreamingConsolidator._build_clusters()` will be the first consumer.

---

## Dependencies

| Dependency | Type | Rationale |
|---|---|---|
| `re` | stdlib | Regex compilation and matching |

Zero dependencies on the Corvid Harness codebase.

---

## Testing

### Unit tests (in `tests/test_consolidation_extraction.py`)

1. **Basic extraction** — `extract_entities("Nobuhiro Watsuki is famous for The Fairly OddParents")` returns `{"Nobuhiro Watsuki", "The Fairly OddParents"}`
2. **Single capitalized word** — `extract_entities("Alice uses pip")` returns `{"Alice"}`
3. **No capitalized words** — `extract_entities("everything is lowercase here")` returns `frozenset()`
4. **Empty string** — `extract_entities("")` returns `frozenset()`
5. **Mixed case where middle word is lowercase** — `extract_entities("The lord of the Rings")` returns `{"The", "Rings"}` — individual capitalized words are captured, multi-word stops at non-capitalized token
6. **Repeated entities** — `extract_entities("Alice and Bob and Alice")` returns `{"Alice", "Bob"}` — deduplicated by frozenset
7. **Entity overlap — shared entity** — `_entity_overlap({"Alice"}, {"Alice", "Bob"})` returns `True`
8. **Entity overlap — no shared entity** — `_entity_overlap({"Alice"}, {"Bob"})` returns `False`
9. **Entity overlap — both empty** — `_entity_overlap(frozenset(), frozenset())` returns `False`
10. **Entity overlap — same set** — `_entity_overlap({"Alice", "Bob"}, {"Alice", "Bob"})` returns `True`
11. **Function is pure** — calling `extract_entities()` with the same string always returns the same frozenset (test by value equality, not identity)

### Edge cases worth noting

- `extract_entities("iPhone 15 Pro")` returns `{"iPhone", "Pro"}` — `"15"` is not capitalized, `"iPhone"` matches as two separate capitalized words due to the internal capital. This is an accepted false positive.
- `extract_entities("")` returns `frozenset()` — no error.

---

## Acceptance criteria

1. `src/corvid_harness/consolidation/extraction.py` exists and exports `extract_entities` and `_entity_overlap`
2. Both functions are pure — same input always produces the same output, no side effects
3. All tests pass with `pytest` (no live provider, no fixtures)
4. `ruff check` passes on the new file
5. Importing from `extraction` does not transitively import AgentMemory, EventBus, or any other Corvid Harness module