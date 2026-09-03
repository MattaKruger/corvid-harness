# Context-map FIFO evidence-cap bounded refresh — superseded follow-up

**Status:** Superseded 2026-08-21
**Date filed:** 2026-08-20
**Superseded by:** `docs/superpowers/plans/2026-08-20-context-map-cartographer-implementation.md`

## Historical finding

The original unbounded-drain fix preserved FIFO evidence but allowed a single `refresh()` call to
make arbitrarily many nested model requests. The Cartographer implementation replaces that cost
profile with a fixed four-successful-batch limit.

## Finding

`ContextMap._select_evidence` (`src/corvid_harness/context_map.py:183`) walks pending events
oldest-first and stops at the first cap it hits (`_MAX_EVIDENCE_EVENTS = 50` or
`_MAX_EVIDENCE_CHARS = 20_000`, `context_map.py:37-38`). Previously, `refresh()` advanced
`processed_through_offset` only to the last event actually *selected* and then returned, so
evidence past the cap waited for a future `refresh()` call — deferred, not lost, but the lag
could grow without bound if eligible evidence kept arriving faster than one call's cap could
drain it.

## Current invariant

`ContextMap.refresh()` selects evidence oldest-first, with each batch capped at
`_MAX_EVIDENCE_EVENTS = 50` and `_MAX_EVIDENCE_CHARS = 20_000`. One refresh processes at most four
successfully published batches. It retains all remaining evidence in FIFO order for the next
refresh; no selected or unselected evidence is skipped.

If a later batch fails before its distilled event is durably appended, that batch and all later
evidence remain pending. Earlier successfully published batches remain processed. A durable
`ContextMapDistilled` append counts as success even if a later subscriber raises during dispatch,
because the event log is authoritative and the context-map projection recovers from that event.

## Note on live-provider runs

`backlog-exceeds-selection-cap` now proves bounded deferral rather than same-call full drain. A
backlog larger than four selection batches remains pending after one refresh and resumes from its
first unprocessed event on the next call. Correction and obsolete cases still require the selected
model pipeline to emit the appropriate Cartographer `DELETE` or replacement operations.

## Possible directions considered

- Advance `processed_through_offset` to the end of the read window regardless of what was
  selected, treating unselected evidence as permanently skipped rather than retried forever.
  Rejected: silently drops evidence in a system whose whole point is deriving state from a
  complete log.
- Select evidence by priority/recency rather than strict FIFO. Rejected: needs a scoring
  heuristic that doesn't exist today and risks starving old-but-still-relevant evidence.
- **Current choice:** strict FIFO with four successful batches per refresh. This bounds nested
  maintenance cost while preserving every unprocessed event for a later refresh.
