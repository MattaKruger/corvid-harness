# Context-map FIFO evidence-cap staleness — tracked follow-up

**Status:** Open, not scheduled
**Date filed:** 2026-08-20
**Demonstrated by:** `evals/datasets/context-map.yaml` case `backlog-exceeds-selection-cap`
(expected-fail by design; see `tests/test_evals.py::test_backlog_exceeds_cap_case_leaves_stale_dispute_key_present`)

## Finding

`ContextMap._select_evidence` (`src/deverino_v2/context_map.py:183`) walks pending events
oldest-first and stops at the first cap it hits (`_MAX_EVIDENCE_EVENTS = 50` or
`_MAX_EVIDENCE_CHARS = 20_000`, `context_map.py:37-38`). `refresh()` then advances
`processed_through_offset` only to the last event actually *selected*
(`context_map.py:149`), not to the end of the pending backlog.

If a backlog since the last `refresh()` exceeds either cap, evidence recorded after the cap
point is not selected in that call. This does not mean it is permanently invisible: the next
`refresh()` call reads pending events from `processed_through_offset + 1` onward, which is
exactly where the previous call stopped, not from the same stuck point. The backlog drains
progressively across successive `refresh()` calls, each one selecting the next batch of
oldest-still-pending evidence, until the resolving event eventually falls inside some call's
selection window.

The real risk is deferral, not permanent loss. `refresh()` runs once per agent turn, so a
correction recorded late in a large backlog can lag by one or more turns while the backlog
drains ahead of it. If eligible evidence keeps arriving faster than roughly 50 events /
20,000 characters per turn on average, that lag grows without bound in practice — but no
single event is permanently excluded by the mechanism itself, only delayed.

## Note on live-provider runs

This finding stands, narrowed as above. Separately: any live-provider run of
`evals/datasets/context-map.yaml` will always exit with failure (`deverino-eval-context-map`
returns 1), because case `backlog-exceeds-selection-cap` is a by-design, expected failure for
exactly one `refresh()` call's evidence window (see the corrected Finding above and the
case's YAML comment). An operator should check the per-case report table — not rely on the
process exit code alone — to distinguish this known, expected failure from a real regression
in one of the other three cases.

## Scope of this note

This is a tracking note, not a design. No fix is proposed or scheduled here — see
`docs/superpowers/specs/2026-08-20-context-map-eval-dataset.md`'s Non-goals and Future
extensions sections for the reasoning. Revisit when this becomes a priority; the eval case
above will flip from expected-fail to expected-pass once a fix lands, and that test's comment
should be updated at that time.

## Possible directions (not evaluated, not committed to)

- Advance `processed_through_offset` to the end of the read window regardless of what was
  selected, treating unselected evidence as permanently skipped rather than retried forever
  (trades "eventually resolves" for "never silently stuck," but does lose the skipped
  evidence rather than deferring it).
- Select evidence by priority/recency rather than strict FIFO, so a small, recent, decisive
  correction can outrank a long tail of older, lower-value tool output.
- Raise the caps, or split one oversized backlog across multiple `refresh()` calls in
  sequence rather than one bounded call.
