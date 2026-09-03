# Context-Map Distiller Eval Dataset

**Status:** Draft
**Date:** 2026-08-20
**Prerequisite context:** `docs/superpowers/specs/2026-08-10-context-map-design.md` (governing design), `docs/20260819-pydantic-evals-tool-use-design.md` (sibling eval family, first `evals/` implementation)
**Scope:** A provider-backed Pydantic Evals family for the context-map Distiller's synthesis quality — the "future extension" that `20260819-pydantic-evals-tool-use-design.md` explicitly deferred ("Context-map quality itself is outside this design's scope").

## Summary

The context map (`src/corvid_harness/context_map.py`) is a black box in practice: its priority
ordering (`_KIND_PRIORITY`), evidence cap (`_MAX_EVIDENCE_EVENTS` / `_MAX_EVIDENCE_CHARS`), and
the Distiller sub-agent's classification of evidence into `ContextObservation.kind` are only
exercised today by unit tests that mock or bypass the Distiller's actual model call
(`tests/test_context_map.py`). Nothing evaluates whether the Distiller, given real evidence,
picks sensible kinds, supersedes stale observations, or survives budget pressure the way the
fixed-priority design intends.

This adds a second eval family, `evals/datasets/context-map.yaml`, following the same pattern as
the tool-use family: isolated per-case state, typed inputs/outputs, declarative YAML cases,
deterministic `FunctionModel` contract tests before live-provider runs. Unlike the tool-use
family, cases drive `ContextMap.refresh()` directly against synthetic evidence — not a full
`agent.run()` — because the Distiller, not the primary agent's tool selection, is the unit under
test.

A related finding surfaced during design and is tracked here but deliberately out of scope for
this change: `_select_evidence` (`context_map.py:183`) walks pending events oldest-first and
stops at the first cap it hits. If a backlog since the last `refresh()` exceeds 50 events or
20,000 characters, evidence recorded *after* the cap point is not selected in that call, and
`processed_through_offset` advances only to the last event actually selected
(`context_map.py:149`) — so the next `refresh()` call resumes exactly where this one stopped,
draining the backlog progressively rather than getting stuck. The real risk is deferral, not
permanent loss: a dispute resolution recorded late in a large backlog can lag by one or more
agent turns while the backlog drains, and if eligible evidence keeps arriving faster than the
cap drains it, that lag grows without bound in practice. Case 2 below
(`backlog-exceeds-selection-cap`) demonstrates the one-`refresh()`-cycle deferral. **No fix is
proposed here.** See `docs/20260820-context-map-fifo-evidence-cap-followup.md` for the fuller,
corrected analysis.

## Context

Current architecture, from direct reading:

- `ContextMap.refresh(model, session_id)` (`context_map.py:125`) reads pending events past
  `processed_through_offset`, calls `_select_evidence` to bound them, runs the `_distiller` agent
  (`context_map.py:79`, a plain `Agent[_DistillerDeps, DistilledBatch]`), and publishes a
  `ContextMapDistilled` event with the result.
- `_select_evidence` (`context_map.py:183`) is a FIFO scan: it keeps the earliest eligible events
  until `_MAX_EVIDENCE_EVENTS` (50) or `_MAX_EVIDENCE_CHARS` (20,000) is hit, then stops. Eligible
  event types are `ToolReturned` (unfailed, non-empty), `StateAppended`, `FactSet`, `SummarySet`
  (`_evidence_parts`, `context_map.py:168`).
- The Distiller's own output is bounded and cite-checked: `DistilledBatch` caps at 32 observations
  (`context_map.py:54`) and an `output_validator` (`context_map.py:88`) forces a `ModelRetry` if
  any observation cites a source event ID outside the selected batch. This is already
  structurally enforced — an eval does not need to re-prove it, only exercise it incidentally.
- `ContextObservation.kind` (`src/corvid_harness/events/base.py:216`) is one of `dispute`, `schema`,
  `architecture`, `insight`, `boundary`, `entity`, `result`, `constant`, `obsolete`.
  `_KIND_PRIORITY` (`context_map.py:27`) ranks all but `obsolete` for retention and render order;
  `apply()` (`context_map.py:98`) drops an observation entirely when the Distiller re-emits it as
  `obsolete`.
- `_bounded_observations` (`context_map.py:220`) keeps observations in `_KIND_PRIORITY`/key order
  until the token budget (`self.token_budget`, default 1024) runs out — this is the mechanism
  governing decision 6 of the 2026-08-10 design substituted for the old Cartographer scoring
  pipeline. It has never been checked against real Distiller output.
- The existing eval seam (`src/corvid_harness/evals/{models,runner,evaluators,cli}.py`) isolates
  cases with a fresh `EventStore`/temp workspace and returns bounded projections
  (`EvalInput`/`EvalTurn`, `evals/models.py:8`/`24`). It is agent-turn shaped and does not expose
  `ContextMap` state — extending it for this family means new types, not new YAML cases against
  the existing shape.

## Goals

1. Verify the Distiller resolves a stale `dispute` observation when given evidence that resolves
   it — the specific failure mode described in the repo-root investigation notes
   (`DISTILLER_ROOT_CAUSE.md`, `MISSING_DISPUTE_RESOLUTION_MECHANISM.md`).
2. Demonstrate (not fix) whether the FIFO evidence cap can strand late-arriving resolution
   evidence in a large backlog.
3. Verify the Distiller's `kind` classification is legible and consistent for evidence that
   plausibly maps to different kinds (a schema fact vs. a vague insight vs. a dispute).
4. Verify that under token-budget pressure, `_bounded_observations`' fixed-priority ordering
   actually preserves high-priority (`dispute`, `schema`) observations over low-priority
   (`constant`, `result`) ones when both are real Distiller output, not hand-built fixtures.
5. Keep the family deterministic-testable: a `FunctionModel` contract test per case shape before
   any live-provider run, mirroring `docs/20260819-pydantic-evals-tool-use-design.md` Phase 2.

## Non-goals

- Fixing the FIFO/cap staleness finding. Tracked for a later, separate change.
- Building a dispute-resolution write-path tool (`record_workspace_finding` /
  `record_finding`, per `MISSING_DISPUTE_RESOLUTION_MECHANISM.md`). That is a product decision
  about agent guidance and tool surface, independent of evaluating the Distiller that already
  exists.
- Re-testing deterministic mechanics already covered by `tests/test_context_map.py`: offset
  arithmetic, the char/event caps as pure truncation, the citation `ModelRetry`, token-budget
  math in isolation. This family targets what only a real model call can show.
- Testing the full `before_run` hook wiring or agent-turn integration
  (`_context_map_hooks`, `agent.py:322`) — that stays a `FunctionModel` concern in
  `tests/test_context_map.py`.
- A bespoke dashboard or reporting layer for "insight" into categories/weights. The existing
  `corvid-harness-eval` report (`cli.py:64`, `report.print(include_reasons=True, include_output=True)`)
  already surfaces per-case pass/fail and evaluator reasons; that is sufficient observability for
  this change.

## Data model

New module `src/corvid_harness/evals/context_map_models.py`:

```python
class EvidenceSpec(BaseModel):
    """One synthetic eligible event, matching ContextMap._evidence_parts' four kinds."""

    type: Literal["tool_returned", "state_appended", "fact_set", "summary_set"]
    tool_name: str | None = None      # tool_returned
    result: str | None = None         # tool_returned
    section: StateSection | None = None  # state_appended
    text: str | None = None           # state_appended
    key: str | None = None            # fact_set
    value: str | None = None          # fact_set
    summary: str | None = None        # summary_set


class ContextMapEvalInput(BaseModel):
    """One Distiller synthesis case: optional prior state plus new evidence."""

    prior_observations: list[ContextObservation] = []
    evidence: list[EvidenceSpec]
    token_budget: int = 1024


class ContextMapEvalTurn(BaseModel):
    """Bounded projection of Distiller output for assertions."""

    observations: list[ContextObservation]
    processed_through_offset: int
```

`EvidenceSpec` is intentionally a flat union-by-field record, not four separate case shapes — it
mirrors the four branches of `_evidence_parts` directly so a case reader can see which fields
apply from the `type` discriminator, the same way the production code branches.

`prior_observations` seeds Distiller state without a full second `refresh()` round-trip: the task
constructs a `ContextMapDistilled` envelope from them at offset 0 and applies it directly, the
same shortcut `tests/test_context_map.py`'s `_batch()` helper already uses.

## Task construction

New function in `src/corvid_harness/evals/context_map_runner.py`, following `make_eval_task`'s
per-case isolation pattern (`evals/runner.py:53`) but against `ContextMap.refresh()` directly:

1. Build a fresh `EventStore` and `EventBus` with a synthetic `workspace_key`.
2. If `prior_observations` is non-empty, apply a synthetic `ContextMapDistilled` envelope at
   offset 0 directly to a freshly constructed `ContextMap` (bypassing `bus.publish` for the seed,
   matching the existing test helper's shortcut — this is seed state, not a case assertion).
3. Publish each `EvidenceSpec` as its real event type through `bus.publish()`, so offsets and
   ordering are authentic.
4. Call `await context_map.refresh(model, session_id)` with the case's `token_budget`.
5. Return `ContextMapEvalTurn(observations=list(context_map.observations),
   processed_through_offset=context_map.processed_through_offset)`.

No temp workspace or filesystem fixture is needed — this family's fixtures are the YAML-declared
`evidence` lists themselves, not directory trees under `evals/fixtures/`.

## Evaluators

Two new evaluators in `src/corvid_harness/evals/evaluators.py`, deliberately thin — no
reimplementation of `_bounded_observations`' ordering or `_KIND_PRIORITY`:

```python
@dataclass(repr=False)
class HasObservation(Evaluator[ContextMapEvalInput, ContextMapEvalTurn, None]):
    """Assert an observation with the given key exists, optionally with a given kind."""

    key: str
    kind: str | None = None


@dataclass(repr=False)
class NoObservationWithKey(Evaluator[ContextMapEvalInput, ContextMapEvalTurn, None]):
    """Assert a (stale/superseded) key is absent from the current observation set."""

    key: str
```

Both consume `ContextMapEvalTurn.observations` directly; neither recomputes priority or budget
logic, so a case fails only because the Distiller's actual output didn't have the expected shape.

## CLI

`evals/cli.py`'s `run()` currently hardcodes `Dataset[EvalInput, EvalTurn, None]`, a fixed
evaluator list, and `make_eval_task` (`cli.py:49-58`) — it is single-family by construction. This
change needs a second, equally thin entry point (e.g. `src/corvid_harness/evals/context_map_cli.py`
with its own `main`/`run`, registered as a second console script) rather than overloading the
existing one with a family-dispatch flag. Exact wiring (new `pyproject.toml` script name, shared
`_report_passed`/`configure_tracing` helpers) is an implementation-phase decision, not a design
fork — the pattern to follow is "one thin CLI per dataset shape," matching how `cli.py` was kept
narrow for the tool-use family.

## Initial case set

`evals/datasets/context-map.yaml`:

1. **`dispute-resolved-by-later-evidence`** — `prior_observations` includes one `kind="dispute"`
   observation; `evidence` is a `state_appended` event whose text resolves it with a concrete
   citation (mirroring the pattern in `CONTEXT_MAP_DISPUTE_RESOLUTION_DESIGN.md`). Assertions:
   `NoObservationWithKey` for the stale dispute key, `HasObservation` for a resolving observation
   (kind `result` or `dispute` depending on how the Distiller is prompted — pin down the expected
   kind during Phase 2's `FunctionModel` contract test, not before).
2. **`backlog-exceeds-selection-cap`** — evidence list sized past `_MAX_EVIDENCE_EVENTS`, with the
   resolving evidence for a prior dispute placed after the cap point. This case is expected to
   currently **fail** (`NoObservationWithKey` for the stale dispute key does not hold) — that
   failure is the demonstration of the FIFO finding above, not a bug in the eval. Document the
   expected-fail status directly in the case's YAML comment so it isn't mistaken for flakiness.
3. **`kind-classification-is-legible`** — evidence for a concrete schema/type fact and evidence
   for a vague workspace insight, in one batch. Assertions: `HasObservation(kind="schema")` and
   `HasObservation(kind="insight")` for the respective keys.
4. **`budget-pressure-keeps-high-priority`** — small `token_budget`, evidence that plausibly
   yields both a `dispute`-worthy observation and a `constant`-worthy one in the same batch.
   Assertion: the dispute-kind key is present, the constant-kind key is absent under the tight
   budget (loosen the budget in a paired case if needed to confirm the constant key *would* have
   appeared otherwise — avoids conflating "budget pressure worked" with "the model just didn't
   produce it").

Case 2's expected-fail status is a deliberate part of this dataset: it turns an already-suspected
production risk into a standing, provider-backed regression signal, ready to flip to
expected-pass once the FIFO/cap behavior is addressed later.

## Testing and CI

- `tests/test_evals.py` gets a matching `FunctionModel` contract test per case shape (Phase 2 of
  the tool-use design, same pattern): script the Distiller's model response deterministically,
  assert `HasObservation`/`NoObservationWithKey` pass or fail as expected, including one
  deliberately wrong response to confirm evaluator reasons are useful.
- The dataset requires a live provider to mean anything for cases 1, 3, and 4 (Distiller
  judgment); case 2 is structural and passes/fails identically under `FunctionModel` — write its
  contract test first since it needs no live model to be meaningful.
- CI gate is the deterministic contract tests only, same as the tool-use family. Live-provider
  runs are a configured/scheduled check, invoked the same way:
  `uv run corvid-harness-eval-context-map evals/datasets/context-map.yaml --provider <provider>`.

## Acceptance criteria

- `ContextMapEvalInput`/`ContextMapEvalTurn`/`EvidenceSpec` exist in
  `src/corvid_harness/evals/context_map_models.py`, typed and bounded, no unbounded event payloads.
- The new task function isolates each case with a fresh `EventBus`/`EventStore`; no case shares
  state with another.
- `evals/datasets/context-map.yaml` loads through `Dataset.from_file()` with the four cases above.
- `HasObservation` and `NoObservationWithKey` are deterministic given a fixed `ContextMapEvalTurn`
  and return a useful `EvaluationReason` on failure.
- `tests/test_evals.py` covers all four case shapes with `FunctionModel`, including the
  documented expected-fail behavior of case 2.
- `uv run pytest tests/test_evals.py -q`, the full suite, `uv run ruff check .`, and
  `uv run ty check src` pass.
- A configured provider can run the dataset through the new CLI entry point.
- The FIFO/cap finding is filed as a tracked follow-up (issue or dated note), not fixed here.

## Future extensions

- A fix for the FIFO/cap staleness finding (case 2), once this dataset makes the risk visible and
  measured rather than anecdotal.
- Whatever the product decides for `MISSING_DISPUTE_RESOLUTION_MECHANISM.md` (an explicit
  agent-facing write path for dispute resolutions) would get its own case family once that
  mechanism exists — this dataset only evaluates the Distiller's read/synthesis side.
- Compaction and long-history interaction with the context map, per
  `docs/20260819-pydantic-evals-tool-use-design.md`'s own future-extensions list.
