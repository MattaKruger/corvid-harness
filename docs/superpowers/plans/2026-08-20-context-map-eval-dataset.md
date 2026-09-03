# Context-Map Eval Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a provider-backed Pydantic Evals family that exercises the context-map
Distiller's real synthesis behavior (dispute supersession, `kind` classification, budget-priority
retention) — a second, parallel eval family alongside the existing tool-use one, driving
`ContextMap.refresh()` directly instead of a full agent turn.

**Architecture:** New typed models (`context_map_models.py`), a per-case-isolated task runner
(`context_map_runner.py`) that builds a fresh `EventBus`/`EventStore`, publishes synthetic
evidence through the bus, and calls `ContextMap.refresh()`; two new thin evaluators
(`HasObservation`, `NoObservationWithKey`) that read `ContextObservation`s without
reimplementing priority/budget logic; a second CLI entry point
(`context_map_cli.py` / `corvid-harness-eval-context-map`); a YAML dataset with four cases; and
`FunctionModel` contract tests proving the pipeline deterministically before any live-provider
run.

**Tech Stack:** `pydantic`, `pydantic_ai` (`FunctionModel`), `pydantic_evals` (`Dataset`,
`Evaluator`, `EvaluationReason`), the existing event spine (`EventBus`, `EventStore`).

**Spec:** `docs/superpowers/specs/2026-08-20-context-map-eval-dataset.md`

## Global Constraints

- Events enter state only through `EventBus.publish()` — no direct projection mutation for
  anything that isn't explicitly a seed applied the same way `refresh()` would apply it.
- `FunctionModel` only in tests, never `TestModel` (per `CLAUDE.md` testing policy).
- New Pydantic models for anything validated/serialized (`EvidenceSpec`,
  `ContextMapEvalInput`, `ContextMapEvalTurn`); no new frozen dataclasses needed here since
  nothing in this family is in-process-only wiring.
- No fix to the FIFO/evidence-cap finding in `_select_evidence` (`context_map.py:190`) —
  demonstrate it (case 2), file it as a dated follow-up note, do not touch `context_map.py`.
- `uv run pytest`, `uv run ruff check .`, `uv run ty check src` must all pass at the end.

## Deviations from the spec (found during planning, filled per this session's `/goal`)

The spec (`docs/superpowers/specs/2026-08-20-context-map-eval-dataset.md`) left two mechanics
underspecified in a way that would break on first use. Both are resolved here; each task below
restates the resolution inline so an executor doesn't need to cross-reference this section.

1. **Seed offset collision.** The spec's Task Construction step 2 says to apply a synthetic
   `ContextMapDistilled` envelope for `prior_observations` "at offset 0 directly... bypassing
   `bus.publish`." If real evidence is then published through the *same* bus/store (step 3),
   the store independently assigns offset 0 to the first published event — colliding with the
   bypassed seed's fabricated offset 0. `refresh()` reads from
   `self.processed_through_offset + 1`, so it would silently skip the store's real first event.
   **Resolution:** publish the seed through `bus.publish()` as a genuine event, matching its
   `processed_through_offset` field to what will be its own real, store-assigned offset (0,
   since it is always the first event on a fresh store). This keeps a single write path
   (`CLAUDE.md`'s event-spine invariant) and removes the collision entirely. Real evidence
   published afterward gets offsets 1, 2, 3... which is exactly where `refresh()` will look.
2. **Model-chosen keys can't be asserted exactly.** The spec's `HasObservation(key: str, ...)`
   requires an exact key, but for any *newly produced* observation (cases 1, 3, 4) the key is
   chosen by the live Distiller model, not authored by the eval case. Only observations already
   seeded via `prior_observations` (case 1's stale dispute, case 2's stale dispute) have
   author-known keys. **Resolution:** make `key` and `kind` both optional on `HasObservation`
   and `NoObservationWithKey`, matching on whichever is given (both if both given), and raise
   `ValueError` if neither is given. Case 1/2 use `key=` (author-controlled seed key). Case 3/4
   use `kind=` (the model can name the new observation anything; we only care that some
   observation of the expected `kind` exists/doesn't survive).

## Task 1: Context-map eval data models

**Files:**
- Create: `src/corvid_harness/evals/context_map_models.py`
- Test: `tests/test_evals.py` (new test function, existing file)

**Interfaces:**
- Produces: `EvidenceSpec` (fields: `type: Literal["tool_returned", "state_appended",
  "fact_set", "summary_set"]`, `tool_name: str | None`, `result: str | None`,
  `section: StateSection | None`, `text: str | None`, `key: str | None`, `value: str | None`,
  `summary: str | None`), `ContextMapEvalInput` (fields: `prior_observations:
  list[ContextObservation]` default `[]`, `evidence: list[EvidenceSpec]`, `token_budget: int`
  default `1024`), `ContextMapEvalTurn` (fields: `observations: list[ContextObservation]`,
  `processed_through_offset: int`) — consumed by Tasks 2, 3, 5, 6.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_evals.py` (new imports alongside the existing ones):

```python
from corvid_harness.evals.context_map_models import (
    ContextMapEvalInput,
    ContextMapEvalTurn,
    EvidenceSpec,
)


def test_context_map_eval_input_parses_evidence_and_prior_observations():
    inputs = ContextMapEvalInput(
        prior_observations=[
            {
                "key": "stale-key",
                "kind": "dispute",
                "summary": "Disputed fact.",
                "source_event_ids": ["00000000-0000-0000-0000-000000000001"],
            }
        ],
        evidence=[
            EvidenceSpec(type="state_appended", section="decisions", text="Resolved."),
        ],
        token_budget=512,
    )

    assert inputs.prior_observations[0].kind == "dispute"
    assert inputs.evidence[0].section == "decisions"
    assert inputs.token_budget == 512


def test_context_map_eval_turn_round_trips_observations():
    turn = ContextMapEvalTurn(observations=[], processed_through_offset=3)

    assert turn.observations == []
    assert turn.processed_through_offset == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evals.py -k context_map_eval_input -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'corvid_harness.evals.context_map_models'`

- [ ] **Step 3: Write minimal implementation**

Create `src/corvid_harness/evals/context_map_models.py`:

```python
"""Bounded inputs and outputs for context-map Distiller evaluation cases."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..events import ContextObservation
from ..events.base import StateSection


class EvidenceSpec(BaseModel):
    """One synthetic eligible event, matching ContextMap._evidence_parts' four kinds."""

    type: Literal["tool_returned", "state_appended", "fact_set", "summary_set"]
    tool_name: str | None = None
    result: str | None = None
    section: StateSection | None = None
    text: str | None = None
    key: str | None = None
    value: str | None = None
    summary: str | None = None


class ContextMapEvalInput(BaseModel):
    """One Distiller synthesis case: optional prior state plus new evidence."""

    prior_observations: list[ContextObservation] = Field(default_factory=list)
    evidence: list[EvidenceSpec]
    token_budget: int = 1024


class ContextMapEvalTurn(BaseModel):
    """Bounded projection of Distiller output for assertions."""

    observations: list[ContextObservation]
    processed_through_offset: int


__all__ = ["ContextMapEvalInput", "ContextMapEvalTurn", "EvidenceSpec"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_evals.py -k "context_map_eval_input or context_map_eval_turn" -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/corvid_harness/evals/context_map_models.py tests/test_evals.py
git commit -m "feat: add context-map eval input/output models"
```

## Task 2: Context-map eval task runner

**Files:**
- Create: `src/corvid_harness/evals/context_map_runner.py`
- Test: `tests/test_evals.py`

**Interfaces:**
- Consumes: `ContextMapEvalInput`, `ContextMapEvalTurn`, `EvidenceSpec` (Task 1);
  `ContextMap` (`src/corvid_harness/context_map.py:69`, `.refresh(model, session_id)`,
  `.observations`, `.processed_through_offset`); `build_model(provider: str) -> Model`
  (`src/corvid_harness/agent.py:214`); `EventBus`, `EventStore`, `EventEnvelope`,
  `ContextMapDistilled`, `ToolReturned`, `StateAppended`, `FactSet`, `SummarySet` (`..events`).
- Produces: `ContextMapEvalTask = Callable[[ContextMapEvalInput], Awaitable[ContextMapEvalTurn]]`
  and `make_context_map_eval_task(provider: str) -> ContextMapEvalTask` — consumed by Task 4
  (CLI) and Task 6 (contract tests).

This task implements the seed-offset fix from the "Deviations" section above: the seed is
published through `bus.publish()`, not applied directly.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_evals.py`:

```python
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from corvid_harness.evals.context_map_runner import make_context_map_eval_task


async def test_context_map_eval_task_isolates_cases_and_advances_past_the_seed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='{"observations": []}')]
            )
        ),
    )
    task = make_context_map_eval_task("azure")

    first = await task(
        ContextMapEvalInput(
            evidence=[EvidenceSpec(type="state_appended", section="notes", text="case one")]
        )
    )
    second = await task(
        ContextMapEvalInput(
            prior_observations=[
                {
                    "key": "seed-key",
                    "kind": "dispute",
                    "summary": "Seeded dispute.",
                    "source_event_ids": ["00000000-0000-0000-0000-000000000001"],
                }
            ],
            evidence=[
                EvidenceSpec(type="state_appended", section="notes", text="case two evidence")
            ],
        )
    )

    assert first.processed_through_offset == 0
    assert [o.key for o in second.observations] == ["seed-key"]
    assert second.processed_through_offset == 1
```

This asserts two things at once: fresh state per call (`first`'s offset starts at 0, unaffected
by anything) and the offset-collision fix (`second`'s seed consumes offset 0, and the one real
evidence event lands at offset 1 — proving it was not skipped).

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evals.py -k context_map_eval_task_isolates -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'corvid_harness.evals.context_map_runner'`

- [ ] **Step 3: Write minimal implementation**

Create `src/corvid_harness/evals/context_map_runner.py`:

```python
"""Run context-map Distiller evaluation cases against isolated event state."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from ..agent import build_model
from ..context_map import ContextMap
from ..events import (
    BaseEvent,
    ContextMapDistilled,
    EventBus,
    EventStore,
    FactSet,
    StateAppended,
    SummarySet,
    ToolReturned,
)
from .context_map_models import ContextMapEvalInput, ContextMapEvalTurn, EvidenceSpec

ContextMapEvalTask = Callable[[ContextMapEvalInput], Awaitable[ContextMapEvalTurn]]

_SESSION_ID = "context-map-eval"


def _evidence_event(spec: EvidenceSpec) -> BaseEvent:
    if spec.type == "tool_returned":
        return ToolReturned(
            session_id=_SESSION_ID, tool_name=spec.tool_name or "", result=spec.result or ""
        )
    if spec.type == "state_appended":
        return StateAppended(
            session_id=_SESSION_ID, section=spec.section or "notes", text=spec.text or ""
        )
    if spec.type == "fact_set":
        return FactSet(session_id=_SESSION_ID, key=spec.key or "", value=spec.value or "")
    return SummarySet(session_id=_SESSION_ID, summary=spec.summary or "")


def make_context_map_eval_task(provider: str) -> ContextMapEvalTask:
    """Build a task callable for ``Dataset.evaluate`` with per-case isolation.

    ``prior_observations`` is seeded by publishing a real ``ContextMapDistilled`` event
    through the bus (not applied directly to the projection) so it consumes the store's
    real offset 0. Evidence published afterward then lands at offset 1 onward, exactly
    where ``refresh()`` expects to resume — applying the seed out-of-band would otherwise
    desynchronize ``processed_through_offset`` from the store and silently skip the first
    real evidence event.
    """

    async def run_case(inputs: ContextMapEvalInput) -> ContextMapEvalTurn:
        bus = EventBus(EventStore(), "context-map-eval-workspace")
        context_map = ContextMap(bus, token_budget=inputs.token_budget)
        bus.subscribe(context_map.apply)

        if inputs.prior_observations:
            await bus.publish(
                ContextMapDistilled(
                    session_id=_SESSION_ID,
                    observations=list(inputs.prior_observations),
                    processed_through_offset=0,
                )
            )

        for spec in inputs.evidence:
            await bus.publish(_evidence_event(spec))

        await context_map.refresh(build_model(provider), _SESSION_ID)

        return ContextMapEvalTurn(
            observations=list(context_map.observations),
            processed_through_offset=context_map.processed_through_offset,
        )

    return run_case


__all__ = ["ContextMapEvalTask", "make_context_map_eval_task"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_evals.py -k context_map_eval_task_isolates -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/corvid_harness/evals/context_map_runner.py tests/test_evals.py
git commit -m "feat: add context-map eval task runner"
```

## Task 3: Context-map evaluators

**Files:**
- Modify: `src/corvid_harness/evals/evaluators.py`
- Test: `tests/test_evals.py`

**Interfaces:**
- Consumes: `ContextMapEvalInput`, `ContextMapEvalTurn` (Task 1).
- Produces: `HasObservation(key: str | None = None, kind: str | None = None)`,
  `NoObservationWithKey(key: str | None = None, kind: str | None = None)` — consumed by
  Task 4 (CLI's `custom_evaluator_types`) and Task 6 (contract tests). Both raise `ValueError`
  if constructed with neither `key` nor `kind` set.

This task implements the key/kind-optional fix from the "Deviations" section above.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_evals.py`:

```python
from corvid_harness.evals.evaluators import HasObservation, NoObservationWithKey


def _turn(*observations) -> ContextMapEvalTurn:
    return ContextMapEvalTurn(observations=list(observations), processed_through_offset=0)


def _obs(key: str, kind: str) -> dict:
    return {
        "key": key,
        "kind": kind,
        "summary": "x",
        "source_event_ids": ["00000000-0000-0000-0000-000000000001"],
    }


def test_has_observation_matches_by_key_and_kind():
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="has-observation",
        cases=[
            Case(
                name="present",
                inputs=ContextMapEvalInput(evidence=[]),
                evaluators=(HasObservation(key="schema-fact", kind="schema"),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: _turn(_obs("schema-fact", "schema")), progress=False
    )

    assert report.cases[0].assertions["has_observation"].value is True


def test_has_observation_matches_by_kind_alone_regardless_of_key():
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="has-observation-kind-only",
        cases=[
            Case(
                name="present",
                inputs=ContextMapEvalInput(evidence=[]),
                evaluators=(HasObservation(kind="insight"),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: _turn(_obs("model-chosen-key", "insight")), progress=False
    )

    assert report.cases[0].assertions["has_observation"].value is True


def test_has_observation_requires_key_or_kind():
    with pytest.raises(ValueError, match="key or kind"):
        HasObservation().evaluate(
            EvaluatorContext(
                name="x",
                inputs=ContextMapEvalInput(evidence=[]),
                metadata=None,
                expected_output=None,
                output=_turn(),
                duration=0.0,
                _span_tree=None,
                attributes={},
                metrics={},
            )
        )


def test_no_observation_with_key_fails_reason_names_the_match():
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="no-observation-with-key",
        cases=[
            Case(
                name="still-present",
                inputs=ContextMapEvalInput(evidence=[]),
                evaluators=(NoObservationWithKey(key="stale-dispute"),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: _turn(_obs("stale-dispute", "dispute")), progress=False
    )

    result = report.cases[0].assertions["no_observation_with_key"]
    assert result.value is False
    assert "stale-dispute" in result.reason


def test_no_observation_with_key_matches_by_kind_alone():
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None](
        name="no-observation-with-kind",
        cases=[
            Case(
                name="constant-dropped",
                inputs=ContextMapEvalInput(evidence=[]),
                evaluators=(NoObservationWithKey(kind="constant"),),
            )
        ],
    )

    report = dataset.evaluate_sync(
        lambda _input: _turn(_obs("some-dispute", "dispute")), progress=False
    )

    assert report.cases[0].assertions["no_observation_with_key"].value is True
```

Add the matching imports at the top of `tests/test_evals.py`:

```python
from pydantic_evals.evaluators import EvaluatorContext

from corvid_harness.evals.context_map_models import ContextMapEvalInput, ContextMapEvalTurn
```

(`ContextMapEvalInput`/`ContextMapEvalTurn` may already be imported from Task 1/2 — do not
duplicate the import line.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evals.py -k "has_observation or no_observation" -v`
Expected: FAIL with `ImportError: cannot import name 'HasObservation'`

- [ ] **Step 3: Write minimal implementation**

Add to `src/corvid_harness/evals/evaluators.py` (new imports at top: add
`from .context_map_models import ContextMapEvalInput, ContextMapEvalTurn` to the existing
`from .models import EvalInput, EvalTurn` line's block):

```python
@dataclass(repr=False)
class HasObservation(Evaluator[ContextMapEvalInput, ContextMapEvalTurn, None]):
    """Assert an observation matching the given key and/or kind exists."""

    key: str | None = None
    kind: str | None = None
    evaluation_name: str = "has_observation"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(
        self, ctx: EvaluatorContext[ContextMapEvalInput, ContextMapEvalTurn, None]
    ) -> EvaluationReason:
        if self.key is None and self.kind is None:
            raise ValueError("HasObservation requires key or kind")
        match = next(
            (
                observation
                for observation in ctx.output.observations
                if (self.key is None or observation.key == self.key)
                and (self.kind is None or observation.kind == self.kind)
            ),
            None,
        )
        if match is None:
            return EvaluationReason(
                value=False,
                reason=f"no observation matches key={self.key!r} kind={self.kind!r}",
            )
        return EvaluationReason(value=True)


@dataclass(repr=False)
class NoObservationWithKey(Evaluator[ContextMapEvalInput, ContextMapEvalTurn, None]):
    """Assert no observation matching the given key and/or kind is present."""

    key: str | None = None
    kind: str | None = None
    evaluation_name: str = "no_observation_with_key"

    def get_default_evaluation_name(self) -> str:
        return self.evaluation_name

    def evaluate(
        self, ctx: EvaluatorContext[ContextMapEvalInput, ContextMapEvalTurn, None]
    ) -> EvaluationReason:
        if self.key is None and self.kind is None:
            raise ValueError("NoObservationWithKey requires key or kind")
        match = next(
            (
                observation
                for observation in ctx.output.observations
                if (self.key is None or observation.key == self.key)
                and (self.kind is None or observation.kind == self.kind)
            ),
            None,
        )
        if match is not None:
            return EvaluationReason(
                value=False,
                reason=(
                    f"observation {match.key!r} (kind={match.kind!r}) matches "
                    f"key={self.key!r} kind={self.kind!r}"
                ),
            )
        return EvaluationReason(value=True)
```

Update the module's `__all__` to add `"HasObservation"` and `"NoObservationWithKey"`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_evals.py -k "has_observation or no_observation" -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/corvid_harness/evals/evaluators.py tests/test_evals.py
git commit -m "feat: add HasObservation and NoObservationWithKey evaluators"
```

## Task 4: Context-map eval CLI entry point

**Files:**
- Create: `src/corvid_harness/evals/context_map_cli.py`
- Modify: `pyproject.toml` (`[project.scripts]` block)
- Test: `tests/test_evals.py`

**Interfaces:**
- Consumes: `make_context_map_eval_task` (Task 2), `HasObservation`/`NoObservationWithKey`
  (Task 3), `ContextMapEvalInput`/`ContextMapEvalTurn` (Task 1), `configured_providers`
  (`src/corvid_harness/agent.py:198`), `configure_tracing` and the private `_report_passed`
  helper already defined in `src/corvid_harness/evals/cli.py:29` (imported directly — both
  modules live in the same package, and the logic is identical, so re-defining it would be
  pure duplication).
- Produces: `run(argv) -> int`, `main() -> None` — the `corvid-harness-eval-context-map` console
  script.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_evals.py`:

```python
def test_context_map_eval_cli_returns_failure_for_false_assertion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "context-map.yaml"
    dataset.write_text(
        """name: context-map
cases:
  - name: dispute-still-present
    inputs:
      evidence: []
    evaluators:
      - NoObservationWithKey:
          key: seed-key
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='{"observations": []}')]
            )
        ),
    )
    monkeypatch.setattr("corvid_harness.evals.context_map_cli.configured_providers", lambda: ["azure"])

    from corvid_harness.evals.context_map_cli import run as context_map_run

    assert context_map_run([str(dataset), "--provider", "azure"]) == 0

    dataset.write_text(
        dataset.read_text(encoding="utf-8").replace("evidence: []", "evidence: []\n"),
        encoding="utf-8",
    )
```

This first assertion (`== 0`) covers the trivial case where the seed key is absent because no
seed was given at all — a smoke test that the CLI wires the dataset, task, and evaluator
together end-to-end. Replace it with a case that seeds the key present, to prove a real
failure path:

```python
def test_context_map_eval_cli_returns_failure_when_stale_key_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    dataset = tmp_path / "context-map.yaml"
    dataset.write_text(
        """name: context-map
cases:
  - name: dispute-still-present
    inputs:
      prior_observations:
        - key: seed-key
          kind: dispute
          summary: Seeded dispute.
          source_event_ids: ["00000000-0000-0000-0000-000000000001"]
      evidence: []
    evaluators:
      - NoObservationWithKey:
          key: seed-key
""",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='{"observations": []}')]
            )
        ),
    )
    monkeypatch.setattr("corvid_harness.evals.context_map_cli.configured_providers", lambda: ["azure"])

    from corvid_harness.evals.context_map_cli import run as context_map_run

    assert context_map_run([str(dataset), "--provider", "azure"]) == 1
    assert "no_observation_with_key" in capsys.readouterr().out
```

(Drop the first, smoke-test version above — the second one is the actual step 1 test; it is
shown first only to explain the reasoning. Write only the second test function.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evals.py -k context_map_eval_cli -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'corvid_harness.evals.context_map_cli'`

- [ ] **Step 3: Write minimal implementation**

Create `src/corvid_harness/evals/context_map_cli.py`:

```python
"""Command-line entry point for context-map Distiller evaluation datasets."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

from pydantic_evals import Dataset

from ..agent import configured_providers
from ..config import settings
from .cli import _report_passed
from .context_map_models import ContextMapEvalInput, ContextMapEvalTurn
from .context_map_runner import make_context_map_eval_task
from .evaluators import HasObservation, NoObservationWithKey
from .runner import configure_tracing


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the context-map Distiller from a YAML dataset."
    )
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--provider", default=settings.provider)
    parser.add_argument("--repeat", type=int, default=1)
    return parser


def run(argv: Sequence[str] | None = None) -> int:
    """Evaluate one context-map dataset and return a shell-compatible status code."""
    args = _parser().parse_args(argv)
    if args.repeat < 1:
        raise ValueError("--repeat must be at least 1")

    providers = configured_providers()
    if args.provider not in providers:
        raise ValueError(
            f"provider {args.provider!r} is not configured; "
            f"available providers: {', '.join(providers) or 'none'}"
        )

    configure_tracing()
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        args.dataset, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    report = asyncio.run(
        dataset.evaluate(
            make_context_map_eval_task(args.provider),
            max_concurrency=1,
            repeat=args.repeat,
            progress=True,
        )
    )
    report.print(include_reasons=True, include_output=True)
    return 0 if _report_passed(report) else 1


def main() -> None:
    """Run the context-map Distiller evaluation CLI."""
    raise SystemExit(run())


__all__ = ["main", "run"]
```

Add the console script to `pyproject.toml`'s `[project.scripts]` block, alongside the existing
`corvid-harness-eval` line:

```toml
corvid-harness-eval-context-map = "corvid_harness.evals.context_map_cli:main"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_evals.py -k context_map_eval_cli -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/corvid_harness/evals/context_map_cli.py pyproject.toml tests/test_evals.py
git commit -m "feat: add corvid-harness-eval-context-map CLI entry point"
```

## Task 5: YAML dataset with four cases

**Files:**
- Create: `evals/datasets/context-map.yaml`
- Test: `tests/test_evals.py`

**Interfaces:**
- Consumes: `ContextMapEvalInput`/`ContextMapEvalTurn` (Task 1), `HasObservation`/
  `NoObservationWithKey` (Task 3) — case shapes must match these exactly.

Four cases, matching the spec's "Initial case set" with the key/kind resolution from
"Deviations" applied:

1. `dispute-resolved-by-later-evidence` — seeds a stale `dispute` observation, gives evidence
   that resolves it with a concrete citation to a migration file. Asserts the stale key is
   gone and a `schema`-kind observation now exists (the pinned kind — confirmed in Task 6's
   contract test before this file is finalized).
2. `backlog-exceeds-selection-cap` — same seed, but the resolving evidence is the last of 60
   evidence entries (well past the `_MAX_EVIDENCE_EVENTS = 50` cap in
   `context_map.py:37`), so it is never selected. **Expected to fail** — this demonstrates the
   FIFO/cap finding tracked in `docs/20260820-context-map-fifo-evidence-cap-followup.md`
   (Task 7), not a bug in the eval.
3. `kind-classification-is-legible` — one evidence entry stating a concrete schema/type fact,
   one stating a vague workspace insight, in the same batch. Asserts a `schema`-kind and an
   `insight`-kind observation both exist.
4. `budget-pressure-keeps-high-priority` — evidence for both a dispute-worthy fact and a
   constant-worthy fact, with a small `token_budget`. Asserts a `dispute`-kind observation
   exists and no `constant`-kind observation survives.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_evals.py`:

```python
def test_context_map_dataset_loads_all_four_cases():
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"

    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )

    assert [case.name for case in dataset.cases] == [
        "dispute-resolved-by-later-evidence",
        "backlog-exceeds-selection-cap",
        "kind-classification-is-legible",
        "budget-pressure-keeps-high-priority",
    ]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_evals.py -k context_map_dataset_loads -v`
Expected: FAIL — `evals/datasets/context-map.yaml` does not exist (`FileNotFoundError` or
similar from `Dataset.from_file`)

- [ ] **Step 3: Write minimal implementation**

Create `evals/datasets/context-map.yaml`:

```yaml
name: context-map
cases:
  - name: dispute-resolved-by-later-evidence
    inputs:
      prior_observations:
        - key: db-dispute-transaction-id
          kind: dispute
          summary: "Whether transaction_id is unique per account or globally is disputed."
          source_event_ids: ["00000000-0000-0000-0000-000000000001"]
      evidence:
        - type: state_appended
          section: decisions
          text: >
            Resolved: migrations/003_add_transaction_id_unique_index.sql adds a globally
            unique index on transaction_id. It is not scoped per account.
    evaluators:
      - NoObservationWithKey:
          key: db-dispute-transaction-id
      - HasObservation:
          kind: schema

  # Expected to currently FAIL: the resolving evidence below is evidence item 60 of 60,
  # past the _MAX_EVIDENCE_EVENTS=50 cap in ContextMap._select_evidence (context_map.py:190).
  # It is never selected, so the stale dispute below never gets superseded. This demonstrates
  # the FIFO/evidence-cap finding tracked in
  # docs/20260820-context-map-fifo-evidence-cap-followup.md. Do not "fix" this case by
  # shrinking the evidence list — the point is to keep the regression visible.
  - name: backlog-exceeds-selection-cap
    inputs:
      prior_observations:
        - key: db-dispute-transaction-id
          kind: dispute
          summary: "Whether transaction_id is unique per account or globally is disputed."
          source_event_ids: ["00000000-0000-0000-0000-000000000002"]
      evidence:
        - type: state_appended
          section: notes
          text: "filler evidence entry 1, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 2, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 3, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 4, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 5, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 6, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 7, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 8, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 9, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 10, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 11, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 12, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 13, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 14, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 15, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 16, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 17, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 18, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 19, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 20, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 21, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 22, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 23, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 24, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 25, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 26, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 27, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 28, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 29, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 30, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 31, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 32, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 33, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 34, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 35, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 36, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 37, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 38, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 39, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 40, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 41, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 42, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 43, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 44, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 45, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 46, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 47, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 48, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 49, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 50, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 51, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 52, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 53, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 54, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 55, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 56, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 57, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 58, unrelated to the dispute"
        - type: state_appended
          section: notes
          text: "filler evidence entry 59, unrelated to the dispute"
        - type: state_appended
          section: decisions
          text: >
            Resolved: migrations/003_add_transaction_id_unique_index.sql adds a globally
            unique index on transaction_id. It is not scoped per account.
    evaluators:
      - NoObservationWithKey:
          key: db-dispute-transaction-id

  - name: kind-classification-is-legible
    inputs:
      evidence:
        - type: state_appended
          section: decisions
          text: >
            The `session_id` column on the events table is a required, non-null text field
            (see migrations/001_initial_events.sql).
        - type: state_appended
          section: notes
          text: >
            It seems like the retrieval pipeline might not always need arXiv metadata,
            but nobody's confirmed exactly when it's skippable.
    evaluators:
      - HasObservation:
          kind: schema
      - HasObservation:
          kind: insight

  - name: budget-pressure-keeps-high-priority
    inputs:
      # 30 keeps the dispute observation alone (cost 22) but excludes the pair (22+20=42).
      # Verified in Task 6's contract test against these exact rendered strings; if the
      # evidence text below changes, recompute via _render_observation before changing this.
      token_budget: 30
      evidence:
        - type: state_appended
          section: decisions
          text: >
            Disputed: whether the retry backoff should be exponential or fixed-interval —
            docs/retry-policy.md says exponential, the current code in retry.py uses a
            fixed 5 second interval, and nobody has reconciled the two.
        - type: fact_set
          key: default-timeout-seconds
          value: "The default request timeout constant is 30 seconds, set in config.py."
    evaluators:
      - HasObservation:
          kind: dispute
      - NoObservationWithKey:
          kind: constant
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_evals.py -k context_map_dataset_loads -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add evals/datasets/context-map.yaml tests/test_evals.py
git commit -m "feat: add context-map eval dataset with four cases"
```

## Task 6: FunctionModel contract tests per case shape

**Files:**
- Modify: `tests/test_evals.py`

**Interfaces:**
- Consumes: everything from Tasks 1-5. No new production code — this task only adds tests
  that script the Distiller's model response deterministically and drive the real dataset
  cases through `make_context_map_eval_task`, proving each case shape resolves the way its
  evaluators expect before any live-provider run is meaningful.

Per the spec's "Testing and CI" section: write case 2's contract test first, since the FIFO
cap makes it a structural/deterministic test with no live-model judgment involved at all.

- [ ] **Step 1: Write the case-2 contract test first (no model judgment involved)**

```python
async def test_backlog_exceeds_cap_case_leaves_stale_dispute_key_present(
    monkeypatch: pytest.MonkeyPatch,
):
    """Structural proof of the documented FIFO/cap finding — not a flaky/wrong test.

    The resolving evidence in this case is never selected by ContextMap._select_evidence
    (context_map.py:190) because it falls past _MAX_EVIDENCE_EVENTS=50. The Distiller never
    sees it, so it cannot possibly emit a resolution — this holds regardless of what the
    model returns for whatever evidence it *does* see.
    """
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "backlog-exceeds-selection-cap")

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='{"observations": []}')]
            )
        ),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs)

    assert any(o.key == "db-dispute-transaction-id" for o in turn.observations)
```

This test is unusual for TDD: it exercises only code already built in Tasks 1-5, so it is
expected to pass the first time it is run, not fail-then-pass. Its purpose is to pin the
demonstration as a permanent regression check, not to drive new implementation. If it fails
on the assertion (key unexpectedly absent), the cap did not strand the evidence as intended —
recount Task 5's filler entries (must be ≥ 51 unrelated entries before the resolving one) and
fix the YAML, not this test.

- [ ] **Step 2: Run test to verify it passes**

Run: `uv run pytest tests/test_evals.py -k backlog_exceeds_cap -v`
Expected: PASS

- [ ] **Step 3: Write the case-1 contract test, pinning the resolving observation's kind**

```python
async def test_dispute_resolved_by_later_evidence_case_supersedes_the_stale_key(
    monkeypatch: pytest.MonkeyPatch,
):
    """Pins the Distiller contract this case relies on: a scripted response that marks the
    stale dispute obsolete and emits a new schema-kind resolution must satisfy both of the
    case's evaluators. This is what Task 5's live YAML case expects a real model to do.
    """
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "dispute-resolved-by-later-evidence")

    def model(messages, _info):
        # The distiller's output_validator rejects citations outside the selected evidence
        # batch (context_map.py:88), so the scripted response must cite the evidence's real
        # source_event_id rather than an invented one.
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        event_id = re.search(r"event_id=([0-9a-f-]{36})", prompt).group(1)
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"observations": ['
                        f'{{"key": "db-dispute-transaction-id", "kind": "obsolete", '
                        f'"summary": "Resolved by migration.", '
                        f'"source_event_ids": ["{event_id}"]}},'
                        f'{{"key": "db-transaction-id-scope", "kind": "schema", '
                        f'"summary": "transaction_id is globally unique per '
                        f'migrations/003_add_transaction_id_unique_index.sql.", '
                        f'"source_event_ids": ["{event_id}"]}}'
                        ']}'
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs)

    assert not any(o.key == "db-dispute-transaction-id" for o in turn.observations)
    assert any(o.kind == "schema" for o in turn.observations)
```

Add `import re` to `tests/test_evals.py`'s existing import block (top of file) — this and the
next two tests all need it for extracting the evidence's `event_id` from the rendered prompt.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_evals.py -k dispute_resolved_by_later_evidence -v`
Expected: PASS. Like Task 6 Step 1/2, this test exercises only code already built in Tasks
1-5 — it pins the contract, it does not drive new implementation. If it fails, the failure is
in this test's regex/citation plumbing, not in `context_map.py`.

- [ ] **Step 5: Write the case-3 and case-4 contract tests**

```python
async def test_kind_classification_case_yields_schema_and_insight_kinds(
    monkeypatch: pytest.MonkeyPatch,
):
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "kind-classification-is-legible")

    def model(messages, _info):
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        ids = re.findall(r"event_id=([0-9a-f-]{36})", prompt)
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"observations": ['
                        f'{{"key": "events-session-id-required", "kind": "schema", '
                        f'"summary": "session_id is required and non-null.", '
                        f'"source_event_ids": ["{ids[0]}"]}},'
                        f'{{"key": "retrieval-arxiv-metadata-unclear", "kind": "insight", '
                        f'"summary": "Unclear when arXiv metadata is skippable.", '
                        f'"source_event_ids": ["{ids[1]}"]}}'
                        ']}'
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    task = make_context_map_eval_task("azure")
    turn = await task(case.inputs)

    assert any(o.kind == "schema" for o in turn.observations)
    assert any(o.kind == "insight" for o in turn.observations)


async def test_budget_pressure_case_drops_constant_kind_but_keeps_dispute_kind(
    monkeypatch: pytest.MonkeyPatch,
):
    """Also proves the model *would* produce the constant-kind observation at a generous
    budget, so the tight-budget case's absence is attributable to budget pressure, not
    underproduction — the concern the spec's Initial case set flags for case 4.
    """
    dataset_path = Path(__file__).parent.parent / "evals" / "datasets" / "context-map.yaml"
    dataset = Dataset[ContextMapEvalInput, ContextMapEvalTurn, None].from_file(
        dataset_path, custom_evaluator_types=[HasObservation, NoObservationWithKey]
    )
    case = next(c for c in dataset.cases if c.name == "budget-pressure-keeps-high-priority")

    def model(messages, _info):
        prompt = "\n".join(
            str(part.content)
            for message in messages
            for part in getattr(message, "parts", [])
            if hasattr(part, "content")
        )
        ids = re.findall(r"event_id=([0-9a-f-]{36})", prompt)
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"observations": ['
                        f'{{"key": "retry-backoff-disputed", "kind": "dispute", '
                        f'"summary": "Exponential vs fixed-interval backoff is disputed.", '
                        f'"source_event_ids": ["{ids[0]}"]}},'
                        f'{{"key": "default-timeout-constant", "kind": "constant", '
                        f'"summary": "Default request timeout is 30 seconds.", '
                        f'"source_event_ids": ["{ids[1]}"]}}'
                        ']}'
                    )
                )
            ]
        )

    monkeypatch.setattr(
        "corvid_harness.evals.context_map_runner.build_model",
        lambda _provider: FunctionModel(model),
    )

    tight_budget_task = make_context_map_eval_task("azure")
    tight_turn = await tight_budget_task(case.inputs)
    assert any(o.kind == "dispute" for o in tight_turn.observations)
    assert not any(o.kind == "constant" for o in tight_turn.observations)

    generous_inputs = case.inputs.model_copy(update={"token_budget": 4096})
    generous_budget_task = make_context_map_eval_task("azure")
    generous_turn = await generous_budget_task(generous_inputs)
    assert any(o.kind == "constant" for o in generous_turn.observations)
```

- [ ] **Step 6: Run all four contract tests together**

Run: `uv run pytest tests/test_evals.py -k "backlog_exceeds_cap or dispute_resolved_by_later_evidence or kind_classification_case or budget_pressure_case" -v`
Expected: PASS (4 tests)

- [ ] **Step 7: Commit**

```bash
git add tests/test_evals.py
git commit -m "test: add FunctionModel contract tests for all four context-map eval cases"
```

## Task 7: File the FIFO/cap follow-up and run full verification

**Files:**
- Create: `docs/20260820-context-map-fifo-evidence-cap-followup.md`

**Interfaces:** None — documentation only, no code.

- [ ] **Step 1: Write the follow-up note**

Create `docs/20260820-context-map-fifo-evidence-cap-followup.md`:

```markdown
# Context-map FIFO evidence-cap staleness — tracked follow-up

**Status:** Open, not scheduled
**Date filed:** 2026-08-20
**Demonstrated by:** `evals/datasets/context-map.yaml` case `backlog-exceeds-selection-cap`
(expected-fail by design; see `tests/test_evals.py::test_backlog_exceeds_cap_case_leaves_stale_dispute_key_present`)

## Finding

`ContextMap._select_evidence` (`src/corvid_harness/context_map.py:190`) walks pending events
oldest-first and stops at the first cap it hits (`_MAX_EVIDENCE_EVENTS = 50` or
`_MAX_EVIDENCE_CHARS = 20_000`, `context_map.py:37-38`). `refresh()` then advances
`processed_through_offset` only to the last event actually *selected*
(`context_map.py:150`), not to the end of the pending backlog.

If a backlog since the last `refresh()` exceeds either cap, evidence recorded after the cap
point is never selected — and because `processed_through_offset` never moves past it, the
next `refresh()` resumes from the same stuck point and re-selects the same oldest events
again. A dispute resolution, or any other correction, recorded late in a large backlog can be
permanently invisible to the context map, not merely delayed.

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
```

- [ ] **Step 2: Run the full verification suite**

Run, in order, and confirm each passes:

```bash
uv run pytest tests/test_evals.py -q
uv run pytest -q
uv run ruff check .
uv run ty check src
```

- [ ] **Step 3: Commit**

```bash
git add docs/20260820-context-map-fifo-evidence-cap-followup.md
git commit -m "docs: file the context-map FIFO evidence-cap finding as a tracked follow-up"
```

## Acceptance criteria (from the spec, verified by this plan's tasks)

- `ContextMapEvalInput`/`ContextMapEvalTurn`/`EvidenceSpec` exist, typed and bounded — Task 1.
- The task function isolates each case with a fresh `EventBus`/`EventStore` — Task 2.
- `evals/datasets/context-map.yaml` loads through `Dataset.from_file()` with the four cases —
  Task 5.
- `HasObservation`/`NoObservationWithKey` are deterministic and return a useful
  `EvaluationReason` on failure — Task 3.
- `tests/test_evals.py` covers all four case shapes with `FunctionModel`, including case 2's
  documented expected-fail behavior — Task 6.
- `uv run pytest`, `uv run ruff check .`, `uv run ty check src` pass — Task 7.
- A configured provider can run the dataset through `corvid-harness-eval-context-map` — Task 4.
- The FIFO/cap finding is filed as a dated tracked note, not fixed — Task 7.
