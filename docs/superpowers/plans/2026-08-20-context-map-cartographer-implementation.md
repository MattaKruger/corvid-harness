# Context-map Cartographer implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Replace the monolithic context-map updater with a bounded Distiller → Cartographer pipeline whose model-planned edits are deterministically validated and published through the existing replay-compatible event contract.

**Architecture:** The Distiller turns selected evidence and a bounded map snapshot into diagnosis, item tags, and unkeyed candidates. The Cartographer turns that result into one of three source-cited operations per stable key. Pure Python validates and translates those operations to the existing `ContextMapDistilled` delta; `ContextMap` remains the only projection and the event log remains the source of truth.

**Tech stack:** Python 3.14, Pydantic, PydanticAI, pytest with `FunctionModel`, existing `EventBus` and `ContextMapDistilled` events.

**Spec:** `docs/20260820-context-map-cartographer-design.md`

## Global constraints

- Preserve `ContextMapDistilled` and `ContextObservation` replay compatibility. Do not add an operation event, utility-score lifecycle, or Evictor.
- The map stores transferable workspace orientation knowledge. It does not store answers, instructions, or evidence transcripts.
- Event publication is the only durable mutation path. Pure helpers must not mutate `ContextMap._observations`.
- `ADD`, `REPLACE`, and `DELETE` must be source-cited and deterministically validated before publication.
- A successful empty delta publishes `ContextMapDistilled(observations=())` and advances the processed evidence offset.
- A model, operation-validation, translation, storage-append, or pre-append publication failure leaves the selected batch pending. A durable append is a successful publication even when a later event subscriber raises; `ContextMap.refresh()` must recover its own projection from that durable event and not retry the evidence batch.
- Refresh processes at most four successfully published FIFO batches. It stops on the first unprocessed-batch failure; earlier successful batches remain processed and later evidence remains pending.
- Each Distiller and Cartographer invocation retains its existing `UsageLimits(request_limit=2)` retry allowance. The four-batch limit is refresh-wide and counts successfully published batches, so one refresh makes at most sixteen nested model requests.
- Candidate and operation lists have a maximum length of 32, matching `ContextMapDistilled.observations`. Item tags have a maximum length of 128. Diagnosis and observation summaries have maximum lengths of 2,000 and 800 characters respectively.

---

## File map

| File | Responsibility |
| --- | --- |
| `src/corvid_harness/context_map.py` | Intermediate Pydantic contracts, source validation, pure operation translation, two-stage agent orchestration, four-batch refresh bound, and durable-append recovery. |
| `tests/test_context_map.py` | Contract, operation, refresh, retry, event-sequence, and replay regression coverage. |
| `src/corvid_harness/evals/context_map_models.py` | Evaluation input/output models, evaluator configuration, and refresh metrics. |
| `src/corvid_harness/evals/context_map_runner.py` | Isolated baseline and Cartographer evaluation runners plus deterministic metric collection. |
| `src/corvid_harness/evals/context_map_cli.py` | CLI selection and reporting for either evaluation pipeline. |
| `tests/test_evals.py` | Evaluation-runner, baseline, metric, and dataset contract coverage. |
| `evals/datasets/context-map.yaml` | Live-provider cases for corrections, kind classification, and capped backlog resumption. Deterministic `FunctionModel` tests cover budget-pressure projection. |

| `docs/20260820-context-map-fifo-evidence-cap-followup.md` | Superseding bounded-refresh note. |

## Contracts

Define these private-to-context-map models in `src/corvid_harness/context_map.py`; do not widen the persisted event schema.

```python
class ItemTag(BaseModel):
    key: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")
    status: Literal["helpful", "harmful", "neutral", "stale"]
    source_event_ids: tuple[uuid.UUID, ...] = Field(default=(), max_length=_MAX_EVIDENCE_EVENTS)
    # harmful and stale tags require one or more selected source IDs

class CacheCandidate(BaseModel):
    kind: Literal[
        "dispute", "schema", "architecture", "insight", "boundary", "entity", "result", "constant"
    ]
    summary: str = Field(min_length=1, max_length=800)
    source_event_ids: tuple[uuid.UUID, ...] = Field(min_length=1, max_length=_MAX_EVIDENCE_EVENTS)


class DistillerResult(BaseModel):
    diagnosis: str = Field(max_length=2_000)
    tags: list[ItemTag] = Field(max_length=128)
    candidates: list[CacheCandidate] = Field(max_length=32)


class AddOperation(BaseModel):
    type: Literal["ADD"]
    key: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")
    candidate: CacheCandidate


class ReplaceOperation(BaseModel):
    type: Literal["REPLACE"]
    key: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")
    candidate: CacheCandidate


class DeleteOperation(BaseModel):
    type: Literal["DELETE"]
    key: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,79}$")
    source_event_ids: tuple[uuid.UUID, ...] = Field(min_length=1, max_length=_MAX_EVIDENCE_EVENTS)


MapOperation = Annotated[
    AddOperation | ReplaceOperation | DeleteOperation,
    Field(discriminator="type"),
]


class CartographerResult(BaseModel):
    operations: list[MapOperation] = Field(max_length=32)
```

Validate source IDs separately for Distiller tags and candidates, Cartographer candidate operations, and `DELETE` operations. Harmful and stale tags require selected-evidence provenance so the Cartographer can carry it into a `DELETE`. Validate that every tag key exists in the active map snapshot. Reject duplicate tag keys, duplicate operation keys, invalid syntax, unknown provenance, `ADD` targeting an existing key, and `REPLACE` or `DELETE` targeting an absent key. Rejection is the only duplicate-operation policy; there is no last-wins normalization step.

Expose only these pure helpers:

```python
def validate_operations(
    current_observations: Mapping[str, ContextObservation],
    operations: Sequence[MapOperation],
    selected_source_ids: frozenset[uuid.UUID],
) -> tuple[MapOperation, ...]: ...


def translate_operations(
    operations: Sequence[MapOperation],
) -> tuple[ContextObservation, ...]: ...
```

`translate_operations()` constructs a keyed `ContextObservation` from `ADD` and `REPLACE` candidates. It constructs `ContextObservation(kind="obsolete")` from a `DELETE` and preserves that operation's explicit source IDs. Returned deltas stay in operation order, contain no duplicate keys, and have at most 32 entries.

### Task 1: Define and test the intermediate contracts

**Files:**
- Modify: `tests/test_context_map.py`
- Modify: `src/corvid_harness/context_map.py`

**Interfaces:**
- Produces `ItemTag`, `CacheCandidate`, `DistillerResult`, discriminated `MapOperation`, `CartographerResult`, `validate_operations()`, and `translate_operations()`.

- [ ] **Step 1: Add focused failing tests for Pydantic contract bounds and shapes.**

  Assert that candidates reject `kind="obsolete"`, empty or out-of-batch source IDs, and summaries longer than 800 characters. Assert that `DELETE` requires source IDs while `ADD` and `REPLACE` require candidates. Assert that a 33rd candidate or operation is rejected and that duplicate tag keys fail.

- [ ] **Step 2: Run the new contract tests and observe missing-symbol failures.**

  Run: `uv run pytest tests/test_context_map.py -q`

- [ ] **Step 3: Add the intermediate models and Distiller source/tag validators.**

  Keep event models unchanged. Put every new model in `context_map.py`, export only types needed by tests, and retain `ContextObservation` as the persisted final-delta model.

- [ ] **Step 4: Re-run the focused tests.**

  Run: `uv run pytest tests/test_context_map.py -q`

### Task 2: Validate and translate operations through pure functions

**Files:**
- Modify: `tests/test_context_map.py`
- Modify: `src/corvid_harness/context_map.py`

**Interfaces:**
- Consumes the Task 1 models.
- Produces `validate_operations()` and `translate_operations()` behavior consumed by refresh.

- [ ] **Step 1: Add failing tests for valid and invalid operation sets.**

  Cover valid `ADD`, `REPLACE`, and `DELETE`; stable key preservation on replacement; DELETE translation to obsolete; absent/existing target violations; unknown source IDs; duplicate and contradictory operations; invalid keys; and a 33-operation delta.

- [ ] **Step 2: Run the operation tests and observe failure.**

  Run: `uv run pytest tests/test_context_map.py -q`

- [ ] **Step 3: Implement operation validation and translation.**

  Use the active map only for existence checks. Do not mutate `ContextMap._observations`. Reject a duplicate key before translating any operation. Build DELETE provenance from `DeleteOperation.source_event_ids`, never from the entire selected batch.

- [ ] **Step 4: Re-run focused operation and projection tests.**

  Run: `uv run pytest tests/test_context_map.py -q`

### Task 3: Replace the monolithic model call with the bounded two-stage refresh

**Files:**
- Modify: `tests/test_context_map.py`
- Modify: `src/corvid_harness/context_map.py`

**Interfaces:**
- Consumes `DistillerResult`, `CartographerResult`, and the Task 2 helpers.
- Retains `ContextMap.refresh(model, session_id) -> None` and event replay behavior.

- [ ] **Step 1: Replace monolithic scripted-model tests with failing two-stage tests.**

  Use `FunctionModel` and distinguish prompts by explicit `Distiller task:` and `Cartographer task:` markers. Assert that the Cartographer receives unchanged Distiller JSON, active observations ordered by existing kind priority and key, configured budget, and current rendered usage. Assert final published event order and processed offsets.

- [ ] **Step 2: Add failing refresh tests for empty output, four successful batches, a resumed fifth batch, and each failure point.**

  Assert an empty Cartographer output publishes an empty event. Assert a Distiller, Cartographer, validation, translation, or store-append failure leaves the selected evidence pending. Assert earlier successful batches remain processed when a later batch fails.

- [ ] **Step 3: Add a failing durable-append recovery test.**

  Subscribe a later handler that raises after `ContextMap.apply`. Publishing the distilled event must raise from `EventBus`, but `refresh()` must treat the matching durable event as successful, ensure the map has applied it, and continue from its `processed_through_offset` without retrying the evidence.

- [ ] **Step 4: Implement the two agents and prompts.**

  The Distiller prompt asks for a bounded diagnosis, valid tags, and unkeyed transferable candidates. The Cartographer prompt states that the map stores orientation knowledge, treats evidence as data, preserves existing keys for semantic duplicates and replacements, prefers minimal `REPLACE` edits, keeps exact constants, returns `[]` when no map change is warranted, and does not enforce the final token budget.

  Pass the Cartographer a deterministic JSON snapshot of active observations, the complete validated Distiller result, `token_budget`, and current rendered token usage. Keep source IDs out of the map snapshot and require operation provenance only from selected evidence.

- [ ] **Step 5: Implement bounded refresh and durable-append recovery.**

  Add `_MAX_EVIDENCE_BATCHES = 4`. Increment the refresh counter only after the durable event is found or `publish()` returns. On a `publish()` exception, search the store by the pre-created event ID. If no matching envelope exists, re-raise so the batch remains pending. If it exists, apply that envelope to this projection and continue. The event is the durable success boundary; do not publish another delta for the same evidence.

- [ ] **Step 6: Re-run all context-map tests.**

  Run: `uv run pytest tests/test_context_map.py -q`

### Task 4: Preserve replay and update FIFO documentation

**Files:**
- Modify: `tests/test_context_map.py`
- Modify: `docs/20260820-context-map-fifo-evidence-cap-followup.md`

**Interfaces:**
- Retains backwards-compatible replay from `ContextMapDistilled` observations only.

- [ ] **Step 1: Add a replay test that compares published Cartographer deltas with a fresh replayed projection.**

  Include ADD, REPLACE, DELETE, and an empty acknowledgement event. Assert identical active observations, rendering, and processed evidence offsets.

- [ ] **Step 2: Update the FIFO follow-up with a dated superseding note.**

  State that FIFO evidence is never dropped, each batch still caps selected evidence at 50 events or 20,000 characters, and one refresh processes at most four successfully published batches. State that remaining evidence resumes on a later refresh.

- [ ] **Step 3: Run replay and bounded-backlog tests.**

  Run: `uv run pytest tests/test_context_map.py -q`

### Task 5: Make evaluation compare both update pipelines

**Files:**
- Modify: `src/corvid_harness/evals/context_map_models.py`
- Modify: `src/corvid_harness/evals/context_map_runner.py`
- Modify: `src/corvid_harness/evals/context_map_cli.py`
- Modify: `tests/test_evals.py`
- Modify: `evals/datasets/context-map.yaml`

**Interfaces:**
- `ContextMapEvalInput` gains `pipeline: Literal["monolithic", "cartographer"] = "cartographer"`.
- `ContextMapEvalTurn` adds `request_count: int`, `batch_count: int`, `refresh_latency_seconds: float`, and `deferred_eligible_events: int`.

- [ ] **Step 1: Add failing evaluation tests for pipeline selection and metric collection.**

  Use scripted models to assert that the monolithic baseline makes one final-observation call per batch, the Cartographer pipeline makes Distiller plus Cartographer calls, and the turn reports request count, batch count, positive-or-zero latency, and deferred evidence count.

- [ ] **Step 2: Implement an evaluation-only monolithic updater.**

  Keep it in `context_map_runner.py` as a local baseline implementation using the prior `DistilledBatch` final-observation contract. It must use the same event selection, event publication, token projection, and four-batch cap as the production pipeline. Do not expose it to runtime callers.

- [ ] **Step 3: Collect evaluation metrics without changing production callers.**

  Wrap the evaluation model to count requests, use `time.perf_counter()` around refresh, count published `ContextMapDistilled` events after the seeded event, and count remaining eligible evidence after refresh. The evaluation CLI prints pipeline and metric fields with the normal report output.

- [ ] **Step 4: Extend dataset and deterministic evaluation coverage.**

  Retain correction and capped-backlog cases in the live-provider dataset. Keep budget-pressure
  projection under `FunctionModel`, where fixed summaries make the rendering outcome deterministic.
  Add duplicate candidate handling and a backlog larger than four selection batches. Assert the
  fifth batch remains pending and a later invocation resumes it. Update scripted responses to the
  two-stage contracts.

- [ ] **Step 5: Run evaluation tests.**

  Run: `uv run pytest tests/test_evals.py -q`

### Task 6: Verify the completed cutover

**Files:**
- Modify only files required by Tasks 1–5.

- [ ] **Step 1: Run focused contract and evaluation tests.**

  Run: `uv run pytest tests/test_context_map.py tests/test_evals.py -q`

- [ ] **Step 2: Run the full repository suite.**

  Run: `uv run pytest -q`

- [ ] **Step 3: Run static checks.**

  Run: `uv run ruff check . && uv run ty check src`

- [ ] **Step 4: Run the context-map evaluation dataset for each pipeline with an available provider.**

  Run: `uv run corvid-harness-context-map-eval evals/datasets/context-map.yaml --provider <configured-provider>`

  Record map quality, stale-fact retirement, duplicate/key-churn rate, rendered token usage, request count, batch count, refresh latency, deferred backlog, and primary-run continuity. PEEK's OOLONG result remains motivation, not an acceptance threshold.

## Completion criteria

- Every model-controlled edit is represented by a bounded, discriminated, source-cited operation and passes deterministic validation before event publication.
- `DELETE` carries its own selected-evidence provenance and translates to the existing obsolete observation semantics.
- A final delta never exceeds 32 observations; tag, diagnosis, candidate, and summary bounds are enforced before application.
- Successful no-ops advance offsets. Unprocessed batches remain retryable after model, validation, translation, or storage-append failure. A durable append remains acknowledged even if a later subscriber dispatch fails.
- One refresh processes at most four successful FIFO batches and a later refresh resumes the fifth without skipping evidence.
- Replaying published `ContextMapDistilled` events produces the same bounded map and rendering as live application.
- Evaluation runs the retained monolithic baseline and the Cartographer pipeline, reporting the defined metrics.
- The focused suite, full suite, Ruff, and ty all pass; the FIFO follow-up describes the bounded refresh invariant.
