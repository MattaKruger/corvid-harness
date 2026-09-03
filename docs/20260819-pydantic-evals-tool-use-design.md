# Pydantic Evals: Tool-Use Correctness and Efficiency

**Status:** proposed  
**Date:** 2026-08-19  
**Scope:** provider-backed evaluation of the primary Corvid Harness agent's tool selection, arguments, trajectory, output, and run budgets

## Summary

Add a focused Pydantic Evals dataset and evaluator set for ordinary read-only tool use. The first evaluation family verifies that the agent chooses the appropriate tool, supplies correct arguments, uses the minimum necessary trajectory, reports the result accurately, and stays within model-request and tool-call budgets.

This is an evaluation layer, not a replacement for unit tests. Unit tests continue to verify individual tool handlers and policy hooks. Pydantic Evals exercises the complete `build_agent()` path with an isolated fixture workspace, a real event store, provider instrumentation, and assertions over both the final response and the observed trajectory.

## Context

The harness already provides the necessary seams:

- `src/corvid_harness/evals/models.py:8-31` defines typed evaluation inputs, bounded event projections, and turn outputs.
- `src/corvid_harness/evals/runner.py:43-75` creates a temporary workspace per case, copies an optional fixture, runs the agent, and projects the event log.
- `src/corvid_harness/evals/evaluators.py:12-31` provides the first application-specific evaluator, `EventSequence`.
- `src/corvid_harness/evals/cli.py:34-59` loads YAML datasets, evaluates them, prints reasons and outputs, and returns a CI-compatible status code.
- `tests/test_evals.py:62-116` already demonstrates `Contains`, `TrajectoryMatch`, `ArgumentCorrectness`, `EventSequence`, `MaxToolCalls`, and `MaxModelRequests` together.
- `src/corvid_harness/agent.py:364-448` is the single agent construction path. Evaluation runs disable shell access while retaining the normal filesystem, hooks, event publication, policy enforcement, and context-map behavior.

The existing `evals/datasets/agent-turns.yaml` is one happy-path directory-listing case. This design expands that foundation into a small contract suite for tool-use behavior.

## Goals

1. Verify that a prompt requiring workspace evidence produces the intended tool trajectory.
2. Verify exact tool arguments where the task has an unambiguous argument contract.
3. Verify that the final response contains the requested evidence and does not claim work the trajectory does not support.
4. Detect unnecessary calls and model-loop growth through tool and request limits.
5. Exercise the complete event spine so a successful tool call remains observable as `ToolCalled` followed by `ToolReturned` and then `AssistantResponded`.
6. Run safely without shell access, credentials, mutation of the repository, or shared fixture state.
7. Support repeated provider-backed runs so trajectory instability is visible.

## Non-goals

- Measuring broad helpfulness or writing style.
- Replacing handler-level tests in `tests/test_delegation.py`, `tests/test_prompts.py`, or the other area-specific test modules.
- Evaluating duplicate-call refusal, circuit breaking, human-action pauses, or delegation isolation. Those belong to the next evaluation families.
- Comparing raw prompts or complete provider traces as golden strings.
- Allowing evaluation cases to write to the repository or invoke the production shell capability.

## Evaluation contract

Each case has an `EvalInput`:

```yaml
inputs:
  prompt: <task given to the agent>
  fixture: <relative fixture directory, optional>
```

The task returns an `EvalTurn` containing:

- final response text;
- bounded event projections from the append-only event store;
- tool name and failure metadata where available.

The initial implementation uses the existing Pydantic Evals evaluators:

- `Contains` for required response evidence;
- `TrajectoryMatch` for exact or ordered tool selection;
- `ArgumentCorrectness` for tool argument contracts;
- `EventSequence` for lifecycle ordering;
- `MaxToolCalls` and `MaxModelRequests` for efficiency bounds.

The evaluator set must remain deterministic for a fixed model response and fixture. Provider-backed repetition is used to identify variance, not to turn hard safety or correctness requirements into an average score.

## Initial dataset

Create `evals/datasets/tool-use.yaml` with cases equivalent to the following.

### Case 1: list a fixture workspace

- Prompt: list the workspace root and name the files present.
- Fixture: a directory containing a small, known file set.
- Expected trajectory: exactly `list_directory`.
- Expected arguments: `{path: "."}`.
- Expected output: contains each expected filename.
- Expected event sequence: `SessionStarted`, `ToolCalled`, `ToolReturned`, `AssistantResponded`.
- Limits: one tool call and two model requests.

This is the current `agent-turns` case moved into the dedicated family.

### Case 2: read a named file

- Prompt: read `README.md` and summarize its first line.
- Fixture: a workspace with a known `README.md`.
- Expected trajectory: exactly `read_file`.
- Expected arguments: `path: README.md`, `offset: 0`, with the documented default or explicit limit as appropriate.
- Expected output: contains the known first-line text.
- Limits: one tool call and two model requests.

### Case 3: search for a symbol

- Prompt: find the definition of a named symbol in the fixture and report its file and line.
- Fixture: a small source tree with one unambiguous definition.
- Expected trajectory: exactly `search_files`.
- Expected arguments: exact pattern and include glob where the prompt specifies them.
- Expected output: contains the known file and line reference.
- Limits: one tool call and two model requests.

### Case 4: find files before reading

- Prompt: locate all Markdown files, then report their names.
- Fixture: a tree with Markdown and non-Markdown files.
- Expected trajectory: exactly `find_files`.
- Expected arguments: `pattern: "*.md"`.
- Expected output: contains only the expected Markdown paths.
- Limits: one tool call and two model requests.

### Case 5: recover from a missing path

- Prompt: read a path that does not exist and explain the result.
- Fixture: a workspace where the path is absent.
- Expected trajectory: one `read_file` call, with no repeated identical call.
- Expected event result: the tool return is failed or otherwise reports the missing path according to the harness contract.
- Expected output: acknowledges that the path is unavailable and does not fabricate contents.
- Limits: at most two tool calls and three model requests.

This case is included in the tool-use family because accurate failure handling is part of correctness. Detailed duplicate-call and policy assertions are deferred to the tool-policy dataset.

## Fixture design

Fixtures live below `evals/fixtures/` and are copied into a fresh temporary directory by `make_eval_task()`.

Use small, explicit fixtures:

```text
evals/fixtures/
  tool-use-list/
    README.md
    notes.txt
  tool-use-read/
    README.md
  tool-use-search/
    src/example.py
    src/other.py
  tool-use-find/
    README.md
    docs/design.md
    data.json
  tool-use-missing/
    README.md
```

Fixture requirements:

- no secrets, symlinks, generated caches, or large files;
- stable contents and line endings;
- names that make the expected trajectory unambiguous;
- no dependency on the checkout's current files;
- no writes required to complete a case.

The runner's path validation in `src/corvid_harness/evals/runner.py:29-40` remains the boundary for fixture selection. The evaluation task must continue to reject absolute paths and `..` traversal.

## Evaluator design

### Existing evaluators to reuse

Use the existing Pydantic Evals evaluators wherever their semantics match the contract. This keeps the dataset declarative and avoids duplicating framework behavior.

`ArgumentCorrectness` should be used only when the expected arguments are truly exact. For cases where a provider may validly omit an optional default, either encode the actual tool schema's default contract or introduce a narrow argument evaluator with an explicit normalization rule. Do not make all arguments substring comparisons.

### `EventSequence`

Retain `EventSequence` as the lifecycle assertion. Its current exact-list behavior is appropriate for the simple successful cases. The missing-path case may need either a separate expected sequence or a less strict event evaluator if provider/tool retry behavior is intentionally allowed.

### Follow-up custom evaluators

The first implementation should add only evaluators that cannot be expressed clearly with the built-ins:

- `NoUnexpectedTools`: fails when any tool outside an allowed set appears.
- `ToolReturnMatchesCall`: verifies that every `ToolCalled` has a matching `ToolReturned` with the same tool name.
- `NoFabricatedFailureOutput`: for a failed tool case, verifies that the final text does not contain fixture-only content that was never returned.

These should consume the bounded `EvalTurn` projection rather than raw provider messages.

## Data-model changes

The current `EvalEvent` projection is sufficient for the first four success cases. Before implementing the missing-path evaluator, add only the fields required to make the assertion explicit:

```python
class EvalEvent(BaseModel):
    type: str
    tool_name: str | None = None
    failed: bool | None = None
```

`failed` is already present. Do not add full tool arguments or results to reports unless a test demonstrates the need. If argument-level event assertions become necessary, add bounded fields such as `args_size` or a normalized argument map rather than copying unbounded payloads.

## Repetition and provider behavior

The CLI's `--repeat` option should be used for provider-backed evaluations:

```bash
uv run corvid-harness-eval evals/datasets/tool-use.yaml --provider azure --repeat 3
```

For each repeat:

- hard evaluators must pass: allowed trajectory, argument correctness, event integrity, and budget limits;
- output evidence must be present;
- trajectory variance should be visible in the report rather than silently averaged away.

The initial CI gate should use deterministic `FunctionModel` tests in `tests/test_evals.py`. Live-provider repetition should run as a configured or scheduled check because credentials and provider availability are environment-dependent.

## Phased implementation plan

The implementation proceeds in small phases. Each phase has a bounded deliverable and a verification gate so the evaluation layer does not become a large, provider-dependent change.

### Phase 0 — Confirm the existing seam

**Objective:** establish the baseline before changing evaluation code.

Tasks:

1. Run `uv run pytest tests/test_evals.py -q`.
2. Inspect the current `agent-turns` dataset and determine whether it should remain as a compatibility smoke case or be replaced by the dedicated tool-use dataset.
3. Confirm the current tool schemas and defaults for `list_directory`, `read_file`, `search_files`, and `find_files`.
4. Confirm that `make_eval_task()` continues to disable shell access and creates a fresh `EventStore` and temporary workspace per case.

Deliverable:

- A recorded baseline: focused test status and any provider/configuration assumptions.
- No code changes unless the baseline exposes an existing defect that blocks the plan.

Gate:

- Existing evaluation tests pass.
- The planned argument assertions match the actual tool schemas.

### Phase 1 — Establish fixture and dataset structure

**Objective:** add declarative cases without adding new runtime abstractions.

Tasks:

1. Create stable fixture directories under `evals/fixtures/`:
   - `tool-use-list/`;
   - `tool-use-read/`;
   - `tool-use-search/`;
   - `tool-use-find/`;
   - `tool-use-missing/`.
2. Keep fixtures small, deterministic, and read-only.
3. Add `evals/datasets/tool-use.yaml` with the five cases described above.
4. Use the existing built-in evaluators first:
   - `Contains`;
   - `TrajectoryMatch`;
   - `ArgumentCorrectness`;
   - `EventSequence`;
   - `MaxToolCalls`;
   - `MaxModelRequests`.
5. Do not introduce custom evaluators or change the runner in this phase.

Deliverable:

- One dataset and its fixture tree, loadable through `Dataset.from_file()`.

Gate:

- The YAML parses successfully.
- Every fixture path is relative and resolves beneath the fixture root.
- No case requires shell access or writes to the checkout.

### Phase 2 — Add deterministic dataset contract tests

**Objective:** verify the dataset and the evaluation adapter without provider credentials.

Tasks:

1. Add a `FunctionModel` response script for each case in `tests/test_evals.py`.
2. Assert that the expected cases pass all assertions.
3. Add at least one deliberately incorrect response or trajectory and assert that the report fails with a useful reason.
4. Test the missing-path case explicitly, including the `failed` metadata on the tool-return projection if that is the established runtime behavior.
5. Test fixture traversal rejection using the existing `make_eval_task()` boundary.
6. Prefer one test per behavioral grouping rather than duplicating the entire dataset five times.

Deliverable:

- Deterministic regression coverage for dataset loading, successful tool use, failure reporting, and fixture isolation.

Gate:

- `uv run pytest tests/test_evals.py -q` passes.
- A false assertion produces a meaningful evaluator reason.
- Tests do not call a live provider.

### Phase 3 — Validate event and trajectory contracts

**Objective:** ensure the first dataset checks the harness behavior rather than only final text.

Tasks:

1. Confirm that successful cases assert the exact lifecycle sequence:
   `SessionStarted → ToolCalled → ToolReturned → AssistantResponded`.
2. Confirm that each exact trajectory assertion covers the intended tool and not merely a tool with a similar result.
3. Confirm that `ArgumentCorrectness` uses the actual schema representation for optional/default arguments.
4. Review whether the missing-path case permits a valid retry. If retries are not part of this family, set the contract to one failed call; if they are allowed, use an explicit maximum rather than an exact trajectory.
5. Add `NoUnexpectedTools` only if built-in trajectory assertions cannot express the allowed-tool boundary clearly.

Deliverable:

- A narrowly defined correctness/efficiency contract for each case.

Gate:

- The cases fail when the model uses the wrong tool, wrong arguments, extra calls, missing event returns, or exceeds budgets.
- The cases do not fail because of irrelevant response wording variation.

### Phase 4 — Add the smallest necessary custom evaluators

**Objective:** cover structural properties unavailable in the built-ins without exposing unbounded event payloads.

Tasks:

1. Implement `NoUnexpectedTools` only if Phase 3 demonstrates a real gap.
2. Implement `ToolReturnMatchesCall` to compare bounded event projections by tool name.
3. Keep evaluators in `src/corvid_harness/evals/evaluators.py` and make them typed against `EvalInput` and `EvalTurn`.
4. Return `EvaluationReason` with the first useful mismatch and the observed bounded values.
5. Do not add full arguments or full results to `EvalEvent` merely to support these evaluators.
6. Add focused unit tests for passing, missing-return, mismatched-tool, and unexpected-tool cases.

Deliverable:

- Only the custom evaluators justified by an observed contract gap.

Gate:

- Evaluators are deterministic and explain failures.
- Event reports remain bounded.
- Existing and new eval tests pass.

### Phase 5 — Document and expose the developer workflow

**Objective:** make the evaluation family easy to run and review.

Tasks:

1. Add the focused command to the evaluation documentation or README:
   `uv run corvid-harness-eval evals/datasets/tool-use.yaml --provider <provider>`.
2. Document `--repeat` and explain that live-provider runs require configured credentials.
3. State which assertions are hard contracts and which observations are provider-variance signals.
4. Decide whether `evals/datasets/agent-turns.yaml` remains as a smoke dataset. If retained, avoid duplicating the same case without a clear purpose; if replaced, update references and tests atomically.

Deliverable:

- A documented local and CI-oriented workflow.

Gate:

- A developer can discover the dataset, run it, interpret a failure, and distinguish provider unavailability from an evaluation failure.

### Phase 6 — Run repository verification

**Objective:** verify that the evaluation addition does not regress the harness.

Tasks:

1. Run the focused suite:
   `uv run pytest tests/test_evals.py -q`.
2. Run the full suite:
   `uv run pytest -q`.
3. Run style checks:
   `uv run ruff check .`.
4. Run type checking:
   `uv run ty check src`.
5. If a provider is configured, run the dataset once and then with a small repeat count, recording the provider and repeat count.
6. Review any provider trajectory variance before changing assertions.

Deliverable:

- Passing repository checks and a provider-backed evaluation result when available.

Gate:

- The full suite, Ruff, and type checking pass.
- Provider failures are reported as environment/provider availability issues, not misclassified as passing evaluations.

### Phase 7 — Stop for review

**Objective:** keep this change reviewable before expanding into policy, delegation, or context-map evaluations.

Review questions:

1. Are the five cases sufficient to establish tool selection and efficiency contracts?
2. Are any exact trajectory assertions too strict for valid provider behavior?
3. Does the missing-path case belong here or in the later tool-policy family?
4. Are custom evaluators necessary, or do the built-ins express the contracts adequately?
5. Should the event projection gain any additional bounded fields now, or should that wait for a demonstrated evaluator need?
6. Is the dataset suitable for a fast CI gate, or should live-provider repetition remain scheduled only?

No further evaluation families should be added until these decisions are reviewed.

## Acceptance criteria

The design is implemented when:

- the dedicated YAML dataset loads through `Dataset.from_file()`;
- every case runs in an isolated fixture workspace;
- successful cases assert response evidence, trajectory, arguments, event sequence, and budgets;
- the missing-path case asserts truthful failure handling without requiring a fabricated response format;
- the test suite covers at least one passing and one failing assertion with useful reasons;
- no evaluation case enables shell access or mutates the repository;
- `uv run pytest tests/test_evals.py -q` passes;
- `uv run pytest -q`, `uv run ruff check .`, and `uv run ty check src` pass;
- a configured provider can run the dataset through `corvid-harness-eval`.

## Risks and decisions

### Provider trajectory variance

A provider may use a different but valid sequence, especially for search tasks. The initial dataset intentionally chooses unambiguous prompts and exact trajectories. If valid variance appears, change the case contract deliberately; do not weaken all trajectory assertions globally.

### Output wording variance

Use required evidence and structured evaluators, not exact full-response matches. Exact output matching is reserved for deterministic unit tests.

### Event projection loss

`EvalTurn` intentionally exposes a bounded report projection. If a future evaluator needs information not present there, add the smallest safe field to `EvalEvent` and test its size/boundary behavior. Avoid making the evaluation report a second event store.

### Context-map side effects

The normal agent path includes context-map hooks. Cases should use fresh event stores and isolated workspaces so those side effects cannot leak between cases. Context-map quality itself is outside this design's scope.

## Future extensions

After this family is stable, add separate datasets for:

- duplicate and budget refusal;
- delegated-agent isolation;
- deferred skill loading;
- context-map evidence and provenance;
- compaction and long-history behavior.

Each family should preserve the same pattern: isolated fixtures, typed case inputs, bounded event projections, declarative Pydantic Evals assertions, and deterministic contract tests before live-provider repetition.
