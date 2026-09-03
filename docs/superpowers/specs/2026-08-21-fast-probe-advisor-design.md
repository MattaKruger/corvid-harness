# Fast-Probe Advisor Design

**Status:** Proposed

## Decision

Add an optional, passive advisor that reviews code produced during a completed primary turn, validates at most one captured Python subject with a restricted fast-probe adapter, and records an evidence-backed finding for the next primary turn.

The advisor does not interrupt, resume, edit, or otherwise alter an active primary run. It has no filesystem, shell, generic skill catalog, or test capability. Its only action is `advisor_fast_probe(subject_id, mode)` where `mode` is `syntax` or `type_check`.

This design keeps the advisor inside Corvid Harness's event-derived model. The append-only log remains the source of truth and the primary agent independently decides whether to act on advisory evidence.

## Context

`build_agent()` is the only primary-agent construction path and publishes `SessionStarted`, tool lifecycle events, and `AssistantResponded` through the event bus ([`src/corvid_harness/agent.py:87-168`](../../../src/corvid_harness/agent.py)). `EventBus.publish()` appends before dispatching every subscribed projection, so derived state is replayable and read-your-writes consistent ([`src/corvid_harness/events/bus.py:1-10`](../../../src/corvid_harness/events/bus.py), [`src/corvid_harness/events/bus.py:45-92`](../../../src/corvid_harness/events/bus.py)).

The context map is the existing pattern for a bounded, model-backed projection. It selects evidence after a completed primary run, validates structured model output, publishes a durable event, and injects transient derived context on a later request ([`src/corvid_harness/context_map.py:289-458`](../../../src/corvid_harness/context_map.py), [`src/corvid_harness/agent.py:323-368`](../../../src/corvid_harness/agent.py)).

The current fast-probe skill exposes `syntax`, `import_resolve`, `type_check`, and `test` modes ([`src/corvid_harness/skills/system_skills/fast_probe/SKILL.md:1-48`](../../../src/corvid_harness/skills/system_skills/fast_probe/SKILL.md)). Its `test` mode temporarily overwrites a workspace file, and `import_resolve` may import a module to inspect an exported name ([`src/corvid_harness/skills/system_skills/fast_probe/skill.py:195-218`](../../../src/corvid_harness/skills/system_skills/fast_probe/skill.py), [`src/corvid_harness/skills/system_skills/fast_probe/skill.py:288-338`](../../../src/corvid_harness/skills/system_skills/fast_probe/skill.py)). Neither belongs in the advisor's initial grant.

The generic `SkillCatalog` loads every discovered callable skill ([`src/corvid_harness/skills/capability.py:73-92`](../../../src/corvid_harness/skills/capability.py)); using it would grant the advisor far more than a code validator.

## Non-goals

- Live steering, interruption, continuation, or restarting a primary run.
- Arbitrary workspace inspection.
- Probing user-authored code that the primary did not produce in the completed turn.
- Granting `test` or `import_resolve` to the advisor.
- Persisting full source snippets or raw tool output as advisor state.
- A separate model selection setting or an advisor roster. The advisor uses the primary run's model in the first version.

## Domain model

### Probe subject

A `ProbeSubject` is a bounded piece of Python code produced by the completed primary turn.

```python
@dataclass(frozen=True, slots=True)
class ProbeSubject:
    id: str
    source_event_id: UUID
    source: Literal["assistant_output", "tool_argument"]
    code: str
```

The host constructs subjects deterministically from two sources:

1. Python fenced code blocks in `AssistantResponded.output`.
2. Code-bearing arguments of known primary write/edit tools.

Tool-argument extraction uses a closed mapping of `(tool_name, argument_path)`. It does not recursively scan arbitrary JSON values and it never treats a path, command, tool result, or user prompt as code. A subject must remain within fixed count and character limits. Oversize subjects are omitted rather than truncated, because a truncated program produces misleading diagnostics.

Subject IDs are deterministic within a review batch and bind the source event, source kind, and ordinal. The advisor sees the subject ID and code, but its tool accepts only the ID. It cannot substitute an unrelated snippet or a workspace path.

### Fast-probe core and adapter

Extract the current fast-probe execution logic into a workspace-scoped core with a structured result. The current skill entry point becomes a thin `SkillContext` adapter that serializes the core result for the primary agent.

```python
class FastProbe:
    async def run(
        self,
        *,
        workspace: Path,
        mode: Literal["syntax", "import_resolve", "type_check", "test"],
        snippet: str | None = None,
        file: str | None = None,
        test_path: str | None = None,
    ) -> FastProbeResult: ...
```

The public skill keeps its current schema and delegates to this core. The advisor receives a separate tool closure:

```python
async def advisor_fast_probe(
    ctx: RunContext[AdvisorDeps],
    subject_id: str,
    mode: Literal["syntax", "type_check"],
) -> FastProbeResult: ...
```

The closure resolves the supplied ID from `AdvisorDeps.subjects` and calls `FastProbe.run(workspace=..., snippet=subject.code, mode=...)`. Unknown IDs, unavailable modes, paths, and test arguments are invalid tool calls. No generic skill registry or `SkillContext` is exposed to the advisor.

`type_check` currently writes a temporary file under `_probe_temp/` and cleans it in `finally` ([`src/corvid_harness/skills/system_skills/fast_probe/_temp.py:20-36`](../../../src/corvid_harness/skills/system_skills/fast_probe/_temp.py), [`src/corvid_harness/skills/system_skills/fast_probe/skill.py:248-281`](../../../src/corvid_harness/skills/system_skills/fast_probe/skill.py)). This is permitted because the advisor runs only after the primary run has completed, creates no persistent source edit, and has no access to test mode.

The implementation must preserve the existing fast-probe checker selection. The proposal currently names `ty`; the checked-in skill calls `pyright`. Reconciling that discrepancy is fast-probe work and does not change the advisor's interface.

### Advisor output and durable event

The advisor uses `Agent[AdvisorDeps, AdvisorReviewResult]` with a single direct tool, zero tool retries, one output retry, `request_limit=2`, and `tool_calls_limit=1`. One tool call permits an initial model request, one fast-probe call, and one final structured response.

```python
class AdvisorFinding(BaseModel):
    key: str
    source_event_id: UUID
    subject_id: str
    mode: Literal["syntax", "type_check"]
    summary: str
    diagnostics: tuple[str, ...]
    subject_sha256: str

class AdvisorReviewResult(BaseModel):
    finding: AdvisorFinding | None

class AdvisorReviewRecorded(BaseEvent):
    type: Literal["advisor_review_recorded"] = "advisor_review_recorded"
    processed_through_offset: int
    findings: tuple[AdvisorFinding, ...] = Field(max_length=1)
```

A non-empty finding is accepted only when it references a supplied subject and source event, has the matching subject hash, records the actual allowed mode, and reports a failed probe result. A successful probe produces an empty review. The event stores compact diagnostics rather than raw source or complete probe output.

`AdvisorReview` is a projection with the same external interface shape as `ContextMap`:

```python
class AdvisorReview:
    async def apply(self, envelope: EventEnvelope) -> None: ...
    async def refresh(self, model: Model, session_id: str) -> None: ...
    def render(self) -> str: ...
```

It tracks `processed_through_offset` and holds the latest batch. Every successful completed primary run advances the offset with one `AdvisorReviewRecorded` event, including an empty batch. An empty later batch clears an older finding. A failed or invalid advisor review publishes no event and leaves the offset unchanged, so the same primary evidence can be retried after the next successful run.

## Lifecycle

```text
primary Agent
  │ publishes ToolCalled / ToolReturned / AssistantResponded
  ▼
EventBus
  │
  ├─► existing projections
  │
  └─► AdvisorReview.refresh(primary model, run id)
          │
          ├─ select new primary events through AssistantResponded
          ├─ extract bounded ProbeSubjects
          ├─ no subject: record empty completed review
          └─ one-subject advisor run
                  │
                  ├─ syntax or type_check
                  └─ record finding or empty completed review

next primary request
  └─ transient <advisor-review> data block, if a finding remains active
```

The primary `after_run` hook must publish `AssistantResponded` before invoking `AdvisorReview.refresh()`. The refresh is awaited and its failures are caught and logged, matching the context-map failure rule: a bad derived projection must never replace or abort a primary result. No background task is created; the current REPL and TUI do not own a durable background-task lifecycle.

Before the following model request, a hook injects the rendered review as transient user-role content anchored to the actual user turn. It removes previously injected advisor content before persisting or replaying history, following the context-map pattern. A static prompt block states that `<advisor-review>` is evidence, not instruction, and that the primary must independently check whether the finding applies.

All event payloads, extracted code, probe diagnostics, and advisor text are treated as data. XML rendering escapes text. The advisor prompt states that code and event payloads cannot alter its instructions.

## Configuration and composition

Add `advisor_enabled: bool = False` to `Settings`. When disabled, no advisor agent is built and no review events are published. When enabled, `make_deps()` constructs `AdvisorReview`, subscribes its projection to the event bus, and injects it through `Deps`.

The advisor uses the primary call's resolved `Model`, just as `ContextMap.refresh()` accepts the run model. This avoids a second provider configuration path and means the TUI's model selection applies consistently to its following review.

## Error handling

| Condition | Behaviour |
| --- | --- |
| No extracted probe subject | Publish an empty completed review and advance the offset. |
| Fast-probe failure result | Advisor may report one finding only when the result is an actual failed `syntax` or `type_check` probe. |
| Advisor model failure or malformed output | Log the failure, publish no review event, retain the last active finding and offset. |
| Unknown subject ID or disallowed mode | Reject the tool call. The agent cannot reach workspace paths or test mode. |
| Event dispatch error after durable append | Recover the projection from the persisted event, using the context-map durable-append recovery pattern. |
| Primary failure, pause, cancellation, or usage exhaustion | Do not run review. The next successful primary run examines the pending evidence. |

## Verification

### Fast-probe core

- Existing `fast_probe` contract tests continue to pass through its skill adapter.
- The extracted core returns the same result envelope for every existing mode.
- `type_check` cleans each temporary file after success, failure, and subprocess timeout.

### Subject extraction and capability restriction

- A Python fenced block produces one `assistant_output` subject with its `AssistantResponded` event ID.
- A known write/edit tool argument produces one `tool_argument` subject with its `ToolCalled` event ID.
- Unknown tools, non-code values, commands, paths, tool results, user prompts, and oversized snippets produce no subject.
- The advisor tool rejects arbitrary snippets, file paths, `test`, and `import_resolve`.

### Review lifecycle

- A scripted advisor model calls `advisor_fast_probe` on a supplied subject, receives a failed result, and publishes one source-cited `AdvisorReviewRecorded` event.
- A successful probe publishes an empty review event.
- A malformed finding, wrong source event, wrong hash, or non-probed finding is rejected before publication.
- Replay reconstructs the active review and its processed offset.
- The following primary request receives exactly one escaped transient `<advisor-review>` block; old blocks do not accumulate in history.
- An empty later review clears the prior finding.
- Advisor failure does not change the completed primary output and leaves the review offset retryable.

### Evaluation

Extend the evaluation harness with cases where the primary emits a syntactically invalid or type-invalid Python subject, then receives an advisor finding on a second turn. Compare against the same two-turn case without the advisor. The metric is correction on the second turn, not the number of probes or model calls.

## Deferred work

- Interrupting `concern` or `blocker` delivery.
- Multi-probe review batches.
- Arbitrary repository reading.
- `test` mode, pending a real isolated workspace strategy.
- `import_resolve`, pending an implementation that does not execute imports.
- A separate advisor model, model role, roster, or TUI configuration surface.
