# Pydantic AI grounding for an event-derived advisor

## Conclusion

The advisor design in [the integration spike](20260821-advisor-integration-spike.md) remains the right Pydantic AI shape. Run the reviewer programmatically after the primary run with a dedicated `Agent`, structured `AdvisorReviewBatch` output, no function tools, no toolsets, and no capabilities. Give it a bounded serialization of primary events as input and publish its validated result through Corvid Harness's event bus.

`fast_probe` belongs to the primary agent's deferred skill catalog. It does not belong to the advisor's capability surface.

## Framework facts

Pydantic AI agents compose instructions, function tools and toolsets, structured output, dependencies, model settings, and capabilities. Capabilities can contribute tools, lifecycle hooks, instructions, and model settings. An agent constructed without tools, toolsets, or capabilities has none of those execution surfaces.

- Official agent documentation: [Agents](https://pydantic.dev/docs/ai/core-concepts/agent/)
- Official capability documentation: [Capabilities](https://pydantic.dev/docs/ai/capabilities/overview/)
- Installed Pydantic AI 2.27.0: `.venv/lib/python3.14/site-packages/pydantic_ai/capabilities/capability.py:29-127`

A Pydantic `output_type` is the right boundary for advisor findings. It validates the model's completed result without granting the model a callable function tool. The review batch should include bounded findings and source-event IDs; Corvid Harness then applies deterministic provenance, size, and deduplication validation before it publishes the event.

- Official guidance: [Agents, structured output](https://pydantic.dev/docs/ai/core-concepts/agent/#introduction)
- Installed interface: `.venv/lib/python3.14/site-packages/pydantic_ai/agent/abstract.py:1280-1423`

The advisor is a programmatic hand-off, rather than agent delegation. Application code completes the primary run, selects the bounded event evidence, calls the advisor, and consumes its structured result. Pydantic AI documents programmatic hand-off as application-controlled sequencing between agents; this preserves the spike's next-turn delivery and avoids live transcript mutation.

- Official guidance: [Multi-agent applications, programmatic agent hand-off](https://pydantic.dev/docs/ai/guides/multi-agent-applications/#programmatic-agent-hand-off)

## Why `build_agent()` is unsuitable

Corvid Harness's primary constructor always adds the `FileSystem` capability, may add `Shell`, and adds `SkillCatalog` whenever skills are discovered: [`agent.py:421-442`](../src/corvid_harness/agent.py#L421-L442). `SkillCatalog` constructs its deferred bundle from every auto-invokable skill: [`capability.py:73-92`](../src/corvid_harness/skills/capability.py#L73-L92), [`registry.py:194-207`](../src/corvid_harness/skills/registry.py#L194-L207).

Pydantic AI deferred capabilities hide their instructions and owned tools until `load_capability` succeeds. They are still part of the agent's capability configuration and become visible on later requests. This supports progressive disclosure for the primary agent. It does not provide a confinement boundary for an advisor constructed with the same catalog.

- Official guidance: [Capabilities on demand](https://pydantic.dev/docs/ai/capabilities/on-demand/)
- Corvid Harness skill capability: [`capability.py:73-92`](../src/corvid_harness/skills/capability.py#L73-L92)

Using `build_agent(..., include_shell=False)` removes only shell access. It leaves filesystem and deferred-skill capabilities installed. An advisor must therefore use a separate constructor rather than a `build_agent()` flag combination.

## Fast-probe boundary

`fast_probe` is declared `auto_invokable: true`: [`fast_probe/SKILL.md:8-45`](../src/corvid_harness/skills/system_skills/fast_probe/SKILL.md#L8-L45). Its modes have different authority:

- `syntax` only parses a supplied string: [`skill.py:104-124`](../src/corvid_harness/skills/system_skills/fast_probe/skill.py#L104-L124).
- `import_resolve` can import an installed module to inspect an exported name: [`skill.py:197-214`](../src/corvid_harness/skills/system_skills/fast_probe/skill.py#L197-L214).
- `type_check` creates a workspace file and invokes `uv run ty check`: [`skill.py:248-281`](../src/corvid_harness/skills/system_skills/fast_probe/skill.py#L248-L281).
- `test` overwrites a workspace file temporarily and invokes pytest: [`skill.py:288-331`](../src/corvid_harness/skills/system_skills/fast_probe/skill.py#L288-L331).

The manifest's `state: read_only` permission limits the skill's blackboard view. It does not restrict direct workspace access, which `SkillContext` provides: [`context.py:58-97`](../src/corvid_harness/skills/context.py#L58-L97).

The advisor may recommend that the next primary turn run an appropriate check. That preserves the spike's rule that advisory text does not itself execute tools or mutate state. The advisor must not invoke `fast_probe` directly.

## Recommended construction and verification

Use a narrow standalone agent, conceptually:

```python
advisor = Agent[[0mNone, AdvisorReviewBatch](
    model,
    name="advisor_review",
    output_type=AdvisorReviewBatch,
    instructions=ADVISOR_REVIEW_INSTRUCTIONS,
    retries={"tools": 0, "output": 1},
)

result = await advisor.run(
    bounded_event_evidence,
    usage_limits=UsageLimits(request_limit=1, tool_calls_limit=0),
)
```

The implementation must omit `capabilities=`, `toolsets=`, and tool decorators. It should use fresh, reviewer-specific input rather than sharing the primary transcript. The `AdvisorReview` module owns event selection and result validation; `agent.py` only schedules it after the completed primary run.

Test the boundary with `TestModel` or `FunctionModel`. Pydantic AI exposes the final `ModelRequestParameters` through `TestModel.last_model_request_parameters`, including the available function tools. Assert that `function_tools == []`, then use a `FunctionModel` to return a valid review batch and assert that publication occurs once after deterministic validation.

- Official guidance: [Unit testing](https://pydantic.dev/docs/ai/guides/testing/)
- Installed `TestModel` implementation: `.venv/lib/python3.14/site-packages/pydantic_ai/models/test.py:62-97,192-219`

## Consequence for the spike

Keep the current staged recommendation: evaluator experiment first, then event-derived review. Add one implementation constraint to the spike: the advisor receives no Corvid Harness primary capabilities, including `SkillCatalog` and `fast_probe`.

## Orchestrator comparison

### Pydantic AI Harness `Advisor`

Defer this capability. It installs an always-visible `advisor` tool on the executor, and the executor decides when to call it during its own model request. The consultation pauses executor streaming, then returns advice to the active executor. Native execution receives the full executor transcript, including system instructions, tool definitions, earlier turns, results, and text already produced in the current response. The local fallback can receive completed executor history and shares the parent run's usage limits.

Those semantics serve live consultation. They conflict with this spike's post-run review lane: bounded event evidence, no primary transcript transfer, one immutable review event, advisor failure isolation, and next-turn delivery. The local fallback does construct a separate advisor agent with no inherited tools, but the primary still owns an executable advisor tool and chooses when to call it.

- Official guidance: [Pydantic AI Harness Advisor](https://pydantic.dev/docs/ai/harness/advisor/)
- Installed implementation: `.venv/lib/python3.14/site-packages/pydantic_ai_harness/advisor/_capability.py:21-187`

### `pydantic_graph`

Defer graph control until Corvid Harness has a session coordinator. A graph would express primary turn, event selection, review, publication, and continuation as typed states and transitions. The current design has one unconditional post-run review operation, while the event log already owns replay and projection state. Adding a graph now would create a second state model across `agent.py`, the REPL, and the TUI without removing an existing coordination problem.

Adopt a graph when advisor delivery gains explicit branches, resumable continuations, human approval, concurrent reviews, or recovery states that belong in one session coordinator. That is also the point at which the spike's deferred live-steering work becomes relevant.

- Official guidance: [Pydantic Graphs](https://pydantic.dev/docs/ai/graph/graph/)

### Direct programmatic hand-off

Use this for the first implementation. Application code runs the primary turn to completion, selects a bounded event range, calls the dedicated tool-free reviewer, validates its structured result, and publishes `AdvisorReviewRecorded`. The next primary request renders the projection. This is Pydantic AI's application-controlled sequencing model, and it preserves the spike's event-derived source of truth.

- Official guidance: [Pydantic AI multi-agent applications, programmatic hand-off](https://pydantic.dev/docs/ai/guides/multi-agent-applications/#programmatic-agent-hand-off)
