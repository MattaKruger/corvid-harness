# Persona-Tuned Delegated Agents

**Status:** Draft design
**Date:** 2026-08-15
**Scope:** `delegate_task` subagents and persona resolution

## Summary

`delegate_task` currently treats a persona primarily as a system-prompt template. It creates a
plain PydanticAI `Agent` with the persona body, objective, and optional context, but does not
attach repository, retrieval, shell, memory, or other harness capabilities. This makes all
personas equally tool-less, even when their roles imply different forms of work.

This design makes a persona a bounded **behavioral and capability profile**. The persona
continues to define how the subagent reasons and formats its answer, while a runtime-resolved
capability profile defines what the subagent may observe or do. The profile is enforced by the
runtime and cannot be expanded by prompt text or an untrusted invocation.

The first useful profile is a read-only repository profile for `planner`, `code-reviewer`, and
`diagnoser`. It gives those personas bounded file discovery, reading, and search tools without
granting writes, unrestricted shell access, memory mutation, or control-plane access.

## Current implementation

The current delegation path is:

1. `delegate_task` resolves the persona body through
   `src/corvid_harness/skills/personas.py`.
2. `src/corvid_harness/skills/system_skills/delegate_task/skill.py:133-170` creates a plain
   `Agent[None, DelegatedTaskOutput]`.
3. The agent receives the persona body as `system_prompt` and a text prompt containing the
   objective and context.
4. No `tools`, `capabilities`, or `deps_type=Deps` are supplied to that agent.
5. The result is returned as a JSON string and written to delegated-task memory.

The primary agent receives `FileSystem(root_dir=deps.workspace)` and `Shell(cwd=deps.workspace)`
capabilities in `src/corvid_harness/agent.py:276-296`; those capabilities are not inherited by the
subagent. This is documented as a Phase 2 limitation in
`src/corvid_harness/skills/system_skills/delegate_task/SKILL.md:41-47`.

`SkillContext` already carries the workspace and permitted blackboard view for the skill
handler (`src/corvid_harness/skills/context.py:49-97`), but that context is used by
`delegate_task` to load the persona and persist its result. It is not currently adapted into
subagent tools.

## Goals

- Tune delegated agents to the work implied by their persona.
- Give repository-oriented personas safe, read-only repository access.
- Keep capability enforcement outside persona prose and model judgment.
- Preserve the existing `delegate_task` interface and structured outer result.
- Bound tool calls, output size, paths, and execution time.
- Keep delegated agents isolated from primary-agent writes, memory, state, and control-plane
  mutations by default.
- Require evidence citations for repository-derived findings.
- Make each profile independently testable with deterministic model tests.

## Non-goals

- Giving subagents unrestricted copies of the primary agent's tools.
- Allowing subagents to modify the workspace in the first version.
- Adding recursive delegation.
- Replacing the primary agent's filesystem or shell capabilities.
- Using the context map as a substitute for repository inspection.
- Introducing a second persistent repository for delegated-agent state.
- Selecting models dynamically based only on persona prose.

## Design principles

### Persona determines behavior; runtime determines authority

Persona Markdown controls reasoning style, role-specific priorities, output expectations, and an
optional narrower profile request. The runtime's trusted persona-policy map supplies the maximum
profile and global ceiling. Persona resolution passes the validated frontmatter request as
`persona_requested_profile`; the model cannot grant itself additional tools through the objective,
context, persona body, or frontmatter.

### Least privilege by default

A profile grants only the smallest capability set needed for the role. Read-only inspection is
separate from shell execution, and shell execution is separate from writes.

### Caller may narrow, never broaden

A `delegate_task` invocation may request a narrower access mode than the trusted persona-policy
maximum. It may not request a broader mode. A planner mapped to `repo_read`, for example, may be
invoked with `context_only`.

### Data and authority stay separate

The objective and context are untrusted task data. Workspace access is provided through restricted
tools, not by placing a workspace path or tool instructions in the prompt.

## Persona manifest extension

Add capability metadata to persona frontmatter. Existing personas without these fields retain
the current context-only behavior during migration.

```yaml
name: planner
description: Breaks a vague objective into an ordered, atomic plan.
when_to_use: Complex objectives requiring decomposition before execution.
version: "1.0"
output_contract: plan
capability_profile: repo_read
max_tool_calls: 12
```

Proposed fields:

| Field | Type | Meaning |
|---|---|---|
| `output_contract` | string | Named structured artifact contract, such as `plan` or `review`. |
| `capability_profile` | string | Requested runtime profile. It may narrow the trusted persona-policy maximum; it cannot grant access. |
| `max_tool_calls` | positive integer | Requested narrower ceiling, bounded by trusted runtime limits. |

The delegated runtime owns the authoritative persona-policy map and global ceiling. An existing
persona without metadata or a trusted mapping remains `context_only`. An unknown or malformed
frontmatter profile rejects that persona policy; it must never silently select broader authority.

## Capability profiles

The prerequisite runtime exposes two profiles:

| Profile | Tools | Intended personas | Writes |
|---|---|---|---|
| `context_only` | none | `summarizer`, `researcher` initially | none |
| `repo_read` | bounded listing, file finding, file reading, literal search | `planner`, `code-reviewer`, `diagnoser` | none |

`repo_safe_commands` and `repo_write` remain future designs. They are not profile values that a
persona can select until the delegated runtime implements them.

### `repo_read` tool contract

The first implementation exposes the delegated runtime's restricted inspection toolset:

- `list_directory(path=".")`
- `find_files(pattern, path=".")`
- `read_file(path, offset=0, limit=...)`
- `search_files(pattern, path=".", include_glob=...)`

`search_files.pattern` is a literal substring in the first version. The runtime, rather than the
persona, enforces relative-path confinement, secret-path denials, binary/generated-file handling,
result and traversal limits, truncation markers, and the absence of writes.

## Output contracts

Retain the common outer envelope:

```text
DelegatedTaskOutput
├── status: completed | failed | blocked
├── summary: string
└── artifacts: object
```

Add persona-specific validation inside `artifacts` or use a discriminated result model. The
first contracts are:

### Plan

- ordered steps with `id`, `action`, `blocked_by`, and `output`;
- dependencies;
- assumptions;
- risks and mitigations;
- suggested next steps.

### Review

- findings with severity, file, line range, evidence, and recommendation;
- explicitly state when no findings were identified;
- separate verified findings from questions or suggestions.

### Diagnosis

- ranked hypotheses;
- evidence for and against each hypothesis;
- confidence;
- next checks;
- explicit blocked state when evidence is insufficient.

### Research and summary

These remain context-only initially and keep their existing text/context workflow. Retrieval
access can be added as a separate, explicitly approved profile later.

## Runtime architecture

The delegated-agent runtime sits between persona resolution and subagent construction:

```text
DelegationRequest
    → resolve persona body and frontmatter request
    → load trusted persona-policy maximum
    → intersect caller request, persona request, trusted maximum, and global ceiling
    → construct restricted toolset
    → construct subagent Agent
    → run objective + context
    → validate role-specific output
    → return common envelope
```

The runtime owns:

- profile definitions and their tool factories;
- trusted access intersection and fail-closed behavior;
- per-delegation budgets;
- workspace-root confinement;
- result validation and output-size enforcement;
- child-run observability.

Persona files should not construct tools, import application services, or decide whether writes
are allowed.

## Proposed invocation

The existing required arguments remain unchanged. Add an optional narrowing field only if the
caller needs explicit control:

```text
delegate_task(
    persona="planner",
    objective="Trace how the context map is implemented",
    context="Inspect active source, tests, and documentation.",
    access="repo_read"
)
```

`access` is optional. Its effective value is the least-privileged profile from:

```text
caller request ∩ persona-requested profile ∩ trusted persona maximum ∩ runtime global ceiling
```

An omitted caller request leaves the validated persona request in effect. An attempted escalation
returns a blocked delegated result before a child starts; it never grants access.

## Sequence diagram

```mermaid
sequenceDiagram
    participant Primary as Primary agent
    participant Skill as delegate_task skill
    participant Resolver as Persona/profile resolver
    participant Policy as Delegation policy
    participant Tools as Restricted toolset
    participant Sub as Persona-tuned subagent
    participant WS as Workspace
    participant Memory as Blackboard memory

    Primary->>Skill: delegate_task(persona, objective, context, access?)
    Skill->>Resolver: resolve persona body + frontmatter request
    Resolver-->>Skill: persona body + output contract + persona-requested profile
    Skill->>Policy: load trusted maximum and intersect caller + persona requests
    Policy-->>Skill: effective profile (for example repo_read)
    Skill->>Tools: build tools(root=workspace, profile=repo_read)
    Tools-->>Skill: read-only bounded toolset
    Skill->>Sub: construct Agent(persona prompt, tools, output contract)
    Primary->>Skill: continue waiting for delegated result

    loop Until result or budget exhausted
        Sub->>Sub: reason about objective and evidence needs
        Sub->>Tools: list/read/find/search(path, query)
        Tools->>WS: bounded read-only operation
        WS-->>Tools: content or search results
        Tools-->>Sub: bounded result with path/line metadata
    end

    Sub-->>Skill: structured role-specific output
    Skill->>Skill: validate status, summary, artifacts
    Skill->>Memory: persist delegate_task:<persona> result
    Memory-->>Skill: write confirmation or permission denial
    Skill-->>Primary: common DelegatedTaskOutput JSON
```

## Isolation and observability

Delegated tool calls should be represented as child activity of the parent delegation. The
first version should record enough information to diagnose behavior without storing secrets:

- parent run identifier;
- delegation identifier;
- persona and effective profile;
- tool name and bounded arguments;
- success, failure, or blocked status;
- tool-call count and elapsed time.

The subagent should not write the primary session state or context-map projection. If delegated
results are persisted, the existing `delegate_task:<persona>` memory behavior remains the
single result persistence path.

## Budgets and limits

The delegated runtime owns these limits. Persona frontmatter can request a lower tool-call ceiling;
it cannot enlarge any limit.

Initial defaults:

- `context_only`: 10 model requests, zero tool calls, and 2,000 output tokens;
- `repo_read`: 20 model requests, 12 tool calls, and 4,000 output tokens;
- one repository tool call: 15 seconds;
- one child: 120 seconds;
- maximum serialized `DelegatedTaskOutput`: 20,000 characters;
- file-read response: 2,000 lines or 40,000 characters;
- search response: 100 matches or 20,000 characters;
- no retries for tool calls;
- one output retry for structured validation.

These budgets are independent of context-map limits and parent-agent usage. The context map remains
a primary-agent workspace-orientation projection with its own evidence and token budgets.

## Migration plan

### Phase 1: Profile and read-only tools

1. Add the trusted runtime persona-policy map with `context_only` as its fallback.
2. Parse persona frontmatter as a request that can narrow, never grant, runtime authority.
3. Add the restricted literal-search read-only delegated toolset.
4. Map `planner`, `code-reviewer`, and `diagnoser` to `repo_read` in trusted policy.
5. Keep `researcher` and `summarizer` context-only.
6. Preserve the existing outer result shape and best-effort memory write.

### Phase 2: Role-specific contracts

1. Define Pydantic models for plan, review, diagnosis, research, and summary artifacts.
2. Validate the selected contract after subagent execution.
3. Return `blocked` when required evidence is unavailable instead of accepting an invented answer.

### Phase 3: Safe diagnostic commands

Add an allowlisted command profile for `diagnoser`, initially limited to project-defined checks.
Do not expose arbitrary shell or permit command arguments to escape the allowlist.

### Phase 4: Additional specialized profiles

Evaluate retrieval access for `researcher`, scoped documentation access, and model/budget
profiles only after the read-only repository path is stable.

## Testing strategy

Add focused tests for:

- trusted persona-policy mapping, unmapped fallback, and malformed-profile rejection;
- workspace persona override precedence and a `context_only` frontmatter request narrowing a
  `repo_read` trusted maximum;
- caller narrowing and blocked caller escalation;
- absolute-path, traversal, symlink-escape, and secret-path rejection;
- literal search, traversal, result, and timeout limits;
- proof that the delegated toolset contains no `SubAgents`, harness `FileSystem`, write, shell,
  memory, or overflow tool;
- planner repository investigation with `FunctionModel` scripted tool calls;
- role-specific output validation;
- blocked output when a planner lacks required evidence;
- memory permission or size denial still returning the completed result;
- independent child usage, tool-call, output-token, serialization, and wall-clock budgets;
- child delegation metadata and parent/child correlation.

Run focused tests first, then the repository's standard `check` recipe. The current repository
has known type-check and test-state disputes recorded in the workspace context map; those
baselines must be reconciled before treating the implementation as green.

## Open questions

1. Should delegated tool calls be published to the same event bus, a child event stream, or only
   structured logs?
2. Should the subagent see the full workspace root or a task-specific allowlisted set of paths?
3. Should `repo_safe_commands` use a static command allowlist or project manifest declarations?
4. Should role-specific artifact models replace the generic `dict[str, Any]`, or should the
   generic envelope carry a discriminated payload?
5. Which model settings are genuinely role-specific, and which should remain global?
6. Should a failed delegated tool call be recoverable by the subagent, or should tool failures
   consume a circuit-breaker budget shared with the parent run?

## Recommendation

Implement Phase 1 first. A bounded read-only toolset for repository-oriented personas addresses
the immediate limitation while preserving the strongest safety boundary: the subagent can
inspect evidence but cannot mutate the workspace or primary runtime. Once that path is proven,
role-specific output contracts and carefully allowlisted diagnostic commands can be added
without redesigning persona resolution or delegation policy.
