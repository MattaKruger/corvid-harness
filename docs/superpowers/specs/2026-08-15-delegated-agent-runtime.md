# Delegated-Agent Runtime

**Status:** Draft prerequisite specification
**Date:** 2026-08-15
**Prerequisite for:** `docs/superpowers/specs/2026-08-15-persona-capability-profiles.md`
**Scope:** The runtime that constructs and executes delegated PydanticAI agents

## Summary

`delegate_task` already creates a separate, ordinary PydanticAI agent, but that agent is
currently tool-less. It receives a persona prompt plus objective and context, returns structured
output, and persists the result. It does not receive the primary agent's `Deps`, tools,
capabilities, filesystem, shell, retrieval, or control-plane hooks.

This specification defines the prerequisite runtime needed before persona-specific capability
profiles can be implemented. It establishes how a delegated agent receives an explicitly scoped
dependency object and toolset, how parent and child execution are isolated and observed, and how
budgets, cancellation, permissions, and recursion are handled.

The first implementation must support a **regular tool-enabled subagent with bounded read-only
repository access**. It must not copy the primary agent's unrestricted capability set. Fully
unrestricted nested agents are outside the first implementation and require a later explicit
security decision.

## Current implementation

The active delegation path is in
`src/corvid_harness/skills/system_skills/delegate_task/skill.py`:

- `execute()` validates `persona` and `objective` at lines 62-89.
- `_load_persona()` resolves the persona body at lines 121-130.
- `_run_subagent()` constructs a plain `Agent[None, DelegatedTaskOutput]` at lines 133-170.
- `_build_subagent_prompt()` passes only objective and context at lines 173-180.
- The result is serialized and written to `delegate_task:<persona>` memory at lines 97-118.

The current subagent construction is effectively:

```python
Agent(
    model,
    name="delegate_task_subagent",
    output_type=DelegatedTaskOutput,
    system_prompt=persona_template,
    retries={"output": 2},
)
```

It has no `tools`, no `deps_type`, and no delegated dependency instance.

The primary agent's capabilities are assembled separately in
`src/corvid_harness/agent.py:276-299`. That assembly includes filesystem and shell capabilities,
plus lifecycle, enforcement, stop-signal, circuit-breaker, and skill-catalog behavior. Those
capabilities must not be implicitly inherited by a child agent.

`SkillContext` is the skill-handler adapter over primary `Deps` at
`src/corvid_harness/skills/context.py:49-97`. It gives the `delegate_task` handler access to the
workspace and permitted blackboard view, but it is not itself a safe dependency object for an
unrestricted nested agent.

## Goals

- Construct a normal PydanticAI subagent with explicitly selected tools.
- Give the subagent a restricted dependency object rather than the primary `Deps` instance.
- Provide a first-class bounded read-only repository toolset.
- Keep workspace access confined to the configured workspace root.
- Prevent delegated agents from mutating the workspace, primary state, memory, event projections,
  context map, or control plane by default.
- Give each child execution explicit budgets, timeout, cancellation, and recursion limits.
- Preserve the existing `delegate_task` outer result and best-effort memory persistence.
- Correlate child execution with the parent for logging and diagnostics.
- Make the runtime usable by the later persona capability-profile specification.
- Keep the first implementation provider-neutral and testable with `FunctionModel`.

## Non-goals

- Giving a delegated agent every tool available to the primary agent.
- Enabling workspace writes in the first version.
- Exposing unrestricted shell execution in the first version.
- Sharing the primary `Deps` object with a child agent.
- Reusing `pydantic_ai_harness.subagents.SubAgents`, which forwards the parent dependency object.
- Reusing `pydantic_ai_harness.FileSystem`, whose public toolset includes write and edit tools.
- Adding durable overflow storage or `ToolOutputLimits` spill behavior for child output.
- Letting delegated agents recursively call `delegate_task` in the first version.
- Making delegated agents independent background workers.
- Creating a second durable repository for child-agent state.
- Solving persona-specific output contracts; that belongs to the dependent persona spec.
- Selecting a different model solely from persona prose.

## Terminology

- **Parent run:** The primary agent/tool execution that invokes `delegate_task`.
- **Child run:** One subagent execution created by `delegate_task`.
- **Delegation request:** The validated persona, objective, context, and optional caller narrowing
  for one child run.
- **Delegated dependencies:** A frozen, capability-scoped object supplied to the child agent.
- **Capability profile:** A member of the closed runtime profile lattice. The first version has
  only `context_only` and `repo_read`.
- **Trusted persona policy:** Runtime-owned configuration mapping a persona name to its maximum
  profile and limits. The resolved `DelegationPolicy` adds the optional
  `persona_requested_profile` parsed from that persona's frontmatter. The request may narrow
  access; it cannot grant it.
- **Effective capability set:** The least-privileged profile from caller-requested access,
  persona-requested access, trusted persona maximum, and global runtime ceiling.
- **Context-only child:** A child with no tools or external dependencies beyond its prompt.
- **Repository-read child:** A child with bounded read-only workspace inspection tools.

## Design principles

### Explicit construction

Every child agent is constructed through one delegated-agent runtime factory. The runtime takes
an explicit request and returns a child execution. No code path may silently reuse the primary
agent's full capability list.

### Separate dependencies from authority

A dependency object supplies access to approved services. It does not itself grant authority;
tool factories and policy objects define the allowed operations. The child never receives the
primary `Deps` object.

### Least privilege

The default child is context-only. Repository access is opt-in and read-only. Shell, retrieval,
memory, writes, and recursive delegation are separate capabilities that must be explicitly
approved in future profiles.

### Fail closed

Unknown profiles, invalid paths, invalid budgets, attempted escalation, and unsupported tool
requests must fail closed. They must not fall back to the primary agent's capabilities.

### Parent remains authoritative

The parent owns the delegation request, effective policy, cancellation, result persistence, and
final interpretation. The child cannot modify parent projections or policy.

### Trusted authority source

Persona body, frontmatter, objective, and context are untrusted task data. A runtime-owned policy
map supplies every persona maximum. The structured `capability_profile` frontmatter value becomes
`persona_requested_profile`, a fourth narrowing input. An absent mapping resolves to
`context_only`; an unknown or malformed configured or requested profile is rejected before a child
is created.

### Bounded evidence and work

Tools bound both their returned evidence and the filesystem work needed to produce it. The child
can cite paths and line numbers, but cannot consume an unbounded file, search result, directory
listing, traversal, or regular-expression evaluation.

## Runtime API

Introduce a small runtime-facing model layer. Exact module names may change during implementation,
but the boundaries are normative.

```python
class CapabilityProfile(StrEnum):
    context_only = "context_only"
    repo_read = "repo_read"


class DelegationRequest(BaseModel):
    persona: str
    objective: str
    context: str = ""
    access: CapabilityProfile | None = None  # caller narrowing only
```

```python
@dataclass(frozen=True, slots=True)
class DelegationPolicy:
    persona_maximum: CapabilityProfile
    persona_requested_profile: CapabilityProfile | None
    runtime_ceiling: CapabilityProfile


@dataclass(frozen=True, slots=True)
class DelegatedRunLimits:
    max_model_requests: int
    max_tool_calls: int
    timeout_seconds: float
    tool_timeout_seconds: float
    max_output_tokens: int
    max_serialized_output_chars: int
```

```python
@dataclass(frozen=True, slots=True)
class DelegatedDeps:
    workspace_root: Path | None
    run_id: str
    parent_run_id: str
    tool_policy: DelegatedToolPolicy
```

`DelegationPolicy` combines trusted runtime configuration with the validated
`persona_requested_profile` parsed by persona resolution. Profile resolution uses the explicit
two-member ordering `context_only < repo_read`; an absent caller or persona request imposes no
additional cap, and the effective profile is the least privileged supplied member of caller
request, persona request, persona maximum, and runtime ceiling.

`DelegatedDeps` contains only services needed by selected tools. It must not contain primary
`Deps`, an unrestricted blackboard facade, event projection mutators, or a callable back to the
parent agent. `DelegatedToolPolicy` owns the resolved root, static read-deny patterns, operation
limits, and the effective profile; it is not model-controlled.

The runtime factory should conceptually expose:

```python
async def run_delegated_agent(
    *,
    request: DelegationRequest,
    persona_template: str,
    model: Model,
    workspace: Path,
    parent_run_id: str,
    policy: DelegationPolicy,
    limits: DelegatedRunLimits,
    cancellation_token: CancellationToken | None = None,
) -> DelegatedTaskOutput: ...
```

The existing `execute()` function remains the public skill entrypoint. It resolves the persona,
loads its trusted policy mapping, constructs the request, calls this runtime, then performs result
serialization and best-effort memory persistence.

## Capability profiles for the prerequisite runtime

The first implementation exposes exactly two profiles:

| Profile | Tools | Workspace writes | Shell | Memory | Recursive delegation |
|---|---|---:|---:|---:|---:|
| `context_only` | none | no | no | no | no |
| `repo_read` | bounded listing, finding, reading, and literal search | no | no | no | no |

`context_only` is the compatibility default. `repo_safe_commands`, `repo_write`, and
`unrestricted` are future design names, not valid profile values. A request for any of them is a
policy denial. The later persona specification may request a runtime-defined profile and declare
an output contract, but the runtime remains the authority that constructs and enforces access.

## Read-only repository toolset

The first nontrivial toolset is `repo_read`:

- `list_directory(path=".")`
- `find_files(pattern, path=".")`
- `read_file(path, offset=0, limit=...)`
- `search_files(pattern, path=".", include_glob=...)`

`search_files.pattern` is a literal substring in the first implementation, not a regular
expression. This avoids model-supplied catastrophic-backtracking patterns. Glob filtering is
limited to the same bounded traversal as every other repository tool.

Every repository tool must:

1. Accept relative paths only and reject an absolute path or an input containing a `..` component.
2. Resolve the candidate and every traversed symlink, then require the resolved target to remain
   under the resolved workspace root.
3. Return canonical paths relative to that root.
4. Deny reading or discovering `.git`, `.git/**`, `.env`, `.env.*`, `*.pem`, `*.key`, and
   `**/secrets*`; the runtime may add repository-specific denied patterns. Provider configuration
   is never injected into the child. Arbitrary secrets embedded in ordinary source cannot be
   detected reliably.
5. Reject binary files and skip known generated artifacts according to the static tool policy.
6. Never write, delete, rename, chmod, or execute a path.
7. Bound each returned result and mark truncation explicitly: file reads stop at 2,000 lines or
   40,000 characters; search stops at 100 matches or 20,000 characters; directory and find
   results stop at 500 entries or 20,000 characters.
8. Bound work before result production: a literal search pattern or glob is at most 256
   characters; each traversal scans at most 10,000 entries and 10 MiB of file content; direct
   reads stream only until the line or character cap is reached; and each tool call has the
   configured per-tool timeout.

The subagent receives schemas that describe these limits. Prompt instructions alone are not an
enforcement mechanism.

## Dependency isolation

The child must not receive `Deps` directly. In particular, it must not inherit:

- the primary workspace filesystem capability with its original permissions;
- the primary shell capability;
- the primary blackboard facade;
- primary session state or context-map projection mutators;
- the primary skill registry and `delegate_task` tool;
- primary lifecycle hooks unless a later design explicitly adapts them;
- provider credentials or configuration unrelated to model construction.

The child may receive a restricted workspace root and immutable run metadata through
`DelegatedDeps`. Tool implementations may use that object to enforce the root and policy.

## PydanticAI construction constraints

The runtime constructs a direct `Agent[DelegatedDeps, DelegatedTaskOutput]` with the selected
plain `Tool` instances and `deps_type=DelegatedDeps`. Repository tools take
`RunContext[DelegatedDeps]`; terminal denials raise `ToolFailed`, while correctable argument
mistakes may raise `ModelRetry`.

The child runs with `UsageLimits(request_limit=..., tool_calls_limit=...,
output_tokens_limit=...)`, `retries={"tools": 0, "output": 1}`, and a per-tool `timeout`.
The runtime applies the child wall-clock limit outside the model with `asyncio.timeout` and passes
a supplied `CancellationToken` to `Agent.run`.

The generic harness `SubAgents` capability is excluded because it forwards parent `Deps` to a
child. The generic harness `FileSystem` capability is excluded because its public toolset includes
write and edit operations. `ToolOutputLimits` is not mounted in the first version: its default
spill store is durable child state and it does not bound the final structured agent output.

## Construction flow

The runtime must perform these stages in order:

1. Validate persona and objective.
2. Resolve persona body and its structured optional `capability_profile` frontmatter request using
   the existing workspace/bundled precedence.
3. Load the trusted policy mapping for the resolved persona. An absent mapping yields
   `context_only`; a malformed or unknown configured or requested profile is rejected.
4. Validate optional caller narrowing and resolve the effective profile through the closed profile
   lattice: caller request, persona request, trusted maximum, and runtime ceiling. Neither caller
   nor persona can broaden trusted authority.
5. Create a child run identifier and validate limits.
6. Build `DelegatedDeps` with only approved services.
7. Build the selected direct toolset.
8. Construct the PydanticAI child agent with the persona prompt, output type, tools, and child
   dependency type.
9. Run objective and context under independent child budgets, per-tool timeouts, wall-clock
   timeout, and cancellation propagation.
10. Validate the output envelope, enforce its token and serialized-size limits, and return either
    a complete `DelegatedTaskOutput` or an explicit failed/blocked result.
11. Emit sanitized child completion metadata.
12. Return to `execute()`, which performs best-effort result persistence.

## Sequence diagram

```mermaid
sequenceDiagram
    participant Parent as Primary agent
    participant Skill as delegate_task.execute
    participant Runtime as Delegated-agent runtime
    participant Policy as Profile/policy resolver
    participant Tools as Restricted tool factory
    participant Child as Child PydanticAI Agent
    participant Workspace as Workspace
    participant Memory as Blackboard memory

    Parent->>Skill: delegate_task(persona, objective, context, access?)
    Skill->>Skill: validate required arguments and resolve persona body
    Skill->>Runtime: request + persona body + trusted policy + parent run ID
    Runtime->>Policy: validate narrowing and resolve the closed profile lattice
    Policy-->>Runtime: effective profile + validated limits
    Runtime->>Tools: build direct tools(profile, workspace root)
    Tools-->>Runtime: isolated toolset + DelegatedDeps
    Runtime->>Child: construct Agent(tools, deps_type, output type)

    loop Child execution
        Child->>Child: reason about objective
        Child->>Tools: invoke bounded repository tool
        Tools->>Workspace: validate confined path and read
        Workspace-->>Tools: bounded content/result
        Tools-->>Child: result with relative path/line metadata
    end

    Child-->>Runtime: structured output or failure
    Runtime->>Runtime: enforce timeout, budgets, cancellation, output envelope
    Runtime-->>Skill: DelegatedTaskOutput + child metadata
    Skill->>Memory: write delegate_task:<persona>
    Memory-->>Skill: confirmation or permission denial
    Skill-->>Parent: serialized delegated result
```

## Budgets, timeout, and cancellation

Child accounting is independent of parent accounting. The runtime must not pass parent `usage`
into the child or reset parent limits. It must log child usage under the parent correlation ID. A
future feature may reserve a parent budget before delegation, but that policy is out of scope.

`DelegatedRunLimits` maps directly to PydanticAI `UsageLimits`: `max_model_requests` to
`request_limit`, `max_tool_calls` to `tool_calls_limit`, and `max_output_tokens` to
`output_tokens_limit`. The runtime also enforces the serialized `DelegatedTaskOutput` cap after
validation. It must never truncate a structured output into invalid JSON; one output retry is
allowed, then an oversized result is `failed`.

Initial limits:

- `context_only`: 10 model requests and 2,000 output tokens;
- `repo_read`: 20 model requests, 12 tool calls, and 4,000 output tokens;
- one tool call: 15 seconds;
- one child: 120 seconds;
- serialized child envelope: 20,000 characters;
- file, search, directory, and traversal limits: the values in the repository-tool contract;
- tool-call retries: zero;
- output validation retries: one.

The runtime enforces the child wall-clock timeout with `asyncio.timeout`. It propagates a supplied
PydanticAI `CancellationToken` to `Agent.run`; parent task cancellation must also cancel the child
await and must be re-raised. Cancellation must not become a completed, failed, or blocked result.
Tool implementations must avoid uninterruptible work; literal search and bounded traversal are
part of that requirement.

## Failure semantics

The runtime distinguishes these cases:

- **Invalid request or trusted configuration:** missing persona/objective, malformed limits, or an
  unknown configured profile raises a validation error before child creation.
- **Policy denial:** a caller requests broader access than permitted. Return a `blocked`
  `DelegatedTaskOutput` without starting a child.
- **Tool denial or definitive tool failure:** raise `ToolFailed` so the child sees an explicit
  failed tool result; tool retries remain zero.
- **Model or output-validation failure:** return `failed` with bounded diagnostic metadata, never
  `completed`.
- **Budget exhaustion or timeout:** return `blocked` with the exhausted limit identified.
- **Cancellation:** re-raise cancellation to the parent runtime; do not serialize a result.
- **Memory denial or size rejection:** log the persistence failure and return the already-complete
  delegated result. Persistence is best effort and cannot discard it.

No failure path may select a broader profile or fall back to unrestricted tools.

## Observability and event boundaries

Child activity needs parent/child correlation without mutating primary projections by accident.
The first implementation may use structured logging if event integration is not yet available.
Each record must include `parent_run_id`, `child_run_id`, persona name, effective profile, model
label without secrets, tool name, tool-call count, elapsed time, and terminal status.

Tool-argument logging is a fixed whitelist: relative path, bounded literal search text or glob,
offset, requested limit, returned count, and truncation flag. It must cap every string at 256
characters and must never log objective/context text, file contents, absolute paths, provider
configuration, or rejected secret-path values.

If child events are later published to the event bus, they must have explicit child scope. They
must not be interpreted as primary session events by the context-map projection, circuit breaker,
or session-state projections unless that behavior is deliberately designed.

## Security requirements

The runtime treats persona files, frontmatter, objectives, contexts, and model outputs as
untrusted authority inputs. The runtime does not inject secrets into the child prompt or tool
results; callers remain responsible for sensitive material supplied in `context`.

Required protections:

- trusted runtime configuration, rather than persona Markdown, supplies every maximum profile;
- validated persona frontmatter and caller-supplied access can narrow but cannot broaden authority;
- tool permissions are runtime data, not prompt instructions;
- paths and symlinks are confined after canonical resolution;
- static secret-path denies and result/work limits are enforced before model-visible output;
- writes, shell, memory, retrieval, and recursive delegation are absent from both first-version
  profiles;
- child cancellation and timeout are enforced outside the model;
- unknown profile names fail closed;
- no child tool or overflow store creates durable state.

## Compatibility

The existing public `delegate_task` call with only `persona` and `objective` continues to work.
During migration:

- an unmapped persona and missing profile metadata resolve to `context_only`;
- existing persona bodies remain valid;
- existing `DelegatedTaskOutput` remains the outer result type;
- existing best-effort memory persistence remains, including a non-fatal persistence size denial;
- `use_mock` remains available for deterministic compatibility tests, but it exercises the same
  policy-resolution and tool-construction path;
- no future profile name is exposed merely for compatibility.

## Testing strategy

Add tests before enabling persona profiles:

### Construction and isolation

- child construction uses `DelegatedDeps`, never primary `Deps` or harness `SubAgents`;
- context-only children receive no tools;
- repository-read children receive only the four approved read tools;
- no harness `FileSystem`, write, shell, memory, skill-catalog, recursive-delegation, or overflow
  tool is present;
- parent and child run identifiers are distinct and correlated;
- child tool calls cannot mutate parent state or projections.

### Workspace confinement and bounded work

- relative paths read within the root; absolute paths and `..` components are rejected;
- symlink containment is enforced for paths and every traversal entry;
- returned paths are workspace-relative;
- static secret-path denies apply to direct reads and recursive discovery;
- literal search, file, find, and directory result caps are explicit and tested;
- traversal entry and byte caps stop unbounded work before output is produced;
- truncation is visible to the child.

### Policy and budgets

- only the two closed profile values are accepted;
- a trusted persona policy map determines maximum access and carries the parsed persona request;
- a `context_only` persona request narrows a `repo_read` trusted maximum;
- caller narrowing works and caller escalation returns `blocked` without child creation;
- request, tool-call, output-token, serialized-envelope, per-tool, and child wall-clock limits
  are enforced;
- child accounting is independent of parent usage;
- cancellation propagates and is re-raised;
- no fallback profile is selected after failure.

### Result and persistence

- structured child output reaches the existing envelope;
- model failures and oversized structured output are not reported as completed;
- cancellation remains distinguishable;
- memory permission and size denial still return the result;
- child metadata is sanitized and correlated;
- `FunctionModel` tests explicitly script tool calls, policy denials, retries, and failures;
- `TestModel` or the existing `use_mock` seam covers only deterministic compatibility output.

Run focused delegated-runtime tests first, then the repository's standard `check` recipe. Existing
workspace notes identify unresolved test and type-check baselines; those must be reconciled before
using a full-suite pass as evidence that this feature is complete.

## Relationship to the persona capability-profile specification

This runtime is the prerequisite layer. The persona specification may add `output_contract`, a
requested `capability_profile`, a narrower tool budget, and role-specific structured artifact
validation. It cannot declare authority.

The runtime owns a trusted persona-policy map. That map supplies each persona maximum profile and
the global ceiling. Persona resolution validates frontmatter into `persona_requested_profile`,
which is included with optional caller access in the effective minimum. Existing or unmapped
personas resolve to `context_only`. An unknown profile in trusted configuration or persona
frontmatter is an error.

The dependency direction is:

```text
persona body and frontmatter
    → requested behavior and persona-requested narrowing
caller access request
    → optional caller narrowing
trusted persona-policy map + runtime ceiling
    → delegated-agent runtime
    → isolated child Agent + approved tools
```

The runtime must not parse persona prose to discover permissions or allow a persona body to
construct tools. The persona specification must use this runtime rather than attaching arbitrary
tools from Markdown.

## Open questions

1. Should child tool calls be represented as ordinary event-log entries with child scope, or as
   structured logs until a child-event model exists?
2. Should `repo_read` receive the full workspace root or a task-specific path allowlist?
3. Should a future write-capable child require explicit human approval per operation, per run, or
   per profile?
4. Should a later safe-command profile use a static allowlist or project-defined command
   manifests?

## Recommendation

Implement the `context_only` and `repo_read` paths first, with a trusted persona-policy map,
dedicated `DelegatedDeps`, direct PydanticAI `Tool` instances, and isolated read-only tools. Keep
literal search, static secret-path denies, bounded traversal, independent child usage, and
best-effort persistence in this first cut. Shell, writes, retrieval, memory, recursive delegation,
and durable child storage remain explicit future features.
