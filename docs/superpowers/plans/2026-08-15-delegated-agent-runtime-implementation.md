# Delegated-Agent Runtime Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `delegate_task`'s tool-less child with a direct, dependency-isolated PydanticAI runtime that supports `context_only` and bounded `repo_read` children.

**Architecture:** Put the immutable policy models, profile resolver, child runner, and common `DelegatedTaskOutput` in `skills/delegation.py`. Put filesystem authority in `skills/delegated_repo.py`, whose four direct `Tool` instances receive only `DelegatedDeps`. `delegate_task` remains the public entrypoint: it resolves persona metadata, obtains trusted policy, calls the runtime, and persists its existing outer JSON result best-effort.

**Tech Stack:** Python 3.14, Pydantic v2, PydanticAI 2.27, `asyncio`, `pathlib`, `pytest`, `pytest-asyncio`, `FunctionModel`.

**Spec:**
- `docs/superpowers/specs/2026-08-15-delegated-agent-runtime.md`
- `docs/superpowers/specs/2026-08-15-persona-capability-profiles.md`

## Global Constraints

- Build a direct `Agent[DelegatedDeps, DelegatedTaskOutput]`; do not use harness `SubAgents`, harness `FileSystem`, or `ToolOutputLimits`.
- The only valid profiles are `context_only` and `repo_read`; every unknown value fails closed.
- Resolve effective access as the minimum of caller access, `persona_requested_profile`, trusted persona maximum, and runtime ceiling. An absent caller or persona request adds no cap.
- The initial trusted persona map is empty. Every production persona remains `context_only` until the follow-up persona implementation assigns a trusted maximum.
- Expose only `list_directory`, `find_files`, `read_file`, and literal `search_files` to `repo_read`. The child receives no shell, memory, retrieval, skill catalog, primary hooks, primary `Deps`, or delegated task tool.
- Paths are relative only; reject absolute paths and any `..` component before resolving. Resolve symlinks and require their canonical target to stay inside the canonical workspace root.
- Deny `.git`, `.git/**`, `.env`, `.env.*`, `*.pem`, `*.key`, and `**/secrets*` for direct reads and recursive discovery.
- Repository tools cap results at: file reads 2,000 lines or 40,000 characters; search 100 matches or 20,000 characters; find/list 500 entries or 20,000 characters. Cap literal pattern and glob length at 256 characters, traversal at 10,000 entries and 10 MiB, and each tool at 15 seconds.
- Child limits are independent from parent usage: `context_only` gets 10 requests, zero tools, and 2,000 output tokens; `repo_read` gets 20 requests, 12 tools, and 4,000 output tokens. Every child has a 120-second wall-clock limit and a 20,000-character serialized output limit.
- Configure PydanticAI with `UsageLimits`, `retries={"tools": 0, "output": 1}`, per-tool `timeout=15`, and outer `asyncio.timeout(120)`. Propagate `CancellationToken` and never catch `CancelledError`.
- Use `ToolFailed` for terminal path, secret, binary, and operation denials. Return `blocked` for policy, budget, and timeout outcomes; return `failed` for model or output-validation failure.
- Log only bounded metadata. Never log objective/context strings, file contents, absolute paths, provider configuration, or rejected secret paths.
- Preserve `delegate_task`'s required `persona` and `objective` arguments, JSON envelope, `use_mock` seam, and best-effort memory write. Treat `PermissionError` and the blackboard's size `ValueError` as non-fatal persistence failures.
- Use strict TDD. `FunctionModel` scripts tool calls and failures; `TestModel` remains limited to deterministic compatibility output.

---

## File Structure

| File | Responsibility |
|---|---|
| `src/corvid_harness/skills/delegation.py` | Profile/domain models, trusted policy lookup, limit resolution, child agent construction, timeout/cancellation/failure translation, structured logging. |
| `src/corvid_harness/skills/delegated_repo.py` | Canonical path checks and the four bounded read-only PydanticAI tools. |
| `src/corvid_harness/skills/personas.py` | Parse and resolve the optional persona `capability_profile` and `max_tool_calls` metadata with workspace-first precedence. |
| `src/corvid_harness/skills/system_skills/delegate_task/skill.py` | Construct the request and trusted policy, invoke the runtime, and preserve outer result persistence. |
| `src/corvid_harness/skills/system_skills/delegate_task/SKILL.md` | Advertise the optional `access` narrowing parameter and the two first-version profiles. |
| `src/corvid_harness/skills/__init__.py` | Export the persona resolver needed by the capability and tests. |
| `tests/test_delegation.py` | Runtime, tool confinement, policy, failure, usage, timeout, cancellation, and structured-output tests. |
| `tests/test_skills.py` | Preserve and extend public `delegate_task` and persona-resolution coverage. |

### Task 1: Define delegation models and deterministic policy resolution

**Files:**
- Create: `src/corvid_harness/skills/delegation.py`
- Create: `tests/test_delegation.py`

**Interfaces:**
- Produces `CapabilityProfile`, `DelegationRequest`, `DelegationPolicy`, `DelegatedRunLimits`, `DelegatedDeps`, `DelegatedTaskOutput`, `PolicyDenied`, `resolve_effective_profile()`, and `limits_for_profile()`.
- Consumes no primary `Deps`; later tasks receive `DelegatedDeps` and the policy/limit resolvers from this module.

- [ ] **Step 1: Write policy-resolution tests**

```python
from corvid_harness.skills.delegation import (
    CapabilityProfile,
    DelegationPolicy,
    DelegationRequest,
    PolicyDenied,
    resolve_effective_profile,
)


def test_persona_request_can_narrow_trusted_repo_read_to_context_only():
    request = DelegationRequest(persona="planner", objective="inspect")
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.repo_read,
        persona_requested_profile=CapabilityProfile.context_only,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    assert resolve_effective_profile(request, policy) is CapabilityProfile.context_only


def test_caller_escalation_is_denied():
    request = DelegationRequest(
        persona="planner", objective="inspect", access=CapabilityProfile.repo_read
    )
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.context_only,
        persona_requested_profile=None,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    with pytest.raises(PolicyDenied):
        resolve_effective_profile(request, policy)
```

- [ ] **Step 2: Run the focused tests and observe the missing-module failure**

Run: `uv run pytest tests/test_delegation.py -q`

Expected: FAIL because `corvid_harness.skills.delegation` does not exist.

- [ ] **Step 3: Add the policy models and resolver**

```python
class CapabilityProfile(StrEnum):
    context_only = "context_only"
    repo_read = "repo_read"


_PROFILE_RANK = {
    CapabilityProfile.context_only: 0,
    CapabilityProfile.repo_read: 1,
}


class DelegationRequest(BaseModel):
    persona: str
    objective: str
    context: str = ""
    access: CapabilityProfile | None = None


@dataclass(frozen=True, slots=True)
class DelegationPolicy:
    persona_maximum: CapabilityProfile
    persona_requested_profile: CapabilityProfile | None
    runtime_ceiling: CapabilityProfile


def resolve_effective_profile(
    request: DelegationRequest, policy: DelegationPolicy
) -> CapabilityProfile:
    permitted = min(policy.persona_maximum, policy.runtime_ceiling, key=_PROFILE_RANK.__getitem__)
    for requested in (policy.persona_requested_profile, request.access):
        if requested is None:
            continue
        if _PROFILE_RANK[requested] > _PROFILE_RANK[permitted]:
            raise PolicyDenied(f"requested profile {requested.value!r} exceeds {permitted.value!r}")
        permitted = requested
    return permitted
```

Add these runtime-owned state types in the same module:

```python
@dataclass(slots=True)
class DelegatedToolPolicy:
    workspace_root: Path
    effective_profile: CapabilityProfile
    denied_patterns: tuple[str, ...]
    max_traversal_entries: int = 10_000
    max_traversal_bytes: int = 10 * 1024 * 1024
    tool_call_count: int = 0


@dataclass(frozen=True, slots=True)
class DelegatedDeps:
    workspace_root: Path | None
    run_id: str
    parent_run_id: str
    tool_policy: DelegatedToolPolicy
```

Add frozen/slotted `DelegatedRunLimits` and `DelegatedTaskOutput` in the same module. Move the current `DelegatedTaskOutput` model out of `skill.py` so its normal package module owns Pydantic forward-reference resolution.

Define `_DEFAULT_PERSONA_MAXIMUMS: Mapping[str, CapabilityProfile] = {}` and a `policy_for_persona(name, persona_requested_profile)` helper that returns `context_only` for unmapped personas and `repo_read` as the initial runtime ceiling. Define `limits_for_profile(profile, requested_max_tool_calls)` to validate a positive optional request and return the exact limits in Global Constraints, with `min(requested_max_tool_calls, 12)` for `repo_read` and zero tools for `context_only`.

- [ ] **Step 4: Run policy tests**

Run: `uv run pytest tests/test_delegation.py -q`

Expected: PASS for four-way minimum, absent-request identity, caller escalation, unknown enum validation, requested tool-budget clamping, and `context_only` zero-tool limits.

- [ ] **Step 5: Commit the domain boundary**

```bash
git add src/corvid_harness/skills/delegation.py tests/test_delegation.py
git commit -m "Add delegated runtime policy models"
```

### Task 2: Resolve structured persona narrowing metadata

**Files:**
- Modify: `src/corvid_harness/skills/personas.py:33-120`
- Modify: `src/corvid_harness/skills/__init__.py:24-41`
- Modify: `tests/test_skills.py:716-825`

**Interfaces:**
- Consumes `CapabilityProfile` from `skills.delegation`.
- Produces `ResolvedPersona(body, persona_requested_profile, max_tool_calls)` and `resolve_persona(workspace, name)`.
- Preserves `persona_body(workspace, name) -> str | None` for current callers.

- [ ] **Step 1: Add persona-resolution tests**

```python
def test_resolve_persona_exposes_a_context_only_narrowing_request(tmp_path):
    from corvid_harness.skills.personas import resolve_persona

    root = tmp_path / "corvid-harness" / "personas"
    root.mkdir(parents=True)
    (root / "planner.md").write_text(
        "---\nname: planner\ndescription: p\nwhen_to_use: p\n"
        "capability_profile: context_only\nmax_tool_calls: 3\n---\nbody\n"
    )

    resolved = resolve_persona(tmp_path, "planner")

    assert resolved is not None
    assert resolved.persona_requested_profile.value == "context_only"
    assert resolved.max_tool_calls == 3


def test_resolve_persona_rejects_unknown_capability_profile(tmp_path):
    from corvid_harness.skills.personas import resolve_persona

    root = tmp_path / "corvid-harness" / "personas"
    root.mkdir(parents=True)
    (root / "planner.md").write_text("---\ncapability_profile: repo_write\n---\nbody\n")

    with pytest.raises(ValueError, match="capability_profile"):
        resolve_persona(tmp_path, "planner")
```

- [ ] **Step 2: Run persona tests and observe the missing resolver failure**

Run: `uv run pytest tests/test_skills.py -q -k 'resolve_persona or delegate_task'`

Expected: FAIL because `resolve_persona` is not exported.

- [ ] **Step 3: Implement strict single-persona resolution**

Add:

```python
@dataclass(frozen=True, slots=True)
class ResolvedPersona:
    body: str
    persona_requested_profile: CapabilityProfile | None
    max_tool_calls: int | None


def resolve_persona(workspace: Path, name: str) -> ResolvedPersona | None:
    """Resolve one workspace-or-bundled persona and validate delegation metadata."""
```

For the first matching path from `_roots(workspace)`, split frontmatter once. A file without frontmatter returns its stripped body with both optional fields as `None`. For frontmatter files, accept only a string `capability_profile` convertible to `CapabilityProfile` and a positive integer `max_tool_calls` that is not `bool`; raise `ValueError` with the source path and field name for an invalid value. Preserve the current body stripping behavior.

Make `persona_body()` return `resolved.body` when `resolve_persona()` finds a file. Extend `PersonaManifest` with the two optional parsed fields so discovery and the one-person resolver agree. Do not put these fields in `persona_catalog_text()`.

- [ ] **Step 4: Run persona and existing delegate tests**

Run: `uv run pytest tests/test_skills.py -q -k 'persona or delegate_task'`

Expected: PASS, including workspace-first override, plain-text persona compatibility, invalid profile rejection, and unchanged catalog output.

- [ ] **Step 5: Commit persona metadata resolution**

```bash
git add src/corvid_harness/skills/personas.py src/corvid_harness/skills/__init__.py tests/test_skills.py
git commit -m "Parse delegated persona metadata"
```

### Task 3: Implement the isolated repository toolset

**Files:**
- Create: `src/corvid_harness/skills/delegated_repo.py`
- Modify: `tests/test_delegation.py`

**Interfaces:**
- Consumes `DelegatedDeps`, `DelegatedToolPolicy`, and `CapabilityProfile` from `skills.delegation`.
- Produces `build_repo_read_tools() -> list[Tool[DelegatedDeps]]` containing exactly `list_directory`, `find_files`, `read_file`, and `search_files`.
- Returns bounded plain-text results with a header containing `path`, returned count, and `truncated=true|false`.

- [ ] **Step 1: Add confinement and bounded-output tests**

```python
def _repo_deps(root: Path) -> DelegatedDeps:
    workspace_root = root.resolve()
    return DelegatedDeps(
        workspace_root=workspace_root,
        run_id="child-1",
        parent_run_id="parent-1",
        tool_policy=DelegatedToolPolicy(
            workspace_root=workspace_root,
            effective_profile=CapabilityProfile.repo_read,
            denied_patterns=(".git", ".git/**", ".env", ".env.*", "*.pem", "*.key", "**/secrets*"),
        ),
    )


async def _call_repo_tool(root: Path, tool_name: str, args: dict[str, object]) -> str:
    step = 0

    def model(_messages, _info):
        nonlocal step
        step += 1
        if step == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=args)])
        return ModelResponse(parts=[TextPart(content='{"status":"completed","summary":"ok"}')])

    agent = Agent(
        FunctionModel(model),
        deps_type=DelegatedDeps,
        output_type=DelegatedTaskOutput,
        tools=build_repo_read_tools(),
    )
    result = await agent.run("inspect", deps=_repo_deps(root))
    return next(
        part.content
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )


async def test_repo_tools_reject_escape_and_secret_paths(tmp_path):
    (tmp_path / ".env").write_text("API_KEY=secret")

    response = await _call_repo_tool(tmp_path, "read_file", {"path": ".env"})

    assert "failed" in response
    assert "API_KEY" not in response


async def test_read_file_marks_character_or_line_truncation(tmp_path):
    source = tmp_path / "large.txt"
    source.write_text("x\n" * 2_001)

    response = await _call_repo_tool(tmp_path, "read_file", {"path": "large.txt"})

    assert "truncated=true" in response
    assert "2000:" in response
```

- [ ] **Step 2: Run repository-tool tests and observe the missing-module failure**

Run: `uv run pytest tests/test_delegation.py -q -k 'repo or read_file or secret'`

Expected: FAIL because `corvid_harness.skills.delegated_repo` does not exist.

- [ ] **Step 3: Implement canonical, bounded operations**

Implement these helpers before registering any tool:

```python
_DENIED_PATTERNS = (".git", ".git/**", ".env", ".env.*", "*.pem", "*.key", "**/secrets*")


def resolve_relative_path(root: Path, raw_path: str) -> Path:
    candidate = PurePath(raw_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ToolFailed("path must be relative and may not contain '..'")
    resolved_root = root.resolve()
    resolved = (resolved_root / candidate).resolve(strict=False)
    if not resolved.is_relative_to(resolved_root):
        raise ToolFailed("path resolves outside the delegated workspace")
    return resolved


def is_denied(relative_path: PurePath) -> bool:
    value = relative_path.as_posix()
    return value == ".git" or any(
        fnmatch.fnmatch(value, pattern)
        or (pattern.startswith("**/") and fnmatch.fnmatch(value, pattern[3:]))
        for pattern in _DENIED_PATTERNS
    )


def bounded_text(lines: Iterable[str], *, char_limit: int, item_limit: int) -> tuple[str, bool]:
    emitted: list[str] = []
    used = 0
    for line in lines:
        if len(emitted) == item_limit or used + len(line) > char_limit:
            return "".join(emitted), True
        emitted.append(line)
        used += len(line)
    return "".join(emitted), False
```

Use `asyncio.to_thread()` for filesystem work. The synchronous worker must track entry count and byte count before yielding each candidate; it must never call `Path.rglob()`, `Path.glob()`, `Path.read_bytes()`, or `Path.read_text()` over an unbounded tree/file. Walk directories with `os.scandir()`/an explicit stack, skip denied entries before stat/read, canonicalize every symlink target, and stop at 10,000 entries or 10 MiB. Read files incrementally in bounded chunks and stop when either the line or character limit is reached.

`search_files` uses `pattern in line`, never `re.compile`. Reject a pattern or glob longer than 256 characters. Treat invalid roots, denied paths, binary files, and unsupported file/directory combinations as `ToolFailed`. Register the exact surface with `Tool(list_directory, name="list_directory", timeout=15)`, `Tool(find_files, name="find_files", timeout=15)`, `Tool(read_file, name="read_file", timeout=15)`, and `Tool(search_files, name="search_files", timeout=15)`. Each function takes `RunContext[DelegatedDeps]`, so every operation receives only the restricted root and policy.

- [ ] **Step 4: Run repository-tool tests**

Run: `uv run pytest tests/test_delegation.py -q -k 'repo or read_file or secret or traversal or symlink'`

Expected: PASS for four-tool inventory, relative-only paths, `..`, absolute escape, symlink escape, secret deny patterns, binary rejection, literal search, relative citations, output truncation, and traversal caps.

- [ ] **Step 5: Commit the read-only boundary**

```bash
git add src/corvid_harness/skills/delegated_repo.py tests/test_delegation.py
git commit -m "Add bounded delegated repository tools"
```

### Task 4: Run a bounded child agent with isolated dependencies

**Files:**
- Modify: `src/corvid_harness/skills/delegation.py`
- Modify: `tests/test_delegation.py`

**Interfaces:**
- Produces `async run_delegated_agent(*, request, persona_template, model, workspace, parent_run_id, policy, limits, cancellation_token=None) -> DelegatedTaskOutput`.
- Uses `build_repo_read_tools()` only for the resolved `repo_read` profile and passes `DelegatedDeps` to `Agent.run()`.

- [ ] **Step 1: Add runner tests with scripted model turns**

```python
def _repo_read_policy() -> DelegationPolicy:
    return DelegationPolicy(
        persona_maximum=CapabilityProfile.repo_read,
        persona_requested_profile=None,
        runtime_ceiling=CapabilityProfile.repo_read,
    )


def _context_only_policy() -> DelegationPolicy:
    return DelegationPolicy(
        persona_maximum=CapabilityProfile.context_only,
        persona_requested_profile=None,
        runtime_ceiling=CapabilityProfile.repo_read,
    )


async def test_repo_read_child_receives_only_read_tools(tmp_path):
    seen_tool_names: list[set[str]] = []

    def model(_messages, info):
        seen_tool_names.append({tool.name for tool in info.function_tools})
        if len(seen_tool_names) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="list_directory", args={})])
        return ModelResponse(parts=[TextPart(content='{"status":"completed","summary":"listed"}')])

    output = await run_delegated_agent(
        request=DelegationRequest(persona="planner", objective="list"),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_repo_read_policy(),
        limits=limits_for_profile(CapabilityProfile.repo_read, None),
    )

    assert output.status == "completed"
    assert seen_tool_names == [
        {"list_directory", "find_files", "read_file", "search_files"},
        {"list_directory", "find_files", "read_file", "search_files"},
    ]


async def test_context_only_child_has_no_function_tools(tmp_path):
    observed = []

    def model(_messages, info):
        observed.append(info.function_tools)
        return ModelResponse(parts=[TextPart(content='{"status":"completed","summary":"ok"}')])

    output = await run_delegated_agent(
        request=DelegationRequest(persona="researcher", objective="summarize"),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_context_only_policy(),
        limits=limits_for_profile(CapabilityProfile.context_only, None),
    )

    assert output.status == "completed"
    assert observed == [[]]
```

Add tests for a policy denial returning `blocked` without invoking the model, tool-call exhaustion returning `blocked`, output-token/use-limit exhaustion returning `blocked`, a 20,001-character structured envelope retrying once then returning `failed`, timeout returning `blocked`, and task cancellation raising `CancelledError`.

For timeout/cancellation, monkeypatch `delegation.build_repo_read_tools` to return a test-only `Tool` whose coroutine waits on an `asyncio.Event`; never add a production slow tool or test-only production option.

- [ ] **Step 2: Run runner tests and observe failure against the unimplemented runner**

Run: `uv run pytest tests/test_delegation.py -q -k 'child or policy or timeout or cancellation or output'`

Expected: FAIL because `run_delegated_agent` is not implemented.

- [ ] **Step 3: Implement child construction and outcome translation**

Use this construction shape:

```python
agent: Agent[DelegatedDeps, DelegatedTaskOutput] = Agent(
    model,
    name="delegate_task_subagent",
    deps_type=DelegatedDeps,
    output_type=DelegatedTaskOutput,
    system_prompt=persona_template,
    tools=tools,
    retries={"tools": 0, "output": 1},
)


@agent.output_validator
def enforce_serialized_output(
    _ctx: RunContext[DelegatedDeps], output: DelegatedTaskOutput
) -> DelegatedTaskOutput:
    if len(output.model_dump_json()) > limits.max_serialized_output_chars:
        raise ModelRetry("delegated output exceeds the serialized-output limit")
    return output
```

Create a fresh UUID child run ID, a `DelegatedToolPolicy`, and frozen `DelegatedDeps`. Select `tools=[]` for `context_only` and `build_repo_read_tools()` for `repo_read`. Invoke:

```python
async with asyncio.timeout(limits.timeout_seconds):
    result = await agent.run(
        _build_subagent_prompt(objective=request.objective, context=request.context),
        deps=delegated_deps,
        run_id=child_run_id,
        usage_limits=UsageLimits(
            request_limit=limits.max_model_requests,
            tool_calls_limit=limits.max_tool_calls,
            output_tokens_limit=limits.max_output_tokens,
        ),
        cancellation_token=cancellation_token,
    )
```

Catch `TimeoutError` and `UsageLimitExceeded` to return bounded `blocked` envelopes. Catch ordinary `Exception` only after those cases and return a bounded `failed` envelope containing the exception class name, never raw request data or provider response. Do not catch `asyncio.CancelledError`. Emit `logging` records with parent/child IDs, persona, profile, tool name, counts, elapsed time, and the fixed safe metadata whitelist.

- [ ] **Step 4: Run runner tests**

Run: `uv run pytest tests/test_delegation.py -q -k 'child or policy or timeout or cancellation or output'`

Expected: PASS for isolated deps/tool inventory, profile denials, limits, output retry/failure, timeout, cancellation propagation, and sanitized child metadata.

- [ ] **Step 5: Commit bounded child execution**

```bash
git add src/corvid_harness/skills/delegation.py tests/test_delegation.py
git commit -m "Run isolated delegated agents"
```

### Task 5: Wire the public skill and preserve compatibility

**Files:**
- Modify: `src/corvid_harness/skills/system_skills/delegate_task/skill.py:1-180`
- Modify: `src/corvid_harness/skills/system_skills/delegate_task/SKILL.md:1-47`
- Modify: `tests/test_skills.py:637-773`

**Interfaces:**
- Consumes `resolve_persona()`, `policy_for_persona()`, `resolve_effective_profile()`, `limits_for_profile()`, and `run_delegated_agent()`.
- Preserves `async execute(ctx, arguments) -> str` and `delegate_task(persona, objective, context?, access?)`.

- [ ] **Step 1: Add public-entrypoint tests**

```python
from corvid_harness.config import settings


async def test_delegate_task_rejects_escalating_access_without_model_call(tmp_path, monkeypatch):
    from corvid_harness.skills.system_skills.delegate_task.skill import execute

    called = False

    async def unexpected_run(**_kwargs):
        nonlocal called
        called = True
        raise AssertionError("a denied delegation must not create a child")

    monkeypatch.setattr(
        "corvid_harness.skills.system_skills.delegate_task.skill.run_delegated_agent", unexpected_run
    )
    result = await execute(
        _delegate_ctx(make_deps(tmp_path)),
        {"persona": "unknown", "objective": "inspect", "access": "repo_read", "use_mock": True},
    )

    assert json.loads(result)["status"] == "blocked"
    assert called is False


async def test_delegate_task_returns_result_when_memory_record_is_too_large(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "memory_max_record_chars", 1)
    result = await execute(
        _delegate_ctx(make_deps(tmp_path)),
        {"persona": "researcher", "objective": "summarize", "use_mock": True},
    )

    assert json.loads(result)["status"] == "completed"
```

- [ ] **Step 2: Run public skill tests and observe the missing `access` behavior**

Run: `uv run pytest tests/test_skills.py -q -k 'delegate_task'`

Expected: FAIL because the current entrypoint still constructs a tool-less `Agent[None, DelegatedTaskOutput]`.

- [ ] **Step 3: Replace the in-skill agent loop with runtime invocation**

Remove `_run_subagent()` and move `_build_subagent_prompt()` to `skills.delegation`. Import `DelegatedTaskOutput` from the runtime module to preserve the module-level name for any external import.

In `execute()`, construct the request exactly as:

```python
request = DelegationRequest(
    persona=persona,
    objective=objective,
    context=context,
    access=arguments.get("access"),
)
```

Call `resolve_persona()` and use `_DEFAULT_PERSONA` with `persona_requested_profile=None` and `max_tool_calls=None` when it returns `None`. Build trusted policy through `policy_for_persona()`, calculate effective profile and limits before calling the runner, and serialize a `blocked` result when `PolicyDenied` is raised.

Keep `use_mock`: pass `TestModel(custom_output_args={"status": "completed", "summary": f"Mock synthesis for: {objective}.", "artifacts": {"limitations": "Mock mode uses deterministic TestModel output."}})` to `run_delegated_agent`; otherwise use `default_model()`. Preserve the outer JSON shape exactly. Expand the persistence handler to catch `(PermissionError, ValueError)`, log only persona and failure class, and return the already-built result.

Add this manifest parameter to `SKILL.md`:

```yaml
access:
  type: string
  enum: [context_only, repo_read]
  description: Optional narrowing profile. It cannot exceed the persona and runtime policy.
```

Update the skill body to name the isolated runtime and bounded read-only profile. Do not expose future profiles in the schema or prose.

- [ ] **Step 4: Run public skill and runtime tests**

Run: `uv run pytest tests/test_skills.py tests/test_delegation.py -q`

Expected: PASS, including old mock mode, persona loading, permission denial, memory size denial, missing required arguments, blocked escalation, and all new runtime tests.

- [ ] **Step 5: Commit public integration**

```bash
git add src/corvid_harness/skills/system_skills/delegate_task/skill.py \
  src/corvid_harness/skills/system_skills/delegate_task/SKILL.md tests/test_skills.py
git commit -m "Wire delegated agent runtime"
```

### Task 6: Run the regression sweep and update implementation-facing documentation

**Files:**
- Modify: `src/corvid_harness/skills/system_skills/delegate_task/SKILL.md:26-47`
- Modify: `docs/superpowers/specs/2026-08-15-delegated-agent-runtime.md` only if implementation reveals a contract mismatch
- Modify: `docs/superpowers/specs/2026-08-15-persona-capability-profiles.md` only if implementation reveals a contract mismatch

**Interfaces:**
- Consumes every preceding task.
- Produces a verified runtime with no uncommitted spec drift.

- [ ] **Step 1: Inspect the final tool inventory and model-visible contracts**

```python
assert [tool.name for tool in build_repo_read_tools()] == [
    "list_directory",
    "find_files",
    "read_file",
    "search_files",
]
```

The `test_context_only_child_has_no_function_tools` contract from Task 4 is the context-only inventory assertion.

Add this assertion to the runtime test suite if it is not already present. Verify `SKILL.md` uses only `context_only` and `repo_read`, documents literal search, and preserves required `persona`/`objective` fields.

- [ ] **Step 2: Run focused tests**

Run: `uv run pytest tests/test_delegation.py tests/test_skills.py -q`

Expected: PASS.

- [ ] **Step 3: Run repository verification**

Run: `uv run pytest -q`

Expected: PASS.

Run: `uv run ruff check .`

Expected: PASS.

Run: `uv run ty check src`

Expected: PASS. If an existing baseline failure remains, record its unchanged file and diagnostic separately from this feature; do not suppress it in the runtime code.

Run: `git diff --check`

Expected: no output and exit code 0.

- [ ] **Step 4: Commit verification adjustments**

```bash
git add docs/superpowers/specs src/corvid_harness tests
git commit -m "Verify delegated agent runtime"
```

## Plan Self-Review

- Runtime authority, profile lattice, persona-requested narrowing, dependency isolation, repository confinement, bounds, cancellation, persistence, observability, and compatibility each map to Tasks 1 through 5.
- Persona-specific trusted assignments remain excluded. The follow-up persona plan owns trusted mappings for `planner`, `code-reviewer`, and `diagnoser`.
- Every interface used by a later task is introduced in an earlier task or named in that task's interface block.
- The plan contains no future-profile implementation, generic filesystem reuse, shell, durable overflow store, retrieval, memory access, or recursive delegation.

## Execution Handoff

Luna should execute Tasks 1 through 6 in order, preserving each red-green checkpoint and commit boundary. The runtime plan deliberately stops before assigning `repo_read` to shipped personas; that assignment belongs to the dependent persona capability-profile work.
