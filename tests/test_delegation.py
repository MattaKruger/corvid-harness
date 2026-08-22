"""Delegated-agent capability policy contracts."""

import asyncio
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_ai import (
    Agent,
    CancellationToken,
    ModelResponse,
    RunContext,
    TextPart,
    Tool,
    ToolCallPart,
)
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage, RunUsage
from pydantic_ai_harness.filesystem import FileSystem

from deverino_v2.delegation import read_only_repo
from deverino_v2.skills import delegation
from deverino_v2.skills.delegated_repo import build_repo_read_tools
from deverino_v2.skills.delegation import (
    CapabilityProfile,
    DelegatedDeps,
    DelegatedRunLimits,
    DelegatedTaskOutput,
    DelegatedToolPolicy,
    DelegationPolicy,
    DelegationRequest,
    PolicyDenied,
    limits_for_profile,
    policy_for_persona,
    resolve_effective_profile,
    run_delegated_agent,
)


def test_all_policy_inputs_narrow_to_the_lowest_requested_profile():
    """A caller cannot retain repo access after a policy source narrows it."""
    request = DelegationRequest(
        persona="planner", objective="inspect", access=CapabilityProfile.context_only
    )
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.repo_read,
        persona_requested_profile=CapabilityProfile.repo_read,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    assert resolve_effective_profile(request, policy) is CapabilityProfile.context_only


def test_persona_request_can_narrow_trusted_repo_read_to_context_only():
    """A persona may request less access than its trusted maximum."""
    request = DelegationRequest(persona="planner", objective="inspect")
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.repo_read,
        persona_requested_profile=CapabilityProfile.context_only,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    assert resolve_effective_profile(request, policy) is CapabilityProfile.context_only


def test_absent_profile_requests_preserve_the_permitted_policy_minimum():
    """Absent optional requests leave the maximum/ceiling intersection intact."""
    request = DelegationRequest(persona="planner", objective="inspect")
    policy = DelegationPolicy(
        persona_maximum=CapabilityProfile.context_only,
        persona_requested_profile=None,
        runtime_ceiling=CapabilityProfile.repo_read,
    )

    assert resolve_effective_profile(request, policy) is CapabilityProfile.context_only


def test_caller_escalation_is_denied():
    """A caller request above policy is rejected rather than silently downgraded."""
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


def test_unknown_persona_defaults_to_context_only_policy():
    """Personas without an explicit trusted maximum receive no repository access."""
    policy = policy_for_persona("unmapped", CapabilityProfile.repo_read)

    assert policy == DelegationPolicy(
        persona_maximum=CapabilityProfile.context_only,
        persona_requested_profile=CapabilityProfile.repo_read,
        runtime_ceiling=CapabilityProfile.repo_read,
    )


def test_a_trusted_persona_can_reach_repo_read():
    """The grant table is what makes ``repo_read`` reachable at all.

    Every other policy test builds ``DelegationPolicy`` by hand, so all of them passed
    while ``_DEFAULT_PERSONA_MAXIMUMS`` was empty and no caller could obtain the profile.
    This one goes through ``policy_for_persona``; emptying the table fails it.
    """
    request = DelegationRequest(
        persona="code-reviewer", objective="review the diff", access=CapabilityProfile.repo_read
    )
    policy = policy_for_persona("code-reviewer", None)

    assert policy.persona_maximum is CapabilityProfile.repo_read
    assert resolve_effective_profile(request, policy) is CapabilityProfile.repo_read


def test_a_context_bound_persona_is_still_denied_repo_read():
    """``summarizer`` tells its child not to go beyond the source; the policy agrees."""
    request = DelegationRequest(
        persona="summarizer", objective="condense", access=CapabilityProfile.repo_read
    )

    with pytest.raises(PolicyDenied):
        resolve_effective_profile(request, policy_for_persona("summarizer", None))


async def test_a_trusted_persona_child_is_offered_the_repo_read_tools(tmp_path: Path):
    """End to end from the persona name: the grant reaches the child's tool surface."""
    seen_tool_names: list[set[str]] = []

    def model(_messages, info):
        seen_tool_names.append({tool.name for tool in info.function_tools})
        return ModelResponse(parts=[TextPart(content='{"status":"completed","summary":"ok"}')])

    request = DelegationRequest(persona="diagnoser", objective="root-cause the failure")
    policy = policy_for_persona("diagnoser", None)

    output = await run_delegated_agent(
        request=request,
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=policy,
        limits=limits_for_profile(resolve_effective_profile(request, policy), None),
    )

    assert output.status == "completed"
    assert seen_tool_names == [{"list_directory", "find_files", "read_file", "search_files"}]


def test_unknown_capability_profile_is_rejected_at_request_boundary():
    """Only the closed runtime profile set may enter delegation policy."""
    with pytest.raises(ValidationError):
        DelegationRequest(persona="planner", objective="inspect", access="write")


def test_runtime_invalid_profile_is_denied_by_limits_resolver():
    """A bypassed runtime profile must not inherit repo-read limits."""
    with pytest.raises(PolicyDenied, match="unsupported capability profile"):
        limits_for_profile("write", None)  # type: ignore


def test_repo_read_tool_budget_is_clamped_to_its_runtime_maximum():
    """A valid caller tool budget cannot exceed the repo-read allowance."""
    assert limits_for_profile(CapabilityProfile.repo_read, 99) == DelegatedRunLimits(
        max_model_requests=20,
        max_tool_calls=12,
        timeout_seconds=120.0,
        tool_timeout_seconds=15.0,
        max_output_tokens=4_000,
        max_serialized_output_chars=20_000,
    )


@pytest.mark.parametrize("requested_max_tool_calls", [None, 1, 12])
def test_context_only_profile_always_disables_tools(requested_max_tool_calls: int | None):
    """Context-only runs never receive tools, even with a valid tool request."""
    assert limits_for_profile(
        CapabilityProfile.context_only, requested_max_tool_calls
    ) == DelegatedRunLimits(
        max_model_requests=10,
        max_tool_calls=0,
        timeout_seconds=120.0,
        tool_timeout_seconds=15.0,
        max_output_tokens=2_000,
        max_serialized_output_chars=20_000,
    )


@pytest.mark.parametrize("requested_max_tool_calls", [0, -1])
def test_requested_tool_budget_must_be_positive(requested_max_tool_calls: int):
    """Zero and negative tool-budget requests cannot enter the runtime."""
    with pytest.raises(ValueError, match="positive"):
        limits_for_profile(CapabilityProfile.repo_read, requested_max_tool_calls)


def _repo_deps(root: Path, *, max_entries: int = 10_000) -> DelegatedDeps:
    workspace_root = root.resolve()
    return DelegatedDeps(
        workspace_root=workspace_root,
        run_id="child-1",
        parent_run_id="parent-1",
        tool_policy=DelegatedToolPolicy(
            workspace_root=workspace_root,
            effective_profile=CapabilityProfile.repo_read,
            denied_patterns=(".git", ".git/**", ".env", ".env.*", "*.pem", "*.key", "**/secrets*"),
            max_traversal_entries=max_entries,
        ),
    )


async def _call_repo_tool(
    root: Path, tool_name: str, args: dict[str, object], *, max_entries: int = 10_000
) -> str:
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
    result = await agent.run("inspect", deps=_repo_deps(root, max_entries=max_entries))
    return next(  # type: ignore
        part.content
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )


def test_repo_tool_inventory_is_exact_and_timed_out():
    """Adding a non-read tool or removing a timeout must fail this contract."""
    tools = build_repo_read_tools()

    assert [tool.name for tool in tools] == [
        "list_directory",
        "find_files",
        "read_file",
        "search_files",
    ]
    assert all(tool.timeout == 15 for tool in tools)


async def test_repo_tool_schemas_expose_the_documented_read_contracts(tmp_path: Path):
    """Changing tool argument names or defaults would break delegated tool calls."""
    from typing import Any

    schemas: dict[str, Any] = {}

    def model(_messages, info):
        schemas.update({tool.name: tool.parameters_json_schema for tool in info.function_tools})
        return ModelResponse(parts=[TextPart(content='{"status":"completed","summary":"ok"}')])

    agent = Agent(
        FunctionModel(model),
        deps_type=DelegatedDeps,
        output_type=DelegatedTaskOutput,
        tools=build_repo_read_tools(),
    )
    await agent.run("inspect", deps=_repo_deps(tmp_path))

    assert schemas["find_files"]["required"] == ["pattern"]
    assert schemas["find_files"]["properties"]["path"]["default"] == "."
    assert schemas["read_file"]["required"] == ["path"]
    assert schemas["read_file"]["properties"]["offset"]["default"] == 0
    assert schemas["read_file"]["properties"]["limit"]["default"] == 2_000
    assert schemas["search_files"]["required"] == ["pattern"]
    assert schemas["search_files"]["properties"]["path"]["default"] == "."
    assert schemas["search_files"]["properties"]["include_glob"]["default"] == "*"


@pytest.mark.parametrize("path", ["../outside", "/tmp/outside"])
async def test_repo_tools_reject_non_relative_paths(tmp_path: Path, path: str):
    """Removing relative-path validation would expose files outside the delegated root."""
    response = await _call_repo_tool(tmp_path, "list_directory", {"path": path})

    assert "failed" in response


async def test_repo_tools_reject_symlink_escapes(tmp_path: Path):
    """Following an external symlink would expose files outside the delegated root."""
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("outside-data")
    link = tmp_path / "outside-link"
    try:
        link.symlink_to(outside)
    except OSError as error:
        pytest.skip(f"symlinks are unavailable: {error}")

    response = await _call_repo_tool(tmp_path, "read_file", {"path": "outside-link"})

    assert "failed" in response
    assert "outside-data" not in response


@pytest.mark.parametrize(
    "path",
    [
        ".git/config",
        ".env",
        ".env.local",
        "server.pem",
        "server.key",
        "secrets.txt",
        "nested/secrets.yml",
    ],
)
async def test_repo_tools_reject_secret_paths(tmp_path: Path, path: str):
    """Weakening a deny pattern would disclose a secret-bearing path."""
    target = tmp_path / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("secret-content")

    response = await _call_repo_tool(tmp_path, "read_file", {"path": path})

    assert "failed" in response
    assert "secret-content" not in response


async def test_repo_tools_reject_binary_files(tmp_path: Path):
    """Removing binary detection would return non-text repository content."""
    (tmp_path / "binary.bin").write_bytes(b"before\x00after")

    response = await _call_repo_tool(tmp_path, "read_file", {"path": "binary.bin"})

    assert "failed" in response


async def test_repo_tools_reject_generated_files(tmp_path: Path):
    """Returning generated artifacts would waste a delegated run's bounded context."""
    (tmp_path / "generated.py").write_text("# Code generated by test. DO NOT EDIT.\nvalue = 1\n")

    response = await _call_repo_tool(tmp_path, "read_file", {"path": "generated.py"})

    assert "failed" in response


async def test_search_files_treats_the_pattern_as_literal_text(tmp_path: Path):
    """Switching to regex matching would make dots match arbitrary characters."""
    (tmp_path / "literal.txt").write_text("a.b\nacb\n")

    response = await _call_repo_tool(tmp_path, "search_files", {"path": ".", "pattern": "a.b"})

    assert "path=. returned=1 truncated=false" in response
    assert "literal.txt:1:a.b" in response
    assert "literal.txt:2:acb" not in response


async def test_read_file_marks_character_or_line_truncation(tmp_path: Path):
    """Dropping read bounds would let a delegated tool return an unbounded file."""
    source = tmp_path / "large.txt"
    source.write_text("x\n" * 2_001)

    response = await _call_repo_tool(tmp_path, "read_file", {"path": "large.txt"})

    assert "path=large.txt returned=2000 truncated=true" in response
    assert "2000:x" in response


async def test_find_files_stops_at_the_traversal_entry_cap(tmp_path: Path):
    """Ignoring the traversal cap would scan arbitrary-size repository trees."""
    for index in range(3):
        (tmp_path / f"file-{index}.txt").write_text("x")

    response = await _call_repo_tool(
        tmp_path, "find_files", {"path": ".", "pattern": "*.txt"}, max_entries=2
    )

    assert "path=. returned=2 truncated=true" in response


async def test_list_directory_uses_relative_citations_and_bounded_headers(tmp_path: Path):
    """Absolute citations would leak the delegated workspace's host path."""
    (tmp_path / "notes.txt").write_text("note")

    response = await _call_repo_tool(tmp_path, "list_directory", {"path": "."})

    assert "path=. returned=1 truncated=false" in response
    assert "notes.txt" in response
    assert str(tmp_path) not in response


async def test_list_directory_caps_results_at_500_rows(tmp_path: Path):
    """Raising the directory result cap would exceed the repository tool contract."""
    for index in range(501):
        (tmp_path / f"entry-{index:03}.txt").write_text("x")

    response = await _call_repo_tool(tmp_path, "list_directory", {"path": "."})

    assert "path=. returned=500 truncated=true" in response


async def test_find_files_caps_results_at_500_rows(tmp_path: Path):
    """Raising the find result cap would exceed the repository tool contract."""
    for index in range(501):
        (tmp_path / f"entry-{index:03}.txt").write_text("x")

    response = await _call_repo_tool(tmp_path, "find_files", {"path": ".", "pattern": "*.txt"})

    assert "path=. returned=500 truncated=true" in response


async def test_search_files_caps_matches_at_100_rows(tmp_path: Path):
    """Returning more than 100 matches would exceed the search result contract."""
    (tmp_path / "matches.txt").write_text("needle\n" * 101)

    response = await _call_repo_tool(tmp_path, "search_files", {"path": ".", "pattern": "needle"})

    assert "path=. returned=100 truncated=true" in response


async def test_read_file_keeps_a_39000_character_line(tmp_path: Path):
    """Reducing read output to 20,000 characters would drop this valid text line."""
    source = tmp_path / "wide.txt"
    source.write_text("x" * 39_000)

    response = await _call_repo_tool(tmp_path, "read_file", {"path": "wide.txt"})

    assert "path=wide.txt returned=1 truncated=false" in response
    assert f"1:{'x' * 39_000}" in response


async def test_read_file_honors_offset_and_limit(tmp_path: Path):
    """Ignoring exposed pagination would return more repository content than requested."""
    source = tmp_path / "lines.txt"
    source.write_text("one\ntwo\nthree\n")

    response = await _call_repo_tool(
        tmp_path, "read_file", {"path": "lines.txt", "offset": 1, "limit": 1}
    )

    assert "path=lines.txt returned=1 truncated=true" in response
    assert "2:two" in response
    assert "1:one" not in response
    assert "3:three" not in response


async def test_search_files_honors_include_glob(tmp_path: Path):
    """Ignoring the file filter would search files outside the requested glob."""
    (tmp_path / "included.py").write_text("needle\n")
    (tmp_path / "excluded.txt").write_text("needle\n")

    response = await _call_repo_tool(
        tmp_path,
        "search_files",
        {"pattern": "needle", "include_glob": "*.py"},
    )

    assert "included.py:1:needle" in response
    assert "excluded.txt:1:needle" not in response


async def test_result_character_budget_includes_list_header(tmp_path: Path):
    """A result header must consume the same bounded tool-output budget as rows."""
    for index in range(500):
        (tmp_path / f"{'x' * 190}-{index:03}.txt").write_text("x")

    response = await _call_repo_tool(tmp_path, "find_files", {"pattern": "*.txt"})

    assert len(response) <= 20_000
    assert "truncated=true" in response


async def test_result_character_budget_includes_read_header(tmp_path: Path):
    """A read response must reserve its header before accepting file rows."""
    source = tmp_path / ("d" * 200)
    source.write_text(f"{'x' * 19_900}\n{'x' * 19_900}\n")

    response = await _call_repo_tool(tmp_path, "read_file", {"path": source.name})

    assert len(response) <= 40_000
    assert "truncated=true" in response


async def test_read_file_decodes_utf8_split_across_chunks(tmp_path: Path):
    """Stateless chunk decoding would reject a valid multibyte UTF-8 character."""
    source = tmp_path / "split-utf8.txt"
    source.write_bytes(b"x" * 8_191 + "é\n".encode())

    response = await _call_repo_tool(tmp_path, "read_file", {"path": "split-utf8.txt"})

    assert "path=split-utf8.txt returned=1 truncated=false" in response
    assert response.endswith("é\n")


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


async def test_repo_read_child_receives_only_read_tools(tmp_path: Path):
    """Adding a broader tool to repo-read runs must violate the isolation boundary."""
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


async def test_context_only_child_has_no_function_tools(tmp_path: Path):
    """Giving context-only children a function tool would expand their capability profile."""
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


async def test_oversized_supplied_limits_block_before_invoking_the_model(tmp_path: Path):
    """Run callers cannot grant tools beyond the effective context-only profile."""
    calls = 0

    def model(_messages, _info):
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart(content='{"status":"completed","summary":"wrong"}')])

    output = await run_delegated_agent(
        request=DelegationRequest(persona="researcher", objective="summarize"),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_context_only_policy(),
        limits=replace(limits_for_profile(CapabilityProfile.context_only, None), max_tool_calls=1),
    )

    assert output.status == "blocked"
    assert calls == 0


async def test_narrower_supplied_limits_remain_usable(tmp_path: Path):
    """Lower caller limits retain the effective profile's authority without widening it."""
    output = await run_delegated_agent(
        request=DelegationRequest(persona="researcher", objective="summarize"),
        persona_template="return JSON",
        model=FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[TextPart(content='{"status":"completed","summary":"ok"}')]
            )
        ),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_context_only_policy(),
        limits=replace(
            limits_for_profile(CapabilityProfile.context_only, None),
            max_model_requests=1,
            timeout_seconds=1.0,
            tool_timeout_seconds=1.0,
            max_output_tokens=10,
            max_serialized_output_chars=100,
        ),
    )

    assert output.status == "completed"


async def test_policy_denial_blocks_without_invoking_the_model(tmp_path: Path):
    """A denied request must stop before an untrusted model sees the objective."""
    calls = 0

    def model(_messages, _info):
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart(content='{"status":"completed","summary":"wrong"}')])

    output = await run_delegated_agent(
        request=DelegationRequest(
            persona="planner", objective="secret objective", access=CapabilityProfile.repo_read
        ),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_context_only_policy(),
        limits=limits_for_profile(CapabilityProfile.context_only, None),
    )

    assert output.status == "blocked"
    assert calls == 0
    assert "secret objective" not in output.summary


async def test_tool_call_exhaustion_returns_a_blocked_envelope(tmp_path: Path):
    """Ignoring the PydanticAI tool budget would allow an unbounded child loop."""
    turns = 0

    def model(_messages, _info):
        nonlocal turns
        turns += 1
        return ModelResponse(parts=[ToolCallPart(tool_name="list_directory", args={})])

    output = await run_delegated_agent(
        request=DelegationRequest(persona="planner", objective="loop"),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_repo_read_policy(),
        limits=replace(limits_for_profile(CapabilityProfile.repo_read, 1), max_tool_calls=1),
    )

    assert output.status == "blocked"
    assert turns == 2


async def test_output_token_exhaustion_returns_a_blocked_envelope(tmp_path: Path):
    """Omitting the output-token budget would let a child exceed its allocated output."""

    def model(_messages, _info):
        return ModelResponse(
            parts=[TextPart(content='{"status":"completed","summary":"too large"}')],
            usage=RequestUsage(output_tokens=2),
        )

    output = await run_delegated_agent(
        request=DelegationRequest(persona="researcher", objective="summarize"),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_context_only_policy(),
        limits=replace(
            limits_for_profile(CapabilityProfile.context_only, None), max_output_tokens=1
        ),
    )

    assert output.status == "blocked"


async def test_oversized_structured_output_retries_once_then_fails(tmp_path: Path):
    """Removing serialized-output validation would accept a 20,001-character envelope."""
    turns = 0

    def model(_messages, _info):
        nonlocal turns
        turns += 1
        return ModelResponse(
            parts=[TextPart(content=f'{{"status":"completed","summary":"{"x" * 20_001}"}}')]
        )

    output = await run_delegated_agent(
        request=DelegationRequest(persona="researcher", objective="summarize"),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_context_only_policy(),
        limits=limits_for_profile(CapabilityProfile.context_only, None),
    )

    assert output.status == "failed"
    assert turns == 2
    assert "x" * 20_001 not in output.summary


async def test_timeout_returns_a_blocked_envelope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An unfinished tool must stop at the delegated run timeout."""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def wait_forever() -> str:
        entered.set()
        await release.wait()
        return "released"

    monkeypatch.setattr(
        delegation, "build_repo_read_tools", lambda: [Tool(wait_forever, name="wait")]
    )

    def model(_messages, _info):
        return ModelResponse(parts=[ToolCallPart(tool_name="wait", args={})])

    output = await run_delegated_agent(
        request=DelegationRequest(persona="planner", objective="wait"),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_repo_read_policy(),
        limits=replace(limits_for_profile(CapabilityProfile.repo_read, None), timeout_seconds=0.01),
    )

    assert entered.is_set()
    assert output.status == "blocked"


async def test_task_cancellation_propagates_from_a_waiting_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Catching cancellation would prevent the caller from stopping a child task."""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def wait_forever() -> str:
        entered.set()
        await release.wait()
        return "released"

    monkeypatch.setattr(
        delegation, "build_repo_read_tools", lambda: [Tool(wait_forever, name="wait")]
    )

    def model(_messages, _info):
        return ModelResponse(parts=[ToolCallPart(tool_name="wait", args={})])

    task = asyncio.create_task(
        run_delegated_agent(
            request=DelegationRequest(persona="planner", objective="wait"),
            persona_template="return JSON",
            model=FunctionModel(model),
            workspace=tmp_path,
            parent_run_id="parent-1",
            policy=_repo_read_policy(),
            limits=limits_for_profile(CapabilityProfile.repo_read, None),
            cancellation_token=CancellationToken(),
        )
    )
    await entered.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_failure_logging_uses_only_safe_metadata(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    """Logging request context or provider failures would disclose delegated task data."""
    caplog.set_level("INFO", logger=delegation.__name__)

    def model(_messages, _info):
        raise RuntimeError("provider response: private-context")

    output = await run_delegated_agent(
        request=DelegationRequest(
            persona="researcher", objective="private-objective", context="private-context"
        ),
        persona_template="return JSON",
        model=FunctionModel(model),
        workspace=tmp_path,
        parent_run_id="parent-1",
        policy=_context_only_policy(),
        limits=limits_for_profile(CapabilityProfile.context_only, None),
    )

    assert output.status == "failed"
    assert output.summary == "Delegated task failed: RuntimeError."
    assert "private-objective" not in caplog.text
    assert "private-context" not in caplog.text
    record = next(
        record for record in caplog.records if record.message == "delegated agent finished"
    )
    assert record.parent_run_id == "parent-1"  # type: ignore
    assert record.child_run_id != record.parent_run_id  # type: ignore
    assert {"objective", "context"}.isdisjoint(record.__dict__)


# ---------------------------------------------------------------------------
# The read-only repository profile (docs/20260822-delegation-on-harness-subagents.md)
# ---------------------------------------------------------------------------


def _run_context() -> RunContext[object]:
    """A minimal context; `FilteredToolset` only needs one to resolve tool definitions."""
    return RunContext(deps=object(), model=FunctionModel(lambda _m, _i: ModelResponse(parts=[])), usage=RunUsage())


async def test_a_delegate_holds_only_the_read_half_of_the_filesystem():
    tools = await read_only_repo(Path.cwd()).get_tools(_run_context())

    assert set(tools) == {"read_file", "list_directory", "search_files", "find_files", "file_info"}


async def test_no_delegate_tool_can_reach_the_parent_deps():
    """`SubAgents` forwards `Deps`; a tool that cannot take a `RunContext` cannot read it."""
    toolset = FileSystem(root_dir=Path.cwd()).get_toolset()

    assert all(not tool.takes_ctx for tool in toolset.tools.values())


async def test_a_denied_secret_is_unreadable_but_a_merely_protected_one_is_not(tmp_path: Path):
    """`protected_patterns` gates writes only, so the deny list is what hides a secret."""
    (tmp_path / ".env").write_text("AZURE_OPENAI_API_KEY=live\n", encoding="utf-8")

    denied = FileSystem(root_dir=tmp_path, denied_patterns=[".env"]).get_toolset()
    with pytest.raises(ModelRetry, match="denied by pattern"):
        await denied.read_file(".env")

    protected_only = FileSystem(root_dir=tmp_path).get_toolset()
    assert "AZURE_OPENAI_API_KEY" in await protected_only.read_file(".env")
