"""Skill discovery, execution, permissions, personas, and knowledge serving."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic_ai import Agent, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from deverino_v2.agent import build_agent
from deverino_v2.blackboard import MemoryWriteRequest
from deverino_v2.deps import Deps, make_deps
from deverino_v2.events import MemoryRecorded, StateAppended, ToolReturned
from deverino_v2.skills import SkillRegistry, parse_skill_frontmatter

# --- Frontmatter parsing ------------------------------------------------------
#


_TOOL_SKILL = """\
---
name: echo
description: Echo back the arguments.
type: tool
version: "1.0"
parameters:
  type: object
  properties:
    message: {type: string, description: the text to echo}
  required: [message]
entrypoint: {module: skill, function: execute}
aliases: [say]
permissions: {blackboard: read, workspace: none}
---
Body for the tool skill (ignored for tool/skill types).
"""

_KNOWLEDGE_SKILL = """\
---
name: developer-pedagogy
description: How the harness teaches the model to use itself.
type: knowledge
version: "0.1"
---
# Developer Pedagogy

This is the markdown body that ``read_skill`` serves raw.
"""

_NO_NAME_SKILL = """\
---
description: A skill with no name field.
---
Body.
"""


def test_parse_tool_skill_golden():
    manifest = parse_skill_frontmatter(_TOOL_SKILL, source=Path("echo/SKILL.md"))
    assert manifest.name == "echo"
    assert manifest.description == "Echo back the arguments."
    assert manifest.type == "tool"
    assert manifest.auto_invokable is True
    assert manifest.parameters["properties"]["message"]["type"] == "string"
    assert manifest.parameters["required"] == ["message"]
    assert manifest.entrypoint == ("skill", "execute")
    assert manifest.aliases == ["say"]
    assert manifest.permissions == {"blackboard": "read", "workspace": "none"}
    assert manifest.source == Path("echo/SKILL.md")
    assert "Body for the tool skill" in manifest.body


def test_parse_knowledge_skill_golden():
    manifest = parse_skill_frontmatter(_KNOWLEDGE_SKILL, source=Path("dp/SKILL.md"))
    assert manifest.name == "developer-pedagogy"
    assert manifest.type == "knowledge"
    assert manifest.auto_invokable is True
    assert manifest.entrypoint == ("skill", "execute")  # default
    assert manifest.aliases == []  # default
    assert manifest.permissions == {}  # default
    assert "# Developer Pedagogy" in manifest.body


def test_parse_defaults_type_skill():
    minimal = "---\nname: x\ndescription: y\n---\nbody\n"
    manifest = parse_skill_frontmatter(minimal, source=Path("x/SKILL.md"))
    assert manifest.type == "skill"  # default
    assert manifest.parameters == {"type": "object", "properties": {}}
    assert manifest.entrypoint == ("skill", "execute")
    assert manifest.aliases == []
    assert manifest.permissions == {}


def test_parse_auto_invokable_false():
    text = "---\nname: x\ndescription: y\nauto_invokable: false\n---\nbody\n"
    manifest = parse_skill_frontmatter(text, source=Path("x/SKILL.md"))
    assert manifest.auto_invokable is False


def test_parse_missing_name_raises():
    with pytest.raises(ValueError, match="name"):
        parse_skill_frontmatter(_NO_NAME_SKILL, source=Path("x/SKILL.md"))


def test_parse_missing_description_raises():
    text = "---\nname: x\n---\nbody\n"
    with pytest.raises(ValueError, match="description"):
        parse_skill_frontmatter(text, source=Path("x/SKILL.md"))


def test_parse_missing_frontmatter_raises():
    with pytest.raises(ValueError, match="frontmatter"):
        parse_skill_frontmatter("no fences here", source=Path("x/SKILL.md"))


# --- Discovery ---------------------------------------------------------------
#


def _write_skill(root: Path, name: str, *, type: str = "skill", **extra: str) -> Path:
    """Write a minimal SKILL.md under ``root/<name>/`` and return the dir.

    String fields are YAML-quoted to dodge the YAML 1.1 bool gotcha (``on``/``off``/``yes``/
    ``no`` parse as booleans in PyYAML). Raw-literal extras (``aliases`` as a YAML list,
    ``parameters`` as JSON, ``auto_invokable`` as a bool) are passed through verbatim.
    """
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    _RAW = {"aliases", "parameters", "auto_invokable"}
    fields: dict[str, str] = {"name": name, "description": f"{name} skill", "type": type, **extra}
    lines: list[str] = []
    for k, v in fields.items():
        if k in _RAW:
            lines.append(f"{k}: {v}")  # pass through YAML literals verbatim
        else:
            lines.append(f"{k}: {v!r}")  # quote strings (bool-gotcha guard)
    fm = "\n".join(lines)
    skill_dir.joinpath("SKILL.md").write_text(f"---\n{fm}\n---\nbody for {name}\n")
    return skill_dir


def test_discover_finds_skills_in_both_roots(tmp_path: Path):
    system = tmp_path / "system"
    project = tmp_path / "project"
    _write_skill(system, "alpha")
    _write_skill(project, "beta")

    registry = SkillRegistry(roots=[system, project])
    registry.discover()

    assert registry.resolve("alpha") is not None
    assert registry.resolve("beta") is not None


def test_discover_dedup_first_wins_on_name_collision(tmp_path: Path):
    system = tmp_path / "system"
    project = tmp_path / "project"
    _write_skill(system, "dup", description="system version")
    _write_skill(project, "dup", description="project version")

    registry = SkillRegistry(roots=[system, project])
    registry.discover()

    manifest = registry.resolve("dup")
    assert manifest is not None
    assert manifest.description == "system version"  # first (system) wins


def test_discover_knowledge_skills_not_in_tools(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(root, "callable", type="skill")
    _write_skill(root, "docs", type="knowledge")

    registry = SkillRegistry(roots=[root])
    registry.discover()

    # callable resolves as a tool/skill; docs is knowledge, served separately.
    assert registry.resolve("callable") is not None
    assert registry.resolve("docs") is not None  # knowledge is still resolvable by name
    tools = registry.build_tools()
    assert [t.name for t in tools] == ["callable"]  # knowledge produces no tool


# --- Resolution --------------------------------------------------------------
#


def test_resolve_by_frontmatter_alias(tmp_path: Path):
    """Frontmatter aliases resolve to the canonical skill."""
    root = tmp_path / "skills"
    _write_skill(
        root, "echo", aliases='["say", "repeat"]'
    )  # aliases written as a YAML list literal

    registry = SkillRegistry(roots=[root])
    registry.discover()

    for alias in ("echo", "say", "repeat"):
        manifest = registry.resolve(alias)
        assert manifest is not None
        assert manifest.name == "echo"
    assert registry.resolve("nonexistent") is None


# --- Tool construction -------------------------------------------------------
#


def test_build_tools_shape(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(
        root,
        "echo",
        type="tool",
        parameters='{"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]}',
    )

    registry = SkillRegistry(roots=[root])
    registry.discover()

    tools = registry.build_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool.name == "echo"
    assert tool.takes_ctx is True
    # parameters_json_schema round-trips the frontmatter parameters
    schema = tool.tool_def.parameters_json_schema
    assert schema["properties"]["msg"]["type"] == "string"
    assert schema["required"] == ["msg"]


def test_build_tools_skips_auto_invokable_false(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(root, "on")  # auto_invokable defaults to True
    _write_skill(root, "off", auto_invokable="false")

    registry = SkillRegistry(roots=[root])
    registry.discover()

    tools = registry.build_tools()
    assert [t.name for t in tools] == ["on"]


# --- Catalog text ------------------------------------------------------------
#


def test_catalog_text_lists_callables_and_knowledge(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(root, "echo", type="tool", description="Echo args.")
    _write_skill(root, "docs", type="knowledge", description="Knowledge docs.")

    registry = SkillRegistry(roots=[root])
    registry.discover()

    text = registry.catalog_text()
    assert "echo" in text and "Echo args." in text
    assert "docs" in text and "Knowledge docs." in text


# --- Progressive disclosure --------------------------------------------------
#
# The base agent sees the catalog ``description`` (in instructions) but NOT the skill
# tool schemas; after ``load_capability("skills")`` the skill tools are visible. We
# inspect via the model function's ``info.function_tools`` (FunctionModel has no
# ``last_model_request_parameters``) and the recorded messages' instructions text.


def _write_project_skill(workspace: Path, name: str, *, type: str = "tool", **extra: str) -> None:
    """Write a skill under ``<workspace>/deverino/skills/<name>/`` (the project root)."""
    skills_root = workspace / "deverino" / "skills"
    _write_skill(skills_root, name, type=type, **extra)


def test_skill_catalog_hides_tools_until_loaded(tmp_path: Path):
    """Skill tools are hidden until ``load_capability``.

    The catalog description appears in the first request's instructions; the only
    function tool the model sees initially is ``load_capability``. After the model calls
    ``load_capability("skills")``, the skill tool (``echo_skill``) becomes visible on
    the next request.
    """
    _write_project_skill(
        tmp_path,
        "echo_skill",
        type="tool",
        description="Echo back the arguments.",
        parameters='{"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]}',
    )
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    seen_tools: list[list[str]] = []
    instructions: list[str] = []
    step = {"i": 0}

    async def model(messages, info):
        # Capture what the model sees on each request.
        seen_tools.append([t.name for t in info.function_tools])
        instructions.append(getattr(messages[-1], "instructions", "") or "")
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        result = agent.run_sync("use the echo skill", deps=deps)

    assert result.output == "done"
    # Request 1: only load_capability is visible — the skill tool schema is hidden.
    assert "echo_skill" not in seen_tools[0]
    assert "load_capability" in seen_tools[0]
    # The catalog description (with the echo entry) steers the model to load it.
    assert "echo_skill" in instructions[0]
    assert "Echo back the arguments." in instructions[0]
    # Request 2: after load_capability("skills"), the skill tool is now visible.
    assert "echo_skill" in seen_tools[1]
    assert "load_capability" in seen_tools[1]  # stays visible (stable tool set)


def test_skill_catalog_absent_when_no_skills(tmp_path: Path):
    """An empty registry adds no load_capability — tested at the registry level.

    ``make_deps`` always includes the system skills root (which now ships
    ``delegate_task``), so an empty registry only arises when ``SkillRegistry`` is built
    with empty/absent roots. We assert the skip predicate (``is_empty``) the capability
    wiring uses, plus that a capability built from an empty registry advertises no tools.
    """
    from deverino_v2.skills import SkillRegistry

    empty = SkillRegistry(roots=[tmp_path / "nonexistent"])
    empty.discover()
    assert empty.is_empty() is True
    # build_tools() yields nothing, and the catalog text is empty.
    assert empty.build_tools() == []
    assert empty.catalog_text() == ""


# --- Execution ---------------------------------------------------------------
#
# A temp ``skill.py`` with ``async def execute``; FunctionModel issues the tool call; the
# closure resolves the manifest, imports ``skill.py``, calls ``execute``, returns its result.


def _write_full_skill(
    root: Path,
    name: str,
    *,
    parameters: str,
    skill_py: str,
    description: str = "A test skill.",
    type: str = "skill",
    permissions: str = "{}",
) -> Path:
    """Write a SKILL.md + skill.py under ``root/<name>/`` (full skill, with executable)."""
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    skill_dir.joinpath("SKILL.md").write_text(
        "---\n"
        f"name: {name!r}\n"
        f"description: {description!r}\n"
        f"type: {type!r}\n"
        f"parameters: {parameters}\n"
        f"permissions: {permissions}\n"
        "---\n"
        f"body for {name}\n"
    )
    skill_dir.joinpath("skill.py").write_text(skill_py)
    return skill_dir


_ECHO_SKILL_PY = '''\
from __future__ import annotations
from typing import Any
from deverino_v2.skills import SkillContext

async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Echo the message back, recording the skill name + run id."""
    msg = arguments.get("message", "")
    return f"echo:{msg} (skill={ctx.skill_name}, run={ctx.run_id})"
'''


def test_skill_execution_end_to_end(tmp_path: Path):
    """The tool closure imports ``skill.py`` and calls ``execute``."""
    skills_root = tmp_path / "deverino" / "skills"
    _write_full_skill(
        skills_root,
        "echo",
        parameters='{"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}',
        skill_py=_ECHO_SKILL_PY,
        description="Echo back the message.",
    )
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            # Load the skill catalog, then call echo.
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="echo", args={"message": "hello"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        result = agent.run_sync("echo hello", deps=deps)

    assert result.output == "done"
    # The skill executed: its ToolReturned event carries the echoed content.
    tool_returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "echo"
    ]
    assert tool_returns, "echo skill produced no ToolReturned event"
    returned = tool_returns[0]
    assert returned.failed is False
    assert "echo:hello" in returned.result
    assert "skill=echo" in returned.result


def test_skill_execution_sync_execute_also_works(tmp_path: Path):
    """``execute`` may be sync; the closure awaits only coroutines."""
    skills_root = tmp_path / "deverino" / "skills"
    _write_full_skill(
        skills_root,
        "sync_echo",
        parameters='{"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}',
        skill_py=(
            "from __future__ import annotations\n"
            "from typing import Any\n"
            "from deverino_v2.skills import SkillContext\n\n"
            "def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:\n"
            "    return \"sync:\" + arguments.get('message','')\n"
        ),
    )
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="sync_echo", args={"message": "hi"})]
            )
        return ModelResponse(parts=[TextPart(content="ok")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("go", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "sync_echo"
    ]
    assert returns and "sync:hi" in returns[0].result


def test_skill_execution_receives_skill_context(tmp_path: Path):
    """``execute`` receives a SkillContext with workspace/run_id/arguments from Deps."""
    skills_root = tmp_path / "deverino" / "skills"
    _write_full_skill(
        skills_root,
        "probe",
        parameters='{"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}',
        skill_py=(
            "from __future__ import annotations\n"
            "from typing import Any\n"
            "from deverino_v2.skills import SkillContext\n\n"
            "async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:\n"
            "    return f\"ws={ctx.workspace.name}|run={bool(ctx.run_id)}|args={arguments['q']}\"\n"
        ),
    )
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="probe", args={"q": "x"})])
        return ModelResponse(parts=[TextPart(content="ok")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("go", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "probe"
    ]
    assert returns
    # workspace is the tmp_path; run_id is a non-empty uuid string.
    assert f"ws={tmp_path.name}" in returns[0].result
    assert "run=True" in returns[0].result
    assert "args=x" in returns[0].result


_AGENT_MEMORY_SKILL_PY = '''\
from __future__ import annotations
from typing import Any
from deverino_v2.blackboard import MemorySearchRequest, MemoryWriteRequest
from deverino_v2.skills import SkillContext

async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Write when granted, then read back — reporting whichever half is refused."""
    memory = ctx.blackboard.agent_memory
    try:
        await memory.write(MemoryWriteRequest(kind="decision", content=arguments["content"]))
        wrote = "ok"
    except PermissionError as exc:
        wrote = f"refused:{exc}"
    hits = await memory.search(MemorySearchRequest())
    return f"wrote={wrote}|read={[hit.memory.content for hit in hits]}"
'''


def _run_agent_memory_skill(tmp_path: Path, permissions: str):
    """Drive the skill through the registry closure — the path production uses."""
    _write_full_skill(
        tmp_path / "deverino" / "skills",
        "remember",
        parameters='{"type": "object", "properties": {"content": {"type": "string"}}, "required": ["content"]}',
        skill_py=_AGENT_MEMORY_SKILL_PY,
        permissions=permissions,
    )
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="remember", args={"content": "use uv"})]
            )
        return ModelResponse(parts=[TextPart(content="ok")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("go", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "remember"
    ]
    assert returns
    return deps, returns[0].result


def test_skill_writes_agent_memory_when_granted(tmp_path: Path):
    deps, result = _run_agent_memory_skill(tmp_path, "{agent_memory: read_write}")
    assert result == "wrote=ok|read=['use uv']"
    assert [r.content for r in deps.blackboard.agent_memory._records.values()] == ["use uv"]


def test_skill_agent_memory_write_is_refused_on_a_read_grant(tmp_path: Path):
    # The exit criterion that Feature 2 lacked: an unpermitted *write* raises, and
    # the refusal reaches the skill rather than being silently dropped.
    deps, result = _run_agent_memory_skill(tmp_path, "{agent_memory: read}")
    assert result.startswith("wrote=refused:")
    assert "cannot record a decision memory" in result
    assert result.endswith("|read=[]")
    # Refused before publication: nothing entered the log or the projection.
    assert not any(isinstance(e.event, MemoryRecorded) for e in deps.bus.store._events)
    assert deps.blackboard.agent_memory._records == {}


def test_skill_agent_memory_read_is_refused_without_a_grant(tmp_path: Path):
    # A grant on the `memory` scratchpad does not open the typed layer. The skill
    # catches PermissionError only around `write`, so the denied attribute access
    # propagates out of the run: a skill's own memory call fails loud (spec §7).
    with pytest.raises(PermissionError, match="cannot read blackboard repo 'agent_memory'"):
        _run_agent_memory_skill(tmp_path, "{memory: read_write}")


# --- Enforcement parity ------------------------------------------------------
#
# A skill called twice with identical args is refused by ToolPolicy and a failed
# ToolReturned is published — the same control flow as builtin tools.


def test_duplicate_skill_call_is_refused(tmp_path: Path):
    """Skill calls flow through ToolPolicy: a repeated (skill, args) is refused."""
    skills_root = tmp_path / "deverino" / "skills"
    _write_full_skill(
        skills_root,
        "echo",
        parameters='{"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}',
        skill_py=_ECHO_SKILL_PY,
    )
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] in (2, 3):
            # Same skill, same args twice → the second is refused by dedup.
            return ModelResponse(parts=[ToolCallPart(tool_name="echo", args={"message": "dup"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("echo twice", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "echo"
    ]
    assert len(returns) == 2
    assert returns[0].failed is False  # first call executed
    assert returns[1].failed is True  # second refused by dedup
    assert "echo:dup" in returns[0].result


# --- Bundled delegation ------------------------------------------------------


def test_delegate_task_is_discovered_as_a_system_skill(tmp_path: Path):
    """delegate_task ships in the package; make_deps discovers it from the system root."""
    deps = make_deps(tmp_path)  # tmp_path has no project skills; system root is the package.
    manifest = deps.skills.resolve("delegate_task")
    assert manifest is not None
    assert manifest.type == "skill"
    assert manifest.entrypoint == ("skill", "execute")
    # It is registered as a tool (auto_invokable defaults to True).
    tools = deps.skills.build_tools()
    assert any(t.name == "delegate_task" for t in tools)
    # The catalog text lists it (the model's steering hint).
    assert "delegate_task" in deps.skills.catalog_text()


def _delegate_ctx(deps, **arguments):
    """Build a delegate_task SkillContext with the skill's permitted blackboard view."""
    from deverino_v2.blackboard.permissions import SkillBlackboard, SkillPermissions
    from deverino_v2.skills import SkillContext

    perms = SkillPermissions.from_mapping({"memory": "read_write", "state": "read"})
    deps.blackboard.set_session("t")
    return SkillContext(
        workspace=deps.workspace,
        bus=deps.bus,
        state=deps.state,
        skills=deps.skills,
        run_id="t",
        skill_name="delegate_task",
        arguments=arguments,
        blackboard=SkillBlackboard(deps.blackboard, perms),
        retrieval=deps.retrieval,
    )


async def test_delegate_task_execute_returns_json_in_mock_mode(tmp_path: Path):
    """execute runs a mock sub-agent and returns its JSON result."""
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    deps = make_deps(tmp_path)
    # Build a SkillContext by hand (the tool closure builds it from RunContext; here we
    # exercise execute directly with a hand-built context).
    ctx = _delegate_ctx(deps, persona="web_researcher", objective="summarize X")
    result = await execute(
        ctx, {"persona": "web_researcher", "objective": "summarize X", "use_mock": True}
    )
    payload = json.loads(result)
    assert payload["status"] == "completed"
    assert "Mock synthesis" in payload["summary"]
    assert payload["artifacts"]["persona"] == "web_researcher"


async def test_delegate_task_writes_result_to_blackboard_memory(tmp_path: Path):
    """Execution persists the delegated result to blackboard memory."""
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    deps = make_deps(tmp_path)
    ctx = _delegate_ctx(deps, persona="web_researcher", objective="summarize X")
    await execute(ctx, {"persona": "web_researcher", "objective": "summarize X", "use_mock": True})
    stored = await deps.blackboard.memory.read("delegate_task:web_researcher")
    assert stored is not None
    payload = json.loads(stored)
    assert payload["status"] == "completed"
    assert payload["artifacts"]["persona"] == "web_researcher"


async def test_delegate_task_memory_write_denied_still_returns_result(tmp_path: Path):
    """A skill without memory write permission returns its result (best-effort)."""
    from deverino_v2.blackboard.permissions import SkillBlackboard, SkillPermissions
    from deverino_v2.skills import SkillContext
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    deps = make_deps(tmp_path)
    deps.blackboard.set_session("t")
    perms = SkillPermissions.from_mapping({"memory": "none"})  # no write, no read
    ctx = SkillContext(
        workspace=deps.workspace,
        bus=deps.bus,
        state=deps.state,
        skills=deps.skills,
        run_id="t",
        skill_name="delegate_task",
        arguments={"persona": "web_researcher", "objective": "summarize X"},
        blackboard=SkillBlackboard(deps.blackboard, perms),
        retrieval=deps.retrieval,
    )
    result = await execute(
        ctx, {"persona": "web_researcher", "objective": "summarize X", "use_mock": True}
    )
    assert json.loads(result)["status"] == "completed"
    assert await deps.blackboard.memory.read("delegate_task:web_researcher") is None


async def test_delegate_task_rejects_escalating_access_without_model_call(
    tmp_path: Path, monkeypatch
):
    """Denied caller access never creates a delegated child."""
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    called = False

    async def unexpected_run(**_kwargs):
        nonlocal called
        called = True
        raise AssertionError("a denied delegation must not create a child")

    monkeypatch.setattr(
        "deverino_v2.skills.system_skills.delegate_task.skill.run_delegated_agent",
        unexpected_run,
    )
    result = await execute(
        _delegate_ctx(make_deps(tmp_path)),
        {"persona": "unknown", "objective": "inspect", "access": "repo_read", "use_mock": True},
    )

    assert json.loads(result)["status"] == "blocked"
    assert called is False


async def test_delegate_task_returns_result_when_memory_record_is_too_large(
    tmp_path: Path, monkeypatch
):
    """Memory persistence failure leaves a completed delegated result intact."""
    from deverino_v2.blackboard.memory import MemoryRepo
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    async def reject_oversized_record(_self, _key: str, _payload: str) -> None:
        raise ValueError("memory record exceeds its size limit")

    monkeypatch.setattr(MemoryRepo, "write", reject_oversized_record)
    result = await execute(
        _delegate_ctx(make_deps(tmp_path)),
        {"persona": "researcher", "objective": "summarize", "use_mock": True},
    )

    assert json.loads(result)["status"] == "completed"


async def test_delegate_task_execute_requires_persona_and_objective(tmp_path: Path):
    """execute raises ValueError on a missing required argument (contract pin)."""
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    deps = make_deps(tmp_path)
    ctx = _delegate_ctx(deps)
    with pytest.raises(ValueError, match="persona"):
        await execute(ctx, {"objective": "x", "use_mock": True})
    with pytest.raises(ValueError, match="objective"):
        await execute(ctx, {"persona": "x", "use_mock": True})


async def test_delegate_task_loads_persona_from_workspace(tmp_path: Path):
    """execute reads a persona template from <workspace>/deverino/personas/<name>.md."""
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    personas = tmp_path / "deverino" / "personas"
    personas.mkdir(parents=True)
    (personas / "researcher.md").write_text("You are a meticulous research sub-agent.")

    deps = make_deps(tmp_path)
    ctx = _delegate_ctx(deps, persona="researcher")
    result = await execute(ctx, {"persona": "researcher", "objective": "find Y", "use_mock": True})
    assert json.loads(result)["status"] == "completed"
    # The mock output does not echo the persona text, but execute did load the file
    # (no FileNotFoundError) — proven by a successful return here.


def test_delegate_task_loads_bundled_persona_and_strips_frontmatter(tmp_path: Path):
    """_load_persona reads a bundled persona, using only the body as the system prompt."""
    from deverino_v2.skills.system_skills.delegate_task.skill import _load_persona

    # A bare workspace (no personas dir) → bundled `researcher` resolves.
    deps = make_deps(tmp_path)
    ctx = _delegate_ctx(deps, persona="researcher")
    body = _load_persona(ctx, "researcher")
    # Frontmatter is stripped: the YAML fence and `name:`/`output_artifacts:` fields are gone.
    assert "---" not in body
    assert "output_artifacts" not in body
    # The body (the actual system prompt) is present.
    assert "research sub-agent" in body
    assert "Output contract" in body


def test_delegate_task_workspace_persona_overrides_bundled(tmp_path: Path):
    """A workspace persona wins over a bundled persona of the same name."""
    from deverino_v2.skills.system_skills.delegate_task.skill import _load_persona

    personas = tmp_path / "deverino" / "personas"
    personas.mkdir(parents=True)
    (personas / "researcher.md").write_text("You are a meticulous research sub-agent.")

    deps = make_deps(tmp_path)
    ctx = _delegate_ctx(deps, persona="researcher")
    body = _load_persona(ctx, "researcher")
    # The workspace override (plain text, no frontmatter) is used verbatim, not the
    # bundled researcher body.
    assert body == "You are a meticulous research sub-agent."


def test_delegate_task_unknown_persona_falls_back_to_inline_default(tmp_path: Path):
    """An unknown persona name falls back to the inline default, not an error."""
    from deverino_v2.skills.system_skills.delegate_task.skill import (
        _DEFAULT_PERSONA,
        _load_persona,
    )

    deps = make_deps(tmp_path)
    ctx = _delegate_ctx(deps, persona="does_not_exist")
    assert _load_persona(ctx, "does_not_exist") == _DEFAULT_PERSONA


# --- list_personas (persona discovery) ----------------------------------------
#
# The model picks a persona for `delegate_task` by calling `list_personas` (rides the
# `skills` capability, like `read_skill`). Discovery shares roots + precedence with
# `delegate_task._load_persona` via `skills.personas`.


def test_list_personas_lists_bundled_personas(tmp_path: Path):
    """persona_catalog_text lists every bundled persona with name + when_to_use."""
    from deverino_v2.skills import persona_catalog_text

    text = persona_catalog_text(tmp_path)
    # The five shipped personas are present, each with its `when_to_use` steering hint.
    for name in ("researcher", "code-reviewer", "diagnoser", "planner", "summarizer"):
        assert f"- {name}:" in text
    assert "use when:" in text
    # Frontmatter-only fields are NOT leaked into the listing.
    assert "output_artifacts" not in text


def test_list_personas_workspace_override_shadows_bundled(tmp_path: Path):
    """A workspace persona of the same name replaces the bundled one in the listing."""
    from deverino_v2.skills import persona_catalog_text

    personas = tmp_path / "deverino" / "personas"
    personas.mkdir(parents=True)
    (personas / "researcher.md").write_text(
        "---\nname: researcher\ndescription: workspace-only researcher.\n"
        "when_to_use: when the workspace override is in effect.\n---\nbody\n"
    )

    text = persona_catalog_text(tmp_path)
    # The workspace override appears (not the bundled description); only one entry.
    assert "workspace-only researcher." in text
    assert text.count("- researcher:") == 1


def test_resolve_persona_exposes_a_context_only_narrowing_request(tmp_path: Path):
    """A listable persona carries validated narrowing metadata to delegation."""
    from deverino_v2.skills import resolve_persona

    root = tmp_path / "deverino" / "personas"
    root.mkdir(parents=True)
    (root / "planner.md").write_text(
        "---\nname: planner\ndescription: p\nwhen_to_use: p\n"
        "capability_profile: context_only\nmax_tool_calls: 3\n---\nbody\n"
    )

    resolved = resolve_persona(tmp_path, "planner")

    assert resolved is not None
    assert resolved.body == "body"
    assert resolved.persona_requested_profile is not None
    assert resolved.persona_requested_profile.value == "context_only"
    assert resolved.max_tool_calls == 3


def test_resolve_persona_rejects_unknown_capability_profile(tmp_path: Path):
    """An unknown metadata profile must not widen a delegated persona's authority."""
    from deverino_v2.skills import resolve_persona

    root = tmp_path / "deverino" / "personas"
    root.mkdir(parents=True)
    source = root / "planner.md"
    source.write_text("---\ncapability_profile: repo_write\n---\nbody\n")

    with pytest.raises(ValueError, match=rf"{source}.*capability_profile"):
        resolve_persona(tmp_path, "planner")


@pytest.mark.parametrize("raw_max_tool_calls", ["true", "0", '"3"'])
def test_resolve_persona_rejects_malformed_tool_budget(tmp_path: Path, raw_max_tool_calls: str):
    """Tool budgets must be positive integers rather than YAML-coerced values."""
    from deverino_v2.skills import resolve_persona

    root = tmp_path / "deverino" / "personas"
    root.mkdir(parents=True)
    source = root / "planner.md"
    source.write_text(f"---\nmax_tool_calls: {raw_max_tool_calls}\n---\nbody\n")

    with pytest.raises(ValueError, match=rf"{source}.*max_tool_calls"):
        resolve_persona(tmp_path, "planner")


def test_resolve_persona_preserves_plain_text_personas(tmp_path: Path):
    """A legacy frontmatter-less persona remains usable through both surfaces."""
    from deverino_v2.skills import resolve_persona
    from deverino_v2.skills.personas import persona_body

    root = tmp_path / "deverino" / "personas"
    root.mkdir(parents=True)
    (root / "legacy.md").write_text("  plain persona body\n")

    resolved = resolve_persona(tmp_path, "legacy")

    assert resolved is not None
    assert resolved.body == "plain persona body"
    assert resolved.persona_requested_profile is None
    assert resolved.max_tool_calls is None
    assert persona_body(tmp_path, "legacy") == "plain persona body"


@pytest.mark.parametrize(
    "text",
    [
        "---\nname: planner\n",
        "--- not-a-fence\nname: planner\n---\nbody\n",
    ],
)
def test_resolve_persona_rejects_unterminated_or_malformed_frontmatter(tmp_path: Path, text: str):
    """A fence signals frontmatter, so invalid fenced personas cannot become legacy text."""
    from deverino_v2.skills import resolve_persona

    root = tmp_path / "deverino" / "personas"
    root.mkdir(parents=True)
    source = root / "planner.md"
    source.write_text(text)

    with pytest.raises(ValueError, match=rf"{source}.*frontmatter"):
        resolve_persona(tmp_path, "planner")


def test_list_personas_empty_when_no_personas(tmp_path: Path):
    """With no bundled + no workspace personas, the listing says so (no error)."""
    import deverino_v2.skills.personas as personas_mod
    from deverino_v2.skills.personas import persona_catalog_text

    # Point discovery at an empty bundled dir by monkeypatching the module constant.
    fake_bundled = tmp_path / "empty_bundled"
    fake_bundled.mkdir()
    orig = personas_mod._BUNDLED_DIR
    personas_mod._BUNDLED_DIR = fake_bundled
    try:
        text = persona_catalog_text(tmp_path)  # no workspace personas either
    finally:
        personas_mod._BUNDLED_DIR = orig
    assert "No personas are available" in text


def test_list_personas_tool_rides_skills_capability(tmp_path: Path):
    """list_personas is hidden until load_capability('skills'), then appears + runs."""
    from pydantic_ai import ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    seen_tools: list[list[str]] = []
    step = {"i": 0}

    async def model(messages, info):
        seen_tools.append([t.name for t in info.function_tools])
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="list_personas", args={})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("list personas", deps=deps)

    # Request 1: list_personas is hidden (deferred); only load_capability is visible.
    assert "list_personas" not in seen_tools[0]
    assert "load_capability" in seen_tools[0]
    # Request 2: after load_capability('skills'), list_personas is visible.
    assert "list_personas" in seen_tools[1]

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "list_personas"
    ]
    assert returns, "list_personas produced no ToolReturned event"
    assert returns[0].failed is False
    assert "researcher" in returns[0].result


def test_personas_surfaced_in_skill_catalog_description(tmp_path: Path):
    """The base agent sees personas before loading the skills capability."""
    from pydantic_ai import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    instructions: list[str] = []
    step = {"i": 0}

    async def model(messages, info):
        instructions.append(getattr(messages[-1], "instructions", "") or "")
        step["i"] += 1
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("anything", deps=deps)

    # Request 1 instructions carry the skills catalog AND the persona listing.
    assert "Personas (for delegate_task" in instructions[0]
    assert "- researcher:" in instructions[0]
    assert "use when:" in instructions[0]


def test_personas_listing_suppressed_when_empty(tmp_path: Path):
    """No personas → the catalog description shows skills only (no "no personas" noise)."""
    from pydantic_ai import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    import deverino_v2.skills.personas as personas_mod

    fake_bundled = tmp_path / "empty_bundled"
    fake_bundled.mkdir()
    orig = personas_mod._BUNDLED_DIR
    personas_mod._BUNDLED_DIR = fake_bundled
    try:
        deps = make_deps(tmp_path)
        agent = build_agent(deps, model="test")
        instructions: list[str] = []
        step = {"i": 0}

        async def model(messages, info):
            instructions.append(getattr(messages[-1], "instructions", "") or "")
            step["i"] += 1
            return ModelResponse(parts=[TextPart(content="done")])

        with agent.override(model=FunctionModel(model)):
            agent.run_sync("anything", deps=deps)
    finally:
        personas_mod._BUNDLED_DIR = orig

    # Skills catalog is present (delegate_task ships from the system root)…
    assert "Skills (call after" in instructions[0]
    # …but no "no personas" hint is appended.
    assert "No personas are available" not in instructions[0]
    assert "Personas (for delegate_task" not in instructions[0]


def test_delegate_task_runs_through_the_agent_tool_seam(tmp_path: Path):
    """End-to-end: the model loads the catalog, calls delegate_task (mock), gets content."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="delegate_task",
                        args={
                            "persona": "researcher",
                            "objective": "summarize Z",
                            "use_mock": True,
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="delegated")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("delegate summarizing Z", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "delegate_task"
    ]
    assert returns, "delegate_task produced no ToolReturned event"
    assert returns[0].failed is False
    assert "Mock synthesis" in returns[0].result


# --- Knowledge serving -------------------------------------------------------


def _write_knowledge_skill(workspace: Path, name: str, *, body: str, **extra: str) -> None:
    """Write a ``type: knowledge`` SKILL.md under the project skills root."""
    skills_root = workspace / "deverino" / "skills"
    skill_dir = skills_root / name
    skill_dir.mkdir(parents=True)
    _RAW = {"aliases", "parameters", "auto_invokable"}
    fields: dict[str, str] = {
        "name": name,
        "description": f"{name} knowledge",
        "type": "knowledge",
        **extra,
    }
    lines: list[str] = []
    for k, v in fields.items():
        if k in _RAW:
            lines.append(f"{k}: {v}")
        else:
            lines.append(f"{k}: {v!r}")
    fm = "\n".join(lines)
    skill_dir.joinpath("SKILL.md").write_text(f"---\n{fm}\n---\n{body}")


def _agent_with_knowledge(workspace: Path) -> tuple[Deps, Agent[Deps, str]]:
    """Build an agent over ``make_deps(workspace)`` + ``build_agent``.

    The workspace's project skills root holds a ``type: knowledge`` skill; the system
    skills root (package) still ships ``delegate_task``. Tests that need a knowledge-only
    registry build a bare registry separately.
    """
    deps = make_deps(workspace)
    agent = build_agent(deps, model="test")
    return deps, agent


def test_read_skill_returns_body(tmp_path: Path):
    """``read_skill`` returns the knowledge skill's markdown body."""
    _write_knowledge_skill(tmp_path, "docs", body="# Docs\n\nKnowledge body here.")
    deps, agent = _agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs"})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"
    ]
    assert returns, "read_skill produced no ToolReturned event"
    assert returns[0].failed is False
    assert "# Docs" in returns[0].result
    assert "Knowledge body here." in returns[0].result


def test_read_skill_resolves_by_alias(tmp_path: Path):
    """``read_skill(alias)`` returns the canonical knowledge skill body."""
    _write_knowledge_skill(
        tmp_path,
        "docs",
        body="# Docs\n\nAlias-resolved body.",
        aliases="[docs-alias]",
    )
    deps, agent = _agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs-alias"})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs via alias", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"
    ]
    assert returns, "read_skill produced no ToolReturned event"
    assert returns[0].failed is False
    assert "Alias-resolved body." in returns[0].result


def test_read_skill_unknown_name_returns_error_string(tmp_path: Path):
    """An unknown or callable skill name returns an error string.

    A name that resolves to a *callable* skill (not knowledge) also hits the unknown path:
    ``knowledge(name)`` returns ``None`` for non-knowledge manifests (Open decision 1), so
    the model sees "unknown knowledge skill: <name>" rather than the callable skill's body.
    """
    # `delegate_task` ships in the package system-skills root → a real callable skill.
    _write_knowledge_skill(tmp_path, "docs", body="# Docs\n\nBody.")
    deps, agent = _agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            # An unknown name.
            return ModelResponse(
                parts=[ToolCallPart(tool_name="read_skill", args={"name": "nope"})]
            )
        if step["i"] == 3:
            # A callable skill name (delegate_task) is NOT knowledge → unknown path.
            return ModelResponse(
                parts=[ToolCallPart(tool_name="read_skill", args={"name": "delegate_task"})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read unknown", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"
    ]
    assert len(returns) == 2
    assert returns[0].failed is False  # unknown name is a normal successful tool call
    assert "unknown knowledge skill: nope" in returns[0].result
    assert returns[1].failed is False
    assert "unknown knowledge skill: delegate_task" in returns[1].result


def test_duplicate_read_skill_call_is_refused(tmp_path: Path):
    """A duplicate ``read_skill("docs")`` call is refused.

    ``read_skill`` flows through the same ``ToolPolicy`` dedup as a callable skill:
    the first call executes, the second is refused and a failed ``ToolReturned`` is published.
    Knowledge calls are not special.
    """
    _write_knowledge_skill(tmp_path, "docs", body="# Docs\n\nBody.")
    deps, agent = _agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] in (2, 3):
            # Same read_skill, same args twice → the second is refused by dedup.
            return ModelResponse(
                parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs"})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs twice", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"
    ]
    assert len(returns) == 2
    assert returns[0].failed is False  # first call executed
    assert returns[1].failed is True  # second refused by dedup
    assert "# Docs" in returns[0].result


def test_knowledge_only_workspace_offers_read_skill(tmp_path: Path):
    """A knowledge-only registry exposes ``read_skill`` through the capability.

    A registry with knowledge skills but no callable tools is NOT empty
    (``is_empty()`` checks ``_tools and _knowledge``), so ``build_agent`` adds the
    ``SkillCatalog`` capability and ``load_capability("skills")`` reveals ``read_skill``.
    Knowledge-only workspaces still benefit from progressive disclosure.
    """
    # Build a registry with ONLY a knowledge skill (no system-skills root → no callable).
    knowledge_root = tmp_path / "skills"
    skill_dir = knowledge_root / "docs"
    skill_dir.mkdir(parents=True)
    skill_dir.joinpath("SKILL.md").write_text(
        "---\nname: docs\ndescription: docs knowledge\ntype: knowledge\n---\n# Docs\n\nBody.\n"
    )
    registry = SkillRegistry(roots=[knowledge_root])
    registry.discover()
    assert registry.is_empty() is False  # knowledge skills make it non-empty

    # Build an agent whose only capability is the catalog over this knowledge-only registry.
    deps = make_deps(tmp_path)
    # Override the deps.skills with our knowledge-only registry.
    deps_knowledge_only = _deps_with_skills(deps, registry)
    agent = build_agent(deps_knowledge_only, model="test")

    seen_tools: list[list[str]] = []
    step = {"i": 0}

    async def model(messages, info):
        seen_tools.append([t.name for t in info.function_tools])
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs"})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs", deps=deps_knowledge_only)

    # Request 1: read_skill hidden (catalog deferred); request 2: visible after load.
    assert "read_skill" not in seen_tools[0]
    assert "read_skill" in seen_tools[1]
    # And it actually served the body end-to-end.
    returns = [
        e.event
        for e in deps_knowledge_only.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"
    ]
    assert returns and "# Docs" in returns[0].result


def _deps_with_skills(deps: Deps, registry: SkillRegistry) -> Deps:
    """Return a copy of ``deps`` with ``skills`` replaced (knowledge-only registry test)."""
    import dataclasses

    return dataclasses.replace(deps, skills=registry)


# --- search_papers -----------------------------------------------------------


def _search_ctx(deps: Deps, retrieval, **arguments):
    """Build a search_papers SkillContext over a supplied retrieval service."""
    from deverino_v2.blackboard.permissions import SkillBlackboard, SkillPermissions
    from deverino_v2.skills import SkillContext

    perms = SkillPermissions.from_mapping({"memory": "read_write", "state": "read"})
    deps.blackboard.set_session("t")
    return SkillContext(
        workspace=deps.workspace,
        bus=deps.bus,
        state=deps.state,
        skills=deps.skills,
        run_id="t",
        skill_name="search_papers",
        arguments=arguments,
        blackboard=SkillBlackboard(deps.blackboard, perms),
        retrieval=retrieval,
    )


class _StubRetrieval:
    """Stands in for RetrievalService; records the call and returns fixed papers."""

    def __init__(self, papers=(), error: Exception | None = None):
        self.papers = list(papers)
        self.error = error
        self.calls: list[dict] = []

    async def search(self, query, *, mode="hybrid", filters=None, top_k=10):
        self.calls.append({"query": query, "mode": mode, "filters": filters, "top_k": top_k})
        if self.error is not None:
            raise self.error
        return self.papers


def _paper_result(title: str, relevance: float = 0.9):
    from deverino_v2.vespa.models import PaperResult, SearchHit

    hit = SearchHit(
        chunk_id="2301.01234v2#3",
        paper_id="2301.01234",
        version=2,
        title=title,
        section_path="3 Results",
        text="The hybrid profile improves recall at ten over BM25.",
        relevance=relevance,
    )
    return PaperResult(
        paper_id="2301.01234",
        version=2,
        title=title,
        authors=("Ada Lovelace", "Alan Turing"),
        categories=("cs.IR",),
        relevance=relevance,
        hits=(hit,),
    )


async def test_search_papers_renders_titles_not_bare_identifiers(tmp_path: Path):
    """A result a model can reason about names the paper, not just its arXiv id."""
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("Retrieval Over Scientific Abstracts")])

    result = await execute(_search_ctx(deps, retrieval), {"query": "hybrid ranking"})

    assert "Retrieval Over Scientific Abstracts" in result
    assert "Ada Lovelace, Alan Turing" in result
    assert "arXiv:2301.01234v2" in result
    assert "[cs.IR]" in result
    assert "3 Results: The hybrid profile improves recall" in result


async def test_search_papers_passes_mode_filters_and_top_k_through(tmp_path: Path):
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("A Paper")])

    await execute(
        _search_ctx(deps, retrieval),
        {"query": "x", "mode": "bm25", "categories": ["cs.IR"], "top_k": 3},
    )

    call = retrieval.calls[0]
    assert call["mode"] == "bm25"
    assert call["top_k"] == 3
    assert call["filters"].categories == ("cs.IR",)


async def test_search_papers_rejects_an_unknown_mode(tmp_path: Path):
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    ctx = _search_ctx(deps, _StubRetrieval())

    with pytest.raises(ValueError, match="unknown mode"):
        await execute(ctx, {"query": "x", "mode": "magic"})
    with pytest.raises(ValueError, match="query"):
        await execute(ctx, {"query": "  "})


async def test_search_papers_says_the_corpus_is_empty_rather_than_the_field_is(
    tmp_path: Path,
):
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)

    result = await execute(_search_ctx(deps, _StubRetrieval()), {"query": "quasars"})

    assert "lacks coverage" in result


async def test_search_papers_survives_an_unreachable_index(tmp_path: Path):
    """An index that is down is an answer to relay, not an exception to raise at the model."""
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval(error=ConnectionError("connection refused"))

    result = await execute(_search_ctx(deps, retrieval), {"query": "x"})

    assert "could not be reached" in result
    assert "deverino-ingest" in result


async def test_search_papers_warns_that_vector_ranking_never_returns_nothing(
    tmp_path: Path,
):
    """ANN always returns its k nearest, so weak matches must be labelled as weak."""
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("An Unrelated Paper", relevance=0.11)])

    hybrid = await execute(_search_ctx(deps, retrieval), {"query": "quasars"})
    lexical = await execute(_search_ctx(deps, retrieval), {"query": "quasars", "mode": "bm25"})

    assert "does not cover the query" in hybrid
    assert "does not cover the query" not in lexical


async def test_search_papers_scopes_a_query_to_named_papers(tmp_path: Path):
    """paper_ids is what turns corpus search into interrogation of one paper.

    The versioned id is the only form the model ever holds: results render
    ``arXiv:2409.00872v2`` and ``read_paper`` requires it. The index keys chunks by the bare
    id, so passing the versioned form through unchanged matched nothing against a real
    corpus. The skill strips the version, and this asserts the form that reaches the index.
    """
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("A Paper")])

    await execute(
        _search_ctx(deps, retrieval),
        {"query": "memory eviction", "paper_ids": ["2409.00872v2"]},
    )

    filters = retrieval.calls[0]["filters"]
    assert filters.paper_ids == ("2409.00872",)
    assert filters.categories == ()


async def test_search_papers_accepts_a_bare_paper_id_unchanged(tmp_path: Path):
    """Stripping must not eat an id that never carried a version."""
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("A Paper")])

    await execute(
        _search_ctx(deps, retrieval),
        {"query": "memory eviction", "paper_ids": ["2409.00872"]},
    )

    assert retrieval.calls[0]["filters"].paper_ids == ("2409.00872",)


async def test_search_papers_sends_no_filters_when_none_are_given(tmp_path: Path):
    """An empty QueryFilters would put an empty where-clause on every plain search."""
    from deverino_v2.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("A Paper")])

    await execute(_search_ctx(deps, retrieval), {"query": "memory eviction"})

    assert retrieval.calls[0]["filters"] is None


def test_search_papers_manifest_advertises_paper_ids(tmp_path: Path):
    """The model can only send an argument the frontmatter schema declares."""
    manifest = make_deps(tmp_path).skills.resolve("search_papers")

    assert manifest is not None
    assert "paper_ids" in manifest.parameters["properties"]


# --- read_paper --------------------------------------------------------------

_TITLE = "SAGE: Self-evolving Agents"


def _corpus(tmp_path: Path, *, sections=None, versions=(2,), abstract="An abstract."):
    """Write a manifest + parsed cache under tmp_path's corpus root.

    Section paths are given as the part *after* the shared title root; the fixture prefixes
    the title so the render-side strip has something to remove. An empty path means the
    title-only section every real paper opens with.
    """
    from deverino_v2.documents.ingest import corpus_root
    from deverino_v2.documents.manifest import CorpusManifest
    from deverino_v2.documents.models import PaperMetadata, ParsedDocument, Section

    pairs = sections or [("", "Title block."), ("1 Introduction", "Intro.")]
    manifest = CorpusManifest(corpus_root(tmp_path))
    for version in versions:
        paper = PaperMetadata(
            paper_id="2409.00872",
            version=version,
            title=_TITLE,
            categories=("cs.CL",),
            abstract=abstract,
        )
        manifest.add(paper)
        manifest.advance(paper.versioned_id, "parsed", parser="pymupdf4llm")
        manifest.write_parsed(
            paper.versioned_id,
            ParsedDocument(
                paper_id=paper.paper_id,
                version=version,
                sections=tuple(
                    Section(path=_TITLE if not path else f"{_TITLE} > {path}", text=text)
                    for path, text in pairs
                ),
            ),
        )
    manifest.save()
    return manifest


def _read_paper_ctx(deps: Deps, **arguments):
    from deverino_v2.blackboard.permissions import SkillBlackboard, SkillPermissions
    from deverino_v2.skills import SkillContext

    return SkillContext(
        workspace=deps.workspace,
        bus=deps.bus,
        state=deps.state,
        skills=deps.skills,
        run_id="t",
        skill_name="read_paper",
        arguments=arguments,
        blackboard=SkillBlackboard(deps.blackboard, SkillPermissions.from_mapping(None)),
        retrieval=deps.retrieval,
    )


async def test_read_paper_outline_strips_the_shared_title_prefix(tmp_path: Path):
    """An outline of 36 lines each carrying a 70-char title prefix is unreadable."""
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title block."), ("3 Method > 3.1 Memory", "Mem.")])

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2"})

    assert "3 Method > 3.1 Memory" in result
    assert f"{_TITLE} > 3 Method" not in result
    assert "Front Matter" in result  # the title-only section keeps an addressable label
    assert "arXiv:2409.00872v2" in result
    assert "An abstract." in result
    assert "(4 chars)" in result  # per-section counts are the parse-quality signal


async def test_read_paper_outline_disambiguates_repeated_paths(tmp_path: Path):
    """85 sections in 8 corpus papers share a path; without this they are unreachable."""
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("D Reference > }", "First."), ("D Reference > }", "Second.")])

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2"})

    assert "D Reference > } (2)" in result


async def test_read_paper_resolves_a_bare_id_and_states_the_version(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872"})

    assert "arXiv:2409.00872v2" in result


async def test_read_paper_lists_versions_rather_than_guessing(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, versions=(1, 2))

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872"})

    assert "2409.00872v1" in result
    assert "2409.00872v2" in result
    assert "An abstract." not in result  # nothing was read


async def test_read_paper_reports_an_unknown_paper_without_raising(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(_read_paper_ctx(deps), {"paper_id": "1234.56789"})

    assert "not in the corpus" in result
    assert "search_papers" in result


async def test_read_paper_reports_a_missing_parse_and_points_at_the_index(tmp_path: Path):
    from deverino_v2.documents.ingest import corpus_root
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)
    (corpus_root(tmp_path) / "parsed" / "2409.00872v2.json").unlink()

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2"})

    assert "no parsed text" in result
    assert "paper_ids" in result


async def test_read_paper_requires_a_paper_id(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    with pytest.raises(ValueError, match="paper_id"):
        await execute(_read_paper_ctx(make_deps(tmp_path)), {"paper_id": " "})


async def test_read_paper_reads_a_section_by_exact_path(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title."), ("3 Method > 3.1 Memory", "Slots evict on age.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "3 Method > 3.1 Memory"}
    )

    assert "Slots evict on age." in result
    assert "arXiv:2409.00872v2" in result  # the version is stated on a section read too


async def test_read_paper_matches_a_section_by_case_insensitive_suffix(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title."), ("3 Method > 3.1 Memory", "Slots evict on age.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "3.1 memory"}
    )

    assert "Slots evict on age." in result


async def test_read_paper_lists_candidates_rather_than_picking_one(tmp_path: Path):
    """Suffix collisions occur in 11 of 87 corpus papers; guessing would be silent."""
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(
        tmp_path,
        sections=[("2 Related > Memory", "Prior work."), ("3 Method > Memory", "Ours.")],
    )

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "Memory"})

    assert "2 Related > Memory" in result
    assert "3 Method > Memory" in result
    assert "Prior work." not in result
    assert "Ours." not in result


async def test_read_paper_reaches_a_disambiguated_section(tmp_path: Path):
    """The path the outline printed is the path that reads it, repeats included."""
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("D Reference > }", "First."), ("D Reference > }", "Second.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "D Reference > } (2)"}
    )

    assert "Second." in result
    assert "First." not in result


async def test_read_paper_reports_an_unknown_section(tmp_path: Path):
    from deverino_v2.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "Appendix C"}
    )

    assert "no section" in result
    assert "1 Introduction" in result  # the outline's own format, so the model can retry


async def test_read_paper_caps_a_runaway_section(tmp_path: Path):
    """The largest section in the corpus is 96,562 chars, about 24k tokens in one return."""
    from deverino_v2.skills.system_skills.read_paper.skill import _SECTION_CHARS, execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title."), ("3 Method", "x" * (_SECTION_CHARS + 500))])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "3 Method"}
    )

    assert len(result) < _SECTION_CHARS + 1_000
    assert "truncated" in result
    assert "paper_ids" in result  # the marker names the way to get the rest


# --- paper_to_implementation -------------------------------------------------


def test_paper_to_implementation_is_knowledge_not_a_tool(tmp_path: Path):
    """A knowledge skill is served by read_skill and never registered as a tool."""
    deps = make_deps(tmp_path)

    manifest = deps.skills.knowledge("paper_to_implementation")

    assert manifest is not None
    assert manifest.type == "knowledge"
    assert "paper_to_implementation" not in {t.name for t in deps.skills.build_tools()}
    assert "read_skill(name)" in deps.skills.catalog_text()


def test_paper_to_implementation_names_the_tool_at_every_step(tmp_path: Path):
    """The procedure is only useful if it names what to call; assert on the body directly."""
    manifest = make_deps(tmp_path).skills.knowledge("paper_to_implementation")

    assert manifest is not None
    for named in ("paper_memory", "search_papers", "read_paper", "paper_ids", "docs/"):
        assert named in manifest.body
    # Both ends of the procedure run through `paper_memory`: the recall at step 1 and the
    # write at step 7. `remember` no longer appears as a tool name (only inside the prose
    # "a remembered version"), so count the tool call rather than the word.
    assert manifest.body.count("`paper_memory`") >= 2


def test_read_skill_serves_the_paper_workflow(tmp_path: Path):
    """The 4d path reaches the procedure with no callable tool involved."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(tool_name="read_skill", args={"name": "paper_to_implementation"})
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("how do I turn a paper into a design doc", deps=deps)

    returns = [
        e.event
        for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"
    ]
    assert returns, "read_skill produced no ToolReturned event"
    assert returns[0].failed is False
    # `ToolReturned.result` is truncated at `_MAX_PAYLOAD = 2000` (`events/base.py:27`), so
    # assert on the opening of the body here and on the whole of it in the test above.
    assert "search_papers" in returns[0].result


# --- paper_memory ------------------------------------------------------------


def _paper_memory_ctx(deps, **arguments):
    """Build a paper_memory SkillContext with the skill's permitted blackboard view."""
    from deverino_v2.blackboard.permissions import SkillBlackboard, SkillPermissions
    from deverino_v2.skills import SkillContext

    deps.blackboard.set_session("t")
    return SkillContext(
        workspace=deps.workspace,
        bus=deps.bus,
        state=deps.state,
        skills=deps.skills,
        run_id="t",
        skill_name="paper_memory",
        arguments=arguments,
        blackboard=SkillBlackboard(
            deps.blackboard, SkillPermissions.from_mapping({"agent_memory": "read_write"})
        ),
        retrieval=deps.retrieval,
    )


def test_paper_memory_manifest_grants_agent_memory_write(tmp_path):
    deps = make_deps(tmp_path)
    manifest = deps.skills.resolve("paper_memory")
    assert manifest is not None
    assert manifest.permissions == {"agent_memory": "read_write"}


async def test_paper_memory_records_then_lists_the_lead(tmp_path):
    from deverino_v2.skills.system_skills.paper_memory.skill import execute

    deps = make_deps(tmp_path)
    result = await execute(
        _paper_memory_ctx(
            deps,
            stable_key="papers.harness.test_time_tuning",
            content="Learns a residual query vector from ranking rewards.",
            paper_ids=["2608.12569v1"],
        ),
        {
            "stable_key": "papers.harness.test_time_tuning",
            "content": "Learns a residual query vector from ranking rewards.",
            "paper_ids": ["2608.12569v1"],
        },
    )
    assert result.startswith("Recorded. 1 paper lead(s):")
    assert "2608.12569v1" in result

    # And a later call with no content recalls it by topic without writing anything.
    recalled = await execute(_paper_memory_ctx(deps), {"topic": "test-time-tuning"})
    assert recalled.startswith("1 paper lead(s):")


async def test_paper_memory_reports_a_bad_id_instead_of_raising(tmp_path):
    from deverino_v2.skills.system_skills.paper_memory.skill import execute

    deps = make_deps(tmp_path)
    result = await execute(
        _paper_memory_ctx(deps),
        {
            "stable_key": "papers.harness.x",
            "content": "a lead",
            "paper_ids": ["2608.12569"],
        },
    )
    assert result.startswith("Not recorded:")
    assert "versioned arXiv id" in result


async def test_paper_memory_says_so_when_nothing_matches(tmp_path):
    from deverino_v2.skills.system_skills.paper_memory.skill import execute

    deps = make_deps(tmp_path)
    result = await execute(_paper_memory_ctx(deps), {"topic": "memory-design"})
    assert result == "No paper leads held for memory-design."


def test_paper_memory_records_a_lead_through_a_real_agent_run(tmp_path: Path):
    """End to end: the tool is reachable and the write lands on the log as MemoryRecorded."""
    from deverino_v2.events import MemoryRecorded

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="paper_memory",
                        args={
                            "stable_key": "papers.harness.search-design",
                            "content": "Hybrid weighting is tuned per corpus, not universal.",
                            "paper_ids": ["2409.00872v2"],
                        },
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("record what that paper says about ranking", deps=deps)

    events = [e.event for e in deps.bus.store._events]
    returns = [e for e in events if isinstance(e, ToolReturned) and e.tool_name == "paper_memory"]
    assert returns and returns[0].failed is False
    assert "Recorded." in returns[0].result

    [recorded] = [e for e in events if isinstance(e, MemoryRecorded)]
    assert recorded.stable_key == "papers.harness.search-design"
    assert recorded.content.startswith("arXiv:2409.00872v2 — ")


def test_paper_memory_normalizes_observed_empty_lookup_payload(tmp_path: Path):
    """A malformed empty-lookup payload (`{}""`) still reaches the tool as an empty call."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})]
            )
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="paper_memory", args='{}""')])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        result = agent.run_sync("list every paper lead", deps=deps)

    assert result.output == "done"
    events = [e.event for e in deps.bus.store._events]
    returns = [e for e in events if isinstance(e, ToolReturned) and e.tool_name == "paper_memory"]
    assert len(returns) == 1
    assert returns[0].failed is False
    assert returns[0].result == "No paper leads held."


# --- record_finding ---------------------------------------------------------


def test_record_finding_manifest_resolves(tmp_path: Path):
    """The record_finding system skill manifest resolves correctly."""
    deps = make_deps(tmp_path)
    manifest = deps.skills.resolve("record_finding")
    assert manifest is not None
    assert manifest.name == "record_finding"
    assert manifest.entrypoint == ("skill", "execute")
    assert manifest.permissions == {"state": "read_write"}
    assert manifest.aliases == ["record_dispute_resolution", "report_finding"]


# --- remember -----------------------------------------------------------------
#
# ``remember`` is a *project-local* skill: it lives in the workspace runtime dir, which
# `.gitignore` excludes, so it is not repo source and a clean clone does not have it. These
# run against the real file through the registry's own importer when it is present, and
# skip when it is not. That is weaker than a shipped-skill test, and it is the honest shape
# for a file the repository does not carry.

_REMEMBER_DIR = Path(__file__).resolve().parents[1] / "deverino" / "skills" / "remember"
_needs_remember = pytest.mark.skipif(
    not (_REMEMBER_DIR / "skill.py").is_file(), reason="project-local skill not in this workspace"
)


def _remember_ctx(deps, **arguments):
    """Build a remember SkillContext with the skill's permitted blackboard view."""
    from deverino_v2.blackboard.permissions import SkillBlackboard, SkillPermissions
    from deverino_v2.skills import SkillContext

    deps.blackboard.set_session("t")
    return SkillContext(
        workspace=deps.workspace,
        bus=deps.bus,
        state=deps.state,
        skills=deps.skills,
        run_id="t",
        skill_name="remember",
        arguments=arguments,
        blackboard=SkillBlackboard(
            deps.blackboard, SkillPermissions.from_mapping({"agent_memory": "read_write"})
        ),
        retrieval=deps.retrieval,
    )


def _remember_execute():
    from deverino_v2.skills.registry import _import_skill_module

    return _import_skill_module("skill", _REMEMBER_DIR).execute


@_needs_remember
def test_remember_manifest_declares_the_query_parameter():
    """Without it in the schema the model cannot pass a query, whatever the code does."""
    manifest = parse_skill_frontmatter(
        (_REMEMBER_DIR / "SKILL.md").read_text(), source=_REMEMBER_DIR / "SKILL.md"
    )
    assert "query" in manifest.parameters["properties"]
    assert manifest.parameters.get("required", []) == []


@_needs_remember
async def test_remember_query_reaches_the_ranking(tmp_path: Path):
    """A query equal to a stable key pins that record above a higher-priority kind.

    ``_rank_key`` (``agent_memory.py:204``) checks the stable key before kind priority, so
    this is the one ordering that cannot happen without the query. Drop ``query=`` from the
    skill's search and the ``episode`` sorts last instead of first.
    """
    execute = _remember_execute()
    deps = make_deps(tmp_path)
    memory = deps.blackboard.agent_memory
    deps.blackboard.set_session("t")

    await memory.write(
        MemoryWriteRequest(
            kind="episode", content="uv sync failed on a stale lock", stable_key="build-tool"
        )
    )
    await memory.write(MemoryWriteRequest(kind="constraint", content="never commit to main"))
    await memory.write(MemoryWriteRequest(kind="fact", content="postgres runs on 55432"))

    ranked = await execute(_remember_ctx(deps), {"query": "build-tool"})
    assert ranked.startswith("Best matches:\n- [episode] uv sync failed")

    # And with no query the constraint leads, so the ordering above is the query's doing.
    listed = await execute(_remember_ctx(deps), {})
    assert listed.startswith("Currently held:\n- [constraint] never commit to main")
