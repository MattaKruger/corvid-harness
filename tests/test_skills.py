"""Skill discovery, execution, permissions, personas, and knowledge serving."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic_ai import Agent, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from corvid_harness.agent import build_agent
from corvid_harness.blackboard import MemoryWriteRequest
from corvid_harness.deps import Deps, make_deps
from corvid_harness.events import MemoryRecorded, ToolReturned
from corvid_harness.skills import SkillRegistry, parse_skill_frontmatter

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
    """Write a skill under ``<workspace>/corvid-harness/skills/<name>/`` (the project root)."""
    skills_root = workspace / "corvid-harness" / "skills"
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
    from corvid_harness.skills import SkillRegistry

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

def test_skill_importer_supports_sibling_relative_imports(tmp_path: Path):
    """Skill entrypoints may import helper modules beside ``skill.py``."""
    from corvid_harness.skills.registry import _import_skill_module

    skill_dir = _write_full_skill(
        tmp_path / "skills",
        "with_helper",
        parameters='{"type": "object", "properties": {}}',
        skill_py="from ._helper import MESSAGE\n",
    )
    skill_dir.joinpath("_helper.py").write_text('MESSAGE = "loaded helper"\n')

    module = None
    import_error = None
    try:
        module = _import_skill_module("skill", skill_dir)
    except ImportError as error:
        import_error = error

    assert import_error is None
    assert module is not None
    assert module.MESSAGE == "loaded helper"


_ECHO_SKILL_PY = '''\
from __future__ import annotations
from typing import Any
from corvid_harness.skills import SkillContext

async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Echo the message back, recording the skill name + run id."""
    msg = arguments.get("message", "")
    return f"echo:{msg} (skill={ctx.skill_name}, run={ctx.run_id})"
'''


def test_skill_execution_end_to_end(tmp_path: Path):
    """The tool closure imports ``skill.py`` and calls ``execute``."""
    skills_root = tmp_path / "corvid-harness" / "skills"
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
    skills_root = tmp_path / "corvid-harness" / "skills"
    _write_full_skill(
        skills_root,
        "sync_echo",
        parameters='{"type": "object", "properties": {"message": {"type": "string"}}, "required": ["message"]}',
        skill_py=(
            "from __future__ import annotations\n"
            "from typing import Any\n"
            "from corvid_harness.skills import SkillContext\n\n"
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
    skills_root = tmp_path / "corvid-harness" / "skills"
    _write_full_skill(
        skills_root,
        "probe",
        parameters='{"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}',
        skill_py=(
            "from __future__ import annotations\n"
            "from typing import Any\n"
            "from corvid_harness.skills import SkillContext\n\n"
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
from corvid_harness.blackboard import MemorySearchRequest, MemoryWriteRequest
from corvid_harness.skills import SkillContext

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
        tmp_path / "corvid-harness" / "skills",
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
# Skills and builtin tools share ToolPolicy. Repeated calls execute normally unless a configured
# per-tool budget refuses them.


def test_repeated_skill_call_executes_twice(tmp_path: Path):
    """Skill calls with identical arguments execute twice without a configured limit."""
    skills_root = tmp_path / "corvid-harness" / "skills"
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
    assert all(not returned.failed for returned in returns)
    assert all("echo:dup" in returned.result for returned in returns)


# --- Knowledge serving -------------------------------------------------------


def _write_knowledge_skill(workspace: Path, name: str, *, body: str, **extra: str) -> None:
    """Write a ``type: knowledge`` SKILL.md under the project skills root."""
    skills_root = workspace / "corvid-harness" / "skills"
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


def test_repeated_read_skill_call_executes_twice(tmp_path: Path):
    """Knowledge skills may be read repeatedly with identical arguments."""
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
    assert all(not returned.failed for returned in returns)
    assert all("# Docs" in returned.result for returned in returns)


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
    from corvid_harness.blackboard.permissions import SkillBlackboard, SkillPermissions
    from corvid_harness.skills import SkillContext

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
        doc_retrieval=retrieval,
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
    from corvid_harness.vespa.models import PaperResult, SearchHit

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
    from corvid_harness.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("Retrieval Over Scientific Abstracts")])

    result = await execute(_search_ctx(deps, retrieval), {"query": "hybrid ranking"})

    assert "Retrieval Over Scientific Abstracts" in result
    assert "Ada Lovelace, Alan Turing" in result
    assert "arXiv:2301.01234v2" in result
    assert "[cs.IR]" in result
    assert "3 Results: The hybrid profile improves recall" in result


async def test_search_papers_passes_mode_filters_and_top_k_through(tmp_path: Path):
    from corvid_harness.skills.system_skills.search_papers.skill import execute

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
    from corvid_harness.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    ctx = _search_ctx(deps, _StubRetrieval())

    with pytest.raises(ValueError, match="unknown mode"):
        await execute(ctx, {"query": "x", "mode": "magic"})
    with pytest.raises(ValueError, match="query"):
        await execute(ctx, {"query": "  "})


async def test_search_papers_says_the_corpus_is_empty_rather_than_the_field_is(
    tmp_path: Path,
):
    from corvid_harness.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)

    result = await execute(_search_ctx(deps, _StubRetrieval()), {"query": "quasars"})

    assert "lacks coverage" in result


async def test_search_papers_survives_an_unreachable_index(tmp_path: Path):
    """An index that is down is an answer to relay, not an exception to raise at the model."""
    from corvid_harness.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval(error=ConnectionError("connection refused"))

    result = await execute(_search_ctx(deps, retrieval), {"query": "x"})

    assert "could not be reached" in result
    assert "corvid-harness-ingest" in result


async def test_search_papers_warns_that_vector_ranking_never_returns_nothing(
    tmp_path: Path,
):
    """ANN always returns its k nearest, so weak matches must be labelled as weak."""
    from corvid_harness.skills.system_skills.search_papers.skill import execute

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
    from corvid_harness.skills.system_skills.search_papers.skill import execute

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
    from corvid_harness.skills.system_skills.search_papers.skill import execute

    deps = make_deps(tmp_path)
    retrieval = _StubRetrieval([_paper_result("A Paper")])

    await execute(
        _search_ctx(deps, retrieval),
        {"query": "memory eviction", "paper_ids": ["2409.00872"]},
    )

    assert retrieval.calls[0]["filters"].paper_ids == ("2409.00872",)


async def test_search_papers_sends_no_filters_when_none_are_given(tmp_path: Path):
    """An empty QueryFilters would put an empty where-clause on every plain search."""
    from corvid_harness.skills.system_skills.search_papers.skill import execute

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
    from corvid_harness.documents.ingest import corpus_root
    from corvid_harness.documents.manifest import CorpusManifest
    from corvid_harness.documents.models import PaperMetadata, ParsedDocument, Section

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
    from corvid_harness.blackboard.permissions import SkillBlackboard, SkillPermissions
    from corvid_harness.skills import SkillContext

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
        doc_retrieval=deps.doc_retrieval,
    )


async def test_read_paper_outline_strips_the_shared_title_prefix(tmp_path: Path):
    """An outline of 36 lines each carrying a 70-char title prefix is unreadable."""
    from corvid_harness.skills.system_skills.read_paper.skill import execute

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
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("D Reference > }", "First."), ("D Reference > }", "Second.")])

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2"})

    assert "D Reference > } (2)" in result


async def test_read_paper_resolves_a_bare_id_and_states_the_version(tmp_path: Path):
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872"})

    assert "arXiv:2409.00872v2" in result


async def test_read_paper_lists_versions_rather_than_guessing(tmp_path: Path):
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, versions=(1, 2))

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872"})

    assert "2409.00872v1" in result
    assert "2409.00872v2" in result
    assert "An abstract." not in result  # nothing was read


async def test_read_paper_reports_an_unknown_paper_without_raising(tmp_path: Path):
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(_read_paper_ctx(deps), {"paper_id": "1234.56789"})

    assert "not in the corpus" in result
    assert "search_papers" in result


async def test_read_paper_reports_a_missing_parse_and_points_at_the_index(tmp_path: Path):
    from corvid_harness.documents.ingest import corpus_root
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)
    (corpus_root(tmp_path) / "parsed" / "2409.00872v2.json").unlink()

    result = await execute(_read_paper_ctx(deps), {"paper_id": "2409.00872v2"})

    assert "no parsed text" in result
    assert "paper_ids" in result


async def test_read_paper_requires_a_paper_id(tmp_path: Path):
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    with pytest.raises(ValueError, match="paper_id"):
        await execute(_read_paper_ctx(make_deps(tmp_path)), {"paper_id": " "})


async def test_read_paper_reads_a_section_by_exact_path(tmp_path: Path):
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title."), ("3 Method > 3.1 Memory", "Slots evict on age.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "3 Method > 3.1 Memory"}
    )

    assert "Slots evict on age." in result
    assert "arXiv:2409.00872v2" in result  # the version is stated on a section read too


async def test_read_paper_matches_a_section_by_case_insensitive_suffix(tmp_path: Path):
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("", "Title."), ("3 Method > 3.1 Memory", "Slots evict on age.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "3.1 memory"}
    )

    assert "Slots evict on age." in result


async def test_read_paper_lists_candidates_rather_than_picking_one(tmp_path: Path):
    """Suffix collisions occur in 11 of 87 corpus papers; guessing would be silent."""
    from corvid_harness.skills.system_skills.read_paper.skill import execute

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
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path, sections=[("D Reference > }", "First."), ("D Reference > }", "Second.")])

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "D Reference > } (2)"}
    )

    assert "Second." in result
    assert "First." not in result


async def test_read_paper_reports_an_unknown_section(tmp_path: Path):
    from corvid_harness.skills.system_skills.read_paper.skill import execute

    deps = make_deps(tmp_path)
    _corpus(tmp_path)

    result = await execute(
        _read_paper_ctx(deps), {"paper_id": "2409.00872v2", "section": "Appendix C"}
    )

    assert "no section" in result
    assert "1 Introduction" in result  # the outline's own format, so the model can retry


async def test_read_paper_caps_a_runaway_section(tmp_path: Path):
    """The largest section in the corpus is 96,562 chars, about 24k tokens in one return."""
    from corvid_harness.skills.system_skills.read_paper.skill import _SECTION_CHARS, execute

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
    from corvid_harness.blackboard.permissions import SkillBlackboard, SkillPermissions
    from corvid_harness.skills import SkillContext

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
        doc_retrieval=deps.doc_retrieval,
    )


def test_paper_memory_manifest_grants_agent_memory_write(tmp_path):
    deps = make_deps(tmp_path)
    manifest = deps.skills.resolve("paper_memory")
    assert manifest is not None
    assert manifest.permissions == {"agent_memory": "read_write"}


async def test_paper_memory_records_then_lists_the_lead(tmp_path):
    from corvid_harness.skills.system_skills.paper_memory.skill import execute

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
    from corvid_harness.skills.system_skills.paper_memory.skill import execute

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
    from corvid_harness.skills.system_skills.paper_memory.skill import execute

    deps = make_deps(tmp_path)
    result = await execute(_paper_memory_ctx(deps), {"topic": "memory-design"})
    assert result == "No paper leads held for memory-design."


def test_paper_memory_records_a_lead_through_a_real_agent_run(tmp_path: Path):
    """End to end: the tool is reachable and the write lands on the log as MemoryRecorded."""
    from corvid_harness.events import MemoryRecorded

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

_REMEMBER_DIR = Path(__file__).resolve().parents[1] / "corvid-harness" / "skills" / "remember"
_needs_remember = pytest.mark.skipif(
    not (_REMEMBER_DIR / "skill.py").is_file(), reason="project-local skill not in this workspace"
)


def _remember_ctx(deps, **arguments):
    """Build a remember SkillContext with the skill's permitted blackboard view."""
    from corvid_harness.blackboard.permissions import SkillBlackboard, SkillPermissions
    from corvid_harness.skills import SkillContext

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
        doc_retrieval=deps.doc_retrieval,
    )


def _remember_execute():
    from corvid_harness.skills.registry import _import_skill_module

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


# --- The design-doc retrieval seam ------------------------------------------


def test_deps_carries_a_separate_design_doc_retrieval_service(tmp_path: Path):
    deps = make_deps(tmp_path)

    assert deps.doc_retrieval is not deps.retrieval
    # Same model and width; the corpora differ, not the embedding contract.
    assert deps.doc_retrieval.model_name == deps.retrieval.model_name


def test_the_two_services_address_different_vespa_document_types(tmp_path: Path):
    deps = make_deps(tmp_path)

    paper_url = deps.retrieval.index._document_url("x")
    doc_url = deps.doc_retrieval.index._document_url("x")

    assert "/paper_chunk/" in paper_url
    assert "/design_doc/" in doc_url


def test_the_design_doc_embedder_uses_its_own_query_instruction(tmp_path: Path):
    from corvid_harness.embeddings.vllm import (
        DESIGN_DOC_QUERY_INSTRUCTION,
        PAPER_QUERY_INSTRUCTION,
    )

    deps = make_deps(tmp_path)

    assert deps.retrieval.embedder._query_instruction == PAPER_QUERY_INSTRUCTION
    assert (
        deps.doc_retrieval.embedder._query_instruction
        == DESIGN_DOC_QUERY_INSTRUCTION
    )


def test_search_docs_ships_as_a_system_skill_tool():
    """The system-skill root is what `make_deps` registers, so discovery is the contract."""
    import corvid_harness.skills

    system_root = Path(corvid_harness.skills.__file__).parent / "system_skills"
    registry = SkillRegistry(roots=[system_root])
    registry.discover()

    manifest = registry.resolve("search_docs")
    assert manifest is not None
    assert manifest.type == "skill"
    assert "search_docs" in {tool.name for tool in registry.build_tools()}
