"""Feature 4 — Skill Registry → Tool (Phases 4a + 4b).

TDD tests 1-5 from ``docs/20260809-feature-4-skill-registry.md``.
- 4a: parser + registry + manifest (tests 1-4) — no agent wiring.
- 4b: the ``SkillCatalog`` capability + progressive disclosure (test 5) — asserts the
  base agent sees the catalog ``description`` but NOT the skill tool schemas until the
  model calls ``load_capability("skills")``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic_ai import Agent, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from deverino_v2.agent import build_agent
from deverino_v2.deps import Deps, make_deps
from deverino_v2.events import ToolReturned
from deverino_v2.skills import SkillRegistry, parse_skill_frontmatter


# --- Test 1: parse_skill_frontmatter (golden examples) ------------------------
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
    assert manifest.version == "1.0"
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
    assert manifest.version == ""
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


# --- Test 2: SkillRegistry.discover (dedup + knowledge split) -----------------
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
            lines.append(f"{k}: {v}")          # pass through YAML literals verbatim
        else:
            lines.append(f'{k}: {v!r}')           # quote strings (bool-gotcha guard)
    fm = "\n".join(lines)
    skill_dir.joinpath("SKILL.md").write_text(f"---\n{fm}\n---\nbody for {name}\n")
    return skill_dir


async def test_discover_finds_skills_in_both_roots(tmp_path: Path):
    system = tmp_path / "system"
    project = tmp_path / "project"
    _write_skill(system, "alpha")
    _write_skill(project, "beta")

    registry = SkillRegistry(roots=[system, project])
    await registry.discover_async()

    assert registry.resolve("alpha") is not None
    assert registry.resolve("beta") is not None


async def test_discover_dedup_first_wins_on_name_collision(tmp_path: Path):
    system = tmp_path / "system"
    project = tmp_path / "project"
    _write_skill(system, "dup", description="system version")
    _write_skill(project, "dup", description="project version")

    registry = SkillRegistry(roots=[system, project])
    await registry.discover_async()

    manifest = registry.resolve("dup")
    assert manifest is not None
    assert manifest.description == "system version"  # first (system) wins


async def test_discover_knowledge_skills_not_in_tools(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(root, "callable", type="skill")
    _write_skill(root, "docs", type="knowledge")

    registry = SkillRegistry(roots=[root])
    await registry.discover_async()

    # callable resolves as a tool/skill; docs is knowledge, served separately.
    assert registry.resolve("callable") is not None
    assert registry.resolve("docs") is not None  # knowledge is still resolvable by name
    tools = registry.build_tools()
    assert [t.name for t in tools] == ["callable"]  # knowledge produces no tool


# --- Test 3: SkillRegistry.resolve (name + alias from frontmatter) ------------
#


async def test_resolve_by_name(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(root, "echo")

    registry = SkillRegistry(roots=[root])
    await registry.discover_async()

    manifest = registry.resolve("echo")
    assert manifest is not None
    assert manifest.name == "echo"


async def test_resolve_by_frontmatter_alias(tmp_path: Path):
    """The hardcoded-shadow-table wart is gone: frontmatter ``aliases:`` resolves."""
    root = tmp_path / "skills"
    _write_skill(
        root, "echo", aliases='["say", "repeat"]'
    )  # aliases written as a YAML list literal

    registry = SkillRegistry(roots=[root])
    await registry.discover_async()

    for alias in ("echo", "say", "repeat"):
        manifest = registry.resolve(alias)
        assert manifest is not None
        assert manifest.name == "echo"
    assert registry.resolve("nonexistent") is None


# --- Test 4: build_tools (auto_invokable gate + Tool shape) -------------------
#


async def test_build_tools_shape(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(
        root,
        "echo",
        type="tool",
        parameters='{"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]}',
    )

    registry = SkillRegistry(roots=[root])
    await registry.discover_async()

    tools = registry.build_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool.name == "echo"
    assert tool.takes_ctx is True
    # parameters_json_schema round-trips the frontmatter parameters
    schema = tool.tool_def.parameters_json_schema
    assert schema["properties"]["msg"]["type"] == "string"
    assert schema["required"] == ["msg"]


async def test_build_tools_skips_auto_invokable_false(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(root, "on")  # auto_invokable defaults to True
    _write_skill(root, "off", auto_invokable="false")

    registry = SkillRegistry(roots=[root])
    await registry.discover_async()

    tools = registry.build_tools()
    assert [t.name for t in tools] == ["on"]


async def test_build_tools_skips_knowledge(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(root, "callable", type="skill")
    _write_skill(root, "docs", type="knowledge")

    registry = SkillRegistry(roots=[root])
    await registry.discover_async()

    tools = registry.build_tools()
    assert [t.name for t in tools] == ["callable"]


# --- catalog_text (bonus — pinned for the 4b capability description) ------------
#


async def test_catalog_text_lists_callables_and_knowledge(tmp_path: Path):
    root = tmp_path / "skills"
    _write_skill(root, "echo", type="tool", description="Echo args.")
    _write_skill(root, "docs", type="knowledge", description="Knowledge docs.")

    registry = SkillRegistry(roots=[root])
    await registry.discover_async()

    text = registry.catalog_text()
    assert "echo" in text and "Echo args." in text
    assert "docs" in text and "Knowledge docs." in text


# --- Test 5: SkillCatalog progressive disclosure (4b) --------------------------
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
    """4b progressive disclosure: skill tools are hidden until ``load_capability``.

    The catalog description appears in the first request's instructions; the only
    function tool the model sees initially is ``load_capability``. After the model calls
    ``load_capability("skills")``, the skill tool (``echo_skill``) becomes visible on
    the next request. ``echo_skill`` is the 4a stub closure (returns the manifest name).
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


# --- Test 6: execution end-to-end (4c) ----------------------------------------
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
        "---\n"
        f"body for {name}\n"
    )
    skill_dir.joinpath("skill.py").write_text(skill_py)
    return skill_dir


_ECHO_SKILL_PY = '''\
from __future__ import annotations
from typing import Any
from deverino_v2.skills import SkillContext, SkillResult

async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> SkillResult:
    """Echo the message back, recording the skill name + run id."""
    msg = arguments.get("message", "")
    return SkillResult(
        status="success",
        content=f"echo:{msg} (skill={ctx.skill_name}, run={ctx.run_id})",
        artifacts={"message": msg},
    )
'''


def test_skill_execution_end_to_end(tmp_path: Path):
    """4c: the tool closure dynamic-imports ``skill.py`` and calls ``execute``."""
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
            return ModelResponse(
                parts=[ToolCallPart(tool_name="echo", args={"message": "hello"})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        result = agent.run_sync("echo hello", deps=deps)

    assert result.output == "done"
    # The skill executed: its ToolReturned event carries the echoed content.
    tool_returns = [
        e.event for e in deps.bus.store._events
        if isinstance(e.event, ToolReturned) and e.event.tool_name == "echo"  # noqa: SLF001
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
            "from deverino_v2.skills import SkillContext, SkillResult\n\n"
            "def execute(ctx: SkillContext, arguments: dict[str, Any]) -> SkillResult:\n"
            "    return SkillResult(status='success', content=\"sync:\" + arguments.get('message',''))\n"
        ),
    )
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="sync_echo", args={"message": "hi"})])
        return ModelResponse(parts=[TextPart(content="ok")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("go", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "sync_echo"]  # noqa: SLF001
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
            "from deverino_v2.skills import SkillContext, SkillResult\n\n"
            "async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> SkillResult:\n"
            "    return SkillResult(\n"
            "        status='success',\n"
            "        content=f\"ws={ctx.workspace.name}|run={bool(ctx.run_id)}|args={arguments['q']}\",\n"
            "    )\n"
        ),
    )
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="probe", args={"q": "x"})])
        return ModelResponse(parts=[TextPart(content="ok")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("go", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "probe"]  # noqa: SLF001
    assert returns
    # workspace is the tmp_path; run_id is a non-empty uuid string.
    assert f"ws={tmp_path.name}" in returns[0].result
    assert "run=True" in returns[0].result
    assert "args=x" in returns[0].result


# --- Test 7: enforcement parity (4c) -----------------------------------------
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
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] in (2, 3):
            # Same skill, same args twice → the second is refused by dedup.
            return ModelResponse(parts=[ToolCallPart(tool_name="echo", args={"message": "dup"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("echo twice", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "echo"]  # noqa: SLF001
    assert len(returns) == 2
    assert returns[0].failed is False       # first call executed
    assert returns[1].failed is True        # second refused by dedup
    assert "echo:dup" in returns[0].result


# --- delegate_task (ported real skill) ----------------------------------------
#
# The 4c deliverable: a real skill ported from the old harness, exercised via the
# system-skills discovery path + a mock-mode execution (no paid API call).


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
    )

async def test_delegate_task_execute_returns_skill_result_in_mock_mode(tmp_path: Path):
    """execute runs a mock sub-agent (TestModel) and returns a SkillResult."""
    from deverino_v2.skills import SkillResult
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    deps = make_deps(tmp_path)
    # Build a SkillContext by hand (the tool closure builds it from RunContext; here we
    # exercise execute directly with a hand-built context).
    ctx = _delegate_ctx(deps, persona="web_researcher", objective="summarize X")
    result = await execute(ctx, {"persona": "web_researcher", "objective": "summarize X", "use_mock": True})
    assert isinstance(result, SkillResult)
    assert result.status == "success"
    payload = json.loads(result.content)
    assert payload["status"] == "completed"
    assert "Mock synthesis" in payload["summary"]
    assert payload["artifacts"]["persona"] == "web_researcher"
    assert result.artifacts["status"] == "completed"


async def test_delegate_task_writes_result_to_blackboard_memory(tmp_path: Path):
    """Feature 2: execute persists the delegated result to blackboard memory."""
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
    from deverino_v2.skills import SkillContext, SkillResult
    from deverino_v2.skills.system_skills.delegate_task.skill import execute

    deps = make_deps(tmp_path)
    deps.blackboard.set_session("t")
    perms = SkillPermissions.from_mapping({"memory": "none"})  # no write, no read
    ctx = SkillContext(
        workspace=deps.workspace, bus=deps.bus, state=deps.state, skills=deps.skills,
        run_id="t", skill_name="delegate_task",
        arguments={"persona": "web_researcher", "objective": "summarize X"},
        blackboard=SkillBlackboard(deps.blackboard, perms),
    )
    result = await execute(ctx, {"persona": "web_researcher", "objective": "summarize X", "use_mock": True})
    assert isinstance(result, SkillResult)
    assert result.status == "success"
    assert await deps.blackboard.memory.read("delegate_task:web_researcher") is None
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
    assert result.status == "success"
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
        _DEFAULT_PERSONA, _load_persona,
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
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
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

    returns = [e.event for e in deps.bus.store._events  # noqa: SLF001
               if isinstance(e.event, ToolReturned) and e.event.tool_name == "list_personas"]
    assert returns, "list_personas produced no ToolReturned event"
    assert returns[0].failed is False
    assert "researcher" in returns[0].result


def test_personas_surfaced_in_skill_catalog_description(tmp_path: Path):
    """The base agent sees personas in the catalog description before load_capability.

    Resolved follow-up to 4b: persona names + `when_to_use` ride the `SkillCatalog`
    description (the per-run text the model sees initially), so the model can pick a
    persona for `delegate_task` without first loading the capability. A bare workspace
    (no project skills) still ships `delegate_task` from the system root, so the
    capability is present and its description is shown.
    """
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
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(
                tool_name="delegate_task",
                args={"persona": "researcher", "objective": "summarize Z", "use_mock": True},
            )])
        return ModelResponse(parts=[TextPart(content="delegated")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("delegate summarizing Z", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "delegate_task"]  # noqa: SLF001
    assert returns, "delegate_task produced no ToolReturned event"
    assert returns[0].failed is False
    assert "Mock synthesis" in returns[0].result


# --- Phase 4d: knowledge serving (read_skill) ---------------------------------
#
# 4d TDD plan (docs/20260809-feature-4-phase-4d-knowledge-serving.md):
#   1. read_skill returns the body
#   2. read_skill resolves by alias
#   3. unknown name (incl. a callable skill name) → error string
#   4. progressive disclosure holds (read_skill rides the catalog, not an eager tool)
#   5. end-to-end through the agent (ToolReturned carries the body)
#   6. enforcement parity (duplicate read_skill refused by ToolPolicy)
#   7. knowledge-only workspace (is_empty() False → capability added → read_skill visible)
#
# All tests go through build_agent + FunctionModel (mirrors 4b/4c). read_skill takes a
# RunContext[Deps]; a hand-built RunContext has many non-defaulted fields, so the agent
# path is the robust inspection path — same as 4c's execution tests.


def _write_knowledge_skill(workspace: Path, name: str, *, body: str, **extra: str) -> None:
    """Write a ``type: knowledge`` SKILL.md under the project skills root."""
    skills_root = workspace / "deverino" / "skills"
    skill_dir = skills_root / name
    skill_dir.mkdir(parents=True)
    _RAW = {"aliases", "parameters", "auto_invokable"}
    fields: dict[str, str] = {"name": name, "description": f"{name} knowledge", "type": "knowledge", **extra}
    lines: list[str] = []
    for k, v in fields.items():
        if k in _RAW:
            lines.append(f"{k}: {v}")
        else:
            lines.append(f"{k}: {v!r}")
    fm = "\n".join(lines)
    skill_dir.joinpath("SKILL.md").write_text(f"---\n{fm}\n---\n{body}")


def _4d_agent_with_knowledge(workspace: Path) -> tuple[Deps, Agent[Deps, str]]:
    """Build an agent over ``make_deps(workspace)`` + ``build_agent``.

    The workspace's project skills root holds a ``type: knowledge`` skill; the system
    skills root (package) still ships ``delegate_task``. Tests that need a knowledge-only
    registry build a bare registry separately.
    """
    deps = make_deps(workspace)
    agent = build_agent(deps, model="test")
    return deps, agent


def test_read_skill_returns_body(tmp_path: Path):
    """4d test 1: ``read_skill`` returns the knowledge skill's markdown body."""
    _write_knowledge_skill(tmp_path, "docs", body="# Docs\n\nKnowledge body here.")
    deps, agent = _4d_agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"]  # noqa: SLF001
    assert returns, "read_skill produced no ToolReturned event"
    assert returns[0].failed is False
    assert "# Docs" in returns[0].result
    assert "Knowledge body here." in returns[0].result


def test_read_skill_resolves_by_alias(tmp_path: Path):
    """4d test 2: ``read_skill(alias)`` returns the same body (4a alias contract holds).

    The 4a alias resolution (``SkillRegistry.resolve`` → ``knowledge(name)``) applies to
    knowledge skills too: an alias declared in frontmatter resolves to the canonical
    knowledge manifest.
    """
    _write_knowledge_skill(
        tmp_path,
        "docs",
        body="# Docs\n\nAlias-resolved body.",
        aliases="[docs-alias]",
    )
    deps, agent = _4d_agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs-alias"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs via alias", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"]  # noqa: SLF001
    assert returns, "read_skill produced no ToolReturned event"
    assert returns[0].failed is False
    assert "Alias-resolved body." in returns[0].result


def test_read_skill_unknown_name_returns_error_string(tmp_path: Path):
    """4d test 3: unknown name → error string (not an exception).

    A name that resolves to a *callable* skill (not knowledge) also hits the unknown path:
    ``knowledge(name)`` returns ``None`` for non-knowledge manifests (Open decision 1), so
    the model sees "unknown knowledge skill: <name>" rather than the callable skill's body.
    """
    # `delegate_task` ships in the package system-skills root → a real callable skill.
    _write_knowledge_skill(tmp_path, "docs", body="# Docs\n\nBody.")
    deps, agent = _4d_agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] == 2:
            # An unknown name.
            return ModelResponse(parts=[ToolCallPart(tool_name="read_skill", args={"name": "nope"})])
        if step["i"] == 3:
            # A callable skill name (delegate_task) is NOT knowledge → unknown path.
            return ModelResponse(parts=[ToolCallPart(tool_name="read_skill", args={"name": "delegate_task"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read unknown", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"]  # noqa: SLF001
    assert len(returns) == 2
    assert returns[0].failed is False  # unknown name is a normal successful tool call
    assert "unknown knowledge skill: nope" in returns[0].result
    assert returns[1].failed is False
    assert "unknown knowledge skill: delegate_task" in returns[1].result


def test_read_skill_rides_catalog_not_eager(tmp_path: Path):
    """4d test 4: progressive disclosure — ``read_skill`` is hidden until ``load_capability``.

    The base agent sees the catalog ``description`` (knowledge skills listed) but NOT
    ``read_skill`` in ``function_tools``; after ``load_capability("skills")`` it appears
    alongside the callable skill tools. ``read_skill`` rides the capability (resolved Q5:
    owned-by-catalog), not an eager tool.
    """
    _write_knowledge_skill(tmp_path, "docs", body="# Docs")
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    seen_tools: list[list[str]] = []
    instructions: list[str] = []
    step = {"i": 0}

    async def model(messages, info):
        seen_tools.append([t.name for t in info.function_tools])
        instructions.append(getattr(messages[-1], "instructions", "") or "")
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs", deps=deps)

    # Request 1: only load_capability is visible — read_skill is hidden with the catalog.
    assert "read_skill" not in seen_tools[0]
    assert "load_capability" in seen_tools[0]
    # The catalog description steers the model to read_skill (knowledge skills listed).
    assert "docs" in instructions[0]
    # Request 2: after load_capability("skills”), read_skill is visible (rides the catalog).
    assert "read_skill" in seen_tools[1]
    assert "load_capability" in seen_tools[1]  # stays visible (stable tool set)


def test_read_skill_end_to_end_carries_body(tmp_path: Path):
    """4d test 5: end-to-end — the model loads the catalog, calls read_skill, references it.

    Mirrors 4c's execution end-to-end test over ``read_skill``: a ``ToolReturned`` event
    carries the body, and the model's final text references it.
    """
    _write_knowledge_skill(tmp_path, "docs", body="# Docs\n\nReferenced body.")
    deps, agent = _4d_agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs"})])
        return ModelResponse(parts=[TextPart(content="I read Referenced body.")])

    with agent.override(model=FunctionModel(model)):
        result = agent.run_sync("read docs", deps=deps)

    assert result.output == "I read Referenced body."
    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"]  # noqa: SLF001
    assert returns, "read_skill produced no ToolReturned event"
    assert returns[0].failed is False
    assert "Referenced body." in returns[0].result


def test_duplicate_read_skill_call_is_refused(tmp_path: Path):
    """4d test 6: enforcement parity — a duplicate ``read_skill("docs")`` is refused.

    ``read_skill`` flows through the same ``ToolPolicy`` dedup as a callable skill (4c test 7):
    the first call executes, the second is refused and a failed ``ToolReturned`` is published.
    Knowledge calls are not special.
    """
    _write_knowledge_skill(tmp_path, "docs", body="# Docs\n\nBody.")
    deps, agent = _4d_agent_with_knowledge(tmp_path)
    step = {"i": 0}

    async def model(messages, info):
        step["i"] += 1
        if step["i"] == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] in (2, 3):
            # Same read_skill, same args twice → the second is refused by dedup.
            return ModelResponse(parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs twice", deps=deps)

    returns = [e.event for e in deps.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"]  # noqa: SLF001
    assert len(returns) == 2
    assert returns[0].failed is False  # first call executed
    assert returns[1].failed is True   # second refused by dedup
    assert "# Docs" in returns[0].result


def test_knowledge_only_workspace_offers_read_skill(tmp_path: Path):
    """4d test 7: knowledge-only registry is non-empty → capability added → read_skill visible.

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
            return ModelResponse(parts=[ToolCallPart(tool_name="load_capability", args={"id": "skills"})])
        if step["i"] == 2:
            return ModelResponse(parts=[ToolCallPart(tool_name="read_skill", args={"name": "docs"})])
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("read docs", deps=deps_knowledge_only)

    # Request 1: read_skill hidden (catalog deferred); request 2: visible after load.
    assert "read_skill" not in seen_tools[0]
    assert "read_skill" in seen_tools[1]
    # And it actually served the body end-to-end.
    returns = [e.event for e in deps_knowledge_only.bus.store._events if isinstance(e.event, ToolReturned) and e.event.tool_name == "read_skill"]  # noqa: SLF001
    assert returns and "# Docs" in returns[0].result


def _deps_with_skills(deps: Deps, registry: SkillRegistry) -> Deps:
    """Return a copy of ``deps`` with ``skills`` replaced (knowledge-only registry test)."""
    import dataclasses

    return dataclasses.replace(deps, skills=registry)
