"""Tests for data-driven prompt composition (Feature 5, Seam A) and tool-policy
enforcement (Seam B).

Composition: the system prompt is assembled from an ordered list of blocks (soul → state →
policy → budget → truncation), registered onto the agent as pydantic-ai system prompts.
Enforcement: explicit per-tool per-run budgets refuse only calls beyond their configured limit
and leave repeated calls unbounded.
"""

from __future__ import annotations

from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.messages import SystemPromptPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel

from corvid_harness.agent import build_agent
from corvid_harness.deps import make_deps
from corvid_harness.prompts import (
    StaticBlock,
    default_assembly,
    register_prompt_blocks,
)


def _system_prompt_text(result) -> str:
    parts = []
    for m in result.all_messages():
        for p in getattr(m, "parts", []):
            if isinstance(p, SystemPromptPart):
                parts.append(p.content)
    return "\n\n".join(parts)


def _no_tool_model(messages, info):
    return ModelResponse(parts=[TextPart(content="ok")])


def _is_distiller_request(messages) -> bool:
    return any(
        "Selected evidence:" in str(getattr(part, "content", ""))
        for message in messages
        for part in getattr(message, "parts", [])
    )


def test_assembly_is_ordered_and_complete(tmp_path):
    """default_assembly puts trusted map guidance between soul and dynamic state."""
    blocks = default_assembly()
    names = [b.name for b in blocks]
    assert names == [
        "soul",
        "context_map_guidance",
        "state",
        "tool_policy",
        "tool_budget",
        "truncation",
    ], names
    assert [type(b).__name__ for b in blocks] == [
        "StaticBlock",
        "StaticBlock",
        "DynamicBlock",
        "StaticBlock",
        "StaticBlock",
        "StaticBlock",
    ], [type(b).__name__ for b in blocks]


def test_register_assembles_blocks_in_order(tmp_path):
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    with agent.override(model=FunctionModel(_no_tool_model)):
        result = agent.run_sync("ping", deps=deps)

    full = _system_prompt_text(result)
    assert "SOUL: Corvid Harness Primary" in full
    assert "## Workspace Context Map" in full
    assert "Runtime STATE is compact durable context" in full
    assert "## Tool Result Policy" in full
    assert "## Tool Budget" in full
    assert "## History Policy" in full

    # pydantic-ai emits instructions first, then registered functions in registration order.
    assert full.index("SOUL: Corvid Harness Primary") < full.index("## Workspace Context Map")
    assert full.index("## Workspace Context Map") < full.index("## Session State")
    assert full.index("Runtime STATE") < full.index("## Tool Result Policy")


def test_default_prompt_allows_repeated_calls(tmp_path):
    """The model may repeat a call when prior output is insufficient or state changed."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    with agent.override(model=FunctionModel(_no_tool_model)):
        result = agent.run_sync("ping", deps=deps)

    prompt = _system_prompt_text(result)
    assert "Re-run a tool when state may have changed" in prompt
    assert "The harness also refuses duplicate calls" not in prompt


def test_state_block_reads_live_projection(tmp_path):
    """The state block is dynamic: it renders the current SessionState projection."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    # First turn: session has just started, zero tool calls.
    with agent.override(model=FunctionModel(_no_tool_model)):
        first = agent.run_sync("ping", deps=deps)
    first_prompt = _system_prompt_text(first)
    assert "tool calls this session: 0" in first_prompt


def test_static_block_is_evaluated_once(tmp_path):
    """A static block holds fixed text; a dynamic block re-reads deps each run."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    with agent.override(model=FunctionModel(_no_tool_model)):
        agent.run_sync("ping", deps=deps)
        second = agent.run_sync("ping", deps=deps)
    # Static policy text is present on the second turn unchanged.
    assert "## Tool Result Policy" in _system_prompt_text(second)


def test_repeated_tool_call_executes_twice(tmp_path):
    """A repeated (tool, args) within a run executes twice without a configured limit."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    step = {"i": 0}

    def model(messages, info):
        if step["i"] < 2:
            step["i"] += 1
            return ModelResponse(
                parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        result = agent.run_sync("list twice", deps=deps)

    tool_returns = [
        p.content
        for m in result.all_messages()
        for p in getattr(m, "parts", [])
        if getattr(p, "part_kind", None) == "tool-return"
    ]

    assert len(tool_returns) == 2, tool_returns
    assert not any("refused" in tool_return for tool_return in tool_returns)
    assert deps.tool_policy._calls == {"list_directory": 2}


def test_per_tool_budget_is_enforced(tmp_path):
    """max_calls_per_run caps a tool's calls; the third call is refused."""
    # Create real dirs so the first two calls succeed (FileSystem raises ModelRetry on missing
    # paths, which would mask the budget path under test).
    for n in (1, 2, 3):
        (tmp_path / f"d{n}").mkdir()

    deps = make_deps(tmp_path)
    deps.tool_policy.max_calls_per_run["list_directory"] = 2
    agent = build_agent(deps, model="test")

    step = {"i": 0}

    def model(messages, info):
        step["i"] += 1
        if step["i"] <= 3:
            # Use distinct paths so the two permitted calls exercise the budget limit.
            return ModelResponse(
                parts=[ToolCallPart(tool_name="list_directory", args={"path": f"d{step['i']}"})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        result = agent.run_sync("list three times", deps=deps)

    tool_returns = [
        p.content
        for m in result.all_messages()
        for p in getattr(m, "parts", [])
        if getattr(p, "part_kind", None) == "tool-return"
    ]
    assert len(tool_returns) == 3, tool_returns
    assert "exceeded per-run budget of 2 call(s)" in tool_returns[2]

    events = [envelope.event for envelope in deps.bus.store._events]
    refusals = [event for event in events if event.type == "tool_refused"]
    failed_returns = [
        event
        for event in events
        if getattr(event, "type", None) == "tool_returned" and event.failed
    ]
    assert len(refusals) == 1
    assert refusals[0].tool_name == "list_directory"
    assert not failed_returns


def test_policy_resets_between_runs(tmp_path):
    """Per-run budgets reset before a second agent run."""
    deps = make_deps(tmp_path)
    deps.tool_policy.max_calls_per_run["list_directory"] = 1
    agent = build_agent(deps, model="test")

    def call_once_then_done(messages, info):
        if _is_distiller_request(messages):
            return ModelResponse(parts=[TextPart(content='{"observations": []}')])
        has_return = any(
            getattr(p, "part_kind", None) == "tool-return"
            for m in messages
            for p in getattr(m, "parts", [])
        )
        if not has_return:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(call_once_then_done)):
        first = agent.run_sync("run 1", deps=deps)
        second = agent.run_sync("run 2", deps=deps)

    first_returns = [
        p.content
        for m in first.all_messages()
        for p in getattr(m, "parts", [])
        if getattr(p, "part_kind", None) == "tool-return"
    ]
    second_returns = [
        p.content
        for m in second.all_messages()
        for p in getattr(m, "parts", [])
        if getattr(p, "part_kind", None) == "tool-return"
    ]
    assert not any("refused" in result for result in first_returns), first_returns
    assert not any("refused" in result for result in second_returns), second_returns
    assert deps.tool_policy._calls == {"list_directory": 1}


def test_state_block_is_dynamic_across_repl_turns(tmp_path):
    """The state block is dynamic: it re-evaluates on turn 2 with message_history.

    A non-dynamic block would be stored once and reused, showing stale state on turn 2.
    This locks in the ``dynamic=True`` choice for any block reading live projections.
    """
    import re

    from pydantic_ai.messages import SystemPromptPart

    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    turn = {"i": 0}

    def model(messages, info):
        if _is_distiller_request(messages):
            return ModelResponse(parts=[TextPart(content='{"observations": []}')])
        turn["i"] += 1
        if turn["i"] == 1:
            return ModelResponse(
                parts=[ToolCallPart(tool_name="list_directory", args={"path": "."})]
            )
        return ModelResponse(parts=[TextPart(content="done")])

    def state_count(result) -> int | None:
        for m in result.all_messages():
            for p in getattr(m, "parts", []):
                if isinstance(p, SystemPromptPart) and "tool calls this session" in p.content:
                    mm = re.search(r"tool calls this session: (\d+)", p.content)
                    if mm:
                        return int(mm.group(1))
        return None

    with agent.override(model=FunctionModel(model)):
        r1 = agent.run_sync("turn 1", deps=deps)
        history = r1.all_messages()
        r2 = agent.run_sync("turn 2", deps=deps, message_history=history)

    # The projection recorded the tool call; the dynamic block on turn 2 reflects it.
    assert deps.state.tool_calls == 1
    assert state_count(r2) == 1, "state block did not re-evaluate on turn 2 (not dynamic?)"


def test_custom_assembly_registers_arbitrary_blocks(tmp_path):
    """register_prompt_blocks accepts a caller-supplied ordered assembly."""
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")
    # Replace the default assembly by registering an extra block on top.
    register_prompt_blocks(agent, [StaticBlock("extra", "## Extra Block\nhello")])
    with agent.override(model=FunctionModel(_no_tool_model)):
        result = agent.run_sync("ping", deps=deps)
    assert "## Extra Block" in _system_prompt_text(result)
