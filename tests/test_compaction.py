"""History compaction configuration and capability contracts."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelResponse, TextContent, TextPart
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RunUsage
from pydantic_ai_harness.compaction import (
    ClearToolResults,
    SummarizingCompaction,
    TieredCompaction,
)

from corvid_harness.agent import (
    build_agent,
    compact_focus,
    compact_history,
    is_compact_command,
)
from corvid_harness.config import Settings, settings
from corvid_harness.deps import make_deps
from corvid_harness.prompts.blocks import TRUNCATION_POLICY


def test_history_compaction_settings_have_conservative_defaults():
    configured = Settings()

    assert configured.history_compaction_target_fraction == 0.75
    assert configured.history_compaction_keep_messages == 20
    assert configured.history_compaction_keep_tool_pairs == 3
    assert configured.history_compaction_fallback_context_window == 200_000


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("history_compaction_target_fraction", 0.0),
        ("history_compaction_target_fraction", 1.0),
        ("history_compaction_keep_messages", -1),
        ("history_compaction_keep_tool_pairs", -1),
        ("history_compaction_fallback_context_window", 0),
    ],
)
def test_history_compaction_settings_reject_invalid_values(field, value):
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_history_policy_describes_harness_compaction():
    assert "clears older tool results" in TRUNCATION_POLICY
    assert "summarizes older conversation" in TRUNCATION_POLICY
    assert "older turns beyond the token budget are dropped" not in TRUNCATION_POLICY


def _capabilities(agent):
    return agent.root_capability.capabilities


def test_primary_agent_registers_configured_tiered_compaction(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_target_fraction", 0.6)
    monkeypatch.setattr(settings, "history_compaction_keep_messages", 7)
    monkeypatch.setattr(settings, "history_compaction_keep_tool_pairs", 2)
    monkeypatch.setattr(settings, "history_compaction_fallback_context_window", 4_096)

    agent = build_agent(make_deps(tmp_path), model="test")
    compactors = [cap for cap in _capabilities(agent) if isinstance(cap, TieredCompaction)]

    assert len(compactors) == 1
    compactor = compactors[0]
    assert compactor.target_fraction == 0.6
    assert compactor.fallback_context_window == 4_096
    assert isinstance(compactor.tiers[0], ClearToolResults)
    assert compactor.tiers[0].keep_pairs == 2
    assert isinstance(compactor.tiers[1], SummarizingCompaction)
    assert compactor.tiers[1].keep_messages == 7
    assert compactor.tiers[1].model is None
    assert compactor.tiers[1].incremental is True


def _message_text(messages) -> str:
    return "\n".join(
        str(getattr(part, "content", "")) for message in messages for part in message.parts
    )


def _tool_history() -> list[ModelRequest | ModelResponse]:
    history: list[ModelRequest | ModelResponse] = []
    for index in range(4):
        call_id = f"call-{index}"
        history.extend(
            [
                ModelRequest(parts=[UserPromptPart(content=f"old request {index}")]),
                ModelResponse(
                    parts=[
                        ToolCallPart(
                            tool_name="read",
                            args={"index": index},
                            tool_call_id=call_id,
                        )
                    ]
                ),
                ModelRequest(
                    parts=[
                        ToolReturnPart(
                            tool_name="read",
                            content="result " * 200,
                            tool_call_id=call_id,
                        )
                    ]
                ),
            ]
        )
    return history


def test_short_history_reaches_model_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_fallback_context_window", 10_000)
    seen = []
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    def model(messages, _info):
        seen.extend(messages)
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("short", deps=deps)

    assert "Summary of previous conversation:" not in _message_text(seen)
    assert "[tool result cleared]" not in _message_text(seen)


def test_stale_tool_results_clear_without_summary_request(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_fallback_context_window", 1_000)
    monkeypatch.setattr(settings, "history_compaction_target_fraction", 0.7)
    monkeypatch.setattr(settings, "history_compaction_keep_tool_pairs", 1)
    summary_requests = 0
    primary_requests = []
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    def model(messages, _info):
        nonlocal summary_requests
        text = _message_text(messages)
        if "You are a context summarization assistant." in text:
            summary_requests += 1
            return ModelResponse(parts=[TextPart(content="unused summary")])
        primary_requests.append(messages)
        return ModelResponse(parts=[TextPart(content="done")])

    with agent.override(model=FunctionModel(model)):
        agent.run_sync("continue", deps=deps, message_history=_tool_history())

    assert summary_requests == 0
    assert "[tool result cleared]" in _message_text(primary_requests[-1])


def test_old_dialogue_becomes_incremental_harness_summary(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_fallback_context_window", 1_000)
    monkeypatch.setattr(settings, "history_compaction_target_fraction", 0.7)
    monkeypatch.setattr(settings, "history_compaction_keep_messages", 2)
    summary_requests = []
    primary_requests = []
    deps = make_deps(tmp_path)
    agent = build_agent(deps, model="test")

    def model(messages, _info):
        text = _message_text(messages)
        if "You are a context summarization assistant." in text:
            summary_requests.append(text)
            number = len(summary_requests)
            return ModelResponse(
                parts=[
                    TextPart(
                        content=(
                            f"## Intent\nintent {number}\n\n"
                            f"## Key decisions\ndecision {number}\n\n"
                            "## Artifacts\nnone\n\n"
                            "## Current state\nworking\n\n"
                            "## Next steps\ncontinue\n\n"
                            "## Open questions\nnone"
                        )
                    )
                ]
            )
        primary_requests.append(text)
        return ModelResponse(parts=[TextPart(content="done")])

    oversized_history = [
        ModelRequest(parts=[UserPromptPart(content="old request " + "x" * 2_000)]),
        ModelResponse(parts=[TextPart(content="old response " + "y" * 2_000)]),
        ModelRequest(parts=[UserPromptPart(content="recent request " + "z" * 2_000)]),
        ModelResponse(parts=[TextPart(content="recent response " + "q" * 2_000)]),
    ]
    with agent.override(model=FunctionModel(model)):
        first = agent.run_sync("continue", deps=deps, message_history=oversized_history)
        second_history = [
            *first.all_messages(),
            ModelRequest(parts=[UserPromptPart(content="new request " + "n" * 2_000)]),
            ModelResponse(parts=[TextPart(content="new response " + "m" * 2_000)]),
        ]
        second = agent.run_sync("continue again", deps=deps, message_history=second_history)

    assert len(summary_requests) == 2
    assert "<previous-summary>" in summary_requests[1]
    assert "Summary of previous conversation:" in primary_requests[-1]
    call_ids = {
        part.tool_call_id
        for message in second.all_messages()
        for part in message.parts
        if isinstance(part, ToolCallPart)
    }
    return_ids = {
        part.tool_call_id
        for message in second.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    }
    assert return_ids <= call_ids


def test_compact_command_parsing():
    assert is_compact_command("/compact")
    assert is_compact_command("  /compact preserve decisions  ")
    assert not is_compact_command("/compaction")
    assert compact_focus("/compact") is None
    assert compact_focus("/compact   ") is None
    assert compact_focus("/compact preserve decisions") == "preserve decisions"


def test_manual_compaction_summarizes_map_free_history(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "history_compaction_keep_messages", 2)
    summary_prompts: list[str] = []

    def model(messages, _info):
        prompt = _message_text(messages)
        assert "transient workspace map" not in prompt
        if "You are a context summarization assistant." in prompt:
            summary_prompts.append(prompt)
            return ModelResponse(parts=[TextPart(content="summary of old work")])
        raise AssertionError("manual compaction made an unexpected primary request")

    history = [
        ModelRequest(
            parts=[
                UserPromptPart(
                    content=[
                        TextContent("transient workspace map", metadata="corvid_harness.context_map"),
                        TextContent("old request"),
                    ]
                )
            ]
        ),
        ModelResponse(parts=[TextPart(content="old response")]),
        ModelRequest(parts=[UserPromptPart(content="recent request")]),
        ModelResponse(parts=[TextPart(content="recent response")]),
    ]
    usage = RunUsage()

    compacted = asyncio.run(
        compact_history(
            history,
            model=FunctionModel(model),
            focus="preserve open decisions",
            usage=usage,
        )
    )

    assert usage.requests == 1
    assert "Give particular weight to: preserve open decisions" in summary_prompts[0]
    assert "Summary of previous conversation:\n\nsummary of old work" in _message_text(compacted)
    assert "recent request" in _message_text(compacted)
    assert "transient workspace map" not in _message_text(compacted)


def test_manual_compaction_leaves_short_history_unchanged():
    calls = 0

    def model(messages, _info):
        nonlocal calls
        calls += 1
        return ModelResponse(parts=[TextPart(content="unexpected")])

    history: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content="short")])]
    usage = RunUsage()

    compacted = asyncio.run(
        compact_history(history, model=FunctionModel(model), focus=None, usage=usage)
    )

    assert compacted == history
    assert usage.requests == 0
    assert calls == 0
