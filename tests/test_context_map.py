"""Deterministic context-map projection behavior."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError
from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from deverino_v2.context_map import ContextMap
from deverino_v2.events import (
    AssistantResponded,
    ContextMapDistilled,
    ContextObservation,
    EventBus,
    EventEnvelope,
    EventStore,
    FactSet,
    StateAppended,
    SummarySet,
    ToolCalled,
    ToolReturned,
)


def _observation(
    key: str,
    kind: str = "architecture",
    summary: str = "The event spine is authoritative.",
) -> ContextObservation:
    return ContextObservation(
        key=key,
        kind=kind,
        summary=summary,
        source_event_ids=[uuid.uuid4()],
    )


def _batch(*observations: ContextObservation, offset: int = 0) -> EventEnvelope:
    return EventEnvelope(
        offset=offset,
        event=ContextMapDistilled(
            session_id="s1",
            observations=list(observations),
            processed_through_offset=offset,
        ),
    )


def _refreshable_map() -> tuple[ContextMap, EventBus]:
    bus = EventBus(EventStore(), "workspace")
    context_map = ContextMap(bus)
    bus.subscribe(context_map.apply)
    return context_map, bus


def _prompt_text(messages) -> str:
    return "\n".join(
        str(part.content)
        for message in messages
        for part in getattr(message, "parts", [])
        if hasattr(part, "content")
    )


async def test_refresh_distills_only_eligible_evidence():
    """Changing the allowlist must not leak excluded log entries to the model."""
    context_map, bus = _refreshable_map()
    excluded = await bus.publish(ToolCalled(session_id="s", tool_name="secret", args="ignore"))
    failed = await bus.publish(
        ToolReturned(session_id="s", tool_name="bad", result="ignore", failed=True)
    )
    empty = await bus.publish(ToolReturned(session_id="s", tool_name="empty", result=""))
    tool = await bus.publish(ToolReturned(session_id="s", tool_name="good", result="keep"))
    state = await bus.publish(StateAppended(session_id="s", section="notes", text="keep"))
    fact = await bus.publish(FactSet(session_id="s", key="mode", value="keep"))
    summary = await bus.publish(SummarySet(session_id="s", summary="keep"))
    response = await bus.publish(AssistantResponded(session_id="s", output="ignore"))
    prompts: list[str] = []

    def model(messages, _info):
        prompts.append(_prompt_text(messages))
        return ModelResponse(parts=[TextPart(content='{"observations": []}')])

    await context_map.refresh(FunctionModel(model), "s")

    assert all(str(envelope.event.event_id) in prompts[0] for envelope in (tool, state, fact, summary))
    assert all(
        str(envelope.event.event_id) not in prompts[0]
        for envelope in (excluded, failed, empty, response)
    )


async def test_refresh_excludes_evidence_from_another_workspace_on_a_shared_store():
    """Direct store reads must retain the EventBus workspace boundary."""
    store = EventStore()
    local_bus = EventBus(store, "local")
    foreign_bus = EventBus(store, "foreign")
    context_map = ContextMap(local_bus)
    local_bus.subscribe(context_map.apply)
    foreign = await foreign_bus.publish(
        StateAppended(session_id="foreign", section="notes", text="foreign evidence")
    )
    local = await local_bus.publish(
        StateAppended(session_id="local", section="notes", text="local evidence")
    )
    prompts: list[str] = []

    def model(messages, _info):
        prompts.append(_prompt_text(messages))
        return ModelResponse(parts=[TextPart(content='{"observations": []}')])

    await context_map.refresh(FunctionModel(model), "local")

    assert str(local.event.event_id) in prompts[0]
    assert str(foreign.event.event_id) not in prompts[0]
    assert context_map.processed_through_offset == local.offset


async def test_refresh_limits_each_batch_to_fifty_evidence_events():
    """Removing the event cap would send a growing backlog in one model request."""
    context_map, bus = _refreshable_map()
    evidence = [
        await bus.publish(StateAppended(session_id="s", section="notes", text=str(index)))
        for index in range(51)
    ]
    prompts: list[str] = []

    def model(messages, _info):
        prompts.append(_prompt_text(messages))
        return ModelResponse(parts=[TextPart(content='{"observations": []}')])

    await context_map.refresh(FunctionModel(model), "s")

    assert all(str(envelope.event.event_id) in prompts[0] for envelope in evidence[:50])
    assert str(evidence[50].event.event_id) not in prompts[0]
    assert context_map.processed_through_offset == evidence[49].offset


async def test_refresh_truncates_oversized_evidence_and_advances_it():
    """An event larger than the character limit must not block all later refreshes."""
    context_map, bus = _refreshable_map()
    oversized = await bus.publish(
        StateAppended(session_id="s", section="notes", text="x" * 25_000)
    )
    later = await bus.publish(StateAppended(session_id="s", section="notes", text="later"))
    prompts: list[str] = []

    def model(messages, _info):
        prompts.append(_prompt_text(messages))
        return ModelResponse(parts=[TextPart(content='{"observations": []}')])

    await context_map.refresh(FunctionModel(model), "s")

    assert str(oversized.event.event_id) in prompts[0]
    assert prompts[0].count("x") < 20_000
    assert str(later.event.event_id) not in prompts[0]
    assert context_map.processed_through_offset == oversized.offset


async def test_refresh_bounds_oversized_evidence_metadata_before_selecting_it():
    """An unbounded fact key must not leave its otherwise useful value pending forever."""
    context_map, bus = _refreshable_map()
    evidence = await bus.publish(
        FactSet(session_id="s", key="k" * 25_000, value="useful evidence")
    )
    prompts: list[str] = []

    def model(messages, _info):
        prompts.append(_prompt_text(messages))
        return ModelResponse(parts=[TextPart(content='{"observations": []}')])

    await context_map.refresh(FunctionModel(model), "s")

    assert str(evidence.event.event_id) in prompts[0]
    assert "useful evidence" in prompts[0]
    assert context_map.processed_through_offset == evidence.offset


async def test_refresh_counts_evidence_line_separators_in_the_character_cap():
    """Ignoring separators lets a full batch exceed the advertised character cap."""
    context_map, bus = _refreshable_map()
    await bus.publish(StateAppended(session_id="s", section="notes", text="first"))
    await bus.publish(StateAppended(session_id="s", section="notes", text="x" * 25_000))
    prompts: list[str] = []

    def model(messages, _info):
        prompts.append(_prompt_text(messages))
        return ModelResponse(parts=[TextPart(content='{"observations": []}')])

    await context_map.refresh(FunctionModel(model), "s")

    evidence = prompts[0].split("Selected evidence:\n", maxsplit=1)[1]
    assert len(evidence) <= 20_000


async def test_refresh_defers_an_event_when_only_its_header_fits():
    """Acknowledging a header without value evidence would silently lose context."""
    context_map, bus = _refreshable_map()
    first = StateAppended(session_id="s", section="notes", text="")
    second = FactSet(session_id="s", key="fact", value="value")
    first_prefix = f"offset=0 event_id={first.event_id} state_appended section=notes: "
    second_prefix = f"offset=1 event_id={second.event_id} fact_set key=fact: "
    first = first.model_copy(
        update={"text": "x" * (20_000 - len(first_prefix) - len(second_prefix) - 1)}
    )
    first_envelope = await bus.publish(first)
    second_envelope = await bus.publish(second)
    prompts: list[str] = []

    def model(messages, _info):
        prompts.append(_prompt_text(messages))
        return ModelResponse(parts=[TextPart(content='{"observations": []}')])

    await context_map.refresh(FunctionModel(model), "s")

    assert str(first_envelope.event.event_id) in prompts[0]
    assert str(second_envelope.event.event_id) not in prompts[0]
    assert context_map.processed_through_offset == first_envelope.offset


async def test_refresh_retries_a_batch_with_an_unknown_source_citation():
    """Dropping source validation would allow an output to cite evidence it never saw."""
    context_map, bus = _refreshable_map()
    evidence = await bus.publish(StateAppended(session_id="s", section="notes", text="keep"))
    calls = 0

    def model(_messages, _info):
        nonlocal calls
        calls += 1
        source_id = uuid.uuid4() if calls == 1 else evidence.event.event_id
        return ModelResponse(
            parts=[
                TextPart(
                    content=(
                        '{"observations":[{"key":"note","kind":"insight",'
                        '"summary":"Kept.","source_event_ids":["'
                        f"{source_id}"
                        '"]}]}'
                    )
                )
            ]
        )

    await context_map.refresh(FunctionModel(model), "s")

    assert calls == 2
    assert context_map.observations[0].source_event_ids == [evidence.event.event_id]


async def test_refresh_publishes_a_valid_empty_batch():
    """A valid empty result must acknowledge evidence rather than process it forever."""
    context_map, bus = _refreshable_map()
    evidence = await bus.publish(StateAppended(session_id="s", section="notes", text="nothing new"))

    def model(_messages, _info):
        return ModelResponse(parts=[TextPart(content='{"observations": []}')])

    await context_map.refresh(FunctionModel(model), "s")

    events = await bus.store.read()
    distilled = events[-1].event
    assert isinstance(distilled, ContextMapDistilled)
    assert distilled.observations == []
    assert distilled.processed_through_offset == evidence.offset
    assert context_map.processed_through_offset == evidence.offset


async def test_refresh_failure_leaves_selected_evidence_pending():
    """Publishing after a provider failure would discard evidence without a valid result."""
    context_map, bus = _refreshable_map()
    await bus.publish(StateAppended(session_id="s", section="notes", text="retry me"))

    def model(_messages, _info):
        raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError, match="provider unavailable"):
        await context_map.refresh(FunctionModel(model), "s")

    assert context_map.processed_through_offset == -1
    assert not any(
        isinstance(envelope.event, ContextMapDistilled)
        for envelope in await bus.store.read()
    )


async def test_projection_inserts_replaces_and_removes_stable_keys():
    projection = ContextMap()

    await projection.apply(_batch(_observation("architecture"), offset=2))
    await projection.apply(
        _batch(
            _observation("architecture", summary="The latest architecture."),
            _observation("obsolete-key", kind="obsolete"),
            offset=5,
        )
    )

    rendered = projection.render()
    assert "The latest architecture." in rendered
    assert "The event spine is authoritative." not in rendered
    assert "obsolete-key" not in rendered
    assert projection.processed_through_offset == 5


async def test_projection_orders_by_kind_priority_then_key():
    projection = ContextMap()

    await projection.apply(
        _batch(
            _observation("zeta", kind="constant"),
            _observation("beta", kind="architecture"),
            _observation("alpha", kind="architecture"),
            _observation("dispute", kind="dispute"),
        )
    )

    rendered = projection.render()
    assert rendered.index("dispute") < rendered.index("alpha")
    assert rendered.index("alpha") < rendered.index("beta")
    assert rendered.index("beta") < rendered.index("zeta")


async def test_projection_greedily_enforces_one_global_budget():
    projection = ContextMap(token_budget=20)

    await projection.apply(
        _batch(
            _observation("first", summary="12345678901234567890"),
            _observation("second", summary="12345678901234567890"),
        )
    )

    rendered = projection.render()
    assert "first" in rendered
    assert "second" not in rendered


async def test_budget_omitted_entries_do_not_reappear_after_retained_entry_is_removed():
    projection = ContextMap(token_budget=10)

    await projection.apply(
        _batch(
            _observation("high", kind="dispute", summary="Keep this."),
            _observation("low", kind="constant", summary="Keep this too."),
            offset=1,
        )
    )
    assert "high" in projection.render()
    assert "low" not in projection.render()

    await projection.apply(
        _batch(_observation("high", kind="obsolete", summary="No longer current."), offset=2)
    )

    assert projection.render() == ""


async def test_projection_advances_on_valid_empty_batches():
    projection = ContextMap()

    await projection.apply(_batch(offset=9))

    assert projection.processed_through_offset == 9
    assert projection.render() == ""


async def test_projection_ignores_non_distilled_events_and_source_ids_are_not_rendered():
    from deverino_v2.events import SessionStarted

    projection = ContextMap()
    source_id = uuid.uuid4()

    await projection.apply(
        EventEnvelope(offset=0, event=SessionStarted(session_id="s1"))
    )
    await projection.apply(
        EventEnvelope(
            offset=1,
            event=ContextMapDistilled(
                session_id="s1",
                observations=[
                    ContextObservation(
                        key="architecture",
                        kind="architecture",
                        summary="The event spine is authoritative.",
                        source_event_ids=[source_id],
                    )
                ],
                processed_through_offset=1,
            ),
        )
    )

    assert projection.processed_through_offset == 1
    assert str(source_id) not in projection.render()


async def test_projection_replay_reconstructs_identically():
    events = [
        _batch(_observation("architecture"), offset=1),
        _batch(_observation("constant", kind="constant"), offset=4),
    ]
    first = ContextMap()
    second = ContextMap()

    for envelope in events:
        await first.apply(envelope)
    for envelope in events:
        await second.apply(envelope)

    assert second.render() == first.render()
    assert second.processed_through_offset == first.processed_through_offset


def test_context_map_token_budget_is_positive_and_defaults_to_1024(monkeypatch):
    from deverino_v2.config import Settings

    monkeypatch.delenv("CONTEXT_MAP_TOKEN_BUDGET", raising=False)
    assert Settings(_env_file=None).context_map_token_budget == 1024

    monkeypatch.setenv("CONTEXT_MAP_TOKEN_BUDGET", "2048")
    assert Settings(_env_file=None).context_map_token_budget == 2048

    with pytest.raises(ValidationError):
        Settings(_env_file=None, context_map_token_budget=0)
