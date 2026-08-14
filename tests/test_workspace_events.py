"""Workspace scoping and context-map event contracts."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError

from deverino_v2.events import (
    ContextMapDistilled,
    ContextObservation,
    EventBus,
    EventStore,
    SessionStarted,
)


def _observation(key: str = "architecture") -> ContextObservation:
    return ContextObservation(
        key=key,
        kind="architecture",
        summary="The event spine is authoritative.",
        source_event_ids=[uuid.uuid4()],
    )


def test_context_observation_contract_and_distilled_cap():
    observation = _observation()
    assert observation.key == "architecture"
    assert observation.source_event_ids

    with pytest.raises(ValidationError):
        ContextObservation(
            key="not valid",
            kind="architecture",
            summary="ok",
            source_event_ids=[uuid.uuid4()],
        )
    with pytest.raises(ValidationError):
        ContextObservation(
            key="empty-source",
            kind="architecture",
            summary="ok",
            source_event_ids=[],
        )
    with pytest.raises(ValidationError):
        ContextMapDistilled(
            session_id="s",
            observations=[_observation(str(i)) for i in range(33)],
            processed_through_offset=0,
        )
    with pytest.raises(ValidationError):
        ContextMapDistilled(
            session_id="s",
            observations=[_observation(), _observation()],
            processed_through_offset=0,
        )
    with pytest.raises(ValidationError):
        ContextMapDistilled(
            session_id="s", observations=[], processed_through_offset=-1  # pyrefly: ignore  # invalid on purpose: asserts the ge=0 constraint fires
        )


async def test_bus_stamps_unscoped_events_without_mutating_them():
    store = EventStore()
    bus = EventBus(store, "/workspace")
    original = SessionStarted(session_id="s")

    envelope = await bus.publish(original)

    assert original.workspace_key == ""
    assert envelope.event.workspace_key == "/workspace"
    assert (await store.read())[0].event.workspace_key == "/workspace"


async def test_published_context_map_payload_nested_collections_are_immutable():
    """The in-memory log retains event objects, so nested audit payloads must be immutable."""
    store = EventStore()
    source_id = uuid.uuid4()
    observation = ContextObservation(
        key="architecture",
        kind="architecture",
        summary="The event spine is authoritative.",
        source_event_ids=[source_id],
    )
    published = await store.append(
        ContextMapDistilled(
            session_id="s",
            observations=[observation],
            processed_through_offset=0,
        )
    )

    assert isinstance(published.event, ContextMapDistilled)
    assert published.event.observations == (observation,)
    assert published.event.observations[0].source_event_ids == (source_id,)
    with pytest.raises(AttributeError):
        published.event.observations.append(observation)  # pyrefly: ignore  # tuple is immutable: append must raise
    with pytest.raises(TypeError):
        published.event.observations[0].source_event_ids[0] = uuid.uuid4()  # pyrefly: ignore  # tuple is immutable: assignment must raise
    assert (await store.read())[0] == published


async def test_bus_rejects_foreign_events():
    store = EventStore()
    bus = EventBus(store, "/workspace")

    with pytest.raises(ValueError, match="workspace"):
        await bus.publish(SessionStarted(session_id="s", workspace_key="/other"))
    assert await store.read() == []


async def test_bus_replay_ignores_historical_unscoped_and_foreign_events():
    store = EventStore()
    await store.append(SessionStarted(session_id="old"))
    await store.append(SessionStarted(session_id="other", workspace_key="/other"))
    await store.append(SessionStarted(session_id="current", workspace_key="/workspace"))
    bus = EventBus(store, "/workspace")
    seen: list[str] = []
    bus.subscribe(lambda envelope: seen.append(envelope.event.session_id))

    await bus.replay()

    assert seen == ["current"]
