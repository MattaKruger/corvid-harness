"""Tests for the event-sourced spine: store, bus, registry, projection."""

from __future__ import annotations

import asyncio

import pytest

from deverino_v2.events import (
    AssistantResponded,
    BaseEvent,
    EventBus,
    EventStore,
    SessionStarted,
    SessionState,
    ToolCalled,
    ToolReturned,
    deserialize_event,
)


# --- Store -------------------------------------------------------------------


async def test_store_append_assigns_monotonic_offsets():
    store = EventStore()
    e0 = await store.append(SessionStarted(session_id="s"))
    e1 = await store.append(ToolCalled(session_id="s", tool_name="t"))
    assert e0.offset == 0
    assert e1.offset == 1
    assert e0.event is not e1.event


async def test_store_read_replays_in_order_from_offset():
    store = EventStore()
    await store.append(SessionStarted(session_id="s"))
    await store.append(ToolCalled(session_id="s", tool_name="a"))
    await store.append(ToolCalled(session_id="s", tool_name="b"))

    tool_calls = [
        e.event.tool_name for e in await store.read() if isinstance(e.event, ToolCalled)
    ]
    assert tool_calls == ["a", "b"]
    from_offset = await store.read(from_offset=2)
    assert [e.offset for e in from_offset] == [2]


async def test_store_last_offset_and_empty():
    store = EventStore()
    assert store.last_offset is None
    await store.append(SessionStarted(session_id="s"))
    assert store.last_offset == 0


# --- Bus ---------------------------------------------------------------------


async def test_bus_publish_appends_and_dispatches_in_order():
    store = EventStore()
    bus = EventBus(store)
    seen: list[int] = []

    async def handler(env):
        seen.append(env.offset)

    bus.subscribe(handler)
    await bus.publish(SessionStarted(session_id="s"))
    await bus.publish(ToolCalled(session_id="s", tool_name="t"))

    assert seen == [0, 1]
    assert store.last_offset == 1


async def test_bus_subscriber_receives_envelopes_with_offset():
    store = EventStore()
    bus = EventBus(store)
    received: list = []
    bus.subscribe(received.append)
    env = await bus.publish(SessionStarted(session_id="s"))
    assert received[0] is env
    assert env.offset == 0


async def test_bus_concurrent_publishes_are_serialized():
    """No interleaving: offsets are monotonic and each publish dispatches fully."""
    store = EventStore()
    bus = EventBus(store)
    order: list[str] = []

    async def slow_handler(env):
        order.append(f"start-{env.offset}")
        await asyncio.sleep(0)
        order.append(f"end-{env.offset}")

    bus.subscribe(slow_handler)
    await asyncio.gather(
        bus.publish(SessionStarted(session_id="s")),
        bus.publish(ToolCalled(session_id="s", tool_name="t")),
    )
    # The two publishes must not interleave their dispatch.
    assert order == ["start-0", "end-0", "start-1", "end-1"], order


# --- Registry / serialization -----------------------------------------------


def test_events_are_immutable():
    e = SessionStarted(session_id="s", prompt="hi")
    with pytest.raises(Exception):
        e.prompt = "nope"  # pyrefly: ignore  # frozen model: assignment must raise


def test_registry_roundtrip():
    original = ToolCalled(session_id="s", tool_name="list_directory", args="{}")
    payload = original.model_dump()
    restored = deserialize_event(payload)
    assert isinstance(restored, ToolCalled)
    assert restored == original


def test_deserialize_unknown_type_raises():
    with pytest.raises(KeyError):
        deserialize_event({"type": "no_such_event", "session_id": "s"})


# --- Projection --------------------------------------------------------------


async def test_session_state_derives_from_log_and_tracks_offset():
    store = EventStore()
    bus = EventBus(store)
    state = SessionState()
    bus.subscribe(state.apply)

    await bus.publish(SessionStarted(session_id="s1", prompt="hi"))
    assert state.session_id == "s1"
    assert state.tool_calls == 0
    assert state.last_offset == 0

    await bus.publish(ToolCalled(session_id="s1", tool_name="list_directory"))
    await bus.publish(ToolReturned(session_id="s1", tool_name="list_directory"))
    assert state.tool_calls == 1
    assert state.last_offset == 2

    await bus.publish(AssistantResponded(session_id="s1", output="done"))
    assert state.last_output == "done"
    assert state.last_offset == 3


async def test_session_state_rebuild_replays_log():
    store = EventStore()
    bus = EventBus(store)
    for i in range(3):
        await bus.publish(ToolCalled(session_id="s", tool_name=f"t{i}"))

    # A fresh projection rebuilt from the same log rederives the same state.
    fresh = SessionState()
    await fresh.rebuild_from(store)
    assert fresh.tool_calls == 3
    assert fresh.last_offset == 2
