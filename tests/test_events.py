"""Tests for the event-sourced spine: store, bus, registry, projection."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from corvid_harness.blackboard import Blackboard
from corvid_harness.events import (
    AssistantResponded,
    ChunksEmbedded,
    DocumentsParsed,
    EventBus,
    EventStore,
    MemoryWritten,
    SessionStarted,
    SessionState,
    ToolCalled,
    ToolReturned,
    VespaFeedCompleted,
    VespaFeedFailed,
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

    tool_calls = [e.event.tool_name for e in await store.read() if isinstance(e.event, ToolCalled)]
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
    bus = EventBus(store, "workspace")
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
    bus = EventBus(store, "workspace")
    received: list = []
    bus.subscribe(received.append)
    env = await bus.publish(SessionStarted(session_id="s"))
    assert received[0] is env
    assert env.offset == 0


async def test_bus_concurrent_publishes_are_serialized():
    """No interleaving: offsets are monotonic and each publish dispatches fully."""
    store = EventStore()
    bus = EventBus(store, "workspace")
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


class CountingStore(EventStore):
    def __init__(self) -> None:
        super().__init__()
        self.read_count = 0

    async def read(self, from_offset: int = 0):
        self.read_count += 1
        await asyncio.sleep(0)
        return await super().read(from_offset)


class FlakyStore(EventStore):
    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    async def read(self, from_offset: int = 0):
        if self.fail:
            self.fail = False
            raise ConnectionError("database unavailable")
        return await super().read(from_offset)


async def test_bus_replays_only_once_for_concurrent_callers():
    store = CountingStore()
    await store.append(
        MemoryWritten(session_id="s1", key="k", payload="v", workspace_key="workspace")
    )
    bus = EventBus(store, "workspace")
    bb = Blackboard(bus)
    bb.set_session("s1")

    await asyncio.gather(bus.replay(), bus.replay())

    assert store.read_count == 1
    assert await bb.memory.read("k") == "v"


async def test_bus_retries_after_failed_replay_read():
    store = FlakyStore()
    await store.append(
        MemoryWritten(session_id="s1", key="k", payload="v", workspace_key="workspace")
    )
    bus = EventBus(store, "workspace")
    bb = Blackboard(bus)
    bb.set_session("s1")

    with pytest.raises(ConnectionError, match="database unavailable"):
        await bus.replay()
    await bus.replay()

    assert await bb.memory.read("k") == "v"


async def test_bus_does_not_redispatch_after_subscriber_failure():
    store = EventStore()
    await store.append(
        MemoryWritten(session_id="s1", key="k", payload="v", workspace_key="workspace")
    )
    bus = EventBus(store, "workspace")
    calls = 0

    async def fail(_envelope):
        nonlocal calls
        calls += 1
        raise ValueError("broken projection")

    bus.subscribe(fail)
    with pytest.raises(ValueError, match="broken projection"):
        await bus.replay()
    with pytest.raises(RuntimeError, match="previous event replay failed"):
        await bus.replay()
    assert calls == 1


async def test_bus_replays_every_projection():
    store = EventStore()
    await store.append(
        MemoryWritten(session_id="s1", key="k", payload="v", workspace_key="workspace")
    )
    bus = EventBus(store, "workspace")
    bb = Blackboard(bus)
    state = SessionState()
    bus.subscribe(state.apply)
    bb.set_session("s1")

    await bus.replay()

    assert await bb.memory.read("k") == "v"
    assert state.last_offset == 0


# --- Registry / serialization -----------------------------------------------


def test_events_are_immutable():
    e = SessionStarted(session_id="s", prompt="hi")
    with pytest.raises(ValidationError):
        e.prompt = "nope"  # ty: ignore  # frozen model: assignment must raise


def test_registry_roundtrip():
    original = ToolCalled(session_id="s", tool_name="list_directory", args="{}")
    payload = original.model_dump()
    restored = deserialize_event(payload)
    assert isinstance(restored, ToolCalled)
    assert restored == original


def test_tool_refused_event_roundtrip():
    restored = deserialize_event(
        {
            "type": "tool_refused",
            "session_id": "s",
            "tool_name": "list_directory",
            "reason": "budget exhausted",
        }
    )

    assert type(restored).__name__ == "ToolRefused"
    assert restored.tool_name == "list_directory"
    assert restored.reason == "budget exhausted"


def test_deserialize_unknown_type_raises():
    with pytest.raises(KeyError):
        deserialize_event({"type": "no_such_event", "session_id": "s"})


# --- Projection --------------------------------------------------------------


async def test_session_state_derives_from_log_and_tracks_offset():
    store = EventStore()
    bus = EventBus(store, "workspace")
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


# --- Corpus discriminator on the ingest events -------------------------------


def test_ingest_events_default_to_the_paper_corpus():
    """The default keeps replay of every already-written log valid."""
    assert ChunksEmbedded(session_id="s").corpus == "papers"
    assert VespaFeedCompleted(session_id="s").corpus == "papers"
    assert VespaFeedFailed(session_id="s").corpus == "papers"
    assert DocumentsParsed(session_id="s").corpus == "papers"


def test_a_corpus_discriminator_survives_serialization():
    event = ChunksEmbedded(session_id="s", corpus="design_docs", chunk_count=7)

    restored = ChunksEmbedded.model_validate(event.model_dump())

    assert restored.corpus == "design_docs"
