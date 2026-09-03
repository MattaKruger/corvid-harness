"""Tests for the typed agent-memory layer (Phase 1 of the MindMemOS spec).

Records, supersession, deterministic ranking, scope and validity filtering, and
replay reconstruction — all over the in-memory event store.
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from corvid_harness.blackboard import (
    AgentMemory,
    Blackboard,
    MemorySearchRequest,
    MemoryWriteRequest,
)
from corvid_harness.events import (
    EVENT_REGISTRY,
    EventBus,
    EventStore,
    MemoryKind,
    MemoryRecorded,
    MemorySuperseded,
    deserialize_event,
)

NOW = datetime(2026, 8, 15, 12, 0, tzinfo=UTC)


async def _memory(session_id: str = "conversation-1") -> tuple[EventStore, Blackboard]:
    store = EventStore()
    bb = Blackboard(EventBus(store, "workspace"))
    bb.set_session(session_id)
    return store, bb


def _write(
    kind: MemoryKind = "fact", content: str = "the spine is authoritative", **kw
) -> MemoryWriteRequest:
    return MemoryWriteRequest(kind=kind, content=content, **kw)


# --- Events ------------------------------------------------------------------


def test_memory_events_are_registered_and_roundtrip():
    assert EVENT_REGISTRY["memory_recorded"] is MemoryRecorded
    assert EVENT_REGISTRY["memory_superseded"] is MemorySuperseded
    source = uuid.uuid4()
    original = MemoryRecorded(
        session_id="c1",
        memory_id=uuid.uuid4(),
        scope="session",
        scope_key="c1",
        kind="decision",
        content="use uv",
        stable_key="build-tool",
        valid_from=NOW,
        source_event_ids=(source,),
    )
    restored = deserialize_event(original.model_dump(mode="json"))
    assert restored == original


def test_memory_recorded_carries_every_log_derived_field():
    # A projection rebuilt from the log alone must reproduce the record, so the event
    # payload is a superset of the record's fields (created_at comes from `timestamp`,
    # status/superseded_by from MemorySuperseded).
    recorded = set(MemoryRecorded.model_fields)
    assert {
        "memory_id",
        "stable_key",
        "scope",
        "scope_key",
        "kind",
        "content",
        "valid_from",
        "valid_to",
        "source_event_ids",
    } <= recorded


# --- Write path --------------------------------------------------------------


async def test_write_publishes_one_event_per_record():
    store, bb = await _memory()
    record = await bb.agent_memory.write(_write())
    assert [type(e.event) for e in await store.read()] == [MemoryRecorded]
    assert record.status == "active"
    assert record.scope_key == "workspace"
    assert record.source_event_ids == ()
    [envelope] = await store.read()
    assert record.created_at == envelope.event.timestamp


async def test_session_scope_keys_on_the_conversation_not_the_run():
    store, bb = await _memory("conversation-1")
    record = await bb.agent_memory.write(_write(scope="session"))
    assert record.scope_key == "conversation-1"


async def test_write_over_the_char_limit_publishes_nothing():
    store, bb = await _memory()
    bb.agent_memory.max_record_chars = 10
    with pytest.raises(ValueError):
        await bb.agent_memory.write(_write(content="x" * 11))
    with pytest.raises(ValueError):
        await bb.agent_memory.write(_write(content=""))
    assert await store.read() == []


async def test_stable_key_replacement_supersedes_the_prior_record():
    store, bb = await _memory()
    first = await bb.agent_memory.write(_write(content="use poetry", stable_key="build-tool"))
    second = await bb.agent_memory.write(_write(content="use uv", stable_key="build-tool"))

    assert [type(e.event) for e in await store.read()] == [
        MemoryRecorded,
        MemoryRecorded,
        MemorySuperseded,
    ]
    hits = await bb.agent_memory.search(MemorySearchRequest())
    assert [hit.memory.memory_id for hit in hits] == [second.memory_id]
    # History is kept, marked rather than deleted.
    superseded = bb.agent_memory._records[first.memory_id]
    assert superseded.status == "superseded"
    assert superseded.superseded_by == second.memory_id


async def test_explicit_obsolescence_removes_a_record_from_results():
    store, bb = await _memory()
    record = await bb.agent_memory.write(_write())
    await bb.agent_memory.supersede(record.memory_id, status="obsolete")
    assert await bb.agent_memory.search(MemorySearchRequest()) == []
    assert bb.agent_memory._records[record.memory_id].status == "obsolete"


# --- Retrieval ---------------------------------------------------------------


async def test_ranking_puts_an_exact_stable_key_match_first():
    store, bb = await _memory()
    await bb.agent_memory.write(_write(kind="correction", content="never force push"))
    target = await bb.agent_memory.write(_write(content="python 3.14", stable_key="runtime"))
    hits = await bb.agent_memory.search(MemorySearchRequest(query="runtime"))
    assert hits[0].memory.memory_id == target.memory_id


async def test_ranking_orders_by_kind_priority_then_overlap():
    store, bb = await _memory()
    await bb.agent_memory.write(_write(kind="episode", content="ran the suite"))
    await bb.agent_memory.write(_write(kind="constraint", content="no network in tests"))
    await bb.agent_memory.write(_write(kind="correction", content="tests are offline"))
    hits = await bb.agent_memory.search(MemorySearchRequest())
    assert [hit.memory.kind for hit in hits] == ["correction", "constraint", "episode"]


async def test_ranking_is_total_under_equal_timestamps():
    # Same kind, same content, same timestamp: only memory_id can order them, and the
    # order must not depend on insertion.
    store, bb = await _memory()
    records = [await bb.agent_memory.write(_write()) for _ in range(5)]
    for record in records:
        bb.agent_memory._records[record.memory_id] = replace(record, created_at=NOW)
    hits = await bb.agent_memory.search(MemorySearchRequest())
    assert [hit.memory.memory_id for hit in hits] == sorted(
        (record.memory_id for record in records), key=str
    )


async def test_search_is_capped_at_max_hits():
    store, bb = await _memory()
    bb.agent_memory.max_hits = 2
    for index in range(4):
        await bb.agent_memory.write(_write(content=f"fact {index}"))
    assert len(await bb.agent_memory.search(MemorySearchRequest())) == 2
    assert len(await bb.agent_memory.search(MemorySearchRequest(limit=3))) == 3


async def test_valid_at_filters_on_the_validity_window():
    store, bb = await _memory()
    await bb.agent_memory.write(
        _write(content="on call rota", valid_from=NOW, valid_to=NOW + timedelta(days=7))
    )
    always = await bb.agent_memory.write(_write(content="timeless"))

    inside = await bb.agent_memory.search(MemorySearchRequest(valid_at=NOW + timedelta(days=1)))
    assert len(inside) == 2
    # An open window matches any moment; a closed one excludes before and at the end.
    before = await bb.agent_memory.search(MemorySearchRequest(valid_at=NOW - timedelta(days=1)))
    after = await bb.agent_memory.search(MemorySearchRequest(valid_at=NOW + timedelta(days=7)))
    assert [hit.memory.memory_id for hit in before] == [always.memory_id]
    assert [hit.memory.memory_id for hit in after] == [always.memory_id]


async def test_search_filters_by_scope():
    store, bb = await _memory()
    workspace = await bb.agent_memory.write(_write(content="w"))
    session = await bb.agent_memory.write(_write(content="s", scope="session"))
    assert [
        h.memory.memory_id
        for h in await bb.agent_memory.search(MemorySearchRequest(scope="workspace"))
    ] == [workspace.memory_id]
    assert [
        h.memory.memory_id
        for h in await bb.agent_memory.search(MemorySearchRequest(scope="session"))
    ] == [session.memory_id]


# --- Replay ------------------------------------------------------------------


async def test_replay_rebuilds_records_and_supersession():
    store, bb = await _memory()
    first = await bb.agent_memory.write(_write(content="use poetry", stable_key="build-tool"))
    second = await bb.agent_memory.write(_write(content="use uv", stable_key="build-tool"))

    fresh = Blackboard(EventBus(store, "workspace"))
    fresh.set_session("conversation-1")
    await fresh.bus.replay()

    assert fresh.agent_memory._records[first.memory_id].superseded_by == second.memory_id
    hits = await fresh.agent_memory.search(MemorySearchRequest())
    assert [hit.memory.content for hit in hits] == ["use uv"]


async def test_another_conversations_session_records_survive_replay_but_stay_out_of_results():
    store, bb = await _memory("conversation-1")
    other = await bb.agent_memory.write(_write(content="theirs", scope="session"))

    fresh = Blackboard(EventBus(store, "workspace"))
    fresh.set_session("conversation-2")
    await fresh.bus.replay()

    # Retained: dropping it would make the projection depend on which process replayed.
    assert other.memory_id in fresh.agent_memory._records
    assert await fresh.agent_memory.search(MemorySearchRequest()) == []


# --- Wiring ------------------------------------------------------------------


def test_agent_memory_is_separate_from_the_scratchpad_repo():
    store = EventStore()
    bb = Blackboard(EventBus(store, "workspace"), memory_max_record_chars=99, memory_max_hits=3)
    assert isinstance(bb.agent_memory, AgentMemory)
    assert bb.agent_memory is not bb.memory
    assert (bb.agent_memory.max_record_chars, bb.agent_memory.max_hits) == (99, 3)
    bb.set_session("c1")
    assert bb.agent_memory.session_id == "c1"
