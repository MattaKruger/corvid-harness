"""Tests for the Feature 2 blackboard: projections, latest-wins memory,
per-repo permissions, and the ``SkillBlackboard`` view.

These exercise the storage-agnostic blackboard over the in-memory event store —
no PostgreSQL or SQLAlchemy.
"""

from __future__ import annotations

import pytest

from deverino_v2.blackboard import (
    Blackboard,
    MemorySearchRequest,
    MemoryWriteRequest,
    SkillBlackboard,
    SkillPermissions,
    StatePayload,
)
from deverino_v2.events import (
    EventBus,
    EventStore,
    MemoryRecorded,
    MemoryWritten,
    StateAppended,
)


async def _blackboard(session_id: str = "s1") -> tuple[EventStore, EventBus, Blackboard]:
    store = EventStore()
    bus = EventBus(store, "workspace")
    bb = Blackboard(bus=bus)
    bb.set_session(session_id)
    return store, bus, bb


# --- StatePayload (the kept typed sections) ----------------------------------


def test_state_payload_append_returns_new_value():
    original = StatePayload()
    p = original.append("notes", "n1").append("decisions", "d1")
    assert original.notes == []
    assert p.notes == ["n1"]
    assert p.decisions == ["d1"]
    assert p is not original
    empty = StatePayload()
    assert empty.notes == []
    assert empty.is_empty()
    assert not p.is_empty()


def test_state_payload_set_fact_and_summary():
    p = StatePayload().set_fact("env", "prod").set_summary("sum")
    assert p.facts == {"env": "prod"}
    assert p.summary == "sum"


def test_state_payload_unknown_section_raises():
    with pytest.raises(ValueError):
        StatePayload().append("nope", "x")  # type: ignore[arg-type]


def test_state_payload_markdown_omits_empty_sections():
    p = StatePayload().append("notes", "n1").set_fact("env", "prod")
    md = p.to_markdown()
    assert "- n1" in md
    assert "- env: prod" in md
    assert "Decisions:" not in md


# --- StateRepo projection ----------------------------------------------------


async def test_state_repo_folds_events_into_payload():
    store, bus, bb = await _blackboard()
    await bb.state.append("notes", "first")
    await bb.state.set_fact("env", "dev")
    await bb.state.set_summary("rolling")
    payload = await bb.state.load()
    assert payload.notes == ["first"]
    assert payload.facts == {"env": "dev"}
    assert payload.summary == "rolling"


async def test_event_bus_replays_log_into_state_repo():
    store, bus, bb = await _blackboard()
    await bb.state.append("notes", "a")
    await bb.state.append("notes", "b")
    fresh = Blackboard(bus=EventBus(store, "workspace"))
    fresh.set_session("s1")
    await fresh.bus.replay()
    payload = await fresh.state.load()
    assert payload.notes == ["a", "b"]


async def test_state_repo_scopes_to_session():
    store, bus, bb = await _blackboard("s1")
    # A state event from another session must not affect s1's payload.
    await bus.publish(StateAppended(session_id="other", section="notes", text="x"))
    payload = await bb.state.load()
    assert payload.notes == []


# --- MemoryRepo (latest-wins) ------------------------------------------------


async def test_memory_write_publishes_event_and_read_returns_latest():
    store, bus, bb = await _blackboard()
    await bb.memory.write("k", "v1")
    await bb.memory.write("k", "v2")
    assert await bb.memory.read("k") == "v2"
    assert await bb.memory.list_keys() == ["k"]


async def test_memory_latest_wins_overwrites_on_replay():
    store, bus, bb = await _blackboard()
    await bb.memory.write("k", "v1")
    await bb.memory.write("k", "v2")
    fresh = Blackboard(bus=EventBus(store, "workspace"))
    fresh.set_session("s1")
    await fresh.bus.replay()
    assert await fresh.memory.read("k") == "v2"


async def test_memory_scopes_to_session():
    store, bus, bb = await _blackboard("s1")
    await bus.publish(MemoryWritten(session_id="other", key="k", payload="x"))
    assert await bb.memory.read("k") is None


# --- Permissions / SkillBlackboard ------------------------------------------


def test_skill_permissions_parses_per_repo_and_defaults_none():
    perms = SkillPermissions.from_mapping({"memory": "read_write", "state": "read"})
    assert perms.can_write("memory")
    assert not perms.can_write("state")
    assert perms.can_read("state")
    assert not perms.can_read("docs")
    # Unknown repos / invalid values ignored → none.
    perms2 = SkillPermissions.from_mapping({"unknown_repo": "read_write", "memory": "bogus"})
    assert not perms2.can_write("memory")
    assert not perms2.can_read("unknown_repo")


def test_skill_permissions_ignores_legacy_blackboard_key():
    # The old coarse `blackboard: read_write` and `workspace:` keys are ignored,
    # not treated as per-repo grants.
    perms = SkillPermissions.from_mapping({"blackboard": "read_write", "workspace": "read"})
    assert not perms.can_read("memory")


async def test_skill_blackboard_denied_repo_raises_permission_error():
    store, bus, bb = await _blackboard()
    perms = SkillPermissions.from_mapping({})  # all none
    view = SkillBlackboard(bb, perms)
    with pytest.raises(PermissionError):
        _ = view.memory


async def test_skill_blackboard_grants_read_view():
    store, bus, bb = await _blackboard()
    await bb.memory.write("k", "v")
    perms = SkillPermissions.from_mapping({"memory": "read"})
    view = SkillBlackboard(bb, perms)
    assert await view.memory.read("k") == "v"


async def test_skill_blackboard_read_only_cannot_write():
    # The gate is closed on the view a skill receives, not on the facade's repo —
    # that one is shared by every skill and stays writable.
    store, bus, bb = await _blackboard()
    view = SkillBlackboard(bb, SkillPermissions.from_mapping({"memory": "read"}))
    with pytest.raises(PermissionError):
        await view.memory.write("k", "v")
    await bb.memory.write("k", "v")
    assert await view.memory.read("k") == "v"


async def test_skill_blackboard_read_only_state_cannot_write():
    store, bus, bb = await _blackboard()
    view = SkillBlackboard(bb, SkillPermissions.from_mapping({"state": "read"}))
    with pytest.raises(PermissionError):
        await view.state.append("notes", "x")
    with pytest.raises(PermissionError):
        await view.state.set_fact("k", "v")


async def test_skill_blackboard_read_write_view_can_write():
    store, bus, bb = await _blackboard()
    view = SkillBlackboard(bb, SkillPermissions.from_mapping({"memory": "read_write"}))
    await view.memory.write("k", "v")
    assert await bb.memory.read("k") == "v"


# --- Permissions / agent memory ----------------------------------------------
# The typed layer is a separate grant from the `memory` scratchpad (spec §4.4.1),
# so granting one must not open the other.


async def test_agent_memory_is_denied_without_its_own_grant():
    store, bus, bb = await _blackboard()
    view = SkillBlackboard(bb, SkillPermissions.from_mapping({"memory": "read_write"}))
    with pytest.raises(PermissionError):
        _ = view.agent_memory


async def test_agent_memory_read_only_view_reads_but_cannot_write():
    store, bus, bb = await _blackboard()
    written = await bb.agent_memory.write(MemoryWriteRequest(kind="fact", content="python 3.14"))
    view = SkillBlackboard(bb, SkillPermissions.from_mapping({"agent_memory": "read"}))

    hits = await view.agent_memory.search(MemorySearchRequest())
    assert [hit.memory.memory_id for hit in hits] == [written.memory_id]

    with pytest.raises(PermissionError):
        await view.agent_memory.write(MemoryWriteRequest(kind="fact", content="denied"))
    with pytest.raises(PermissionError):
        await view.agent_memory.supersede(written.memory_id)

    # A refused write leaves both the log and the projection untouched.
    assert [type(e.event) for e in await store.read()] == [MemoryRecorded]
    assert list(bb.agent_memory._records) == [written.memory_id]
    # The facade's repo is shared by every skill and stays writable.
    assert bb.agent_memory._can_write


async def test_agent_memory_read_write_view_writes_through_to_the_facade():
    store, bus, bb = await _blackboard()
    view = SkillBlackboard(bb, SkillPermissions.from_mapping({"agent_memory": "read_write"}))
    record = await view.agent_memory.write(
        MemoryWriteRequest(kind="decision", content="use uv", stable_key="build-tool")
    )
    # One projection, reached from either side.
    hits = await bb.agent_memory.search(MemorySearchRequest())
    assert [hit.memory.memory_id for hit in hits] == [record.memory_id]
