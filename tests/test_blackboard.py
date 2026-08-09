"""Tests for the Feature 2 blackboard: in-memory repos, projections, latest-wins
memory, batched snapshots, per-repo permissions, and the ``SkillBlackboard`` view.

These exercise the seams the Postgres backed implementation will satisfy — no
Postgres, no SQLAlchemy. The in-memory fakes live in
:mod:`deverino_v2.blackboard.in_memory`.
"""

from __future__ import annotations

import pytest

from deverino_v2.blackboard import (
    InMemoryBlackboard,
    SkillBlackboard,
    SkillPermissions,
    StatePayload,
)
from deverino_v2.events import EventBus, EventStore, MemoryWritten, StateAppended


async def _blackboard(session_id: str = "s1") -> tuple[EventStore, EventBus, InMemoryBlackboard]:
    store = EventStore()
    bus = EventBus(store)
    bb = InMemoryBlackboard(bus=bus)
    bb.set_session(session_id)
    return store, bus, bb


# --- StatePayload (the kept typed sections) ----------------------------------


def test_state_payload_append_returns_new_value():
    p = StatePayload.empty().append("notes", "n1").append("decisions", "d1")
    assert p.notes == ["n1"]
    assert p.decisions == ["d1"]
    empty = StatePayload.empty()
    assert empty.notes == []
    assert empty.is_empty()
    assert not p.is_empty()


def test_state_payload_set_fact_and_summary():
    p = StatePayload.empty().set_fact("env", "prod").set_summary("sum")
    assert p.facts == {"env": "prod"}
    assert p.summary == "sum"


def test_state_payload_unknown_section_raises():
    with pytest.raises(ValueError):
        StatePayload.empty().append("nope", "x")  # type: ignore[arg-type]


def test_state_payload_markdown_omits_empty_sections():
    p = StatePayload.empty().append("notes", "n1").set_fact("env", "prod")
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
    assert bb.state.last_offset == 2


async def test_state_repo_rebuild_replays_log():
    store, bus, bb = await _blackboard()
    await bb.state.append("notes", "a")
    await bb.state.append("notes", "b")
    fresh = InMemoryBlackboard(bus=EventBus(store))
    fresh.set_session("s1")
    await fresh.load_or_rebuild(store)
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
    fresh = InMemoryBlackboard(bus=EventBus(store))
    fresh.set_session("s1")
    await fresh.load_or_rebuild(store)
    assert await fresh.memory.read("k") == "v2"


async def test_memory_scopes_to_session():
    store, bus, bb = await _blackboard("s1")
    await bus.publish(MemoryWritten(session_id="other", key="k", payload="x"))
    assert await bb.memory.read("k") is None


# --- Snapshots / restart -----------------------------------------------------


async def test_snapshot_then_restart_replays_from_last_offset():
    store, bus, bb = await _blackboard()
    await bb.memory.write("k", "v1")
    await bb.state.append("notes", "n1")
    await bb.snapshot_all()
    offset_after_snapshot = bb.memory.last_offset
    assert offset_after_snapshot == 1

    # Events after the snapshot boundary.
    await bb.memory.write("k2", "v2")
    await bb.state.set_fact("env", "dev")

    # A new blackboard loads snapshots then replays the tail.
    fresh = InMemoryBlackboard(bus=EventBus(store))
    fresh.set_session("s1")
    await fresh.load_or_rebuild(store)
    assert await fresh.memory.read("k") == "v1"
    assert await fresh.memory.read("k2") == "v2"
    payload = await fresh.state.load()
    assert payload.notes == ["n1"]
    assert payload.facts == {"env": "dev"}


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
    store, bus, bb = await _blackboard()
    perms = SkillPermissions.from_mapping({"memory": "read"})
    # Wire the repo's write gate from the permission (mirrors how make_deps wires it).
    bb.memory._can_write = perms.can_write("memory")  # type: ignore[attr-defined]
    with pytest.raises(PermissionError):
        await bb.memory.write("k", "v")
