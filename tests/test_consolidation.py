"""Tests for the dreaming consolidation module.

Entity extraction, cluster construction, mutation application, budget and cluster
containment, and end-to-end conflict resolution — all over ``FunctionModel`` with no
live provider.
"""

from __future__ import annotations

import uuid

from pydantic_ai import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import UsageLimits

from corvid_harness.blackboard import (
    Blackboard,
    MemorySearchRequest,
    MemoryWriteRequest,
)
from corvid_harness.blackboard.agent_memory import AgentMemory
from corvid_harness.consolidation import (
    ConsolidationAction,
    ConsolidationReport,
    DetectedIssue,
    DetectionResult,
    DreamingConsolidator,
    PlanningResult,
    extract_entities,
)
from corvid_harness.events import (
    EVENT_REGISTRY,
    DreamingCompleted,
    EventBus,
    EventStore,
)

DETECTION_MARKER = "You are a memory consolidation system"
PLANNING_MARKER = "You are a memory consolidation planner"


def _prompt_text(messages) -> str:
    return "\n".join(
        str(part.content)
        for message in messages
        for part in getattr(message, "parts", [])
        if hasattr(part, "content")
    )


def _reply(result: DetectionResult | PlanningResult) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=result.model_dump_json())])


def _conflict(*memory_ids: uuid.UUID) -> DetectionResult:
    return DetectionResult(
        issues=[
            DetectedIssue(
                issue_type="conflict",
                affected_memory_ids=list(memory_ids),
                explanation="Same predicate, different values",
            )
        ]
    )


def _archive(*memory_ids: uuid.UUID) -> PlanningResult:
    return PlanningResult(
        actions=[
            ConsolidationAction(
                operation="archive",
                affected_memory_ids=list(memory_ids),
                rationale="the newer record wins",
            )
        ]
    )


async def _setup() -> tuple[EventStore, Blackboard, DreamingConsolidator]:
    store = EventStore()
    bb = Blackboard(EventBus(store, "workspace"))
    bb.set_session("test-session")
    consolidator = DreamingConsolidator(memory=bb.agent_memory, bus=bb.bus)
    return store, bb, consolidator


async def _all_active(memory: AgentMemory) -> dict[uuid.UUID, object]:
    hits = await memory.search(MemorySearchRequest(scope="workspace", limit=None))
    return {hit.memory.memory_id: hit.memory for hit in hits}


# --- Entity extraction --------------------------------------------------------


def test_extract_entities_finds_capitalized_phrases():
    result = extract_entities("Nobuhiro Watsuki is famous for The Fairly OddParents")
    assert result == {"Nobuhiro Watsuki", "The Fairly OddParents"}


def test_extract_entities_empty_string():
    assert extract_entities("") == set()


def test_extract_entities_no_capitalized_words():
    assert extract_entities("lowercase only") == set()


def test_extract_entities_single_capital():
    assert extract_entities("Alice") == {"Alice"}


def test_extract_entities_stops_at_a_lowercase_token_and_deduplicates():
    assert extract_entities("The lord of the Rings") == {"The", "Rings"}
    assert extract_entities("Alice and Bob and Alice") == {"Alice", "Bob"}


# --- Cluster construction -----------------------------------------------------


async def test_cluster_construction_groups_by_shared_entity():
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    r3 = await m.write(MemoryWriteRequest(kind="fact", content="Bob uses npm"))

    clusters = consolidator._build_clusters([r1, r2, r3], await _all_active(m))

    # r1 and r2 share "Alice"; r3 is alone with "Bob"
    assert len(clusters) == 1
    assert {r.memory_id for r in clusters[0]} == {r1.memory_id, r2.memory_id}


async def test_no_overlap_means_no_cluster():
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Bob uses npm"))

    assert consolidator._build_clusters([r1, r2], await _all_active(m)) == []


async def test_cluster_size_cap_is_enforced():
    _store, bb, consolidator = await _setup()
    consolidator.max_cluster_size = 2
    m = bb.agent_memory

    records = [
        await m.write(MemoryWriteRequest(kind="fact", content=f"Alice fact {index}"))
        for index in range(5)
    ]

    clusters = consolidator._build_clusters(records, await _all_active(m))
    # Five records all mentioning "Alice", capped at two: two full clusters, and the
    # leftover seed forms a singleton, which is dropped.
    assert [len(cluster) for cluster in clusters] == [2, 2]
    assert sum(len(cluster) for cluster in clusters) == 4


# --- High-water mark ----------------------------------------------------------


async def test_consolidate_with_no_pending_records_returns_empty_report():
    _store, _bb, consolidator = await _setup()

    def model(messages, _info):
        raise AssertionError("no cluster means no model call")

    report = await consolidator.consolidate(
        model=FunctionModel(model),
        session_id="test",
        usage_limits=UsageLimits(request_limit=0),
    )
    assert isinstance(report, ConsolidationReport)
    assert report.records_scanned == 0


# --- Mutation application -----------------------------------------------------


async def test_archive_action_calls_supersede():
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))

    action = ConsolidationAction(
        operation="archive",
        affected_memory_ids=[r.memory_id],
        rationale="outdated",
    )
    applied = await consolidator._apply_actions([action], frozenset({r.memory_id}))

    assert applied == [action]
    assert m._records[r.memory_id].status == "obsolete"


async def test_merge_action_creates_consolidated_record_and_supersedes_originals():
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Alice prefers uv"))

    action = ConsolidationAction(
        operation="merge",
        affected_memory_ids=[r1.memory_id, r2.memory_id],
        consolidated_content="Alice uses uv (prefers uv over pip)",
        rationale="merged",
    )
    await consolidator._apply_actions([action], frozenset({r1.memory_id, r2.memory_id}))

    assert m._records[r1.memory_id].status == "superseded"
    assert m._records[r2.memory_id].status == "superseded"

    hits = await m.search(MemorySearchRequest(query="Alice build tool"))
    assert any("uv" in hit.memory.content and "pip" in hit.memory.content for hit in hits)


async def test_action_citing_a_record_outside_the_cluster_is_dropped():
    """A retry-exhausted plan must not reach a record the model never saw."""
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    inside = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    outside = await m.write(MemoryWriteRequest(kind="fact", content="Bob uses npm"))

    action = ConsolidationAction(
        operation="archive",
        affected_memory_ids=[inside.memory_id, outside.memory_id],
        rationale="hallucinated id",
    )
    applied = await consolidator._apply_actions([action], frozenset({inside.memory_id}))

    assert applied == []
    assert m._records[inside.memory_id].status == "active"
    assert m._records[outside.memory_id].status == "active"


# --- DreamingCompleted event --------------------------------------------------


async def test_dreaming_completed_event_is_registered():
    assert EVENT_REGISTRY["dreaming_completed"] is DreamingCompleted


# --- Report -------------------------------------------------------------------


def test_consolidation_report_summary():
    report = ConsolidationReport(
        records_scanned=10,
        clusters_processed=2,
        actions_taken=(
            ConsolidationAction(
                operation="archive", affected_memory_ids=[uuid.uuid4()], rationale="old"
            ),
            ConsolidationAction(
                operation="merge", affected_memory_ids=[uuid.uuid4()], rationale="dup"
            ),
        ),
    )
    summary = report.summary()
    assert "10 records" in summary
    assert "2 clusters" in summary
    assert "1 archive" in summary
    assert "1 create/merge" in summary


# --- End-to-end over FunctionModel --------------------------------------------


async def test_end_to_end_conflict_resolution():
    """Two conflicting records about the same entity — dreaming archives the older one."""
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv"))
    stages: list[str] = []

    def model(messages, _info):
        prompt = _prompt_text(messages)
        if DETECTION_MARKER in prompt:
            stages.append("detection")
            assert str(r1.memory_id) in prompt
            return _reply(_conflict(r1.memory_id, r2.memory_id))
        assert PLANNING_MARKER in prompt
        stages.append("planning")
        assert "Same predicate, different values" in prompt
        return _reply(_archive(r1.memory_id))

    report = await consolidator.consolidate(
        model=FunctionModel(model),
        session_id="test",
        usage_limits=UsageLimits(request_limit=4),
    )

    assert stages == ["detection", "planning"]
    assert [action.operation for action in report.actions_taken] == ["archive"]
    assert m._records[r1.memory_id].status == "obsolete"
    assert m._records[r2.memory_id].status == "active"

    published = (await bb.bus.store.read())[-1]
    assert published.event == DreamingCompleted(
        session_id="test",
        records_scanned=2,
        clusters_processed=1,
        actions_taken=1,
        event_id=published.event.event_id,
        timestamp=published.event.timestamp,
        workspace_key="workspace",
    )
    # The mark sits on the event that recorded the pass, above every mutation it made.
    assert consolidator.processed_through_offset == published.offset


async def test_no_issues_means_no_actions():
    """Two records with no detected conflict produce no mutations."""
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv too"))

    def model(messages, _info):
        assert DETECTION_MARKER in _prompt_text(messages)
        return _reply(DetectionResult())

    report = await consolidator.consolidate(
        model=FunctionModel(model),
        session_id="test",
        usage_limits=UsageLimits(request_limit=4),
    )
    assert report.actions_taken == ()
    assert m._records[r1.memory_id].status == "active"
    assert m._records[r2.memory_id].status == "active"


async def test_planner_citing_a_foreign_id_leaves_every_record_active():
    """The output validator retries, then the pass gives up rather than guessing."""
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv"))
    foreign = uuid.uuid4()
    attempts: list[str] = []

    def model(messages, _info):
        prompt = _prompt_text(messages)
        if DETECTION_MARKER in prompt:
            return _reply(_conflict(r1.memory_id, r2.memory_id))
        attempts.append("planning")
        return _reply(_archive(foreign))

    report = await consolidator.consolidate(
        model=FunctionModel(model),
        session_id="test",
        usage_limits=UsageLimits(request_limit=8),
    )

    assert len(attempts) == 2  # the retry the output validator asked for
    assert report.actions_taken == ()
    assert m._records[r1.memory_id].status == "active"
    assert m._records[r2.memory_id].status == "active"


async def test_pass_budget_is_shared_across_clusters():
    """Two requests buys one cluster; the second waits for the next turn."""
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    alice_old = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    alice_new = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv"))
    bob_old = await m.write(MemoryWriteRequest(kind="fact", content="Bob uses npm"))
    bob_new = await m.write(MemoryWriteRequest(kind="fact", content="Bob uses pnpm"))
    requests = 0

    def model(messages, _info):
        nonlocal requests
        requests += 1
        prompt = _prompt_text(messages)
        if DETECTION_MARKER in prompt:
            if str(alice_old.memory_id) in prompt:
                return _reply(_conflict(alice_old.memory_id, alice_new.memory_id))
            return _reply(_conflict(bob_old.memory_id, bob_new.memory_id))
        if str(alice_old.memory_id) in prompt:
            return _reply(_archive(alice_old.memory_id))
        return _reply(_archive(bob_old.memory_id))

    report = await consolidator.consolidate(
        model=FunctionModel(model),
        session_id="test",
        usage_limits=UsageLimits(request_limit=2),
    )

    assert requests == 2
    assert report.clusters_processed == 2
    assert len(report.actions_taken) == 1
    assert m._records[alice_old.memory_id].status == "obsolete"
    assert m._records[bob_old.memory_id].status == "active"


async def test_a_failed_cluster_does_not_stop_the_next_one():
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv"))
    bob_old = await m.write(MemoryWriteRequest(kind="fact", content="Bob uses npm"))
    bob_new = await m.write(MemoryWriteRequest(kind="fact", content="Bob uses pnpm"))

    def model(messages, _info):
        prompt = _prompt_text(messages)
        if "Alice" in prompt:
            raise RuntimeError("provider unavailable")
        if DETECTION_MARKER in prompt:
            return _reply(_conflict(bob_old.memory_id, bob_new.memory_id))
        return _reply(_archive(bob_old.memory_id))

    report = await consolidator.consolidate(
        model=FunctionModel(model),
        session_id="test",
        usage_limits=UsageLimits(request_limit=8),
    )

    assert len(report.actions_taken) == 1
    assert m._records[bob_old.memory_id].status == "obsolete"


async def test_a_second_pass_does_not_reconsolidate_its_own_merge():
    """The merged record is written above the mark, so it is not a seed next pass."""
    _store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Alice prefers uv"))
    passes = 0

    def model(messages, _info):
        nonlocal passes
        passes += 1
        prompt = _prompt_text(messages)
        if DETECTION_MARKER in prompt:
            return _reply(
                DetectionResult(
                    issues=[
                        DetectedIssue(
                            issue_type="duplicate",
                            affected_memory_ids=[r1.memory_id, r2.memory_id],
                            explanation="one fact split in two",
                        )
                    ]
                )
            )
        return _reply(
            PlanningResult(
                actions=[
                    ConsolidationAction(
                        operation="merge",
                        affected_memory_ids=[r1.memory_id, r2.memory_id],
                        consolidated_content="Alice prefers uv over pip",
                        rationale="merged",
                    )
                ]
            )
        )

    first = await consolidator.consolidate(model=FunctionModel(model), session_id="test")
    assert len(first.actions_taken) == 1
    assert passes == 2

    second = await consolidator.consolidate(model=FunctionModel(model), session_id="test")
    assert second == ConsolidationReport()
    assert passes == 2  # no further model calls

    active = await _all_active(m)
    assert [record.content for record in active.values()] == ["Alice prefers uv over pip"]


async def test_replay_reproduces_the_post_consolidation_state():
    store, bb, consolidator = await _setup()
    m = bb.agent_memory

    r1 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses pip"))
    r2 = await m.write(MemoryWriteRequest(kind="fact", content="Alice uses uv"))

    def model(messages, _info):
        prompt = _prompt_text(messages)
        if DETECTION_MARKER in prompt:
            return _reply(_conflict(r1.memory_id, r2.memory_id))
        return _reply(_archive(r1.memory_id))

    await consolidator.consolidate(model=FunctionModel(model), session_id="test")

    replayed_bus = EventBus(store, "workspace")
    replayed = AgentMemory(replayed_bus, session_id="test-session")
    replayed_bus.subscribe(replayed.apply)
    await replayed_bus.replay()

    assert replayed._records == m._records
