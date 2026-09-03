"""Tests for the paper-memory service (Phase 2 of the paper-memory draft).

Validation at the write boundary, structured fields derived back out of a stored record,
paper-id and topic lookup, and the permission gate — all over the in-memory event store.
The service stores nothing of its own, so replay is a test of the derivation surviving a
round trip through the log rather than of a projection rebuilding.
"""

from __future__ import annotations

import pytest

from corvid_harness.blackboard import (
    Blackboard,
    MemorySearchRequest,
    MemoryWriteRequest,
    PaperMemorySearchRequest,
    PaperMemoryWriteRequest,
)
from corvid_harness.blackboard.permissions import SkillBlackboard, SkillPermissions
from corvid_harness.events import EventBus, EventStore, MemoryRecorded, MemorySuperseded

TTT = "2608.12569v1"
LEAD = "Learn a residual vector in embedding space. Relevant when reranking feedback exists."


async def _papers() -> tuple[EventStore, Blackboard]:
    store = EventStore()
    bb = Blackboard(EventBus(store, "workspace"))
    bb.set_session("conversation-1")
    return store, bb


def _write(
    stable_key: str = "papers.harness.test_time_tuning",
    content: str = LEAD,
    paper_ids: tuple[str, ...] = (TTT,),
    **kw,
) -> PaperMemoryWriteRequest:
    return PaperMemoryWriteRequest(
        stable_key=stable_key, content=content, paper_ids=paper_ids, **kw
    )


# --- Write path --------------------------------------------------------------


async def test_write_publishes_one_memory_recorded_with_the_ids_rendered_in():
    store, bb = await _papers()
    record = await bb.paper_memory.write(_write())

    assert [type(e.event) for e in await store.read()] == [MemoryRecorded]
    assert record.memory.content.startswith(f"arXiv:{TTT} — ")
    assert record.paper_ids == (TTT,)
    assert record.topic_keys == ("harness", "test-time-tuning")


async def test_an_id_already_spelled_in_the_content_is_not_repeated():
    store, bb = await _papers()
    record = await bb.paper_memory.write(
        _write(content=f"Paper: arXiv:{TTT} (TTT-Embed) — learns a residual vector.")
    )
    assert record.memory.content.count(TTT) == 1
    assert record.paper_ids == (TTT,)


async def test_an_unversioned_or_malformed_id_publishes_nothing():
    store, bb = await _papers()
    for bad in ("2608.12569", "arXiv:2608.12569v1", "not-an-id", "2608.12569v"):
        with pytest.raises(ValueError, match="versioned arXiv id"):
            await bb.paper_memory.write(_write(paper_ids=(bad,)))
    assert await store.read() == []


async def test_a_stable_key_outside_the_namespace_publishes_nothing():
    store, bb = await _papers()
    with pytest.raises(ValueError, match="must start with"):
        await bb.paper_memory.write(_write(stable_key="harness.test_time_tuning"))
    assert await store.read() == []


async def test_the_content_limit_still_applies_through_the_service():
    store, bb = await _papers()
    bb.agent_memory.max_record_chars = 20
    with pytest.raises(ValueError, match="over the"):
        await bb.paper_memory.write(_write(content="x" * 50))
    assert await store.read() == []


async def test_stable_key_replacement_supersedes_the_prior_lead():
    store, bb = await _papers()
    await bb.paper_memory.write(_write(content="first reading"))
    await bb.paper_memory.write(_write(content="second reading"))

    assert [type(e.event) for e in await store.read()] == [
        MemoryRecorded,
        MemoryRecorded,
        MemorySuperseded,
    ]
    records = await bb.paper_memory.search(PaperMemorySearchRequest())
    assert [r.memory.content for r in records] == [f"arXiv:{TTT} — second reading"]


# --- Lookup ------------------------------------------------------------------


async def test_lookup_by_paper_id_is_exact_and_version_sensitive():
    store, bb = await _papers()
    await bb.paper_memory.write(_write())
    await bb.paper_memory.write(
        _write(stable_key="papers.harness.search-design", paper_ids=("2409.00872v2",))
    )

    found = await bb.paper_memory.search(PaperMemorySearchRequest(paper_ids=(TTT,)))
    assert [r.memory.stable_key for r in found] == ["papers.harness.test_time_tuning"]
    # A bare id is not the id that was recorded.
    assert await bb.paper_memory.search(PaperMemorySearchRequest(paper_ids=("2608.12569",))) == []


async def test_lookup_matches_a_lead_citing_any_of_the_requested_ids():
    store, bb = await _papers()
    await bb.paper_memory.write(_write(paper_ids=(TTT, "2409.00872v2")))
    found = await bb.paper_memory.search(
        PaperMemorySearchRequest(paper_ids=("2409.00872v2", "2605.11325v4"))
    )
    assert len(found) == 1


async def test_topic_lookup_crosses_underscores_and_case():
    store, bb = await _papers()
    await bb.paper_memory.write(_write())
    for topic in ("test_time_tuning", "test-time-tuning", "Test-Time-Tuning", "harness"):
        found = await bb.paper_memory.search(PaperMemorySearchRequest(topic=topic))
        assert len(found) == 1, topic
    assert await bb.paper_memory.search(PaperMemorySearchRequest(topic="papers")) == []


async def test_a_topic_phrase_finds_the_lead_it_describes():
    """The exact string the live end-to-end run passed, which used to return nothing.

    The manifest asks for a key segment; the model supplied a phrase, got "No paper leads
    held" for a paper the log already covered, and wrote a second record beside the first.
    One shared word is enough to prevent that.
    """
    store, bb = await _papers()
    await bb.paper_memory.write(_write())

    found = await bb.paper_memory.search(
        PaperMemorySearchRequest(topic="test-time optimisation query embeddings retrieval")
    )

    assert [r.memory.stable_key for r in found] == ["papers.harness.test_time_tuning"]
    # A phrase sharing nothing with the keys still matches nothing.
    assert await bb.paper_memory.search(PaperMemorySearchRequest(topic="vespa feed latency")) == []


async def test_lookup_ignores_records_outside_the_papers_namespace():
    store, bb = await _papers()
    await bb.agent_memory.write(
        MemoryWriteRequest(kind="decision", content="use uv", stable_key="build-tool")
    )
    await bb.paper_memory.write(_write())
    records = await bb.paper_memory.search(PaperMemorySearchRequest())
    assert [r.memory.stable_key for r in records] == ["papers.harness.test_time_tuning"]


async def test_the_namespace_listing_is_not_truncated_at_the_generic_hit_cap():
    # The reason the service scans rather than calling search() with its default limit:
    # `remember` shows at most `max_hits` records, so a paper set larger than that would
    # come back silently short.
    store, bb = await _papers()
    bb.agent_memory.max_hits = 2
    for index in range(5):
        await bb.paper_memory.write(_write(stable_key=f"papers.harness.feature-{index}"))

    assert len(await bb.agent_memory.search(MemorySearchRequest())) == 2
    assert len(await bb.paper_memory.search(PaperMemorySearchRequest())) == 5
    assert len(await bb.paper_memory.search(PaperMemorySearchRequest(limit=3))) == 3


# --- Replay ------------------------------------------------------------------


async def test_structured_fields_survive_a_round_trip_through_the_log():
    store, bb = await _papers()
    await bb.paper_memory.write(_write(paper_ids=(TTT, "2409.00872v2")))

    fresh = Blackboard(EventBus(store, "workspace"))
    fresh.set_session("conversation-1")
    await fresh.bus.replay()

    [record] = await fresh.paper_memory.search(PaperMemorySearchRequest(paper_ids=(TTT,)))
    assert record.paper_ids == (TTT, "2409.00872v2")
    assert record.topic_keys == ("harness", "test-time-tuning")


# --- Permissions -------------------------------------------------------------


async def test_a_read_only_grant_can_look_up_but_not_record():
    store, bb = await _papers()
    await bb.paper_memory.write(_write())

    view = SkillBlackboard(bb, SkillPermissions.from_mapping({"agent_memory": "read"}))
    assert len(await view.paper_memory.search(PaperMemorySearchRequest())) == 1
    with pytest.raises(PermissionError):
        await view.paper_memory.write(_write(content="a second reading"))
    assert len([e for e in await store.read()]) == 1


async def test_a_denied_grant_cannot_reach_the_service_at_all():
    store, bb = await _papers()
    view = SkillBlackboard(bb, SkillPermissions.from_mapping({}))
    with pytest.raises(PermissionError):
        _ = view.paper_memory


async def test_read_write_reaches_the_facade_service_itself():
    store, bb = await _papers()
    view = SkillBlackboard(bb, SkillPermissions.from_mapping({"agent_memory": "read_write"}))
    assert view.paper_memory is bb.paper_memory
