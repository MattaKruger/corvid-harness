"""Deterministic context-map projection behavior."""

from __future__ import annotations

import uuid

import pytest
from pydantic import ValidationError

from deverino_v2.context_map import ContextMap
from deverino_v2.events import (
    ContextMapDistilled,
    ContextObservation,
    EventEnvelope,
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
