"""Dependency injection seam for the agent.

Principle #1: one agent-construction path, ``Agent[Deps, Output]`` with ``deps_type=Deps``
injected via ``RunContext``. No module globals, no second deps-less construction path.

``Deps`` carries the event bus (the write boundary) plus the workspace root the generic
harness capabilities operate on. Domain repositories and projections are added here
incrementally as features land — this is the single place they get assembled.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .events import EventBus, EventStore, SessionState

if TYPE_CHECKING:
    from .blackboard import Blackboard
    from .consolidation import DreamingConsolidator
    from .context_map import ContextMap
    from .control import RunControl
    from .prompts import ToolPolicy
    from .retrieval import RetrievalService
    from .skills import SkillRegistry
    from .vespa.models import DocResult, PaperResult


@dataclass(frozen=True, slots=True)
class Deps:
    """Dependencies injected into every agent run via ``RunContext[Deps]``.

    Domain projections and policy objects are added here incrementally as features land —
    this is the single place they get assembled. ``state`` is the live :class:`SessionState`
    projection (subscribed to the bus); ``tool_policy`` is the mutable per-run guard held by
    reference so the enforcement hooks can mutate it across a run; ``run_control`` is the
    control-plane projection (consecutive-failure count, derived from the log) the circuit
    breaker reads; ``blackboard`` is the Feature 2 projection facade; ``retrieval`` is the
    arXiv corpus search service (embedder + Vespa index).
    """

    workspace: Path
    bus: EventBus
    state: SessionState
    tool_policy: ToolPolicy
    run_control: RunControl
    skills: SkillRegistry
    blackboard: Blackboard
    context_map: ContextMap
    consolidator: DreamingConsolidator
    retrieval: RetrievalService[PaperResult]
    doc_retrieval: RetrievalService[DocResult]


def make_deps(workspace: Path, *, event_store: EventStore | None = None) -> Deps:
    """Wire the event-sourced spine (store + bus + state projection) and return ``Deps``.

    One place assembles the generic infra + domain projections. The ``SessionState``
    projection subscribes to the bus so it stays in sync with the log (read-your-writes).
    The ``SkillRegistry`` is constructed from the system + project skill roots and
    discovered synchronously from the local filesystem. A supplied ``event_store`` takes
    precedence over ``DATABASE_URL``; otherwise the configured durable SQL store or an
    in-memory store is selected as before.
    """
    # Late imports keep the composition root from participating in the domain modules'
    # annotation-only dependency on ``Deps``.
    from .blackboard import Blackboard  # noqa: PLC0415
    from .config import settings  # noqa: PLC0415
    from .consolidation import DreamingConsolidator  # noqa: PLC0415
    from .context_map import ContextMap  # noqa: PLC0415
    from .control import RunControl  # noqa: PLC0415
    from .embeddings import VllmEmbedder  # noqa: PLC0415
    from .embeddings.vllm import DESIGN_DOC_QUERY_INSTRUCTION  # noqa: PLC0415
    from .prompts import ToolPolicy  # noqa: PLC0415
    from .retrieval import RetrievalService  # noqa: PLC0415
    from .skills import SkillRegistry  # noqa: PLC0415
    from .vespa import DESIGN_DOCS, HttpVespaIndex  # noqa: PLC0415

    if event_store is not None:
        store = event_store
    elif settings.database_url:
        from .storage import SqlEventStore  # noqa: PLC0415
        from .storage.db import make_sessionmaker  # noqa: PLC0415

        store = SqlEventStore(make_sessionmaker(settings.database_url))
    else:
        store = EventStore()

    bus = EventBus(store, str(workspace.resolve()))
    state = SessionState()
    run_control = RunControl()
    skills = SkillRegistry(
        roots=[
            Path(__file__).parent / "skills" / "system_skills",
            workspace / "corvid-harness" / "skills",
        ]
    )
    skills.discover()
    blackboard = Blackboard(
        bus,
        memory_max_record_chars=settings.memory_max_record_chars,
        memory_max_hits=settings.memory_max_hits,
    )
    context_map = ContextMap(bus, token_budget=settings.context_map_token_budget)
    consolidator = DreamingConsolidator(memory=blackboard.agent_memory, bus=bus)
    # Constructed unconditionally: both are lazy HTTP clients that connect on first use, so
    # an agent run that never searches never touches Vespa or the embedding server.
    retrieval = RetrievalService(
        VllmEmbedder(
            base_url=settings.vllm_base_url,
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
        ),
        HttpVespaIndex(settings.vespa_url),
    )
    # A second service over the same server and the same model. Two instances rather than one
    # because Qwen3-Embedding is instruction-aware and the query task differs by corpus; the
    # document side is raw text either way, so no stored vector is affected.
    doc_retrieval = RetrievalService(
        VllmEmbedder(
            base_url=settings.vllm_base_url,
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            query_instruction=DESIGN_DOC_QUERY_INSTRUCTION,
        ),
        HttpVespaIndex(settings.vespa_url, corpus=DESIGN_DOCS),
    )
    bus.subscribe(state.apply)
    bus.subscribe(run_control.apply)
    bus.subscribe(context_map.apply)
    return Deps(
        workspace=workspace,
        bus=bus,
        state=state,
        tool_policy=ToolPolicy(),
        run_control=run_control,
        skills=skills,
        blackboard=blackboard,
        context_map=context_map,
        consolidator=consolidator,
        retrieval=retrieval,
        doc_retrieval=doc_retrieval,
    )


__all__ = ["Deps", "make_deps"]
