"""Offline memory consolidation (dreaming) — conflict detection and compaction.

Reads the ``AgentMemory`` read model, builds entity-centred clusters, runs two LLM
passes (detect then plan), and applies conservative mutations through the existing
write/supersede path.

``docs/main/20260815-dreaming-consolidation-design.md``. The design's §5.7 attached this
to ``agent.py``'s ``before_run`` hook; it attaches in ``SessionCoordinator.run_turn``
instead, because post-turn derived work moved to the coordinator
(``docs/20260821-session-coordinator-design.md``).
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext, UnexpectedModelBehavior
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.models import Model
from pydantic_ai.usage import RunUsage, UsageLimits

from .blackboard.agent_memory import (
    AgentMemory,
    MemoryRecord,
    MemorySearchRequest,
    MemoryWriteRequest,
)
from .events import DreamingCompleted, EventBus, MemoryRecorded

_log = logging.getLogger(__name__)

# --- Constants ----------------------------------------------------------------

LOOKBACK_RECORDS = 100
MAX_CLUSTER_SIZE = 10
MAX_LLM_REQUESTS_PER_PASS = 4
MAX_RECORD_CHARS_FOR_LLM = 2000

# Matches capitalized sequences (candidate entity mentions). The inner class is
# ``[a-zA-Z]`` rather than ``[a-z]`` so an internal capital does not split a mention:
# "The Fairly OddParents" is one entity, not "The Fairly Odd" plus "Parents".
_ENTITY_PATTERN = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b")


# --- Entity extraction --------------------------------------------------------


def extract_entities(text: str) -> frozenset[str]:
    """Extract candidate entity mentions from memory content.

    Phase 1: regex for capitalized phrases. No NER model, no embedding.
    False positives are acceptable — the detection LLM validates clusters.
    """
    return frozenset(_ENTITY_PATTERN.findall(text))


def _entity_overlap(entities_a: frozenset[str], entities_b: frozenset[str]) -> bool:
    """Binary overlap: do two entity sets share any mention?"""
    return bool(entities_a & entities_b)


# --- LLM output models --------------------------------------------------------


class DetectedIssue(BaseModel):
    """One issue found in a memory cluster."""

    issue_type: Literal["conflict", "duplicate", "complement", "low_value", "ambiguous"]
    affected_memory_ids: list[uuid.UUID] = Field(min_length=1)
    explanation: str = Field(max_length=1000)


class DetectionResult(BaseModel):
    """Issues found in one cluster."""

    issues: list[DetectedIssue] = Field(default_factory=list, max_length=10)


class ConsolidationAction(BaseModel):
    """One mutation action for a cluster."""

    operation: Literal["archive", "create", "merge", "link", "noop"]
    affected_memory_ids: list[uuid.UUID] = Field(min_length=1)
    consolidated_content: str | None = None
    rationale: str = Field(max_length=1000)


class PlanningResult(BaseModel):
    """Mutation plan for one cluster."""

    actions: list[ConsolidationAction] = Field(default_factory=list, max_length=5)


# --- Dependencies for the two LLM agents -------------------------------------

# Both stages are constrained to the cluster they were handed: a memory id the model did
# not receive is a hallucination, and acting on one would archive an unrelated record.
# Same contract as the context map's "cites evidence outside the selected batch"
# (``context_map.py:318``).


@dataclass(frozen=True, slots=True)
class _DetectionDeps:
    cluster_ids: frozenset[uuid.UUID]


@dataclass(frozen=True, slots=True)
class _PlanningDeps:
    cluster_ids: frozenset[uuid.UUID]
    max_content_chars: int


# --- Consolidator -------------------------------------------------------------


@dataclass
class DreamingConsolidator:
    """Offline memory consolidation: detect issues, plan actions, apply mutations.

    Attaches in ``SessionCoordinator.run_turn()`` after the context-map refresh.

    Tracks processed records via an offset-based high-water mark over
    ``MemoryRecorded`` events — the same pattern as
    ``ContextMap.processed_through_offset``.
    """

    memory: AgentMemory
    bus: EventBus
    processed_through_offset: int = -1
    lookback_records: int = LOOKBACK_RECORDS
    max_cluster_size: int = MAX_CLUSTER_SIZE

    def __post_init__(self) -> None:
        self._detection_agent: Agent[_DetectionDeps, DetectionResult] = Agent(
            None,
            name="dreaming_detector",
            deps_type=_DetectionDeps,
            output_type=DetectionResult,
            retries={"output": 1, "tools": 0},
            model_settings={"timeout": 60},
        )

        self._planning_agent: Agent[_PlanningDeps, PlanningResult] = Agent(
            None,
            name="dreaming_planner",
            deps_type=_PlanningDeps,
            output_type=PlanningResult,
            retries={"output": 1, "tools": 0},
            model_settings={"timeout": 60},
        )

        @self._detection_agent.output_validator
        def _detection_stays_in_cluster(
            ctx: RunContext[_DetectionDeps], result: DetectionResult
        ) -> DetectionResult:
            for issue in result.issues:
                if set(issue.affected_memory_ids) - ctx.deps.cluster_ids:
                    raise ModelRetry("issue cites a memory id outside the cluster")
            return result

        @self._planning_agent.output_validator
        def _plan_stays_in_cluster(
            ctx: RunContext[_PlanningDeps], result: PlanningResult
        ) -> PlanningResult:
            for action in result.actions:
                if set(action.affected_memory_ids) - ctx.deps.cluster_ids:
                    raise ModelRetry("action cites a memory id outside the cluster")
                content = action.consolidated_content
                if content is not None and len(content) > ctx.deps.max_content_chars:
                    raise ModelRetry(
                        f"consolidated content is over the {ctx.deps.max_content_chars}-char limit"
                    )
            return result

    async def consolidate(
        self,
        model: Model,
        session_id: str,
        *,
        usage_limits: UsageLimits | None = None,
    ) -> ConsolidationReport:
        """Run one consolidation pass.

        1. Select pending ``MemoryRecorded`` events past the offset.
        2. Resolve those to active ``MemoryRecord`` objects.
        3. Build entity-centred clusters.
        4. For each cluster: detect issues, plan actions.
        5. Apply mutations through ``AgentMemory.write()`` / ``.supersede()``.
        6. Publish ``DreamingCompleted`` and mark the log processed through it.

        ``usage_limits`` bounds the *pass*, not each call: one ``RunUsage`` is shared by
        every stage of every cluster, so an exhausted budget stops the pass and the
        remaining clusters wait for the next turn.
        """
        limits = usage_limits or UsageLimits(request_limit=MAX_LLM_REQUESTS_PER_PASS)
        usage = RunUsage()

        # Step 1: find pending MemoryRecorded events past the high-water mark.
        all_envelopes = await self.bus.store.read(self.processed_through_offset + 1)
        if not all_envelopes:
            return ConsolidationReport()
        head_offset = all_envelopes[-1].offset
        pending_envelopes = [
            envelope
            for envelope in all_envelopes
            if isinstance(envelope.event, MemoryRecorded)
            and envelope.event.workspace_key == self.bus.workspace_key
        ][-self.lookback_records :]

        if not pending_envelopes:
            self.processed_through_offset = head_offset
            return ConsolidationReport()

        # Step 2: resolve to records. ``search`` already drops superseded records and
        # records from another scope, so the pending set needs no second filter.
        all_active = {
            hit.memory.memory_id: hit.memory
            for hit in await self.memory.search(
                MemorySearchRequest(scope="workspace", limit=None)
            )
        }
        pending_records = [
            all_active[envelope.event.memory_id]
            for envelope in pending_envelopes
            if envelope.event.memory_id in all_active
        ]

        # Step 3: build entity-centred clusters.
        clusters = self._build_clusters(pending_records, all_active) if pending_records else []
        actions: list[ConsolidationAction] = []

        # Step 4: detect + plan for each cluster.
        for cluster in clusters:
            cluster_ids = frozenset(record.memory_id for record in cluster)
            try:
                issues = await self._detect_issues(cluster, model, limits, usage)
                if not issues.issues:
                    continue
                plan = await self._plan_actions(cluster, issues, model, limits, usage)
                if not plan.actions:
                    continue
                actions.extend(await self._apply_actions(plan.actions, cluster_ids))
            except UsageLimitExceeded:
                _log.info("dreaming: pass budget spent; remaining clusters wait for the next turn")
                break
            except Exception:  # noqa: BLE001 — one bad cluster never costs the whole pass
                _log.exception("dreaming: cluster failed; continuing to next")

        # Steps 5 and 6: publish the observability event, then mark the log processed
        # through *that* event. Its offset sits above every mutation this pass published,
        # so a merge's own ``MemoryRecorded`` is never fed back in as a seed next turn.
        envelope = await self.bus.publish(
            DreamingCompleted(
                session_id=session_id,
                records_scanned=len(pending_envelopes),
                clusters_processed=len(clusters),
                actions_taken=len(actions),
            )
        )
        self.processed_through_offset = envelope.offset

        return ConsolidationReport(
            records_scanned=len(pending_envelopes),
            clusters_processed=len(clusters),
            actions_taken=tuple(actions),
        )

    def _build_clusters(
        self,
        pending: list[MemoryRecord],
        all_active: dict[uuid.UUID, MemoryRecord],
    ) -> list[list[MemoryRecord]]:
        """Group records by shared entity mentions. Singletons are dropped."""
        seed_entities = {r.memory_id: extract_entities(r.content) for r in pending}
        clusters: list[list[MemoryRecord]] = []
        assigned: set[uuid.UUID] = set()

        for seed in pending:
            if seed.memory_id in assigned:
                continue
            cluster = [seed]
            assigned.add(seed.memory_id)
            seed_ent = seed_entities.get(seed.memory_id) or frozenset()
            if not seed_ent:
                continue

            for other_id, other_rec in all_active.items():
                if other_id in assigned or other_id == seed.memory_id:
                    continue
                other_ent = seed_entities.get(other_id) or extract_entities(other_rec.content)
                if _entity_overlap(seed_ent, other_ent):
                    cluster.append(other_rec)
                    assigned.add(other_id)
                    if len(cluster) >= self.max_cluster_size:
                        break

            if len(cluster) > 1:
                clusters.append(cluster)

        return clusters

    async def _detect_issues(
        self,
        cluster: list[MemoryRecord],
        model: Model,
        limits: UsageLimits,
        usage: RunUsage,
    ) -> DetectionResult:
        prompt = self._detection_prompt(cluster)
        try:
            result = await self._detection_agent.run(
                prompt,
                model=model,
                deps=_DetectionDeps(frozenset(r.memory_id for r in cluster)),
                usage_limits=limits,
                usage=usage,
            )
            return result.output
        except UnexpectedModelBehavior as error:
            _log.warning("dreaming detection failed for cluster: %s", error)
            return DetectionResult()

    def _detection_prompt(self, cluster: list[MemoryRecord]) -> str:
        records_text = "\n".join(
            f"  [{r.memory_id}] kind={r.kind} stable_key={r.stable_key or '(none)'} "
            f"created={r.created_at.isoformat()} content={r.content[:MAX_RECORD_CHARS_FOR_LLM]}"
            for r in cluster
        )
        return (
            "You are a memory consolidation system. Examine these memory records "
            "that share entity mentions and identify issues.\n\n"
            "Issues to detect:\n"
            "- conflict: same predicate, different values, different timestamps\n"
            "- duplicate: same or semantically equivalent content, different keys\n"
            "- complement: two or more records that together form a complete fact\n"
            "- low_value: ephemeral, redundant, or non-factual content\n"
            "- ambiguous: uncertain entity identity or predicate alignment\n\n"
            f"Cluster ({len(cluster)} records):\n{records_text}\n\n"
            "Output a JSON list of issues with type, affected_memory_ids, "
            "and an explanation. Cite only the memory ids listed above. "
            "If no issues found, output an empty list."
        )

    async def _plan_actions(
        self,
        cluster: list[MemoryRecord],
        issues: DetectionResult,
        model: Model,
        limits: UsageLimits,
        usage: RunUsage,
    ) -> PlanningResult:
        prompt = self._planning_prompt(cluster, issues)
        try:
            result = await self._planning_agent.run(
                prompt,
                model=model,
                deps=_PlanningDeps(
                    cluster_ids=frozenset(r.memory_id for r in cluster),
                    max_content_chars=self.memory.max_record_chars,
                ),
                usage_limits=limits,
                usage=usage,
            )
            return result.output
        except UnexpectedModelBehavior as error:
            _log.warning("dreaming planning failed for cluster: %s", error)
            return PlanningResult()

    def _planning_prompt(self, cluster: list[MemoryRecord], issues: DetectionResult) -> str:
        records_text = "\n".join(
            f"  [{r.memory_id}] kind={r.kind} stable_key={r.stable_key or '(none)'} "
            f"created={r.created_at.isoformat()} content={r.content}"
            for r in cluster
        )
        issues_text = "\n".join(
            f"  - [{i.issue_type}] {i.explanation} records={i.affected_memory_ids}"
            for i in issues.issues
        )
        return (
            "You are a memory consolidation planner. Given detected issues in a "
            "memory cluster, produce a conservative mutation plan.\n\n"
            "Rules:\n"
            "1. When records conflict, the newer timestamp wins (temporal supersede).\n"
            "2. When uncertain about entity identity or temporal order, do NOT archive — "
            "leave as no-op.\n"
            "3. Duplicates: merge into one consolidated record, supersede both originals.\n"
            "4. Complements: merge into one consolidated record, preserving all information.\n"
            "5. Low-value: archive with a note. Originals stay in the log forever.\n"
            "6. Records with a stable_key are explicitly managed by their key lifecycle — "
            "skip them (no-op) unless the conflict is with a non-stable-key record.\n"
            f"7. Cite only the memory ids listed below, and keep consolidated content under "
            f"{self.memory.max_record_chars} characters.\n\n"
            f"Cluster ({len(cluster)} records):\n{records_text}\n\n"
            f"Detected issues:\n{issues_text}\n\n"
            "Output a JSON list of actions. Each action specifies the operation, "
            "the affected memory IDs, an optional consolidated content (for create/merge), "
            "and a rationale. Return [] when no action is safe."
        )

    async def _apply_actions(
        self,
        actions: list[ConsolidationAction],
        cluster_ids: frozenset[uuid.UUID],
    ) -> list[ConsolidationAction]:
        """Apply the plan, returning only the actions that were carried out.

        The cluster check repeats the planner's output validator on purpose: a plan that
        survived retry exhaustion still must not reach a record the model never saw.
        """
        applied: list[ConsolidationAction] = []
        for action in actions:
            if set(action.affected_memory_ids) - cluster_ids:
                _log.warning(
                    "dreaming: dropped %s action citing memory ids outside its cluster",
                    action.operation,
                )
                continue
            try:
                match action.operation:
                    case "archive":
                        for mid in action.affected_memory_ids:
                            await self.memory.supersede(mid, status="obsolete")

                    case "create" | "merge":
                        if not action.consolidated_content:
                            continue
                        new_record = await self.memory.write(
                            MemoryWriteRequest(
                                kind="fact",
                                content=action.consolidated_content,
                                stable_key=None,
                            )
                        )
                        for mid in action.affected_memory_ids:
                            await self.memory.supersede(
                                mid, superseded_by=new_record.memory_id
                            )

                    case "link" | "noop":
                        pass
            except Exception:  # noqa: BLE001 — one rejected mutation never stops the rest
                _log.exception("dreaming: action %s failed; continuing", action.operation)
            else:
                applied.append(action)
        return applied


# --- Report -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConsolidationReport:
    """Observability record for one consolidation pass."""

    records_scanned: int = 0
    clusters_processed: int = 0
    actions_taken: tuple[ConsolidationAction, ...] = ()

    def summary(self) -> str:
        n_archive = sum(1 for a in self.actions_taken if a.operation == "archive")
        n_create = sum(1 for a in self.actions_taken if a.operation in ("create", "merge"))
        return (
            f"scanned {self.records_scanned} records across "
            f"{self.clusters_processed} clusters, took {len(self.actions_taken)} actions "
            f"({n_archive} archive, {n_create} create/merge)"
        )


__all__ = [
    "ConsolidationAction",
    "ConsolidationReport",
    "DetectedIssue",
    "DetectionResult",
    "DreamingConsolidator",
    "PlanningResult",
    "extract_entities",
]
