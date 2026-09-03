"""Pooling, label validation, and measurement for Vespa retrieval profiles."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable

from ..retrieval import RetrievalService
from ..vespa.models import PaperResult, RankProfile
from .models import (
    AcceptedBenchmark,
    BenchmarkPool,
    BenchmarkQuery,
    BenchmarkReport,
    Judgement,
    MetricScores,
    ModeRun,
    PooledCandidate,
    PooledPassage,
    RankedPaper,
)
from .snapshot import CorpusSnapshotter

MODES: tuple[RankProfile, ...] = ("bm25", "dense", "hybrid")
_CUTOFFS = (1, 5, 10)


class BenchmarkRunner:
    """Run fixed queries through unchanged retrieval profiles and score accepted labels."""

    def __init__(self, retrieval: RetrievalService, snapshotter: CorpusSnapshotter) -> None:
        self._retrieval = retrieval
        self._snapshotter = snapshotter

    async def create_pool(self, workspace, queries: tuple[BenchmarkQuery, ...]) -> BenchmarkPool:
        snapshot = await self._snapshotter.build(workspace, queries, self._retrieval)
        runs = await self._run_modes(queries)
        return BenchmarkPool(
            snapshot=snapshot,
            queries=queries,
            candidates=_pool_candidates(runs),
            runs=runs,
        )

    @staticmethod
    def accept_labels(pool: BenchmarkPool, labels: tuple[Judgement, ...]) -> AcceptedBenchmark:
        expected = {(candidate.query_id, candidate.versioned_id) for candidate in pool.candidates}
        actual = {(label.query_id, label.versioned_id) for label in labels}
        if len(actual) != len(labels):
            raise ValueError("labels contain duplicate query and versioned paper IDs")
        if actual != expected:
            raise ValueError("labels must cover exactly the pooled candidates")
        if any(label.snapshot_id != pool.snapshot.snapshot_id for label in labels):
            raise ValueError("labels must use the pool snapshot ID")

        query_ids = {query.query_id for query in pool.queries}
        if {label.query_id for label in labels} != query_ids:
            raise ValueError("labels must cover every benchmark query")
        positive_ids = {label.query_id for label in labels if label.relevance == 1}
        if missing := sorted(query_ids - positive_ids):
            raise ValueError(
                f"queries have no direct-support positive judgement: {', '.join(missing)}"
            )

        return AcceptedBenchmark(
            snapshot=pool.snapshot,
            queries=pool.queries,
            labels=tuple(sorted(labels, key=_label_key)),
        )

    async def score(self, workspace, accepted: AcceptedBenchmark) -> BenchmarkReport:
        current = await self._snapshotter.build(workspace, accepted.queries, self._retrieval)
        if current != accepted.snapshot:
            expected = accepted.snapshot.model_dump()
            actual = current.model_dump()
            changed = sorted(key for key in expected if expected[key] != actual[key])
            raise ValueError(f"benchmark snapshot mismatch: {', '.join(changed)}")

        runs = await self._run_modes(accepted.queries)
        relevant_by_query: dict[str, set[str]] = defaultdict(set)
        for label in accepted.labels:
            if label.relevance == 1:
                relevant_by_query[label.query_id].add(label.versioned_id)
        metrics = {
            mode: _metrics(
                (run for run in runs if run.mode == mode),
                relevant_by_query,
            )
            for mode in MODES
        }
        return BenchmarkReport(snapshot=current, runs=runs, metrics=metrics)

    async def _run_modes(self, queries: tuple[BenchmarkQuery, ...]) -> tuple[ModeRun, ...]:
        runs: list[ModeRun] = []
        for mode in MODES:
            for query in queries:
                papers = await self._retrieval.search(query.text, mode=mode, top_k=10)
                runs.append(
                    ModeRun(
                        query_id=query.query_id,
                        mode=mode,
                        results=tuple(_ranked_paper(paper) for paper in papers),
                    )
                )
        return tuple(runs)


def _label_key(label: Judgement) -> tuple[str, str]:
    return label.query_id, label.versioned_id


def _ranked_paper(paper: PaperResult) -> RankedPaper:
    return RankedPaper(
        versioned_id=paper.versioned_id,
        title=paper.title,
        authors=paper.authors,
        categories=paper.categories,
        relevance=paper.relevance,
        passages=tuple(
            PooledPassage(
                chunk_id=hit.chunk_id,
                section_path=hit.section_path,
                text=hit.text,
                relevance=hit.relevance,
            )
            for hit in paper.hits
        ),
    )


def _pool_candidates(runs: tuple[ModeRun, ...]) -> tuple[PooledCandidate, ...]:
    candidates: dict[tuple[str, str], dict] = {}
    for run in runs:
        for result in run.results:
            key = (run.query_id, result.versioned_id)
            current = candidates.setdefault(
                key,
                {
                    "query_id": run.query_id,
                    "versioned_id": result.versioned_id,
                    "title": result.title,
                    "authors": result.authors,
                    "categories": result.categories,
                    "relevance": result.relevance,
                    "modes": set(),
                    "passages": {},
                },
            )
            current["modes"].add(run.mode)
            current["passages"].update({passage.chunk_id: passage for passage in result.passages})

    return tuple(
        PooledCandidate(
            query_id=candidate["query_id"],
            versioned_id=candidate["versioned_id"],
            title=candidate["title"],
            authors=candidate["authors"],
            categories=candidate["categories"],
            relevance=candidate["relevance"],
            modes=tuple(mode for mode in MODES if mode in candidate["modes"]),
            passages=tuple(
                candidate["passages"][chunk_id] for chunk_id in sorted(candidate["passages"])
            ),
        )
        for candidate in sorted(
            candidates.values(),
            key=lambda candidate: (
                candidate["query_id"],
                candidate["title"],
                candidate["versioned_id"],
            ),
        )
    )


def _metrics(runs: Iterable[ModeRun], relevant_by_query: dict[str, set[str]]) -> MetricScores:
    values: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        relevant = relevant_by_query[run.query_id]
        ranked = [result.versioned_id for result in run.results]
        for cutoff in _CUTOFFS:
            values[f"recall_at_{cutoff}"].append(_recall_at(ranked, relevant, cutoff))
            values[f"ndcg_at_{cutoff}"].append(_ndcg_at(ranked, relevant, cutoff))
        values["mrr"].append(_reciprocal_rank(ranked, relevant))
    return MetricScores(**{name: sum(scores) / len(scores) for name, scores in values.items()})


def _recall_at(ranked: list[str], relevant: set[str], cutoff: int) -> float:
    return len(set(ranked[:cutoff]) & relevant) / len(relevant)


def _reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for position, paper_id in enumerate(ranked, start=1):
        if paper_id in relevant:
            return 1.0 / position
    return 0.0


def _ndcg_at(ranked: list[str], relevant: set[str], cutoff: int) -> float:
    gains = sum(
        1.0 / math.log2(position + 1)
        for position, paper_id in enumerate(ranked[:cutoff], start=1)
        if paper_id in relevant
    )
    ideal = sum(
        1.0 / math.log2(position + 1) for position in range(1, min(len(relevant), cutoff) + 1)
    )
    return gains / ideal


__all__ = ["MODES", "BenchmarkRunner"]
