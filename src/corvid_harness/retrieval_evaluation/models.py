"""Validated artifacts for the offline Vespa retrieval benchmark."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class BenchmarkQuery(BaseModel):
    """One fixed research question in the benchmark suite."""

    model_config = ConfigDict(frozen=True)

    query_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class Judgement(BaseModel):
    """One human binary relevance judgement for a snapshot-bound candidate."""

    model_config = ConfigDict(frozen=True)

    snapshot_id: str = Field(min_length=1)
    query_id: str = Field(min_length=1)
    versioned_id: str = Field(min_length=1)
    relevance: Literal[0, 1]


class CorpusSnapshot(BaseModel):
    """The corpus and retrieval inputs against which labels remain valid."""

    model_config = ConfigDict(frozen=True)

    schema_version: Literal[1] = 1
    snapshot_id: str = Field(min_length=16, max_length=16)
    manifest_sha256: str = Field(min_length=64, max_length=64)
    queries_sha256: str = Field(min_length=64, max_length=64)
    vespa_schema_sha256: str = Field(min_length=64, max_length=64)
    paper_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    vespa_document_count: int = Field(ge=0)
    parser_version: str = Field(min_length=1)
    chunking_version: str = Field(min_length=1)
    embedding_input_template_version: str = Field(min_length=1)
    embedding_model: str = Field(min_length=1)
    embedding_dimension: int = Field(gt=0)


class PooledPassage(BaseModel):
    """A retrieved passage shown to the human labeler."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    section_path: str
    text: str
    relevance: float


class RankedPaper(BaseModel):
    """One paper in a rank-profile run for one query."""

    model_config = ConfigDict(frozen=True)

    versioned_id: str = Field(min_length=1)
    title: str
    authors: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    relevance: float
    passages: tuple[PooledPassage, ...] = ()


class ModeRun(BaseModel):
    """The ordered papers returned by one rank profile for one query."""

    model_config = ConfigDict(frozen=True)

    query_id: str = Field(min_length=1)
    mode: Literal["bm25", "dense", "hybrid"]
    results: tuple[RankedPaper, ...]


class PooledCandidate(RankedPaper):
    """A paper candidate pooled from one or more rank profiles."""

    query_id: str = Field(min_length=1)
    modes: tuple[Literal["bm25", "dense", "hybrid"], ...]


class BenchmarkPool(BaseModel):
    """The snapshot-bound candidates and source runs sent for labelling."""

    model_config = ConfigDict(frozen=True)

    snapshot: CorpusSnapshot
    queries: tuple[BenchmarkQuery, ...]
    candidates: tuple[PooledCandidate, ...]
    runs: tuple[ModeRun, ...]


class AcceptedBenchmark(BaseModel):
    """A complete human-labelled benchmark ready for scoring."""

    model_config = ConfigDict(frozen=True)

    snapshot: CorpusSnapshot
    queries: tuple[BenchmarkQuery, ...]
    labels: tuple[Judgement, ...]


class MetricScores(BaseModel):
    """Mean binary relevance metrics for one rank profile."""

    model_config = ConfigDict(frozen=True)

    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_1: float
    ndcg_at_5: float
    ndcg_at_10: float


class BenchmarkReport(BaseModel):
    """Fresh profile runs and their measurements for one accepted snapshot."""

    model_config = ConfigDict(frozen=True)

    snapshot: CorpusSnapshot
    runs: tuple[ModeRun, ...]
    metrics: dict[Literal["bm25", "dense", "hybrid"], MetricScores]


__all__ = ["BenchmarkQuery", "CorpusSnapshot", "Judgement"]
