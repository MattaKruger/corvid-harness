"""Tests for the retrieval service: mode selection and what reaches the index."""

from __future__ import annotations

from collections.abc import Sequence

from corvid_harness.embeddings import FakeEmbedder
from corvid_harness.retrieval import RetrievalService
from corvid_harness.vespa.models import PaperResult, QueryFilters, RankProfile


class RecordingIndex:
    """A fake :class:`VespaIndex` that records how it was queried."""

    def __init__(self, papers: list[PaperResult] | None = None) -> None:
        self.papers = papers or []
        self.calls: list[dict] = []

    async def feed_chunks(self, chunks):
        raise AssertionError("retrieval must not feed")

    async def document_count(self) -> int:
        return len(self.papers)

    async def search(
        self,
        query: str,
        *,
        embedding: Sequence[float] | None = None,
        rank_profile: RankProfile = "hybrid",
        filters: QueryFilters | None = None,
        top_k: int = 20,
    ) -> list[PaperResult]:
        self.calls.append(
            {
                "query": query,
                "embedding": None if embedding is None else list(embedding),
                "rank_profile": rank_profile,
                "filters": filters,
                "top_k": top_k,
            }
        )
        return self.papers


def _service(
    papers: list[PaperResult] | None = None,
) -> tuple[RetrievalService, RecordingIndex]:
    index = RecordingIndex(papers)
    return RetrievalService(FakeEmbedder(dimension=4), index), index


async def test_bm25_mode_does_not_embed_the_query():
    service, index = _service()

    await service.search("dense retrieval", mode="bm25")

    assert index.calls[0]["rank_profile"] == "bm25"
    assert index.calls[0]["embedding"] is None


async def test_vector_modes_embed_the_query():
    for mode in ("dense", "hybrid"):
        service, index = _service()

        await service.search("dense retrieval", mode=mode)

        assert index.calls[0]["rank_profile"] == mode
        assert len(index.calls[0]["embedding"]) == 4


async def test_filters_and_top_k_reach_the_index():
    service, index = _service()
    filters = QueryFilters(categories=("cs.IR",))

    await service.search("x", mode="bm25", filters=filters, top_k=3)

    assert index.calls[0]["filters"] == filters
    assert index.calls[0]["top_k"] == 3


async def test_the_index_ranking_is_returned_untouched():
    """``top_k`` is the grouping clause's ``max()``; re-slicing here would hide a bug."""
    papers = [
        PaperResult(paper_id=f"2301.0000{n}", version=1, title=f"P{n}", relevance=1.0 - n / 10)
        for n in range(3)
    ]
    service, _ = _service(papers)

    assert await service.search("x", mode="bm25", top_k=2) == papers


async def test_service_reports_the_embedding_model():
    service, _ = _service()

    assert service.model_name == "fake"
