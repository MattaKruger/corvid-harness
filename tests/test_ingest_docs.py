"""Tests for design-doc ingestion: what reaches the index and what reaches the log."""

from __future__ import annotations

from pathlib import Path

import pytest

from corvid_harness.deps import make_deps
from corvid_harness.documents.ingest_docs import ingest_docs
from corvid_harness.embeddings import FakeEmbedder
from corvid_harness.retrieval import RetrievalService
from corvid_harness.vespa.models import FeedReport


class RecordingIndex:
    """A fake index that records everything fed to it."""

    def __init__(self) -> None:
        self.fed: list = []

    async def feed_chunks(self, chunks) -> FeedReport:
        self.fed.extend(chunks)
        return FeedReport(fed=len(chunks), failed=0)

    async def document_count(self) -> int:
        return len(self.fed)

    async def search(self, query, **kwargs):
        raise AssertionError("ingest must not search")


def _corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "nested").mkdir(parents=True)
    (root / "20260820-context-map-design.md").write_text(
        "# Context-map Cartographer\n\n## Decision\n\nRun on a bounded window.\n",
        encoding="utf-8",
    )
    (root / "nested" / "20260101-old-thing.md").write_text(
        "# Old Thing\n\n**Status:** Superseded 2026-08-21\n\n## Body\n\nreplaced\n",
        encoding="utf-8",
    )
    return root


def _deps_with(tmp_path: Path, index) -> object:
    deps = make_deps(tmp_path)
    # ``Deps`` is a frozen slotted dataclass; replacing one injected collaborator is exactly
    # what that seam exists for.
    object.__setattr__(deps, "doc_retrieval", RetrievalService(FakeEmbedder(dimension=4), index))
    return deps


async def test_ingest_feeds_every_document_and_reports_the_chunk_count(tmp_path: Path):
    index = RecordingIndex()
    deps = _deps_with(tmp_path, index)

    fed = await ingest_docs(deps, docs_root=_corpus(tmp_path))

    assert fed == len(index.fed) > 0
    doc_ids = {document.chunk.doc_id for document in index.fed}
    assert doc_ids == {"20260820-context-map-design", "nested--20260101-old-thing"}


async def test_a_superseded_declaration_reaches_the_fed_fields(tmp_path: Path):
    index = RecordingIndex()
    deps = _deps_with(tmp_path, index)

    await ingest_docs(deps, docs_root=_corpus(tmp_path))

    by_doc = {d.chunk.doc_id: d.to_fields() for d in index.fed}
    assert by_doc["nested--20260101-old-thing"]["superseded"] is True
    assert by_doc["20260820-context-map-design"]["superseded"] is False


async def test_refeeding_produces_the_same_document_ids(tmp_path: Path):
    """Derived ids make the feed idempotent rather than accumulating duplicates."""
    root = _corpus(tmp_path)
    first, second = RecordingIndex(), RecordingIndex()

    await ingest_docs(_deps_with(tmp_path, first), docs_root=root)
    await ingest_docs(_deps_with(tmp_path, second), docs_root=root)

    assert [d.document_id for d in first.fed] == [d.document_id for d in second.fed]


async def test_ingest_publishes_the_document_corpus_event_sequence(tmp_path: Path):
    index = RecordingIndex()
    deps = _deps_with(tmp_path, index)

    await ingest_docs(deps, docs_root=_corpus(tmp_path))

    published = [envelope.event for envelope in await deps.bus.store.read()]
    types = [event.type for event in published]
    assert types == ["documents_parsed", "chunks_embedded", "vespa_feed_completed"]
    # The discriminator is what makes these distinguishable from a paper ingest.
    assert all(event.corpus == "design_docs" for event in published)
    # No fetch step, so no documents_fetched, and no snapshot.
    assert "documents_fetched" not in types
    assert "corpus_snapshot_created" not in types


async def test_an_empty_tree_publishes_zero_counts_rather_than_failing(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    index = RecordingIndex()
    deps = _deps_with(tmp_path, index)

    fed = await ingest_docs(deps, docs_root=empty)

    assert fed == 0
    assert index.fed == []
    types = [envelope.event.type for envelope in await deps.bus.store.read()]
    assert types == ["documents_parsed", "chunks_embedded", "vespa_feed_completed"]


async def test_a_feed_failure_is_published_before_it_raises(tmp_path: Path):
    class ExplodingIndex(RecordingIndex):
        async def feed_chunks(self, chunks) -> FeedReport:
            raise RuntimeError("vespa unreachable")

    deps = _deps_with(tmp_path, ExplodingIndex())

    with pytest.raises(RuntimeError, match="vespa unreachable"):
        await ingest_docs(deps, docs_root=_corpus(tmp_path))

    events = [envelope.event for envelope in await deps.bus.store.read()]
    assert events[-1].type == "vespa_feed_failed"
    assert events[-1].corpus == "design_docs"
    assert "vespa unreachable" in events[-1].error
