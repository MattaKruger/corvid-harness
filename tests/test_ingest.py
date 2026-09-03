"""Tests for the ingestion pipeline: resumption, degradation, and event signals."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from corvid_harness.deps import make_deps
from corvid_harness.documents import ingest as ingest_module
from corvid_harness.documents.ingest import corpus_root, ingest, local_pdf_ids, rebuild_index
from corvid_harness.documents.manifest import CorpusManifest
from corvid_harness.documents.models import PaperMetadata
from corvid_harness.embeddings import FakeEmbedder
from corvid_harness.retrieval import RetrievalService
from corvid_harness.vespa.models import FeedReport

FIXTURE_PDF = Path(__file__).parent / "fixtures" / "sample_paper.pdf"

PAPERS = [
    PaperMetadata(
        paper_id="2301.01234",
        version=2,
        title="Retrieval Over Scientific Abstracts",
        authors=("Ada Lovelace",),
        categories=("cs.IR",),
        abstract="We compare lexical and dense ranking on a fixed corpus of abstracts.",
    )
]


class CollectingIndex:
    """Accepts every feed and remembers what it was given."""

    def __init__(self) -> None:
        self.fed: list = []
        self.searches: list = []

    async def feed_chunks(self, chunks) -> FeedReport:
        self.fed.extend(chunks)
        return FeedReport(fed=len(chunks))

    async def search(self, query, **kwargs):
        self.searches.append(query)
        return []

    async def document_count(self) -> int:
        return len(self.fed)


class RejectingIndex(CollectingIndex):
    async def feed_chunks(self, chunks) -> FeedReport:
        return FeedReport(fed=0, failed=len(chunks), errors=("rejected",))


def _deps(tmp_path: Path, index):
    """Swap the real embedder and Vespa client out of the composition root's result."""
    base = make_deps(tmp_path)
    retrieval = RetrievalService(FakeEmbedder(dimension=4), index)
    return dataclasses.replace(base, retrieval=retrieval)


def _stub_acquisition(monkeypatch, *, downloads: list[str] | None = None):
    async def fetch_metadata(query, *, limit, client=None):
        return PAPERS[:limit]

    async def download_pdf(paper, directory, *, client=None):
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{paper.versioned_id}.pdf"
        destination.write_bytes(FIXTURE_PDF.read_bytes())
        if downloads is not None:
            downloads.append(paper.versioned_id)
        return destination

    monkeypatch.setattr(ingest_module, "fetch_metadata", fetch_metadata)
    monkeypatch.setattr(ingest_module, "download_pdf", download_pdf)


def test_ingest_parser_accepts_the_rebuild_index_flag():
    args = ingest_module.parse_args(["--rebuild-index"])

    assert args.rebuild_index is True


def _event_types(deps) -> list[str]:
    return [type(envelope.event).__name__ for envelope in deps.bus.store._events]


async def test_ingest_runs_end_to_end_and_indexes_readable_chunks(tmp_path, monkeypatch):
    _stub_acquisition(monkeypatch)
    index = CollectingIndex()
    deps = _deps(tmp_path, index)

    manifest = await ingest(deps, query="cat:cs.IR", limit=1)

    entry = manifest.get("2301.01234v2")
    assert entry is not None
    assert entry.stage == "fed"
    assert entry.chunk_count == len(index.fed)
    assert index.fed, "nothing reached the index"
    # Every indexed chunk carries the paper's readable identity, not just its id.
    assert all(item.chunk.title == PAPERS[0].title for item in index.fed)
    assert all(item.authors == ("Ada Lovelace",) for item in index.fed)
    assert all(len(item.embedding) == 4 for item in index.fed)
    # Section-aware chunking survived the whole pipeline.
    assert {item.chunk.section_path for item in index.fed} == {
        "1 Introduction",
        "2 Method",
        "3 Results",
    }


async def test_ingest_publishes_status_signals_and_no_content(tmp_path, monkeypatch):
    """The log records how far the run got. Papers and vectors stay out of it."""
    _stub_acquisition(monkeypatch)
    deps = _deps(tmp_path, CollectingIndex())

    await ingest(deps, query="cat:cs.IR", limit=1)

    assert _event_types(deps) == [
        "CorpusSnapshotCreated",
        "DocumentsFetched",
        "DocumentsParsed",
        "ChunksEmbedded",
        "VespaFeedCompleted",
    ]
    events = {type(e.event).__name__: e.event for e in deps.bus.store._events}
    assert events["CorpusSnapshotCreated"].paper_count == 1
    assert events["DocumentsParsed"].degraded == 0
    assert events["ChunksEmbedded"].chunk_count > 0
    assert events["VespaFeedCompleted"].fed > 0
    # No event carries paper text or a vector — the log is a status channel.
    serialized = " ".join(e.event.model_dump_json() for e in deps.bus.store._events)
    assert "Dense retrieval has become" not in serialized


async def test_ingest_resumes_without_redownloading_or_reparsing(tmp_path, monkeypatch):
    downloads: list[str] = []
    _stub_acquisition(monkeypatch, downloads=downloads)
    index = CollectingIndex()
    deps = _deps(tmp_path, index)

    await ingest(deps, query="cat:cs.IR", limit=1)
    first_feed = len(index.fed)
    await ingest(deps, query="cat:cs.IR", limit=1)

    assert downloads == ["2301.01234v2"]  # the second run downloads nothing
    assert len(index.fed) == first_feed  # and feeds nothing

    # And says so. Counting corpus size instead of work done would have the resumed run
    # claim a download and a parse it never performed.
    events = [e.event for e in deps.bus.store._events]
    fetched = [e for e in events if type(e).__name__ == "DocumentsFetched"]
    parsed = [e for e in events if type(e).__name__ == "DocumentsParsed"]
    assert [e.downloaded for e in fetched] == [1, 0]
    assert [e.parsed for e in parsed] == [1, 0]


async def test_rebuild_index_refeeds_the_manifest_without_acquisition(tmp_path, monkeypatch):
    downloads: list[str] = []
    _stub_acquisition(monkeypatch, downloads=downloads)
    index = CollectingIndex()
    deps = _deps(tmp_path, index)

    await ingest(deps, query="cat:cs.IR", limit=1)
    original_chunks = len(index.fed)
    index.fed.clear()  # Represents a freshly reset Vespa projection.

    manifest = await rebuild_index(deps)

    entry = manifest.get("2301.01234v2")
    assert entry is not None and entry.stage == "fed"
    assert len(index.fed) == original_chunks
    assert downloads == ["2301.01234v2"]


async def test_rebuild_index_refuses_a_nonempty_projection(tmp_path, monkeypatch):
    _stub_acquisition(monkeypatch)
    index = CollectingIndex()
    deps = _deps(tmp_path, index)

    await ingest(deps, query="cat:cs.IR", limit=1)

    with pytest.raises(ValueError, match="must be empty"):
        await rebuild_index(deps)

    entry = CorpusManifest(corpus_root(tmp_path)).load().get("2301.01234v2")
    assert entry is not None and entry.stage == "fed"


async def test_a_rejected_feed_leaves_the_paper_retryable(tmp_path, monkeypatch):
    _stub_acquisition(monkeypatch)
    deps = _deps(tmp_path, RejectingIndex())

    manifest = await ingest(deps, query="cat:cs.IR", limit=1)

    entry = manifest.get("2301.01234v2")
    assert entry is not None
    assert entry.stage == "parsed"  # not advanced to fed
    assert "feed" in entry.error


async def test_metadata_only_skips_extraction_and_indexes_abstracts(tmp_path, monkeypatch):
    downloads: list[str] = []
    _stub_acquisition(monkeypatch, downloads=downloads)
    index = CollectingIndex()
    deps = _deps(tmp_path, index)

    await ingest(deps, query="cat:cs.IR", limit=1, metadata_only=True)

    assert downloads == []
    assert len(index.fed) == 1
    assert index.fed[0].chunk.section_path == "Abstract"
    assert "lexical and dense ranking" in index.fed[0].chunk.text
    assert "DocumentsParsed" not in _event_types(deps)


async def test_corpus_lives_under_the_workspace(tmp_path, monkeypatch):
    _stub_acquisition(monkeypatch)
    deps = _deps(tmp_path, CollectingIndex())

    await ingest(deps, query="cat:cs.IR", limit=1)

    root = corpus_root(tmp_path)
    assert root == tmp_path / "corvid-harness" / "corpus"
    assert (root / "manifest.jsonl").exists()
    assert (root / "pdf" / "2301.01234v2.pdf").exists()
    assert (root / "parsed" / "2301.01234v2.json").exists()
    # The manifest on disk is what a resumed run reads.
    assert CorpusManifest(root).load().get("2301.01234v2") is not None


# --- Local PDF corpus --------------------------------------------------------


def test_local_pdf_ids_recognises_the_shapes_a_hand_built_corpus_has(tmp_path: Path):
    for name in (
        "2605.18747.pdf",  # bare identifier
        "2508.08322v1.pdf",  # versioned
        "code_as_agent_harness__2605.19932.pdf",  # prefixed by a human
        "notes.pdf",  # no identifier at all
    ):
        (tmp_path / name).write_bytes(b"%PDF-1.4")

    found = local_pdf_ids(tmp_path)

    assert set(found) == {"2605.18747", "2508.08322", "2605.19932"}
    assert found["2605.19932"].name == "code_as_agent_harness__2605.19932.pdf"


async def test_pdf_dir_ingest_resolves_titles_and_copies_into_the_corpus(tmp_path, monkeypatch):
    """Files are named by identifier; the title has to come from arXiv or nothing does."""
    source = tmp_path / "papers"
    source.mkdir()
    (source / "2301.01234.pdf").write_bytes(FIXTURE_PDF.read_bytes())

    async def fetch_by_ids(ids, *, client=None):
        assert list(ids) == ["2301.01234"]
        return PAPERS

    monkeypatch.setattr(ingest_module, "fetch_by_ids", fetch_by_ids)
    index = CollectingIndex()
    deps = _deps(tmp_path / "workspace", index)

    manifest = await ingest(deps, pdf_dir=source)

    entry = manifest.get("2301.01234v2")
    assert entry is not None
    assert entry.stage == "fed"
    assert entry.paper.title == PAPERS[0].title
    # Copied, not moved: the source directory belongs to the user.
    assert (source / "2301.01234.pdf").exists()
    assert (manifest.pdf_dir / "2301.01234v2.pdf").exists()
    assert all(item.chunk.title == PAPERS[0].title for item in index.fed)


async def test_pdf_dir_ingest_reports_files_arxiv_cannot_resolve(tmp_path, monkeypatch):
    source = tmp_path / "papers"
    source.mkdir()
    (source / "2301.01234.pdf").write_bytes(FIXTURE_PDF.read_bytes())
    (source / "9999.99999.pdf").write_bytes(FIXTURE_PDF.read_bytes())

    async def fetch_by_ids(ids, *, client=None):
        return PAPERS  # arXiv knows nothing about 9999.99999

    monkeypatch.setattr(ingest_module, "fetch_by_ids", fetch_by_ids)
    deps = _deps(tmp_path / "workspace", CollectingIndex())

    manifest = await ingest(deps, pdf_dir=source)

    assert [e.key for e in manifest.entries()] == ["2301.01234v2"]
    fetched = next(
        e.event for e in deps.bus.store._events if type(e.event).__name__ == "DocumentsFetched"
    )
    assert fetched.downloaded == 1
    assert fetched.failed == 1  # the unresolvable file is counted, not silently dropped


async def test_pdf_dir_ingest_is_resumable(tmp_path, monkeypatch):
    source = tmp_path / "papers"
    source.mkdir()
    (source / "2301.01234.pdf").write_bytes(FIXTURE_PDF.read_bytes())

    async def fetch_by_ids(ids, *, client=None):
        return PAPERS

    monkeypatch.setattr(ingest_module, "fetch_by_ids", fetch_by_ids)
    index = CollectingIndex()
    deps = _deps(tmp_path / "workspace", index)

    await ingest(deps, pdf_dir=source)
    first = len(index.fed)
    await ingest(deps, pdf_dir=source)

    assert len(index.fed) == first
    parsed = [
        e.event.parsed
        for e in deps.bus.store._events
        if type(e.event).__name__ == "DocumentsParsed"
    ]
    assert parsed == [1, 0]  # the second run re-parses nothing
