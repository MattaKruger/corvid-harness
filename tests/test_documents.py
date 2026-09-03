"""Tests for the arXiv corpus: acquisition, extraction, chunking, manifest."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from corvid_harness.documents.arxiv import download_pdf, fetch_metadata, parse_feed
from corvid_harness.documents.chunking import (
    MAX_CHUNK_CHARS,
    chunk_document,
    embedding_input,
    split_text,
)
from corvid_harness.documents.manifest import CorpusManifest
from corvid_harness.documents.models import PaperMetadata, ParsedDocument, Section
from corvid_harness.documents.parsing import (
    PARSER_VERSION,
    drop_shared_root,
    parse_pdf,
    split_sections,
)

FIXTURE_PDF = Path(__file__).parent / "fixtures" / "sample_paper.pdf"

# One entry, trimmed to the elements the parser reads. The title is deliberately wrapped
# across lines — that is how arXiv actually serves it, and it is the shape that produces
# ragged titles if the parser forgets to normalize.
ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2301.01234v2</id>
    <published>2023-01-03T18:00:00Z</published>
    <title>Retrieval Over
      Scientific Abstracts</title>
    <summary>We compare lexical and dense ranking on a fixed corpus.</summary>
    <author><name>Ada Lovelace</name></author>
    <author><name>Alan Turing</name></author>
    <category term="cs.IR"/>
    <category term="cs.CL"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/not-an-arxiv-identifier</id>
    <title>Malformed</title>
  </entry>
</feed>
"""


def _paper(published: datetime | None = None) -> PaperMetadata:
    return PaperMetadata(
        paper_id="2301.01234",
        version=2,
        title="Retrieval Over Scientific Abstracts",
        abstract="We compare lexical and dense ranking.",
        published=published,
    )


# --- Atom parsing ------------------------------------------------------------


def test_parse_feed_extracts_readable_identity():
    papers = parse_feed(ATOM_FEED)

    assert len(papers) == 1  # the unidentifiable entry is dropped, not guessed at
    paper = papers[0]
    assert paper.paper_id == "2301.01234"
    assert paper.version == 2
    assert paper.versioned_id == "2301.01234v2"
    # The line-wrapped title must arrive as one clean line: this is the field a reader
    # sees instead of the arXiv id.
    assert paper.title == "Retrieval Over Scientific Abstracts"
    assert paper.authors == ("Ada Lovelace", "Alan Turing")
    assert paper.categories == ("cs.IR", "cs.CL")
    assert paper.pdf_url == "https://arxiv.org/pdf/2301.01234v2"


async def test_fetch_metadata_queries_arxiv_over_https_and_respects_the_limit():
    """The ``http://`` address arXiv's docs print 301s, and httpx does not follow that."""
    calls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        return httpx.Response(200, text=ATOM_FEED)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        papers = await fetch_metadata("cat:cs.IR", limit=1, client=client)

    assert len(papers) == 1
    assert calls[0].scheme == "https"
    assert calls[0].params["search_query"] == "cat:cs.IR"
    assert calls[0].params["max_results"] == "1"


# --- PDF download ------------------------------------------------------------


async def test_download_pdf_caches_and_does_not_refetch(tmp_path: Path):
    requests = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, content=b"%PDF-1.4 fake")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        first = await download_pdf(_paper(), tmp_path, client=client)
        second = await download_pdf(_paper(), tmp_path, client=client)

    assert first == second == tmp_path / "2301.01234v2.pdf"
    assert requests == 1  # a re-run must not hit arXiv again
    assert not list(tmp_path.glob("*.part"))


# --- Extraction --------------------------------------------------------------


def test_parse_pdf_recovers_sections_from_a_real_pdf():
    parsed = parse_pdf(FIXTURE_PDF, _paper())

    assert not parsed.degraded
    assert parsed.parser == "pymupdf4llm"
    paths = [section.path for section in parsed.sections]
    # Real headings, not one flat blob — this is what makes section-aware chunking work.
    assert paths == ["1 Introduction", "2 Method", "3 Results"]
    assert "References" not in " ".join(paths)


def test_parse_pdf_degrades_to_the_abstract_when_extraction_fails(tmp_path: Path):
    """A paper that cannot be parsed stays in the corpus with a diagnostic."""
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf at all")

    parsed = parse_pdf(broken, _paper())

    assert parsed.degraded
    assert parsed.diagnostic
    assert parsed.parser == "metadata-only"
    assert parsed.sections[0].text == "We compare lexical and dense ranking."


def test_split_sections_tracks_heading_nesting():
    markdown = (
        "# Paper\n\nignored short intro\n\n"
        "## Method\n\n" + "m" * 200 + "\n\n"
        "### Training\n\n" + "t" * 200 + "\n\n"
        "## Results\n\n" + "r" * 200 + "\n"
    )

    paths = [section.path for section in split_sections(markdown)]

    assert paths == [
        "Paper > Method",
        "Paper > Method > Training",
        "Paper > Results",
    ]


def test_drop_shared_root_removes_the_paper_title_prefix():
    sections = [
        Section(path="Paper > Method", text="x"),
        Section(path="Paper > Results", text="y"),
    ]

    assert [s.path for s in drop_shared_root(sections)] == ["Method", "Results"]


def test_drop_shared_root_keeps_paths_with_nothing_left_to_strip():
    sections = [Section(path="Method", text="x"), Section(path="Results", text="y")]

    assert drop_shared_root(sections) == sections


# --- Chunking ----------------------------------------------------------------


def test_chunk_document_carries_title_and_provenance():
    paper = _paper()
    parsed = ParsedDocument(
        paper_id=paper.paper_id,
        version=paper.version,
        sections=(Section(path="Method", text="a" * 300),),
        parser="pymupdf4llm",
        parser_version=PARSER_VERSION,
    )

    chunks = chunk_document(parsed, paper)

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "2301.01234v2#0"
    assert chunks[0].title == paper.title
    assert chunks[0].section_path == "Method"
    assert chunks[0].parser_version == PARSER_VERSION
    # Title and section ride into the embedding: a bare paragraph is ambiguous.
    text = embedding_input(chunks[0])
    assert text.startswith(f"Title: {paper.title}\nSection: Method\nContent: ")

    assert chunks[0].chunking_version == "2"


def test_chunk_document_replaces_vespa_incompatible_noncharacters():
    paper = _paper()
    parsed = ParsedDocument(
        paper_id=paper.paper_id,
        version=paper.version,
        sections=(Section(path="Method", text="before\uffffafter\ufffebeyond"),),
        parser="pymupdf4llm",
        parser_version=PARSER_VERSION,
    )

    chunk = chunk_document(parsed, paper)[0]

    assert chunk.text == "before\ufffdafter\ufffdbeyond"


def test_chunk_document_splits_an_oversized_section_and_keeps_its_path():
    paper = _paper()
    paragraph = "word " * 200  # ~1000 chars
    parsed = ParsedDocument(
        paper_id=paper.paper_id,
        version=paper.version,
        sections=(Section(path="Method", text="\n\n".join([paragraph] * 6)),),
        parser="pymupdf4llm",
        parser_version=PARSER_VERSION,
    )

    chunks = chunk_document(parsed, paper)

    assert len(chunks) > 1
    assert all(chunk.section_path == "Method" for chunk in chunks)
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    # Ordinals are document-wide and stable, which is what makes the feed idempotent.
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    # The ceiling is a calibration point, but it must actually bound the output.
    assert max(len(chunk.text) for chunk in chunks) <= MAX_CHUNK_CHARS * 1.5


# --- Manifest ----------------------------------------------------------------


def test_manifest_round_trips_and_resumes(tmp_path: Path):
    manifest = CorpusManifest(tmp_path).load()
    paper = _paper(datetime(2023, 1, 3, tzinfo=UTC))
    manifest.add(paper)
    manifest.advance(paper.versioned_id, "downloaded")
    manifest.save()

    reloaded = CorpusManifest(tmp_path).load()
    entry = reloaded.get(paper.versioned_id)

    assert entry is not None
    assert entry.paper.title == paper.title  # metadata survives, so no refetch is needed
    assert entry.reached("fetched")
    assert entry.reached("downloaded")
    assert not entry.reached("parsed")
    assert [e.key for e in reloaded.pending("parsed")] == [paper.versioned_id]


def test_manifest_add_does_not_reset_existing_progress(tmp_path: Path):
    manifest = CorpusManifest(tmp_path).load()
    paper = _paper()
    manifest.add(paper)
    manifest.advance(paper.versioned_id, "fed", chunk_count=7)

    manifest.add(paper)  # the same query returns it again on the next run

    entry = manifest.get(paper.versioned_id)
    assert entry is not None
    assert entry.stage == "fed"
    assert entry.chunk_count == 7


def test_manifest_fail_records_without_advancing(tmp_path: Path):
    manifest = CorpusManifest(tmp_path).load()
    paper = _paper()
    manifest.add(paper)

    manifest.fail(paper.versioned_id, "download: timeout")

    entry = manifest.get(paper.versioned_id)
    assert entry is not None
    assert entry.stage == "fetched"  # stays put, so a resumed run retries it
    assert entry.error == "download: timeout"


def test_manifest_load_of_a_missing_file_is_an_empty_corpus(tmp_path: Path):
    assert CorpusManifest(tmp_path / "nothing").load().entries() == []


@pytest.mark.parametrize("stage", ["fetched", "downloaded", "parsed", "fed"])
def test_manifest_reached_is_ordered(tmp_path: Path, stage):
    manifest = CorpusManifest(tmp_path).load()
    paper = _paper()
    manifest.add(paper)
    entry = manifest.advance(paper.versioned_id, stage)

    assert entry.reached("fetched")
    assert entry.reached(stage)


# --- Fence-aware splitting ---------------------------------------------------


def test_split_text_defaults_leave_paper_behaviour_unchanged():
    text = "\n\n".join(["para " * 200] * 5)

    assert split_text(text) == split_text(text, fences=False)
    assert len(split_text(text)) > 1


def test_fence_aware_splitting_never_breaks_a_code_block():
    prose = "word " * 400
    block = "```python\n" + "x = 1\n" * 300 + "```"
    text = f"{prose}\n\n{block}\n\n{prose}"

    for piece in split_text(text, fences=True):
        assert piece.count("```") % 2 == 0, piece[:200]


def test_fence_aware_splitting_keeps_an_oversized_block_whole():
    """A fenced block longer than the ceiling is emitted intact rather than cut."""
    block = "```\n" + "y = 2\n" * 900 + "```"

    pieces = split_text(block, fences=True)

    assert len(pieces) == 1
    assert len(pieces[0]) > MAX_CHUNK_CHARS


# --- Section splitting for a second corpus -----------------------------------


def test_split_sections_defaults_still_drop_short_and_excluded_sections():
    markdown = "# T\n\n## Decision\n\nShort.\n\n## References\n\n" + "x " * 200

    paths = [section.path for section in split_sections(markdown)]

    assert "T > Decision" not in paths
    assert "T > References" not in paths


def test_a_short_decision_section_survives_for_design_documents():
    """Dropping the decision from a decision record is the worst failure available."""
    markdown = "# Tool-failure Semantics\n\n## Decision\n\nDefer implementation.\n"

    sections = split_sections(markdown, min_chars=1, exclude=None)

    assert any(
        section.path.endswith("Decision") and "Defer implementation." in section.text
        for section in sections
    )


def test_design_documents_keep_their_references_sections():
    markdown = "# D\n\n## References\n\nSee arXiv:2501.01880.\n"

    paths = [section.path for section in split_sections(markdown, min_chars=1, exclude=None)]

    assert "D > References" in paths
