"""Tests for the design-doc corpus: identity, lineage, and chunking."""

from __future__ import annotations

from pathlib import Path

from deverino_v2.documents.design_docs import (
    DOC_CHUNKING_VERSION,
    DesignDocMetadata,
    chunk_design_doc,
    declares_superseded,
    doc_date,
    doc_embedding_input,
    read_design_docs,
    topic_slug,
)

# --- Identity derived from the filename --------------------------------------


def test_topic_slug_is_the_first_two_tokens_after_the_date():
    assert topic_slug("20260820-context-map-cartographer-design") == "context-map"
    assert topic_slug("20261010-context-map-evictor-design") == "context-map"
    assert topic_slug("2026-08-20-context-map-eval-dataset") == "context-map"
    assert topic_slug("20260816-ttt-embed-design") == "ttt-embed"
    assert topic_slug("20250110-ttt-embed-design-exploration") == "ttt-embed"


def test_a_document_with_no_date_prefix_clusters_on_its_own_name():
    assert topic_slug("diagrams") == "diagrams"
    assert topic_slug("test-infra-reorg") == "test-infra"


def test_doc_date_reads_both_filename_conventions():
    assert doc_date("20260820-context-map-cartographer-design") == 1787184000
    assert doc_date("2026-08-20-context-map-cartographer-implementation") == 1787184000
    assert doc_date("diagrams") == 0


# --- Lineage from a declaration, never an inference --------------------------


def test_a_superseded_by_header_marks_the_document():
    text = (
        "# Context-map FIFO evidence-cap bounded refresh\n\n"
        "**Status:** Superseded 2026-08-21\n"
        "**Superseded by:** `docs/superpowers/plans/2026-08-20-cartographer.md`\n"
    )

    assert declares_superseded(text) is True


def test_the_word_supersede_inside_a_code_sample_does_not_count():
    """`20260815-mindmemos-memory-layer-spec.md` discusses a supersede() API at length."""
    text = (
        "# MindMemOS\n\n```python\nasync def supersede(self, memory_id, *, "
        "superseded_by=None, status='superseded'): ...\n```\n"
        "A later write with the same key supersedes this one.\n"
    )

    assert declares_superseded(text) is False


def test_the_convention_quoted_in_a_code_fence_does_not_count():
    """The spec for this feature shows the header lines as an example; it is not superseded."""
    text = (
        "# Design-Doc Retrieval\n\nThese documents already carry a convention:\n\n"
        "```\n**Status:** Superseded 2026-08-21\n"
        "**Superseded by:** `docs/plans/cartographer.md`\n```\n\nA document is superseded"
        " when it carries that line.\n"
    )

    assert declares_superseded(text) is False


def test_a_supersedes_header_does_not_mark_the_document_it_names():
    """"Supersedes" is frequently partial, so only a document's own claim is trusted."""
    text = "# Tool-failure Semantics\n\n**Supersedes:** parts of `docs/control-plane.md`\n"

    assert declares_superseded(text) is False


# --- Reading the real corpus ------------------------------------------------


def test_read_design_docs_covers_the_repository_corpus():
    docs = read_design_docs(Path("docs"))

    assert len(docs) > 50
    by_id = {metadata.doc_id: metadata for metadata, _ in docs}
    # Nested directories are included, not just the top level.
    assert any(m.rel_path.startswith("docs/superpowers/plans/") for m in by_id.values())
    # Title comes from the H1, not the filename.
    cartographer = by_id["20260820-context-map-cartographer-design"]
    assert cartographer.title == "Context-map Cartographer"
    assert cartographer.topic_slug == "context-map"
    assert cartographer.superseded is False
    # Exactly one document in the corpus declares itself superseded today.
    superseded = sorted(m.doc_id for m in by_id.values() if m.superseded)
    assert superseded == ["20260820-context-map-fifo-evidence-cap-followup"]


# --- Chunking ---------------------------------------------------------------


def _metadata() -> DesignDocMetadata:
    return DesignDocMetadata(
        doc_id="20260820-context-map-cartographer-design",
        rel_path="docs/20260820-context-map-cartographer-design.md",
        title="Context-map Cartographer",
        topic_slug="context-map",
        doc_date=1787184000,
        superseded=False,
    )


def test_chunks_carry_identity_lineage_and_provenance():
    body = "# Context-map Cartographer\n\n## Decision\n\nRun the distiller on a window.\n"

    chunks = chunk_design_doc(_metadata(), body)

    assert chunks
    first = chunks[0]
    assert first.doc_id == "20260820-context-map-cartographer-design"
    assert first.chunk_id == "20260820-context-map-cartographer-design#0"
    assert first.ordinal == 0
    assert first.title == "Context-map Cartographer"
    assert first.topic_slug == "context-map"
    assert first.doc_date == 1787184000
    assert first.superseded is False
    assert first.chunking_version == DOC_CHUNKING_VERSION
    assert "Decision" in " ".join(chunk.section_path for chunk in chunks)


def test_ordinals_are_document_wide_so_refeeding_is_idempotent():
    body = "# T\n\n## A\n\nalpha\n\n## B\n\nbeta\n\n## C\n\ngamma\n"

    chunks = chunk_design_doc(_metadata(), body)

    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))


def test_a_short_decision_section_is_not_dropped():
    body = "# T\n\n## Decision\n\nDefer.\n"

    texts = [chunk.text for chunk in chunk_design_doc(_metadata(), body)]

    assert any("Defer." in text for text in texts)


def test_code_fences_survive_chunking_intact():
    body = "# T\n\n## Impl\n\n" + "prose " * 400 + "\n\n```python\n" + "x = 1\n" * 300 + "```\n"

    for chunk in chunk_design_doc(_metadata(), body):
        assert chunk.text.count("```") % 2 == 0


def test_embedding_input_carries_title_and_section():
    chunk = chunk_design_doc(_metadata(), "# T\n\n## Decision\n\nDefer.\n")[0]

    rendered = doc_embedding_input(chunk)

    assert rendered.startswith("Title: Context-map Cartographer")
    assert "Section: " in rendered
    assert "Content: " in rendered
