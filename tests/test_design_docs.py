"""Tests for the design-doc corpus: identity, lineage, and chunking."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from corvid_harness.documents.design_docs import (
    DOC_CHUNKING_VERSION,
    DesignDocMetadata,
    chunk_design_doc,
    declares_superseded,
    doc_date,
    doc_embedding_input,
    read_design_docs,
    topic_slug,
)
from corvid_harness.skills.system_skills.search_docs.skill import execute
from corvid_harness.vespa.models import DocHit, DocResult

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
    # The documents in the corpus that declare themselves superseded today.
    superseded = sorted(m.doc_id for m in by_id.values() if m.superseded)
    assert superseded == [
        "20260820-context-map-fifo-evidence-cap-followup",
        "main--20260815-dreaming-consolidation-spec-01-dataclasses",
        "main--20260815-dreaming-consolidation-spec-02-entity-extraction",
    ]
    # Every document is present: a stem-keyed id silently dropped one of the two
    # 2026-08-20-context-map-eval-dataset documents.
    assert len(by_id) == len(docs)


def test_colliding_stems_get_distinct_ids_so_neither_is_overwritten():
    """`superpowers/plans/` and `superpowers/specs/` hold a document of the same name, and a
    stem-keyed id made one silently overwrite the other: 1220 chunks fed, 1207 stored."""
    docs = read_design_docs(Path("docs"))

    ids = [m.doc_id for m, _ in docs]
    assert len(ids) == len(set(ids))
    assert "superpowers--plans--2026-08-20-context-map-eval-dataset" in ids
    assert "superpowers--specs--2026-08-20-context-map-eval-dataset" in ids
    # A document directly under the root keeps its bare stem.
    assert "20260820-context-map-cartographer-design" in ids


def test_rel_path_is_relative_whether_the_root_is_absolute_or_not(tmp_path: Path):
    """An absolute root wrote the ingesting machine's home directory into the index."""
    root = tmp_path / "docs" / "nested"
    root.mkdir(parents=True)
    (root / "20260820-a-thing.md").write_text("# A Thing\n\nbody\n", encoding="utf-8")

    absolute = read_design_docs((tmp_path / "docs").resolve())

    assert [m.rel_path for m, _ in absolute] == ["docs/nested/20260820-a-thing.md"]
    assert [m.doc_id for m, _ in absolute] == ["nested--20260820-a-thing"]
    assert not any(m.rel_path.startswith("/") for m, _ in absolute)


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


def test_control_characters_are_stripped_so_vespa_accepts_the_chunk():
    """A doc that pasted terminal output carries ANSI escapes; Vespa rejects code point 0x1B
    with a message naming neither the document nor the character."""
    body = "# T\n\n## Log\n\nrun \x1b[32mok\x1b[0m done\x00here\n"

    texts = [chunk.text for chunk in chunk_design_doc(_metadata(), body)]

    assert any("run [32mok[0m donehere" in text for text in texts)
    for text in texts:
        assert not any(ord(ch) < 0x20 and ch not in "\t\n\r" for ch in text)


def test_tabs_and_newlines_survive_because_vespa_accepts_them():
    body = "# T\n\n## Code\n\nline one\n\tindented\nline two\n"

    texts = [chunk.text for chunk in chunk_design_doc(_metadata(), body)]

    assert any("\tindented" in text for text in texts)


def test_embedding_input_carries_title_and_section():
    chunk = chunk_design_doc(_metadata(), "# T\n\n## Decision\n\nDefer.\n")[0]

    rendered = doc_embedding_input(chunk)

    assert rendered.startswith("Title: Context-map Cartographer")
    assert "Section: " in rendered
    assert "Content: " in rendered


# --- The search_docs skill --------------------------------------------------


class _Retrieval:
    """Stands in for the design-doc RetrievalService; records the call."""

    def __init__(self, results=None, error: Exception | None = None):
        self.results = list(results or ())
        self.error = error
        self.calls: list[dict] = []

    async def search(self, query, *, mode="hybrid", filters=None, top_k=10):
        self.calls.append({"query": query, "mode": mode, "filters": filters, "top_k": top_k})
        if self.error is not None:
            raise self.error
        return self.results


def _ctx(retrieval) -> SimpleNamespace:
    return SimpleNamespace(doc_retrieval=retrieval)


def _result(doc_id: str, *, superseded: bool = False) -> DocResult:
    return DocResult(
        doc_id=doc_id,
        title="Context-map Cartographer",
        rel_path=f"docs/{doc_id}.md",
        topic_slug="context-map",
        doc_date=1787184000,
        superseded=superseded,
        relevance=0.71,
        hits=(
            DocHit(
                chunk_id=f"{doc_id}#0",
                doc_id=doc_id,
                title="Context-map Cartographer",
                rel_path=f"docs/{doc_id}.md",
                section_path="Design > Refresh",
                text="The distiller runs on a bounded evidence window.",
                relevance=0.71,
            ),
        ),
    )


async def test_search_docs_renders_path_date_and_passages():
    retrieval = _Retrieval([_result("20260820-context-map-cartographer-design")])

    out = await execute(_ctx(retrieval), {"query": "how is the context map bounded"})

    assert "Context-map Cartographer" in out
    # The path is the read instruction: there is no read_doc tool.
    assert "docs/20260820-context-map-cartographer-design.md" in out
    assert "filesystem tools" in out
    assert "2026-08-20" in out
    assert "Design > Refresh" in out
    assert "bounded evidence window" in out


async def test_a_superseded_document_is_marked_in_the_render():
    retrieval = _Retrieval([_result("20260820-old", superseded=True)])

    out = await execute(_ctx(retrieval), {"query": "x"})

    assert "SUPERSEDED" in out


async def test_topic_and_supersession_arguments_become_filters():
    retrieval = _Retrieval([_result("d")])

    await execute(
        _ctx(retrieval), {"query": "x", "topic": "context-map", "include_superseded": False}
    )

    filters = retrieval.calls[0]["filters"]
    assert filters.topic_slug == "context-map"
    assert filters.include_superseded is False


async def test_an_unrestricted_search_sends_no_filter_object():
    retrieval = _Retrieval([_result("d")])

    await execute(_ctx(retrieval), {"query": "x"})

    assert retrieval.calls[0]["filters"] is None


async def test_top_k_is_capped():
    retrieval = _Retrieval([_result("d")])

    await execute(_ctx(retrieval), {"query": "x", "top_k": 500})

    assert retrieval.calls[0]["top_k"] == 20


async def test_an_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="unknown mode"):
        await execute(_ctx(_Retrieval()), {"query": "x", "mode": "magic"})


async def test_a_missing_query_is_rejected():
    with pytest.raises(ValueError, match="requires query"):
        await execute(_ctx(_Retrieval()), {})


async def test_an_unreachable_index_is_an_answer_not_a_crash():
    retrieval = _Retrieval(error=RuntimeError("connection refused"))

    out = await execute(_ctx(retrieval), {"query": "x"})

    assert "could not be reached" in out
    assert "corvid-harness-ingest-docs" in out


async def test_an_empty_result_says_the_corpus_lacks_coverage():
    out = await execute(_ctx(_Retrieval([])), {"query": "quantum tunnelling"})

    assert "No design documents" in out
