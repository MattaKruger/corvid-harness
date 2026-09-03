"""search_docs — retrieve from this repository's indexed design documents.

A formatting adapter, and deliberately nothing more. Which rank profile a mode maps to and
when a query gets embedded belong to :class:`corvid_harness.retrieval.RetrievalService` — the
same service class the arXiv corpus uses, differing only in the corpus its index addresses.

Rendering carries the file path because there is no ``read_doc`` tool. ``read_paper`` exists
because a PDF is not a readable workspace file; a markdown document is, so the model is
pointed at the path and reads it with the framework filesystem capability.

The superseded marker comes from a document's own header declaration, never from an inference
about which document is newer.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from corvid_harness.skills import SkillContext
from corvid_harness.vespa.models import DocFilters, DocResult, RankProfile

_log = logging.getLogger(__name__)

_MODES: tuple[RankProfile, ...] = ("hybrid", "dense", "bm25")
_DEFAULT_TOP_K = 5
_MAX_TOP_K = 20
# Passages shown per document. A design doc is far shorter than a paper, so two passages plus
# the path is enough to decide whether to read the whole thing.
_PASSAGES_PER_DOC = 2
_PASSAGE_CHARS = 400


def _render(document: DocResult) -> str:
    date = (
        datetime.fromtimestamp(document.doc_date, tz=UTC).strftime("%Y-%m-%d")
        if document.doc_date
        else "undated"
    )
    header = f"{document.title}\n  {document.rel_path} · {date}"
    if document.topic_slug:
        header += f" · topic: {document.topic_slug}"
    header += f" · score {document.relevance:.3f}"
    if document.superseded:
        header += "\n  SUPERSEDED — this document declares itself replaced."

    passages = [
        f"  · {hit.section_path}: {hit.text[:_PASSAGE_CHARS].strip()}"
        for hit in document.hits[:_PASSAGES_PER_DOC]
        if hit.text.strip()
    ]
    return "\n".join([header, *passages])


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Search the design-doc corpus and render the results for the model."""
    query = str(arguments.get("query") or "").strip()
    if not query:
        msg = "search_docs requires query"
        raise ValueError(msg)

    raw_mode = str(arguments.get("mode") or "hybrid")
    if raw_mode not in _MODES:
        msg = f"unknown mode {raw_mode!r}; expected one of {', '.join(_MODES)}"
        raise ValueError(msg)
    # Model output is untrusted until validated; the membership check above is that
    # validation, so narrowing to the rank-profile literal here is sound.
    mode = raw_mode

    top_k = min(int(arguments.get("top_k") or _DEFAULT_TOP_K), _MAX_TOP_K)
    topic = str(arguments.get("topic") or "").strip()
    raw_include = arguments.get("include_superseded")
    include = True if raw_include is None else bool(raw_include)
    # No filter object at all when nothing is restricted, so the YQL stays as short as the
    # paper path's and an unfiltered search is visibly unfiltered.
    filters = (
        DocFilters(topic_slug=topic, include_superseded=include) if topic or not include else None
    )

    try:
        documents = await ctx.doc_retrieval.search(query, mode=mode, filters=filters, top_k=top_k)
    except Exception as exc:  # noqa: BLE001 — an unreachable index is an answer, not a crash
        _log.warning("search_docs failed for %r: %s", query, exc)
        return (
            f"The design-doc index could not be reached ({type(exc).__name__}: {exc}). "
            "Run `docker compose up -d vespa` and `corvid-harness-ingest-docs` if the corpus has "
            "not been built."
        )

    if not documents:
        return (
            f"No design documents match {query!r}. The corpus is a snapshot of the last "
            "`corvid-harness-ingest-docs` run — this means it lacks coverage, or the document was "
            "written after that run."
        )

    body = "\n\n".join(_render(document) for document in documents)
    header = f"{len(documents)} design document(s) for {query!r} ({mode} ranking):"
    if mode != "bm25":
        # Nearest-neighbour search always returns its k nearest documents, so a query the
        # corpus does not cover comes back full of weak matches rather than empty. Said here
        # rather than cut off at a threshold: the scores are visible, and picking a floor
        # would be a guess dressed up as a filter.
        header += (
            "\n(Vector ranking always returns the nearest documents — a low score means the"
            " corpus does not cover the query, not that the document answers it.)"
        )
    return f"{header}\n\nRead a document in full with the filesystem tools at its path.\n\n{body}"


__all__ = ["execute"]
