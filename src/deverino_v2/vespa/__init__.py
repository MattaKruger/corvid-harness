"""Vespa: the retrieval index.

One document per chunk and three rank profiles (``bm25``, ``dense``, ``hybrid``) per corpus,
declared in ``app/schemas/paper_chunk.sd`` and ``app/schemas/design_doc.sd``, behind a single
:class:`~.client.VespaIndex` interface. Which corpus a client addresses is a
:class:`~.corpus.CorpusSpec`, not a second client. The index owns bulk content and vectors;
the event log gets only feed status. See ``docs/handover/vespa-handover.md`` and
``docs/superpowers/specs/2026-08-22-design-doc-retrieval-design.md``.

The application package under ``app/`` is deployed by :mod:`deploy` — it is not created at
runtime, so the schema is reviewable as source.
"""

from __future__ import annotations

from .client import HttpVespaIndex, VespaIndex
from .corpus import DESIGN_DOCS, PAPERS, CorpusSpec
from .models import (
    DocFilters,
    DocHit,
    DocResult,
    FeedReport,
    IndexedChunk,
    IndexedDesignDoc,
    PaperResult,
    QueryFilters,
    RankProfile,
    SearchHit,
)

__all__ = [
    "DESIGN_DOCS",
    "PAPERS",
    "CorpusSpec",
    "DocFilters",
    "DocHit",
    "DocResult",
    "FeedReport",
    "HttpVespaIndex",
    "IndexedChunk",
    "IndexedDesignDoc",
    "PaperResult",
    "QueryFilters",
    "RankProfile",
    "SearchHit",
    "VespaIndex",
]
