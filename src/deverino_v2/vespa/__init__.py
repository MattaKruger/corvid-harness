"""Vespa: the retrieval index for the arXiv corpus.

One document per chunk, three rank profiles (``bm25``, ``dense``, ``hybrid``) declared in
``app/schemas/paper_chunk.sd``, and a single :class:`~.client.VespaIndex` interface between
Vespa and everything above it. The index owns bulk content and vectors; the event log gets
only feed status. See ``docs/handover/vespa-handover.md``.

The application package under ``app/`` is deployed by :mod:`deploy` — it is not created at
runtime, so the schema is reviewable as source.
"""

from __future__ import annotations

from .client import HttpVespaIndex, VespaIndex
from .models import (
    FeedReport,
    IndexedChunk,
    PaperResult,
    QueryFilters,
    RankProfile,
    SearchHit,
)

__all__ = [
    "FeedReport",
    "HttpVespaIndex",
    "IndexedChunk",
    "PaperResult",
    "QueryFilters",
    "RankProfile",
    "SearchHit",
    "VespaIndex",
]
