"""Domain models at the Vespa boundary.

Vespa speaks JSON in both directions, so these are the translation layer: a
:class:`~deverino_v2.documents.models.Chunk` plus its vector becomes an
:class:`IndexedChunk` on the way in, and Vespa's nested ``root.children`` response becomes
:class:`SearchHit` on the way out. Framework-shaped payloads stop here — nothing above this
layer sees a ``fields`` dict.

Pydantic because these cross a serialization boundary, per this repo's split between
validated records and in-process wiring values.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..documents.models import Chunk

RankProfile = Literal["bm25", "dense", "hybrid"]


class IndexedChunk(BaseModel):
    """A chunk paired with its embedding, ready to feed."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    embedding: tuple[float, ...]
    authors: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    published: int = 0

    @property
    def document_id(self) -> str:
        """Stable and derived, so re-feeding a paper overwrites rather than duplicates."""
        return f"{self.chunk.paper_id}v{self.chunk.version}-{self.chunk.ordinal}"

    def to_fields(self) -> dict[str, Any]:
        """The ``fields`` body of a ``/document/v1`` PUT."""
        return {
            "chunk_id": self.chunk.chunk_id,
            "paper_id": self.chunk.paper_id,
            "version": self.chunk.version,
            "ordinal": self.chunk.ordinal,
            "title": self.chunk.title,
            "authors": list(self.authors),
            "categories": list(self.categories),
            "section_path": self.chunk.section_path,
            "chunk_text": self.chunk.text,
            "published": self.published,
            "parser_version": self.chunk.parser_version,
            "chunking_version": self.chunk.chunking_version,
            # An indexed dense tensor is fed as ``{"values": [...]}``. A bare array is
            # rejected with "Expected start of JSON object, got VALUE_STRING", which names
            # neither the field nor the real problem.
            "embedding": {"values": list(self.embedding)},
        }


class QueryFilters(BaseModel):
    """Metadata restrictions applied alongside the ranked query."""

    model_config = ConfigDict(frozen=True)

    categories: tuple[str, ...] = ()
    paper_ids: tuple[str, ...] = ()


class SearchHit(BaseModel):
    """One retrieved chunk, carrying enough to be read by a human.

    ``title`` and ``authors`` are non-optional in practice for exactly that reason: a hit
    that renders as ``arXiv:2301.01234#7`` is not a usable search result.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    paper_id: str
    version: int
    title: str
    authors: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    section_path: str = ""
    text: str = ""
    relevance: float = 0.0
    rank_profile: RankProfile = "hybrid"

    @property
    def versioned_id(self) -> str:
        return f"{self.paper_id}v{self.version}"

    @classmethod
    def from_child(cls, child: dict[str, Any], *, rank_profile: RankProfile) -> SearchHit:
        """Build a hit from one entry of Vespa's ``root.children``."""
        fields = child.get("fields", {})
        return cls(
            chunk_id=fields.get("chunk_id", ""),
            paper_id=fields.get("paper_id", ""),
            version=int(fields.get("version", 0)),
            title=fields.get("title", ""),
            authors=tuple(fields.get("authors", ())),
            categories=tuple(fields.get("categories", ())),
            section_path=fields.get("section_path", ""),
            text=fields.get("chunk_text", ""),
            relevance=float(child.get("relevance", 0.0)),
            rank_profile=rank_profile,
        )


class PaperResult(BaseModel):
    """Chunk hits grouped to the paper that owns them.

    Retrieval returns chunks; a reader wants papers. Grouping is Vespa's, not ours: a
    ``group(paper_id)`` clause runs over the whole matched set, whereas collapsing a flat
    page of chunks in Python returns however many distinct papers that page happened to
    contain. The index still stores one document per chunk.
    """

    model_config = ConfigDict(frozen=True)

    paper_id: str
    version: int
    title: str
    authors: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    relevance: float = 0.0
    hits: tuple[SearchHit, ...] = ()

    @property
    def versioned_id(self) -> str:
        return f"{self.paper_id}v{self.version}"

    @classmethod
    def from_group(cls, group: dict[str, Any], *, rank_profile: RankProfile) -> PaperResult:
        """Build a paper from one ``group:string:<paper_id>`` node of a grouping response.

        Identity fields come from the best hit rather than from the group: the grouping key
        is ``paper_id`` alone, so title, authors and version are read off a document.
        ``relevance`` is the group's ``best`` aggregate, which ranks a paper by its single
        strongest passage — one passage that answers the query beats five weak mentions.
        """
        hitlists = [
            child
            for child in group.get("children", ())
            if str(child.get("id", "")).startswith("hitlist:")
        ]
        hits = tuple(
            SearchHit.from_child(child, rank_profile=rank_profile)
            for hitlist in hitlists
            for child in hitlist.get("children", ())
            if "fields" in child
        )
        best = hits[0] if hits else None
        return cls(
            paper_id=str(group.get("value", "")),
            # ponytail: version off the best hit. The grouping key is paper_id, so a corpus
            # holding two versions of one paper collapses them; group on a composite key if
            # a snapshot ever carries both.
            version=best.version if best else 0,
            title=best.title if best else "",
            authors=best.authors if best else (),
            categories=best.categories if best else (),
            relevance=float(group.get("fields", {}).get("best", 0.0)),
            hits=hits,
        )


class FeedReport(BaseModel):
    """Outcome of one feed batch."""

    model_config = ConfigDict(frozen=True)

    fed: int = 0
    failed: int = 0
    errors: tuple[str, ...] = Field(default=(), max_length=20)

    @property
    def ok(self) -> bool:
        return self.failed == 0


__all__ = [
    "FeedReport",
    "IndexedChunk",
    "PaperResult",
    "QueryFilters",
    "RankProfile",
    "SearchHit",
]
