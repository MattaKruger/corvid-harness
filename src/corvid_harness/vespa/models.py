"""Domain models at the Vespa boundary.

Vespa speaks JSON in both directions, so these are the translation layer: a
:class:`~corvid_harness.documents.models.Chunk` plus its vector becomes an
:class:`IndexedChunk` on the way in, and Vespa's nested ``root.children`` response becomes
:class:`SearchHit` on the way out. Framework-shaped payloads stop here — nothing above this
layer sees a ``fields`` dict.

Pydantic because these cross a serialization boundary, per this repo's split between
validated records and in-process wiring values.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..documents.design_docs import DocChunk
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

    def clauses(self) -> tuple[str, ...]:
        """YQL fragments for the fields this corpus filters on.

        The fragments live here rather than in the client because the field names they
        reference belong to a corpus, and the client no longer knows which one.
        """
        rendered: list[str] = []
        if self.categories:
            terms = " or ".join(f'categories contains "{c}"' for c in self.categories)
            rendered.append(f"({terms})")
        if self.paper_ids:
            terms = " or ".join(f'paper_id contains "{p}"' for p in self.paper_ids)
            rendered.append(f"({terms})")
        return tuple(rendered)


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
    def from_group(
        cls, group: dict[str, Any], *, rank_profile: RankProfile, id_field: str = "paper_id"
    ) -> PaperResult:
        """Build a paper from one ``group:string:<paper_id>`` node of a grouping response.

        ``id_field`` is accepted to satisfy the ``GroupParser`` protocol and is always
        ``paper_id`` here; the group's own ``value`` already carries the key.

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


class DocFilters(BaseModel):
    """Metadata restrictions for the design-doc corpus.

    ``include_superseded`` defaults to True so an unfiltered search sees everything. The flag
    is a declaration a document makes about itself, not a reason to hide it from a reader who
    asked a direct question.
    """

    model_config = ConfigDict(frozen=True)

    topic_slug: str = ""
    include_superseded: bool = True

    def clauses(self) -> tuple[str, ...]:
        rendered: list[str] = []
        if self.topic_slug:
            rendered.append(f'(topic_slug contains "{self.topic_slug}")')
        if not self.include_superseded:
            rendered.append("superseded = false")
        return tuple(rendered)


class DocHit(BaseModel):
    """One retrieved passage of a design document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc_id: str
    title: str = ""
    rel_path: str = ""
    section_path: str = ""
    text: str = ""
    relevance: float = 0.0
    rank_profile: RankProfile = "hybrid"

    @classmethod
    def from_child(cls, child: dict[str, Any], *, rank_profile: RankProfile) -> DocHit:
        fields = child.get("fields", {})
        return cls(
            chunk_id=fields.get("chunk_id", ""),
            doc_id=fields.get("doc_id", ""),
            title=fields.get("title", ""),
            rel_path=fields.get("rel_path", ""),
            section_path=fields.get("section_path", ""),
            text=fields.get("chunk_text", ""),
            relevance=float(child.get("relevance", 0.0)),
            rank_profile=rank_profile,
        )


class DocResult(BaseModel):
    """Passage hits grouped to the design document that owns them.

    No ``version`` field: documents do not have versions, so ``group(doc_id)`` is a unique key
    and the collapse caveat that applies to :class:`PaperResult` does not arise here.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    title: str = ""
    rel_path: str = ""
    topic_slug: str = ""
    doc_date: int = 0
    superseded: bool = False
    relevance: float = 0.0
    hits: tuple[DocHit, ...] = ()

    @classmethod
    def from_group(
        cls, group: dict[str, Any], *, rank_profile: RankProfile, id_field: str = "doc_id"
    ) -> DocResult:
        """Build a document from one ``group:string:<doc_id>`` node.

        Identity and lineage come off the best hit rather than the group, because the grouping
        key is ``doc_id`` alone. ``relevance`` is the group's ``best`` aggregate: one passage
        that answers the question beats five weak mentions.
        """
        hitlists = [
            child
            for child in group.get("children", ())
            if str(child.get("id", "")).startswith("hitlist:")
        ]
        hits = tuple(
            DocHit.from_child(child, rank_profile=rank_profile)
            for hitlist in hitlists
            for child in hitlist.get("children", ())
            if "fields" in child
        )
        best = hits[0] if hits else None
        fields = next(
            (
                child["fields"]
                for hitlist in hitlists
                for child in hitlist.get("children", ())
                if "fields" in child
            ),
            {},
        )
        return cls(
            doc_id=str(group.get("value", "")),
            title=best.title if best else "",
            rel_path=best.rel_path if best else "",
            topic_slug=fields.get("topic_slug", ""),
            doc_date=int(fields.get("doc_date", 0)),
            superseded=bool(fields.get("superseded", False)),
            relevance=float(group.get("fields", {}).get("best", 0.0)),
            hits=hits,
        )


class IndexedDesignDoc(BaseModel):
    """A design-document chunk paired with its embedding, ready to feed."""

    model_config = ConfigDict(frozen=True)

    chunk: DocChunk
    embedding: tuple[float, ...]

    @property
    def document_id(self) -> str:
        """Derived, so re-feeding a document overwrites rather than duplicates."""
        return f"{self.chunk.doc_id}-{self.chunk.ordinal}"

    def to_fields(self) -> dict[str, Any]:
        """The ``fields`` body of a ``/document/v1`` POST."""
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "ordinal": self.chunk.ordinal,
            "title": self.chunk.title,
            "rel_path": self.chunk.rel_path,
            "topic_slug": self.chunk.topic_slug,
            "doc_date": self.chunk.doc_date,
            "superseded": self.chunk.superseded,
            "section_path": self.chunk.section_path,
            "chunk_text": self.chunk.text,
            "parser_version": self.chunk.parser_version,
            "chunking_version": self.chunk.chunking_version,
            # An indexed dense tensor is fed as ``{"values": [...]}``; a bare array is
            # rejected with a message naming neither the field nor the real problem.
            "embedding": {"values": list(self.embedding)},
        }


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
    "DocFilters",
    "DocHit",
    "DocResult",
    "FeedReport",
    "IndexedChunk",
    "IndexedDesignDoc",
    "PaperResult",
    "QueryFilters",
    "RankProfile",
    "SearchHit",
]
