"""Domain models for the arXiv corpus.

The retrieval pipeline's contract, defined at the boundary and validated once: arXiv's
Atom XML becomes :class:`PaperMetadata`, a PDF becomes :class:`ParsedDocument`, and a
parsed document becomes :class:`Chunk` records that are embedded and fed to Vespa.

Pydantic (not dataclasses) because every one of these is serialized — to the JSONL corpus
manifest, and onward into Vespa documents. See ``docs/handover/vespa-handover.md``.

Provenance is carried, not inferred. ``parser_version`` and ``chunking_version`` ride on
every chunk because changing extraction or chunk boundaries invalidates the embeddings
already in the index, and the only way to detect that is to have recorded which produced
what.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

_ARXIV_ABS = "https://arxiv.org/abs"
_ARXIV_PDF = "https://arxiv.org/pdf"


class PaperMetadata(BaseModel):
    """One arXiv paper as returned by the Atom API.

    ``paper_id`` excludes the version suffix (``2301.01234``); ``version`` holds it
    separately so a v1 and a v2 of the same paper are distinct corpus entries rather than
    one overwriting the other.
    """

    model_config = ConfigDict(frozen=True)

    paper_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    title: str = Field(min_length=1)
    authors: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    abstract: str = ""
    published: datetime | None = None

    @property
    def versioned_id(self) -> str:
        """The stable identifier arXiv itself uses, e.g. ``2301.01234v2``."""
        return f"{self.paper_id}v{self.version}"

    @property
    def abs_url(self) -> str:
        return f"{_ARXIV_ABS}/{self.versioned_id}"

    @property
    def pdf_url(self) -> str:
        return f"{_ARXIV_PDF}/{self.versioned_id}"


class Section(BaseModel):
    """A heading-delimited span of a parsed paper."""

    model_config = ConfigDict(frozen=True)

    path: str = Field(min_length=1)
    text: str = ""


class ParsedDocument(BaseModel):
    """Extraction output for one paper, successful or degraded.

    A failed extraction still produces a document — one section holding the abstract, with
    ``diagnostic`` explaining what went wrong. A paper is never silently dropped from the
    corpus, because a missing paper and an unparseable paper need different fixes.
    """

    model_config = ConfigDict(frozen=True)

    paper_id: str
    version: int
    sections: tuple[Section, ...] = ()
    parser: str = ""
    parser_version: str = ""
    diagnostic: str | None = None

    @property
    def degraded(self) -> bool:
        return self.diagnostic is not None


class Chunk(BaseModel):
    """The unit fed to Vespa: one retrievable span with its paper's readable identity.

    ``title`` is duplicated onto every chunk deliberately. It is the field a human reads in
    a result list, it feeds the BM25 profile, and it belongs in the embedding input — none
    of which work if the chunk only knows its paper's ID.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    paper_id: str
    version: int
    ordinal: int = Field(ge=0)
    title: str
    section_path: str
    text: str
    chunking_version: str
    parser_version: str


__all__ = ["Chunk", "PaperMetadata", "ParsedDocument", "Section"]
