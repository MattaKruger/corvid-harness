"""This repository's design documents as a retrievable corpus.

The second corpus in the index, addressed through the same client and service as the arXiv
papers (``vespa/corpus.py``). What is bespoke here is only what markdown documents have and
papers do not: an identity derived from a filename, a topic cluster, and a supersession
declaration.

No markdown parser lives here. :func:`~corvid_harness.documents.parsing.split_sections` already
splits markdown into nested heading paths, because ``pymupdf4llm`` emits markdown and the
paper path has always consumed it; this module passes the two parameters that make it right
for prose documents instead of papers.

Lineage is stated, not inferred. ``topic_slug`` clusters related documents so a reader sees a
topic's history together, and ``superseded`` is set only when a document says so in its own
header. Cluster position was rejected as a supersession signal: a design document and its
implementation plan share a topic and a date, and neither supersedes the other.

See ``docs/superpowers/specs/2026-08-22-design-doc-retrieval-design.md``.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .chunking import split_text
from .parsing import split_sections

# Bumped when the section parameters below change. Separate from ``PARSER_VERSION`` so the
# PDF path and this one invalidate their vectors independently.
DOC_PARSER_VERSION = "1"
# Bumped when chunk boundaries or the embedding template change.
DOC_CHUNKING_VERSION = "1"

# Design documents keep every section: a two-line "## Decision" is the most valuable thing in
# a decision record, and a References section is content rather than noise.
_MIN_SECTION_CHARS = 1
_TOPIC_TOKENS = 2

_DATED_STEM = re.compile(r"^(?P<date>\d{8}|\d{4}-\d{2}-\d{2})-(?P<rest>.+)$")
_H1 = re.compile(r"^#\s+(?P<title>.+?)\s*$", re.MULTILINE)
# Anchored to the header-field form at the start of a line. A bare word match would fire on
# the several dozen incidental uses inside code samples in the memory-layer spec.
_SUPERSEDED_BY = re.compile(r"^\*\*Superseded by:\*\*", re.MULTILINE)
_STATUS_SUPERSEDED = re.compile(r"^\*\*Status:\*\*\s*Superseded\b", re.MULTILINE | re.IGNORECASE)
# Vespa rejects any code point that is illegal in XML, and reports it as "Could not parse
# field 'chunk_text' of type string" with the code point and nothing else. The C0 controls
# other than tab, newline, and carriage return are the ones that actually appear here: a
# design document that pasted terminal output carries ANSI escapes (0x1B), which is how this
# was found. Surrogates and the two noncharacters are rejected the same way.
_ILLEGAL_IN_VESPA = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
# Fenced blocks are stripped before the scan. A document that documents the convention shows
# the header lines as an example, and the design spec for this very feature does exactly that.
_FENCED = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


class DesignDocMetadata(BaseModel):
    """One design document's identity and lineage.

    Pydantic because it is serialized onward into Vespa documents, matching
    :class:`~corvid_harness.documents.models.PaperMetadata`.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    rel_path: str = Field(min_length=1)
    title: str = Field(min_length=1)
    topic_slug: str = ""
    doc_date: int = 0
    superseded: bool = False


class DocChunk(BaseModel):
    """The unit fed to Vespa: one retrievable span carrying its document's identity.

    Title, topic, date, and the superseded flag are duplicated onto every chunk for the same
    reason ``Chunk.title`` is: they are what a reader sees in a result line, what the filters
    restrict on, and what the embedding input includes.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    doc_id: str
    ordinal: int = Field(ge=0)
    title: str
    rel_path: str
    topic_slug: str
    doc_date: int
    superseded: bool
    section_path: str
    text: str
    chunking_version: str
    parser_version: str


def topic_slug(stem: str) -> str:
    """The first two hyphen-separated tokens after any date prefix.

    Two tokens rather than a role-suffix stoplist: ``context-map-cartographer-design`` and
    ``context-map-evictor-design`` both yield ``context-map`` with no knowledge of what
    "design" means. A stem with no date prefix clusters on its own leading tokens.
    """
    match = _DATED_STEM.match(stem)
    rest = match.group("rest") if match else stem
    return "-".join(rest.split("-")[:_TOPIC_TOKENS])


def doc_date(stem: str) -> int:
    """Epoch seconds from the filename's date prefix, or 0 when it has none.

    Both conventions present in ``docs/`` are handled: ``20260820-`` and ``2026-08-20-``.
    """
    match = _DATED_STEM.match(stem)
    if match is None:
        return 0
    raw = match.group("date").replace("-", "")
    return int(datetime.strptime(raw, "%Y%m%d").replace(tzinfo=UTC).timestamp())


def declares_superseded(text: str) -> bool:
    """Whether a document states, in its own header, that it has been superseded.

    Only a document's declaration about itself is trusted. A ``**Supersedes:**`` line in
    another document is deliberately not used, because it is frequently partial — the
    tool-failure spec supersedes "the duplicate-call portions of" the control-plane document,
    and flagging that whole document as superseded would be false.

    Fenced code blocks are removed first: a document explaining the convention quotes the
    header lines as an example, and counting that as a declaration marks the wrong document.
    """
    prose = _FENCED.sub("", text)
    return bool(_SUPERSEDED_BY.search(prose) or _STATUS_SUPERSEDED.search(prose))


def read_design_docs(root: Path) -> list[tuple[DesignDocMetadata, str]]:
    """Every markdown document under ``root``, with its metadata, ordered by path.

    ``rel_path`` is relative to ``root.parent``, so an absolute ``/repo/docs`` and a relative
    ``docs`` both yield ``docs/x.md``. One rule rather than a base-path argument: the index is
    read by a model that then opens the file from the workspace root, and an absolute path
    both breaks that and writes the ingesting machine's home directory into the corpus.

    ``doc_id`` is the path under ``root`` rather than the filename stem, because stems are not
    unique: ``superpowers/plans/`` and ``superpowers/specs/`` hold a document of the same name,
    and a stem-keyed id made one silently overwrite the other in the index. A document directly
    under ``root`` still has its bare stem as its id. ``topic_slug`` and ``doc_date`` continue
    to read the stem, which is where the convention lives.

    ponytail: reads whole files and re-reads on every run. 67 files at a megabyte total; add
    content-hash skipping when the corpus outgrows a few hundred documents.
    """
    base = root.parent
    found: list[tuple[DesignDocMetadata, str]] = []
    for path in sorted(root.rglob("*.md")):
        body = path.read_text(encoding="utf-8")
        heading = _H1.search(body)
        stem = path.stem
        # "--" rather than "/": this becomes a Vespa document id, which sits in a URL path
        # segment, so a slash would need escaping at every call site that builds one.
        doc_id = path.relative_to(root).as_posix().removesuffix(".md").replace("/", "--")
        found.append(
            (
                DesignDocMetadata(
                    doc_id=doc_id,
                    rel_path=path.relative_to(base).as_posix(),
                    title=heading.group("title").strip() if heading else stem,
                    topic_slug=topic_slug(stem),
                    doc_date=doc_date(stem),
                    superseded=declares_superseded(body),
                ),
                body,
            )
        )
    return found


def chunk_design_doc(metadata: DesignDocMetadata, body: str) -> list[DocChunk]:
    """Turn one document into retrievable chunks, ordered as the document reads.

    ``ordinal`` runs across the whole document rather than per section, so ``chunk_id`` is
    stable and the feed is idempotent: re-ingesting overwrites the same Vespa documents
    instead of accumulating duplicates.
    """
    sections = split_sections(body, min_chars=_MIN_SECTION_CHARS, exclude=None)
    chunks: list[DocChunk] = []
    for section in sections:
        for piece in split_text(section.text, fences=True):
            if not piece.strip():
                continue
            ordinal = len(chunks)
            chunks.append(
                DocChunk(
                    chunk_id=f"{metadata.doc_id}#{ordinal}",
                    doc_id=metadata.doc_id,
                    ordinal=ordinal,
                    title=metadata.title,
                    rel_path=metadata.rel_path,
                    topic_slug=metadata.topic_slug,
                    doc_date=metadata.doc_date,
                    superseded=metadata.superseded,
                    section_path=section.path,
                    # Dropped rather than substituted: an escape sequence is invisible in
                    # the source, so a replacement character would be noise in a passage a
                    # model reads.
                    text=_ILLEGAL_IN_VESPA.sub("", piece),
                    chunking_version=DOC_CHUNKING_VERSION,
                    parser_version=DOC_PARSER_VERSION,
                )
            )
    return chunks


def doc_embedding_input(chunk: DocChunk) -> str:
    """The text actually embedded for a document chunk.

    Its own function rather than reusing ``chunking.embedding_input``: the template is part of
    this corpus's embedding contract and is versioned under :data:`DOC_CHUNKING_VERSION`, so
    sharing one would mean a change to either corpus invalidating the other's vectors.
    """
    return f"Title: {chunk.title}\nSection: {chunk.section_path}\nContent: {chunk.text}"


__all__ = [
    "DOC_CHUNKING_VERSION",
    "DOC_PARSER_VERSION",
    "DesignDocMetadata",
    "DocChunk",
    "chunk_design_doc",
    "declares_superseded",
    "doc_date",
    "doc_embedding_input",
    "read_design_docs",
    "topic_slug",
]
