"""PDF extraction via PyMuPDF, producing section-structured documents.

``pymupdf4llm.to_markdown`` handles the two things that break naive extraction of arXiv
PDFs: multi-column layout and heading detection. Markdown headings are what make
section-aware chunking possible at all — without them the paper is one flat blob and every
chunk carries the same meaningless ``section_path``.

Extraction never raises out of this module. A paper that cannot be parsed becomes a
degraded :class:`ParsedDocument` carrying its abstract and a diagnostic, because dropping
it would hide a systematic parser failure behind a smaller corpus.

:data:`PARSER_VERSION` is recorded on every chunk. Bump it whenever the extraction or the
section-splitting below changes — the embeddings already in Vespa were produced by the old
one, and nothing else can detect the mismatch.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .models import PaperMetadata, ParsedDocument, Section

_log = logging.getLogger(__name__)

PARSER = "pymupdf4llm"
PARSER_VERSION = "1"

_HEADING = re.compile(r"^(?P<level>#{1,6})\s+(?P<title>.+?)\s*$", re.MULTILINE)
# Extraction emits headings with their emphasis intact (``## **2 Method**``). Left in, the
# markers leak into every section path and stop the exclusion below from matching.
_EMPHASIS = re.compile(r"[*_`]+")
# Trailing sections that retrieve badly: a reference list matches almost any query on
# surface terms while answering none of them.
_EXCLUDED = re.compile(
    r"^(references|bibliography|acknowledg(e)?ments|appendix\b.*)$", re.IGNORECASE
)
# A heading-free run this short is a figure caption or a stray page artifact, not content.
_MIN_SECTION_CHARS = 120


def _normalize(text: str) -> str:
    """Collapse the blank-line runs and page artifacts markdown extraction leaves behind."""
    text = re.sub(r"-\n(?=\w)", "", text)  # de-hyphenate across line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sections(
    markdown: str,
    *,
    min_chars: int = _MIN_SECTION_CHARS,
    exclude: re.Pattern[str] | None = _EXCLUDED,
) -> list[Section]:
    """Split markdown into heading-delimited sections, nesting tracked.

    Nesting is tracked so ``section_path`` reads ``Method > Training`` rather than losing
    the parent — a chunk's location in the document is part of what makes it retrievable.
    Content before the first heading becomes ``Front Matter``, which in a paper usually
    holds the title block and abstract.

    Both knobs exist because this splitter serves two corpora, and the defaults are the
    paper settings: a short heading-free run is a figure caption or a page artifact, and a
    reference list matches almost any query while answering none. Design documents pass
    ``min_chars=1, exclude=None`` — a two-line ``## Decision`` section is the most valuable
    thing in a decision record, and a document's References section is content there.
    """
    sections: list[Section] = []
    stack: list[str] = []
    cursor = 0
    heading_path = "Front Matter"

    def emit(path: str, body: str) -> None:
        body = _normalize(body)
        if not body or len(body) < min_chars:
            return
        leaf = path.rsplit(" > ", 1)[-1]
        if exclude is not None and exclude.match(leaf.strip()):
            return
        sections.append(Section(path=path, text=body))

    for match in _HEADING.finditer(markdown):
        emit(heading_path, markdown[cursor : match.start()])
        level = len(match.group("level"))
        del stack[level - 1 :]
        stack.append(" ".join(_EMPHASIS.sub("", match.group("title")).split()))
        heading_path = " > ".join(stack)
        cursor = match.end()

    emit(heading_path, markdown[cursor:])
    return sections


def drop_shared_root(sections: list[Section]) -> list[Section]:
    """Strip a leading path segment every section shares.

    Papers usually open with an ``# Title`` heading, which would otherwise prefix every
    section path with the paper's own title — information already on the chunk, and noise
    in a result line. Only stripped when it is genuinely shared and something remains.
    """
    roots = {section.path.split(" > ", 1)[0] for section in sections}
    if len(roots) != 1 or any(" > " not in section.path for section in sections):
        return sections
    return [
        section.model_copy(update={"path": section.path.split(" > ", 1)[1]}) for section in sections
    ]


def _fallback(paper: PaperMetadata, diagnostic: str) -> ParsedDocument:
    return ParsedDocument(
        paper_id=paper.paper_id,
        version=paper.version,
        sections=(Section(path="Abstract", text=paper.abstract),),
        parser="metadata-only",
        parser_version=PARSER_VERSION,
        diagnostic=diagnostic,
    )


def parse_pdf(path: Path, paper: PaperMetadata) -> ParsedDocument:
    """Extract ``path`` into sections, degrading to abstract-only on any failure.

    ``to_markdown`` is asked for text alone: images and vector graphics cost extraction
    time and contribute nothing a text index can retrieve on.
    """
    import pymupdf4llm  # noqa: PLC0415 — a heavy import, only paid on the parse path

    try:
        # ``to_markdown`` returns a list of per-page dicts when ``page_chunks`` is set and a
        # single string otherwise; narrowed here rather than propagating the union inward.
        markdown = str(
            pymupdf4llm.to_markdown(
                str(path), ignore_images=True, ignore_graphics=True, show_progress=False
            )
        )
    except Exception as exc:  # noqa: BLE001 — one bad PDF must not end the ingest run
        _log.warning("extraction failed for %s: %s", paper.versioned_id, exc)
        return _fallback(paper, f"{type(exc).__name__}: {exc}")

    sections = split_sections(markdown)
    if not sections:
        return _fallback(paper, "extraction produced no usable sections")

    return ParsedDocument(
        paper_id=paper.paper_id,
        version=paper.version,
        sections=tuple(drop_shared_root(sections)),
        parser=PARSER,
        parser_version=PARSER_VERSION,
    )


__all__ = [
    "PARSER",
    "PARSER_VERSION",
    "drop_shared_root",
    "parse_pdf",
    "split_sections",
]
