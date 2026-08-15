"""arXiv acquisition: Atom metadata and PDF download.

The Atom API is a handful of query parameters returning XML, so it is called directly with
``httpx`` and parsed with stdlib ``xml.etree`` rather than through the ``arxiv`` package —
a dependency that wraps exactly this. See ``docs/handover/vespa-handover.md``.

Titles come from this layer or not at all. An arXiv ID is not readable, so the title is
extracted here, whitespace-normalized (Atom wraps them across lines), and carried through
the manifest, the chunk, and every search hit.

Acquisition is polite by construction: arXiv asks for at least three seconds between
requests, enforced here as :data:`_MIN_REQUEST_INTERVAL` rather than left to the caller.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from xml.etree import ElementTree

import httpx

from .models import PaperMetadata

_log = logging.getLogger(__name__)

# HTTPS, not the http:// address the arXiv docs still print — that 301s, and httpx does not
# follow redirects by default.
_API_URL = "https://export.arxiv.org/api/query"
_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
# arXiv's terms of use ask for one request per three seconds.
_MIN_REQUEST_INTERVAL = 3.0
# arXiv caps a single response; larger corpora page through `start`.
_PAGE_SIZE = 100
_ID_PATTERN = re.compile(r"(?P<id>[^/]+?)v(?P<version>\d+)$")


def _text(element: ElementTree.Element | None) -> str:
    """Collapse Atom's line-wrapped text into a single normalized line."""
    if element is None or element.text is None:
        return ""
    return " ".join(element.text.split())


def _parse_entry(entry: ElementTree.Element) -> PaperMetadata | None:
    """Build one :class:`PaperMetadata`, or ``None`` for an entry we cannot identify."""
    raw_id = _text(entry.find("atom:id", _NS))
    match = _ID_PATTERN.search(raw_id)
    if match is None:
        _log.warning("skipping arXiv entry with unparseable id %r", raw_id)
        return None

    published = entry.find("atom:published", _NS)
    return PaperMetadata(
        paper_id=match.group("id"),
        version=int(match.group("version")),
        title=_text(entry.find("atom:title", _NS)),
        authors=tuple(
            _text(name) for name in entry.findall("atom:author/atom:name", _NS)
        ),
        categories=tuple(
            term
            for category in entry.findall("atom:category", _NS)
            if (term := category.get("term"))
        ),
        abstract=_text(entry.find("atom:summary", _NS)),
        published=(
            None if published is None else _parse_timestamp(_text(published))
        ),
    )


def _parse_timestamp(value: str) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def parse_feed(xml: str) -> list[PaperMetadata]:
    """Parse an Atom response into papers, dropping entries with no usable identifier.

    Split out from :func:`fetch_metadata` so the parser is testable against a recorded
    response without a network call.
    """
    root = ElementTree.fromstring(xml)
    parsed = (_parse_entry(entry) for entry in root.findall("atom:entry", _NS))
    return [paper for paper in parsed if paper is not None]


async def fetch_metadata(
    query: str, *, limit: int, client: httpx.AsyncClient | None = None
) -> list[PaperMetadata]:
    """Fetch up to ``limit`` papers for an arXiv search query (e.g. ``cat:cs.IR``).

    Results are ordered newest-first so a fixed query plus a fixed limit reproduces the
    same snapshot for as long as no newer paper lands in the category.
    """
    owned = client is None
    client = client or httpx.AsyncClient(timeout=60.0)
    papers: list[PaperMetadata] = []
    try:
        while len(papers) < limit:
            if papers:
                await asyncio.sleep(_MIN_REQUEST_INTERVAL)
            response = await client.get(
                _API_URL,
                params={
                    "search_query": query,
                    "start": len(papers),
                    "max_results": min(_PAGE_SIZE, limit - len(papers)),
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
            )
            response.raise_for_status()
            page = parse_feed(response.text)
            if not page:
                break
            papers.extend(page)
    finally:
        if owned:
            await client.aclose()
    return papers[:limit]


async def fetch_by_ids(
    ids: Sequence[str], *, client: httpx.AsyncClient | None = None
) -> list[PaperMetadata]:
    """Fetch metadata for specific arXiv identifiers, versioned or not.

    The entry point for a corpus of PDFs already on disk. Those files are named by
    identifier, and an identifier is not a title — the metadata still has to come from
    arXiv or every search result would name papers by number. An unversioned id resolves
    to the latest version, which is how the local file gets its versioned corpus name.
    """
    owned = client is None
    client = client or httpx.AsyncClient(timeout=60.0)
    papers: list[PaperMetadata] = []
    try:
        for start in range(0, len(ids), _PAGE_SIZE):
            if start:
                await asyncio.sleep(_MIN_REQUEST_INTERVAL)
            batch = ids[start : start + _PAGE_SIZE]
            response = await client.get(
                _API_URL,
                params={"id_list": ",".join(batch), "max_results": len(batch)},
            )
            response.raise_for_status()
            papers.extend(parse_feed(response.text))
    finally:
        if owned:
            await client.aclose()
    return papers


async def download_pdf(
    paper: PaperMetadata, directory: Path, *, client: httpx.AsyncClient | None = None
) -> Path:
    """Download ``paper``'s PDF into ``directory``, returning the cached path.

    A present file is returned untouched — ingestion is re-run routinely and re-fetching a
    corpus that arXiv already served is both slow and rude.
    """
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{paper.versioned_id}.pdf"
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    owned = client is None
    client = client or httpx.AsyncClient(timeout=120.0, follow_redirects=True)
    try:
        response = await client.get(paper.pdf_url)
        response.raise_for_status()
        # Written via a temporary name so an interrupted download never leaves a truncated
        # PDF that the next run would treat as cached.
        partial = destination.with_suffix(".pdf.part")
        partial.write_bytes(response.content)
        partial.replace(destination)
    finally:
        if owned:
            await client.aclose()
    return destination


__all__ = ["download_pdf", "fetch_by_ids", "fetch_metadata", "parse_feed"]
