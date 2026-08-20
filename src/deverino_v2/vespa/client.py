"""Vespa behind a narrow interface.

The handover's constraint is that Vespa stays behind a client/repository interface and no
HTTP call reaches a tool or a skill. :class:`VespaIndex` is that interface; everything
above it (the retrieval service, the ingest pipeline, the search skill) depends on the
protocol and never on ``httpx``.

Talking to Vespa directly rather than through ``pyvespa``: feed is a PUT per document and
query is a POST of a YQL body, which is what the wrapper wraps. One fewer dependency, and
the request shape stays visible where the rank profiles are chosen.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import Protocol

import httpx

from .models import FeedReport, IndexedChunk, PaperResult, QueryFilters, RankProfile

_log = logging.getLogger(__name__)

_NAMESPACE = "deverino"
_DOCUMENT_TYPE = "paper_chunk"
# Vespa on a laptop; enough parallelism to keep the feed busy without drowning it.
_FEED_CONCURRENCY = 8
# Candidate chunks the nearest-neighbour operator considers, as a multiple of the caller's
# top_k. Grouping runs over whatever matched, but ANN recall is bounded by targetHits: a
# query asking for 10 papers with targetHits 10 can only ever see 10 chunks.
_TARGET_HITS_FACTOR = 4
# Passages kept per paper. Above the search skill's two, so rendering has headroom without
# the index shipping a paper's whole body.
_HITS_PER_GROUP = 3


class VespaIndex(Protocol):
    """Feed chunks in, get ranked papers out."""

    async def feed_chunks(self, chunks: Sequence[IndexedChunk]) -> FeedReport: ...

    async def document_count(self) -> int: ...

    async def search(
        self,
        query: str,
        *,
        embedding: Sequence[float] | None = None,
        rank_profile: RankProfile = "hybrid",
        filters: QueryFilters | None = None,
        top_k: int = 20,
    ) -> list[PaperResult]: ...


def _filter_clause(filters: QueryFilters | None) -> str:
    """Build the metadata restriction appended to the YQL where clause."""
    if filters is None:
        return ""
    clauses = []
    if filters.categories:
        terms = " or ".join(f'categories contains "{category}"' for category in filters.categories)
        clauses.append(f"({terms})")
    if filters.paper_ids:
        terms = " or ".join(f'paper_id contains "{paper}"' for paper in filters.paper_ids)
        clauses.append(f"({terms})")
    return "".join(f" and {clause}" for clause in clauses)


def build_query_body(
    query: str,
    *,
    embedding: Sequence[float] | None,
    rank_profile: RankProfile,
    filters: QueryFilters | None,
    top_k: int,
) -> dict:
    """Compose the ``/search/`` request body for a rank profile.

    Split out from :meth:`HttpVespaIndex.search` so the YQL for each mode is assertable
    without a running Vespa — the three profiles differ only here, and a wrong ``where``
    clause is the failure that looks like bad ranking.

    Grouping is server-side. Fetching a flat page of chunks and collapsing them in Python
    truncates twice: a query asking for ten papers got however many distinct papers happened
    to appear in the top forty chunks, which measured as eight on a real query and thirteen
    of twenty at ``top_k=20``. ``group(paper_id)`` runs over the entire matched set, so
    ``max(top_k)`` means top_k papers.

    The nearest-neighbour operand keeps its own parentheses. Without them
    ``userQuery() or {targetHits:N}nearestNeighbor(...)`` stops parsing once a grouping
    clause follows it ("no viable alternative at input").
    """
    target_hits = max(top_k * _TARGET_HITS_FACTOR, top_k)
    neighbor = f"({{targetHits:{target_hits}}}nearestNeighbor(embedding, q))"
    restriction = _filter_clause(filters)

    if rank_profile == "bm25":
        where = f"userQuery(){restriction}"
    elif rank_profile == "dense":
        where = f"{neighbor}{restriction}"
    else:
        where = f"(userQuery() or {neighbor}){restriction}"

    grouping = (
        f"| all(group(paper_id) max({top_k}) order(-max(relevance()))"
        f" each(output(max(relevance()) as(best))"
        f" max({_HITS_PER_GROUP}) each(output(summary()))))"
    )

    body: dict = {
        "yql": f"select * from {_DOCUMENT_TYPE} where {where} {grouping}",
        "ranking.profile": rank_profile,
        # Every hit arrives inside the group tree; a flat page alongside it is pure payload.
        "hits": 0,
    }
    if rank_profile != "dense":
        # ``userQuery()`` reads the query string; the dense profile has no lexical side.
        body["query"] = query
        body["type"] = "weakAnd"
    if rank_profile != "bm25":
        if embedding is None:
            msg = f"rank profile {rank_profile!r} requires a query embedding"
            raise ValueError(msg)
        body["input.query(q)"] = list(embedding)
    return body


def _paper_groups(payload: dict) -> list[dict]:
    """The per-paper group nodes in a grouping response.

    Vespa nests them ``root`` → ``group:root:0`` → ``grouplist:paper_id`` → one group per
    paper. Found by label rather than by fixed index because a query that matches nothing
    returns the root with no levels beneath it.
    """
    for group_root in payload.get("root", {}).get("children", []):
        for node in group_root.get("children", []):
            if str(node.get("id", "")).startswith("grouplist:"):
                return [group for group in node.get("children", []) if "fields" in group]
    return []


class HttpVespaIndex:
    """A :class:`VespaIndex` over Vespa's document and search APIs."""

    def __init__(self, base_url: str, *, client: httpx.AsyncClient | None = None) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client

    def _document_url(self, document_id: str) -> str:
        return f"{self._base_url}/document/v1/{_NAMESPACE}/{_DOCUMENT_TYPE}/docid/{document_id}"

    async def feed_chunks(self, chunks: Sequence[IndexedChunk]) -> FeedReport:
        """PUT every chunk, reporting failures rather than raising on the first one.

        A partial feed is the normal failure: one malformed document should not abandon
        the other few thousand, and the manifest needs to know which papers landed.
        """
        if not chunks:
            return FeedReport()

        owned = self._client is None
        client = self._client or httpx.AsyncClient(timeout=60.0)
        semaphore = asyncio.Semaphore(_FEED_CONCURRENCY)
        errors: list[str] = []

        async def put(chunk: IndexedChunk) -> bool:
            async with semaphore:
                try:
                    # POST, not PUT. In ``/document/v1`` PUT is a *partial update* whose
                    # fields must be ``{"assign": ...}`` operations; a whole document is a
                    # POST. Sent as a PUT, every field is rejected with "Expected start of
                    # JSON object, got VALUE_STRING". POST also replaces an existing
                    # document, which is what makes re-feeding idempotent.
                    response = await client.post(
                        self._document_url(chunk.document_id),
                        json={"fields": chunk.to_fields()},
                    )
                except Exception as exc:  # noqa: BLE001 — recorded, not swallowed
                    _log.warning("feed failed for %s: %s", chunk.document_id, exc)
                    errors.append(f"{chunk.document_id}: {exc}")
                    return False
                if response.is_error:
                    # Vespa puts the reason in the body; the status alone says only that
                    # something about the document was wrong.
                    reason = response.text[:200]
                    _log.warning(
                        "feed rejected %s (%s): %s",
                        chunk.document_id,
                        response.status_code,
                        reason,
                    )
                    errors.append(f"{chunk.document_id}: {response.status_code} {reason}")
                    return False
                return True

        try:
            results = await asyncio.gather(*(put(chunk) for chunk in chunks))
        finally:
            if owned:
                await client.aclose()

        fed = sum(results)
        return FeedReport(fed=fed, failed=len(results) - fed, errors=tuple(errors[:20]))

    async def document_count(self) -> int:
        """Return Vespa's current number of indexed chunk documents."""
        owned = self._client is None
        client = self._client or httpx.AsyncClient(timeout=60.0)
        try:
            response = await client.post(
                f"{self._base_url}/search/",
                json={"yql": f"select * from {_DOCUMENT_TYPE} where true", "hits": 0},
            )
            response.raise_for_status()
            payload = response.json()
        finally:
            if owned:
                await client.aclose()

        try:
            return int(payload["root"]["fields"]["totalCount"])
        except (KeyError, TypeError, ValueError) as exc:
            msg = "Vespa search response has no numeric totalCount"
            raise ValueError(msg) from exc

    async def search(
        self,
        query: str,
        *,
        embedding: Sequence[float] | None = None,
        rank_profile: RankProfile = "hybrid",
        filters: QueryFilters | None = None,
        top_k: int = 20,
    ) -> list[PaperResult]:
        body = build_query_body(
            query,
            embedding=embedding,
            rank_profile=rank_profile,
            filters=filters,
            top_k=top_k,
        )
        owned = self._client is None
        client = self._client or httpx.AsyncClient(timeout=60.0)
        try:
            response = await client.post(f"{self._base_url}/search/", json=body)
            response.raise_for_status()
            payload = response.json()
        finally:
            if owned:
                await client.aclose()

        return [
            PaperResult.from_group(group, rank_profile=rank_profile)
            for group in _paper_groups(payload)
        ]


__all__ = ["HttpVespaIndex", "VespaIndex", "build_query_body"]
