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

from .corpus import PAPERS, CorpusSpec, FeedDocument, Filters
from .models import FeedReport, RankProfile

_log = logging.getLogger(__name__)

_NAMESPACE = "corvid-harness"
# Vespa on a laptop; enough parallelism to keep the feed busy without drowning it.
_FEED_CONCURRENCY = 8
# Candidate chunks the nearest-neighbour operator considers, as a multiple of the caller's
# top_k. Grouping runs over whatever matched, but ANN recall is bounded by targetHits: a
# query asking for 10 papers with targetHits 10 can only ever see 10 chunks.
_TARGET_HITS_FACTOR = 4
# Passages kept per paper. Above the search skill's two, so rendering has headroom without
# the index shipping a paper's whole body.
_HITS_PER_GROUP = 3


class VespaIndex[R](Protocol):
    """Feed documents in, get ranked results out.

    Generic over the result model so a corpus's service is typed: a
    ``RetrievalService[DocResult]`` cannot be handed a paper index by accident.
    """

    async def feed_chunks(self, chunks: Sequence[FeedDocument]) -> FeedReport: ...

    async def document_count(self) -> int: ...

    async def search(
        self,
        query: str,
        *,
        embedding: Sequence[float] | None = None,
        rank_profile: RankProfile = "hybrid",
        filters: Filters | None = None,
        top_k: int = 20,
    ) -> list[R]: ...


def _filter_clause(filters: Filters | None) -> str:
    """Join a filter model's own fragments onto the YQL where clause."""
    if filters is None:
        return ""
    return "".join(f" and {clause}" for clause in filters.clauses())


def build_query_body(
    query: str,
    *,
    embedding: Sequence[float] | None,
    rank_profile: RankProfile,
    filters: Filters | None,
    top_k: int,
    corpus: CorpusSpec = PAPERS,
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
        f"| all(group({corpus.id_field}) max({top_k}) order(-max(relevance()))"
        f" each(output(max(relevance()) as(best))"
        f" max({_HITS_PER_GROUP}) each(output(summary()))))"
    )

    body: dict = {
        "yql": f"select * from {corpus.document_type} where {where} {grouping}",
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


def _result_groups(payload: dict) -> list[dict]:
    """The per-result group nodes in a grouping response.

    Vespa nests them ``root`` → ``group:root:0`` → ``grouplist:<id field>`` → one group per
    document. Found by the ``grouplist:`` prefix rather than by fixed index or exact label,
    because a query that matches nothing returns the root with no levels beneath it and the
    label varies by corpus.
    """
    for group_root in payload.get("root", {}).get("children", []):
        for node in group_root.get("children", []):
            if str(node.get("id", "")).startswith("grouplist:"):
                return [group for group in node.get("children", []) if "fields" in group]
    return []


class HttpVespaIndex:
    """A :class:`VespaIndex` over Vespa's document and search APIs.

    ``corpus`` defaults to :data:`~corvid_harness.vespa.corpus.PAPERS` so every pre-existing
    call site and test is unchanged by the parameterisation.
    """

    def __init__(
        self,
        base_url: str,
        *,
        client: httpx.AsyncClient | None = None,
        corpus: CorpusSpec = PAPERS,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._client = client
        self._corpus = corpus

    def _document_url(self, document_id: str) -> str:
        return (
            f"{self._base_url}/document/v1/{_NAMESPACE}"
            f"/{self._corpus.document_type}/docid/{document_id}"
        )

    async def feed_chunks(self, chunks: Sequence[FeedDocument]) -> FeedReport:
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

        async def put(chunk: FeedDocument) -> bool:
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
                json={
                    "yql": f"select * from {self._corpus.document_type} where true",
                    "hits": 0,
                },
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
        filters: Filters | None = None,
        top_k: int = 20,
    ) -> list:
        body = build_query_body(
            query,
            embedding=embedding,
            rank_profile=rank_profile,
            filters=filters,
            top_k=top_k,
            corpus=self._corpus,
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
            self._corpus.result.from_group(
                group, rank_profile=rank_profile, id_field=self._corpus.id_field
            )
            for group in _result_groups(payload)
        ]


__all__ = ["HttpVespaIndex", "VespaIndex", "build_query_body"]
