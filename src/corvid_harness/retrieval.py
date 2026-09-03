"""Retrieval over the arXiv corpus: the contract the skill and the evaluation share.

Sits between the embedder and the index, owning the two things neither of them should:
which rank profile a mode maps to, and when a query needs a vector. Collapsing chunks into
papers used to live here too and now belongs to Vespa's grouping clause — a page of chunks
grouped after the fact returns fewer papers than were asked for.
The handover requires retrieval be a service before it is a skill
(``docs/handover/vespa-handover.md:484``) — this is that service, and it runs perfectly well
with no agent in the process.

Mode is the experiment. ``bm25``, ``dense``, and ``hybrid`` exist to be compared against
each other on the same corpus and the same queries; the whole pipeline is built to answer
whether hybrid actually wins.
"""

from __future__ import annotations

import logging

from .embeddings.base import Embedder
from .vespa.client import VespaIndex
from .vespa.corpus import Filters
from .vespa.models import RankProfile

_log = logging.getLogger(__name__)


class RetrievalService[R]:
    """Query one corpus in one of three modes and return results with provenance.

    Generic over the corpus's result model. The body decides nothing corpus-specific, which
    is why one service serves both the arXiv papers and this repo's design docs: the document
    type, the grouping key, and the result model live on the index's
    :class:`~corvid_harness.vespa.corpus.CorpusSpec`.
    """

    def __init__(self, embedder: Embedder, index: VespaIndex[R]) -> None:
        self._embedder = embedder
        self._index = index

    @property
    def embedder(self) -> Embedder:
        """Exposed for the ingest pipeline, which embeds documents rather than queries."""
        return self._embedder

    @property
    def index(self) -> VespaIndex[R]:
        """Exposed for the ingest pipeline, which feeds rather than searches."""
        return self._index

    @property
    def model_name(self) -> str:
        return self._embedder.model_name

    async def search(
        self,
        query: str,
        *,
        mode: RankProfile = "hybrid",
        filters: Filters | None = None,
        top_k: int = 10,
    ) -> list[R]:
        """Retrieve results, each carrying the passages that matched.

        The only thing this decides is whether the query needs a vector; ranking and the
        collapse from chunks to papers are Vespa's, expressed in the YQL that
        :func:`~corvid_harness.vespa.client.build_query_body` composes. ``top_k`` is applied by
        the grouping clause, so no slice happens here.
        """
        embedding = None
        if mode != "bm25":
            embedding = await self._embedder.embed_query(query)
        return await self._index.search(
            query,
            embedding=embedding,
            rank_profile=mode,
            filters=filters,
            top_k=top_k,
        )


__all__ = ["RetrievalService"]
