"""The ``Embedder`` seam.

One interface for embedding, as the rewrite doc requires — the old harness carried three
embedding stacks and the consolidation is
``docs/20260808-harness-rewrite-on-pydantic-ai.md:263-270``. The retrieval pipeline talks
to this and nothing else, so swapping the model or the serving strategy is one line in
``make_deps``.

The document/query split is not decoration. Instruction-tuned embedding models (Qwen3
among them) expect a task instruction on the query side and raw text on the document side,
and embedding both the same way measurably costs retrieval quality.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

# A single embedding. A plain list, not a model: it crosses no validation boundary and
# wrapping thousands of vectors in Pydantic buys nothing.
Embedding = list[float]


@runtime_checkable
class Embedder(Protocol):
    """Turns text into vectors of a fixed width.

    ``dimension`` is part of the contract because Vespa's tensor field declares a fixed
    width; a mismatch is a feed-time rejection, and the pipeline checks it up front.
    """

    @property
    def model_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[Embedding]: ...

    async def embed_query(self, text: str) -> Embedding: ...


__all__ = ["Embedder", "Embedding"]
