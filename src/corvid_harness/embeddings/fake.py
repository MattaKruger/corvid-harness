"""A deterministic embedder for tests and offline runs.

Hashes text into a unit vector. Nearby texts do not land near each other, so this proves
wiring — that a query reaches the index with a correctly-shaped vector — and nothing about
retrieval quality. Quality is what the evaluation harness measures, against the real model.

Deterministic on purpose: the same text always yields the same vector, so a test can feed
a corpus and then query it without a running server.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from .base import Embedding


class FakeEmbedder:
    """An :class:`~.base.Embedder` with no dependencies and no network."""

    def __init__(self, *, dimension: int = 8, model: str = "fake") -> None:
        self._dimension = dimension
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    def _vector(self, text: str) -> Embedding:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        # Cycle the digest so any requested width is filled from the same seed.
        raw = [digest[index % len(digest)] / 255.0 for index in range(self._dimension)]
        norm = math.sqrt(sum(value * value for value in raw)) or 1.0
        return [value / norm for value in raw]

    async def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        return [self._vector(text) for text in texts]

    async def embed_query(self, text: str) -> Embedding:
        return self._vector(text)


__all__ = ["FakeEmbedder"]
