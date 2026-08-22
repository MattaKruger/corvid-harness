"""Embedding against a local vLLM server over its OpenAI-compatible API.

The model runs outside this project, on the host. ``vllm-metal`` needs native arm64 Python
3.12 and this repo pins ``>=3.14``, so an in-process import was never available — and the
HTTP boundary turns out to be the better one anyway: no torch, no transformers, and no MLX
in this dependency tree, with the model swappable by restarting one server.

    vllm-mlx serve --embedding-model mlx-community/Qwen3-Embedding-0.6B-8bit

Qwen3-Embedding is instruction-aware, so :meth:`embed_query` prefixes the task instruction
while :meth:`embed_documents` sends raw text. The instruction is per-instance because it names
the retrieval task, and this harness serves two corpora: asking for "passages from scientific
papers" is the wrong task for a question about this repo's own architecture.

Only the query side carries a prefix, so choosing a different one changes no stored vector.
:data:`INPUT_TEMPLATE_VERSION` tracks :data:`PAPER_QUERY_INSTRUCTION`; the evaluation
snapshot fingerprint records that module constant
(``retrieval_evaluation/snapshot.py:55``) and will need the per-instance value when the
evaluation harness gains a second corpus.
"""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from .base import Embedding

INPUT_TEMPLATE_VERSION = "1"
PAPER_QUERY_INSTRUCTION = (
    "Instruct: Given a research question, retrieve passages from scientific papers "
    "that answer it\nQuery: "
)
# The same model and width, a different retrieval task. Sending a question about this repo's
# architecture through the paper instruction asks for scientific papers, which is not what the
# design-doc corpus holds.
DESIGN_DOC_QUERY_INSTRUCTION = (
    "Instruct: Given a question about a software system's architecture or design decisions, "
    "retrieve passages from its design documents that answer it\nQuery: "
)
# Kept modest: the server holds every text in a batch in memory at once, and a long paper
# section is thousands of tokens.
_BATCH_SIZE = 32


class VllmEmbedder:
    """An :class:`~.base.Embedder` backed by an OpenAI-compatible ``/v1/embeddings``."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        dimension: int,
        client: httpx.AsyncClient | None = None,
        query_instruction: str = PAPER_QUERY_INSTRUCTION,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._dimension = dimension
        self._client = client
        self._query_instruction = query_instruction

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        return self._dimension

    async def _post(self, texts: Sequence[str]) -> list[Embedding]:
        owned = self._client is None
        client = self._client or httpx.AsyncClient(timeout=300.0)
        try:
            response = await client.post(
                f"{self._base_url}/v1/embeddings",
                json={"model": self._model, "input": list(texts)},
            )
            response.raise_for_status()
            payload = response.json()
        finally:
            if owned:
                await client.aclose()

        # The server is an external boundary: validate the shape here rather than letting a
        # wrong-width vector reach Vespa and fail as an opaque feed rejection.
        vectors = [item["embedding"] for item in payload["data"]]
        for vector in vectors:
            if len(vector) != self._dimension:
                msg = (
                    f"{self._model} returned {len(vector)}-dimensional vectors, "
                    f"expected {self._dimension}"
                )
                raise ValueError(msg)
        return vectors

    async def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        vectors: list[Embedding] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            vectors.extend(await self._post(texts[start : start + _BATCH_SIZE]))
        return vectors

    async def embed_query(self, text: str) -> Embedding:
        vectors = await self._post([f"{self._query_instruction}{text}"])
        return vectors[0]


__all__ = [
    "DESIGN_DOC_QUERY_INSTRUCTION",
    "INPUT_TEMPLATE_VERSION",
    "PAPER_QUERY_INSTRUCTION",
    "VllmEmbedder",
]
