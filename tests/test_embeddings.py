"""Tests for the ``Embedder`` seam and its vLLM implementation."""

from __future__ import annotations

import json

import httpx
import pytest

from corvid_harness.embeddings import Embedder, FakeEmbedder, VllmEmbedder
from corvid_harness.embeddings.vllm import (
    DESIGN_DOC_QUERY_INSTRUCTION,
    PAPER_QUERY_INSTRUCTION,
)


def _server(dimension: int = 4, capture: list | None = None) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        if capture is not None:
            capture.append({"url": str(request.url), "body": body})
        return httpx.Response(
            200,
            json={"data": [{"embedding": [0.1] * dimension} for _ in body["input"]]},
        )

    return httpx.MockTransport(handler)


async def test_vllm_embedder_posts_to_the_openai_compatible_endpoint():
    captured: list = []
    async with httpx.AsyncClient(transport=_server(capture=captured)) as client:
        embedder = VllmEmbedder(
            base_url="http://localhost:8000/",
            model="qwen3",
            dimension=4,
            client=client,
        )
        vectors = await embedder.embed_documents(["one", "two"])

    assert vectors == [[0.1] * 4, [0.1] * 4]
    assert captured[0]["url"] == "http://localhost:8000/v1/embeddings"
    assert captured[0]["body"] == {"model": "qwen3", "input": ["one", "two"]}


async def test_vllm_embedder_instructs_queries_but_not_documents():
    """Qwen3 is instruction-aware; embedding both sides identically costs recall."""
    captured: list = []
    async with httpx.AsyncClient(transport=_server(capture=captured)) as client:
        embedder = VllmEmbedder(
            base_url="http://localhost:8000",
            model="qwen3",
            dimension=4,
            client=client,
        )
        await embedder.embed_documents(["a passage from a paper"])
        await embedder.embed_query("what does the paper claim")

    document_input = captured[0]["body"]["input"][0]
    query_input = captured[1]["body"]["input"][0]
    assert document_input == "a passage from a paper"
    assert query_input.startswith("Instruct:")
    assert query_input.endswith("Query: what does the paper claim")


async def test_vllm_embedder_rejects_a_width_mismatch():
    """A wrong-width vector must fail here, not as an opaque Vespa feed rejection."""
    async with httpx.AsyncClient(transport=_server(dimension=8)) as client:
        embedder = VllmEmbedder(
            base_url="http://localhost:8000",
            model="qwen3",
            dimension=1024,
            client=client,
        )
        with pytest.raises(ValueError, match="8-dimensional"):
            await embedder.embed_query("anything")


async def test_fake_embedder_is_deterministic_and_normalized():
    embedder = FakeEmbedder(dimension=8)

    first = await embedder.embed_query("retrieval")
    second = await embedder.embed_query("retrieval")
    other = await embedder.embed_query("something else")

    assert first == second
    assert first != other
    assert len(first) == 8
    assert sum(value * value for value in first) == pytest.approx(1.0)


def test_both_implementations_satisfy_the_protocol():
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(VllmEmbedder(base_url="http://x", model="m", dimension=1), Embedder)


# --- Per-corpus query instruction -------------------------------------------


def _echo_handler(sent: list[list[str]]):
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={"data": [{"embedding": [0.0, 1.0]}]})

    return handler


async def test_the_default_query_instruction_is_the_paper_one():
    sent: list[list[str]] = []

    async with httpx.AsyncClient(transport=httpx.MockTransport(_echo_handler(sent))) as client:
        embedder = VllmEmbedder(base_url="http://x", model="m", dimension=2, client=client)
        await embedder.embed_query("hybrid retrieval")

    assert sent[0][0] == f"{PAPER_QUERY_INSTRUCTION}hybrid retrieval"


async def test_a_supplied_instruction_replaces_the_paper_prefix():
    sent: list[list[str]] = []

    async with httpx.AsyncClient(transport=httpx.MockTransport(_echo_handler(sent))) as client:
        embedder = VllmEmbedder(
            base_url="http://x",
            model="m",
            dimension=2,
            client=client,
            query_instruction=DESIGN_DOC_QUERY_INSTRUCTION,
        )
        await embedder.embed_query("how is the context map bounded")

    assert sent[0][0].startswith("Instruct: Given a question about")
    assert "scientific papers" not in sent[0][0]
    assert sent[0][0].endswith("how is the context map bounded")


async def test_documents_are_still_embedded_without_any_instruction():
    """Only the query side is prefixed, so no stored vector is affected by the choice."""
    sent: list[list[str]] = []

    async with httpx.AsyncClient(transport=httpx.MockTransport(_echo_handler(sent))) as client:
        embedder = VllmEmbedder(
            base_url="http://x",
            model="m",
            dimension=2,
            client=client,
            query_instruction=DESIGN_DOC_QUERY_INSTRUCTION,
        )
        await embedder.embed_documents(["raw passage"])

    assert sent[0] == ["raw passage"]
