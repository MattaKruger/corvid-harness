"""Embedding generation behind one interface.

One ``Embedder`` protocol (:mod:`base`), one production implementation talking to a local
vLLM server (:mod:`vllm`), and a deterministic stand-in for tests (:mod:`fake`).

Vectors are bulk data. They live in Vespa, never in an event payload, the blackboard, or
durable agent state — a constraint the handover states outright
(``docs/handover/vespa-handover.md:222``).
"""

from __future__ import annotations

from .base import Embedder, Embedding
from .fake import FakeEmbedder
from .vllm import VllmEmbedder

__all__ = ["Embedder", "Embedding", "FakeEmbedder", "VllmEmbedder"]
