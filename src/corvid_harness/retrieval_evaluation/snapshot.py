"""Snapshot construction for retrieval benchmark artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

from ..documents.chunking import CHUNKING_VERSION
from ..documents.ingest import corpus_root
from ..documents.manifest import CorpusManifest
from ..documents.parsing import PARSER_VERSION
from ..embeddings.vllm import INPUT_TEMPLATE_VERSION
from ..retrieval import RetrievalService
from .models import BenchmarkQuery, CorpusSnapshot

_SCHEMA_PATH = Path(__file__).parents[1] / "vespa" / "app" / "schemas" / "paper_chunk.sd"


class CorpusSnapshotter:
    """Build a verified description of the manifest, index, and retrieval inputs."""

    async def build(
        self,
        workspace: Path,
        queries: tuple[BenchmarkQuery, ...],
        retrieval: RetrievalService,
    ) -> CorpusSnapshot:
        manifest = CorpusManifest(corpus_root(workspace)).load()
        fed_entries = [entry for entry in manifest.entries() if entry.stage == "fed"]
        if not fed_entries:
            msg = f"no fed corpus at {manifest.path}; run corvid-harness-ingest first"
            raise ValueError(msg)

        chunk_count = sum(entry.chunk_count for entry in fed_entries)
        vespa_document_count = await retrieval.index.document_count()
        if vespa_document_count != chunk_count:
            msg = (
                f"Vespa document count {vespa_document_count} does not match manifest chunk count "
                f"{chunk_count}; re-ingest or reconcile before benchmarking."
            )
            raise ValueError(msg)

        values = {
            "schema_version": 1,
            "manifest_sha256": _sha256(manifest.path.read_bytes()),
            "queries_sha256": _queries_sha256(queries),
            "vespa_schema_sha256": _sha256(_SCHEMA_PATH.read_bytes()),
            "paper_count": len(fed_entries),
            "chunk_count": chunk_count,
            "vespa_document_count": vespa_document_count,
            "parser_version": PARSER_VERSION,
            "chunking_version": CHUNKING_VERSION,
            "embedding_input_template_version": INPUT_TEMPLATE_VERSION,
            "embedding_model": retrieval.model_name,
            "embedding_dimension": retrieval.embedder.dimension,
        }
        snapshot_id = _sha256(_canonical_json(values))[:16]
        return CorpusSnapshot(snapshot_id=snapshot_id, **values)


def _queries_sha256(queries: tuple[BenchmarkQuery, ...]) -> str:
    rows = [query.model_dump_json() for query in sorted(queries, key=lambda query: query.query_id)]
    return _sha256(("\n".join(rows) + "\n").encode())


def _canonical_json(values: Mapping[str, object]) -> bytes:
    return json.dumps(values, sort_keys=True, separators=(",", ":")).encode()


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


__all__ = ["CorpusSnapshotter"]
