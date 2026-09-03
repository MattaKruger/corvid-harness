"""Design-doc ingestion: this repository's ``docs/`` tree in, Vespa documents out.

Deterministic and runnable with no agent in the process, the same hard constraint the arXiv
pipeline carries (``docs/handover/vespa-handover.md:536``). The ``search_docs`` skill is an
adapter over the index this fills; it is not how the index gets filled.

Separate from :mod:`ingest` rather than a branch inside it. That pipeline exists to survive
network fetches and expensive PDF extraction: it downloads, caches, resumes, and records
per-paper progress in a manifest. None of those stages exist here, and there is no manifest
either — walking a megabyte of local markdown costs seconds, so a resumption mechanism would
be scaffolding for a failure that does not happen.

Three status events per run, carrying counts only. The documents themselves live on disk and
in Vespa, per the event-spine rule that the log is a source of truth rather than a transport.

    uv run corvid-harness-ingest-docs
    uv run corvid-harness-ingest-docs --docs-root some/other/tree

See ``docs/superpowers/specs/2026-08-22-design-doc-retrieval-design.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..events import ChunksEmbedded, DocumentsParsed, VespaFeedCompleted, VespaFeedFailed
from ..vespa.models import IndexedDesignDoc
from .design_docs import (
    DOC_PARSER_VERSION,
    chunk_design_doc,
    doc_embedding_input,
    read_design_docs,
)

if TYPE_CHECKING:
    from ..deps import Deps

_log = logging.getLogger(__name__)

CORPUS = "design_docs"
PARSER = "markdown"


async def ingest_docs(
    deps: Deps,
    *,
    docs_root: Path | None = None,
    session_id: str = "ingest-docs",
) -> int:
    """Chunk, embed, and feed every markdown document under ``docs_root``.

    Returns the number of chunks fed. One embedding pass and one feed batch for the whole
    corpus: unlike the paper pipeline there is no per-document progress worth attributing,
    because a re-run is cheap enough that partial success needs no bookkeeping.
    """
    root = docs_root if docs_root is not None else deps.workspace / "docs"
    documents = read_design_docs(root)
    chunks = [chunk for metadata, body in documents for chunk in chunk_design_doc(metadata, body)]

    await deps.bus.publish(
        DocumentsParsed(
            session_id=session_id,
            corpus=CORPUS,
            parser=PARSER,
            parser_version=DOC_PARSER_VERSION,
            parsed=len(documents),
            degraded=0,
        )
    )

    retrieval = deps.doc_retrieval
    if not chunks:
        # Published rather than returned silently: an empty run and a failed run need
        # different fixes, and the log is where that distinction has to survive.
        _log.warning("no markdown documents found under %s", root)
        await deps.bus.publish(
            ChunksEmbedded(session_id=session_id, corpus=CORPUS, model="", chunk_count=0)
        )
        await deps.bus.publish(
            VespaFeedCompleted(session_id=session_id, corpus=CORPUS, fed=0, failed=0)
        )
        return 0

    try:
        vectors = await retrieval.embedder.embed_documents(
            [doc_embedding_input(chunk) for chunk in chunks]
        )
        report = await retrieval.index.feed_chunks(
            [
                IndexedDesignDoc(chunk=chunk, embedding=tuple(vector))
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
        )
    except Exception as exc:
        await deps.bus.publish(
            VespaFeedFailed(
                session_id=session_id,
                corpus=CORPUS,
                error=f"{type(exc).__name__}: {exc}",
            )
        )
        raise

    await deps.bus.publish(
        ChunksEmbedded(
            session_id=session_id,
            corpus=CORPUS,
            model=retrieval.model_name,
            chunk_count=len(chunks),
        )
    )
    await deps.bus.publish(
        VespaFeedCompleted(
            session_id=session_id, corpus=CORPUS, fed=report.fed, failed=report.failed
        )
    )
    return report.fed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse document-ingestion options."""
    parser = argparse.ArgumentParser(
        description="Ingest this repository's design docs into Vespa."
    )
    parser.add_argument(
        "--docs-root",
        type=Path,
        help="markdown tree to ingest (default: <workspace>/docs)",
    )
    return parser.parse_args(argv)


def main() -> None:
    from ..deps import make_deps  # noqa: PLC0415 — CLI entry point only

    args = parse_args()
    deps = make_deps(Path.cwd())
    fed = asyncio.run(ingest_docs(deps, docs_root=args.docs_root))
    print(f"fed {fed} design-doc chunks")


__all__ = ["CORPUS", "PARSER", "ingest_docs", "main", "parse_args"]
