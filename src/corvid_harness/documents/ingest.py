"""The ingestion pipeline: arXiv query in, Vespa documents out.

Deterministic, resumable, and runnable with no agent in the process — a hard constraint
from the handover (``docs/handover/vespa-handover.md:536``). The ``search_papers`` skill is
an adapter over the index this fills; it is not how the index gets filled.

Resumption is the manifest's job. Every stage checks how far a paper already got, so a
re-run after a crash, a rate limit, or an extraction failure redoes exactly the papers that
need it. Cached PDFs and cached extraction output are never regenerated.

Each stage publishes one small status event through the bus. Counts and identifiers only —
the papers themselves live on disk and in Vespa.

    uv run corvid-harness-ingest --query "cat:cs.IR" --limit 200
    uv run corvid-harness-ingest --pdf-dir path/to/pdfs      # a corpus already on disk
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from ..embeddings.base import Embedder
from ..events import (
    ChunksEmbedded,
    CorpusSnapshotCreated,
    DocumentsFetched,
    DocumentsParsed,
    VespaFeedCompleted,
    VespaFeedFailed,
)
from ..vespa.client import VespaIndex
from ..vespa.models import IndexedChunk
from .arxiv import download_pdf, fetch_by_ids, fetch_metadata
from .chunking import chunk_document, embedding_input
from .manifest import CorpusManifest, ManifestEntry
from .models import Chunk, ParsedDocument, Section
from .parsing import PARSER, PARSER_VERSION, parse_pdf

if TYPE_CHECKING:
    from ..deps import Deps

_log = logging.getLogger(__name__)

# arXiv serves PDFs; a handful at a time is enough to keep the pipeline moving without
# looking like a scraper.
_DOWNLOAD_CONCURRENCY = 4


def corpus_root(workspace: Path) -> Path:
    return workspace / "corvid-harness" / "corpus"


async def _fetch(manifest: CorpusManifest, query: str, limit: int) -> list[ManifestEntry]:
    papers = await fetch_metadata(query, limit=limit)
    entries = [manifest.add(paper) for paper in papers]
    manifest.save()
    return entries


_PDF_ID = re.compile(r"(?P<id>\d{4}\.\d{4,5})(?:v(?P<version>\d+))?")


def local_pdf_ids(directory: Path) -> dict[str, Path]:
    """Map arXiv identifier → local PDF for every recognisable file in ``directory``.

    Names are matched loosely on purpose: a hand-collected corpus has files like
    ``2605.18747.pdf``, ``2508.08322v1.pdf``, and ``code_as_agent_harness__2605.18747.pdf``.
    A file with no identifier in its name is skipped and logged — without one there is no
    way to get a title, and a paper indexed under a filename is not findable.
    """
    found: dict[str, Path] = {}
    for path in sorted(directory.glob("*.pdf")):
        match = _PDF_ID.search(path.stem)
        if match is None:
            _log.warning("skipping %s: no arXiv identifier in the filename", path.name)
            continue
        found.setdefault(match.group("id"), path)
    return found


async def _adopt_local(
    manifest: CorpusManifest, directory: Path
) -> tuple[list[ManifestEntry], int]:
    """Register local PDFs as a corpus, fetching their metadata from arXiv.

    Copies rather than moves or links: the corpus cache is derived state that a re-run may
    overwrite, and the source directory is the user's.
    """
    local = local_pdf_ids(directory)
    if not local:
        return [], 0

    papers = await fetch_by_ids(list(local))
    resolved = {paper.paper_id: paper for paper in papers}
    missing = sorted(set(local) - set(resolved))
    if missing:
        _log.warning("no arXiv metadata for %d file(s): %s", len(missing), missing)

    manifest.pdf_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for paper_id, source in local.items():
        paper = resolved.get(paper_id)
        if paper is None:
            continue
        entry = manifest.add(paper)
        destination = manifest.pdf_dir / f"{paper.versioned_id}.pdf"
        if not destination.exists():
            shutil.copyfile(source, destination)
        if not entry.reached("downloaded"):
            entry = manifest.advance(entry.key, "downloaded")
        entries.append(entry)
    manifest.save()
    return entries, len(missing)


async def _download(manifest: CorpusManifest, entries: list[ManifestEntry]) -> tuple[int, int]:
    """Download the PDFs of entries not past ``fetched``. Returns (downloaded, failed).

    Counts work actually done, not corpus size. A resumed run downloads nothing and must
    say so — an event claiming forty downloads on a run that made zero requests turns the
    log from a record into a guess.
    """
    pending = [entry for entry in entries if not entry.reached("downloaded")]
    if not pending:
        return 0, 0

    semaphore = asyncio.Semaphore(_DOWNLOAD_CONCURRENCY)
    failures = 0

    async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:

        async def one(entry: ManifestEntry) -> None:
            nonlocal failures
            async with semaphore:
                try:
                    await download_pdf(entry.paper, manifest.pdf_dir, client=client)
                except Exception as exc:  # noqa: BLE001 — recorded so the run can retry
                    _log.warning("download failed for %s: %s", entry.key, exc)
                    manifest.fail(entry.key, f"download: {exc}")
                    failures += 1
                    return
                manifest.advance(entry.key, "downloaded")

        await asyncio.gather(*(one(entry) for entry in pending))

    manifest.save()
    return len(pending) - failures, failures


def _parse(manifest: CorpusManifest, entries: list[ManifestEntry]) -> tuple[int, int]:
    """Extract PDFs to sections. Returns (parsed, degraded) for this run only.

    Synchronous and serial: PyMuPDF is CPU-bound, so threading it would contend rather
    than overlap. This is the slow stage, and the cached output is why a re-run is fast —
    which is also why the counts must exclude the papers it skipped.
    """
    parsed_count = 0
    degraded = 0
    for entry in entries:
        if entry.reached("parsed") and manifest.read_parsed(entry.key) is not None:
            continue
        if not entry.reached("downloaded"):
            continue

        pdf = manifest.pdf_dir / f"{entry.key}.pdf"
        parsed = parse_pdf(pdf, entry.paper)
        parsed_count += 1
        if parsed.degraded:
            degraded += 1
        manifest.write_parsed(entry.key, parsed)
        manifest.advance(
            entry.key,
            "parsed",
            parser=parsed.parser,
            error=parsed.diagnostic or "",
        )
    manifest.save()
    return parsed_count, degraded


def _chunks_for(manifest: CorpusManifest, entry: ManifestEntry) -> list[Chunk]:
    raw = manifest.read_parsed(entry.key)
    if raw is None:
        return []
    return chunk_document(ParsedDocument.model_validate(raw), entry.paper)


async def _embed_and_feed(
    manifest: CorpusManifest,
    entries: list[ManifestEntry],
    embedder: Embedder,
    index: VespaIndex,
) -> tuple[int, int, int]:
    """Embed and feed every parsed-but-unfed paper. Returns (chunks, fed, failed).

    One paper at a time: a paper's chunks are embedded and fed together so its manifest
    entry can be advanced only when its documents are actually in the index. Batching
    across papers would be faster and would make partial failure unattributable.
    """
    total_chunks = fed = failed = 0
    for entry in entries:
        if entry.reached("fed") or not entry.reached("parsed"):
            continue
        chunks = _chunks_for(manifest, entry)
        if not chunks:
            manifest.fail(entry.key, "no chunks produced")
            continue

        vectors = await embedder.embed_documents([embedding_input(chunk) for chunk in chunks])
        published = entry.paper.published
        report = await index.feed_chunks(
            [
                IndexedChunk(
                    chunk=chunk,
                    embedding=tuple(vector),
                    authors=entry.paper.authors,
                    categories=entry.paper.categories,
                    published=int(published.timestamp()) if published else 0,
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ]
        )
        total_chunks += len(chunks)
        fed += report.fed
        failed += report.failed
        if report.ok:
            manifest.advance(entry.key, "fed", chunk_count=len(chunks))
        else:
            manifest.fail(entry.key, f"feed: {report.errors[0] if report.errors else ''}")

    manifest.save()
    return total_chunks, fed, failed


async def ingest(
    deps: Deps,
    *,
    query: str = "",
    limit: int = 0,
    pdf_dir: Path | None = None,
    metadata_only: bool = False,
    session_id: str = "ingest",
) -> CorpusManifest:
    """Run the pipeline end to end against ``deps``' embedder and index.

    Two sources, same pipeline below them. ``query`` fetches a snapshot from arXiv;
    ``pdf_dir`` adopts PDFs already on disk, still resolving their metadata from arXiv so
    every paper keeps a readable title.

    ``metadata_only`` skips download and extraction and indexes abstracts alone — the cheap
    loop for iterating on ranking or on the evaluation set without waiting on PDFs. It has
    no meaning for a local corpus, where the PDFs are the reason for running.
    """
    manifest = CorpusManifest(corpus_root(deps.workspace)).load()

    if pdf_dir is not None:
        entries, unresolved = await _adopt_local(manifest, pdf_dir)
        await deps.bus.publish(
            CorpusSnapshotCreated(
                session_id=session_id,
                query=f"pdf_dir:{pdf_dir}",
                paper_count=len(entries),
            )
        )
        await deps.bus.publish(
            DocumentsFetched(session_id=session_id, downloaded=len(entries), failed=unresolved)
        )
        parsed, degraded = _parse(manifest, manifest.entries())
        await deps.bus.publish(
            DocumentsParsed(
                session_id=session_id,
                parser=PARSER,
                parser_version=PARSER_VERSION,
                parsed=parsed,
                degraded=degraded,
            )
        )
        return await _finish(deps, manifest, session_id)

    entries = await _fetch(manifest, query, limit)
    await deps.bus.publish(
        CorpusSnapshotCreated(session_id=session_id, query=query, paper_count=len(entries))
    )

    if metadata_only:
        for entry in entries:
            if entry.reached("parsed"):
                continue
            manifest.write_parsed(
                entry.key,
                ParsedDocument(
                    paper_id=entry.paper.paper_id,
                    version=entry.paper.version,
                    sections=(Section(path="Abstract", text=entry.paper.abstract),),
                    parser="metadata-only",
                    parser_version=PARSER_VERSION,
                ),
            )
            manifest.advance(entry.key, "parsed", parser="metadata-only")
        manifest.save()
    else:
        downloaded, failures = await _download(manifest, entries)
        await deps.bus.publish(
            DocumentsFetched(session_id=session_id, downloaded=downloaded, failed=failures)
        )
        parsed, degraded = _parse(manifest, manifest.entries())
        await deps.bus.publish(
            DocumentsParsed(
                session_id=session_id,
                parser=PARSER,
                parser_version=PARSER_VERSION,
                parsed=parsed,
                degraded=degraded,
            )
        )

    return await _finish(deps, manifest, session_id)


async def rebuild_index(deps: Deps, *, session_id: str = "rebuild-index") -> CorpusManifest:
    """Refeed a manually reset Vespa projection from cached parsed corpus documents."""
    manifest = CorpusManifest(corpus_root(deps.workspace)).load()
    fed_entries = [entry for entry in manifest.entries() if entry.stage == "fed"]
    if not fed_entries:
        raise ValueError(f"no fed corpus at {manifest.path}; ingest before rebuilding the index")
    missing_parsed = [entry.key for entry in fed_entries if manifest.read_parsed(entry.key) is None]
    if missing_parsed:
        raise ValueError(f"fed entries have no cached parsed document: {', '.join(missing_parsed)}")
    document_count = await deps.retrieval.index.document_count()
    if document_count:
        raise ValueError(
            f"Vespa projection must be empty before rebuilding the index; found {document_count} documents"
        )

    for entry in fed_entries:
        manifest.advance(
            entry.key,
            "parsed",
            chunk_count=entry.chunk_count,
            parser=entry.parser,
        )
    manifest.save()
    return await _finish(deps, manifest, session_id)


async def _finish(deps: Deps, manifest: CorpusManifest, session_id: str) -> CorpusManifest:
    """Embed and feed everything parsed-but-unfed, whatever brought it into the corpus."""
    try:
        chunks, fed, failed = await _embed_and_feed(
            manifest, manifest.entries(), deps.retrieval.embedder, deps.retrieval.index
        )
    except Exception as exc:
        await deps.bus.publish(
            VespaFeedFailed(session_id=session_id, error=f"{type(exc).__name__}: {exc}")
        )
        raise

    await deps.bus.publish(
        ChunksEmbedded(
            session_id=session_id,
            model=deps.retrieval.model_name,
            chunk_count=chunks,
        )
    )
    await deps.bus.publish(VespaFeedCompleted(session_id=session_id, fed=fed, failed=failed))
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ingestion and projection-rebuild options."""
    parser = argparse.ArgumentParser(description="Ingest an arXiv corpus into Vespa.")
    parser.add_argument("--query", default="cat:cs.IR", help="arXiv search query")
    parser.add_argument("--limit", type=int, default=100, help="papers to ingest")
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        help=(
            "ingest PDFs already on disk, named by arXiv id. Metadata is still resolved "
            "from arXiv so papers keep readable titles. Overrides --query."
        ),
    )
    parser.add_argument(
        "--metadata-only",
        action="store_true",
        help="index abstracts only; skip PDF download and extraction",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="refeed the cached corpus into an empty, manually reset Vespa projection",
    )
    return parser.parse_args(argv)


def main() -> None:
    """``corvid-harness-ingest`` — run ingestion or refeed a reset Vespa projection."""
    args = parse_args()
    if args.pdf_dir is not None and not args.pdf_dir.is_dir():
        raise SystemExit(f"not a directory: {args.pdf_dir}")
    if args.rebuild_index and (args.pdf_dir is not None or args.metadata_only):
        raise SystemExit("--rebuild-index cannot be combined with --pdf-dir or --metadata-only")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from ..deps import make_deps  # noqa: PLC0415 — CLI entry point only

    deps = make_deps(Path.cwd())
    if args.rebuild_index:
        manifest = asyncio.run(rebuild_index(deps))
    else:
        manifest = asyncio.run(
            ingest(
                deps,
                query=args.query,
                limit=args.limit,
                pdf_dir=args.pdf_dir,
                metadata_only=args.metadata_only,
            )
        )
    fed = sum(1 for entry in manifest.entries() if entry.reached("fed"))
    print(f"{fed}/{len(manifest.entries())} papers indexed — {manifest.path}")


__all__ = ["corpus_root", "ingest", "local_pdf_ids", "main", "parse_args", "rebuild_index"]
