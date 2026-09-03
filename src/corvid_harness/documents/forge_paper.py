"""Index a local non-arXiv PDF by forging arXiv metadata.

The existing pipeline expects an arXiv identifier in the filename and resolves
metadata from arXiv. For a paper that was never submitted to arXiv — or for a
preprint whose PDF we have but whose metadata we want to supply directly —
this module patches the acquisition stage so the rest of the pipeline
(parse → chunk → embed → feed) runs unchanged.

Usage::

    uv run corvid-harness-forge-paper paper.pdf \\
        --paper-id "9999.99999" --version 1 \\
        --title "A Programming Paradigm for Spatiotemporal Composability" \\
        --authors "Yifan Shi" "Wei Zhang" "Tianyi Cui" \\
        --categories "cs.PL" "cs.SE"

``--paper-id`` must match the arXiv pattern ``XXXX.XXXXX`` so that
``local_pdf_ids()``, ``search_papers``, ``read_paper``, and ``paper_memory``
all accept it. The version is appended internally to form the versioned id
(e.g. ``9999.99999v1``).

If ``--title`` is omitted it is read from the PDF's embedded metadata. If
``--authors`` is omitted the PDF metadata ``author`` field is used. The abstract
defaults to empty — supply it with ``--abstract`` or leave it out.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

from .ingest import ingest, local_pdf_ids
from .manifest import CorpusManifest
from .models import PaperMetadata

_log = logging.getLogger(__name__)


def _extract_pdf_metadata(path: Path) -> dict[str, str | None]:
    """Read PDF metadata (title, author) via PyMuPDF without a full parse."""
    import pymupdf  # noqa: PLC0415 — heavy import, only on this path

    doc = pymupdf.open(str(path))
    meta = doc.metadata
    doc.close()
    return {
        "title": meta.get("title") or None,
        "author": meta.get("author") or None,
    }


def forge_paper_metadata(
    *,
    paper_id: str,
    version: int,
    title: str,
    authors: tuple[str, ...] = (),
    categories: tuple[str, ...] = (),
    abstract: str = "",
    published: datetime | None = None,
) -> PaperMetadata:
    """Build a :class:`PaperMetadata` from supplied values.

    Validated by Pydantic on construction, so a missing title or a malformed
    paper_id fails here rather than halfway through the pipeline.
    """
    return PaperMetadata(
        paper_id=paper_id,
        version=version,
        title=title,
        authors=authors,
        categories=categories,
        abstract=abstract,
        published=published or datetime.now(UTC),
    )


async def index_paper(
    workspace: Path,
    pdf_source: Path,
    metadata: PaperMetadata,
) -> CorpusManifest:
    """Copy the PDF under the forged id and run the standard pipeline.

    Patching strategy: ``ingest(pdf_dir=path)`` calls ``_adopt_local()``, which
    calls ``fetch_by_ids()`` (imported from ``.arxiv``) to resolve arXiv metadata.
    We replace that function at the module level so it returns our forged metadata
    instead of hitting arXiv.
    """
    from . import ingest as ingest_module  # noqa: PLC0415 — late import to avoid
    # circularity when this module is imported from __init__.py

    # Stage 1 — stage the PDF where local_pdf_ids can find it.
    staging = workspace / "_forge_staging"
    staging.mkdir(parents=True, exist_ok=True)
    forged_name = f"{metadata.paper_id}.pdf"
    dest = staging / forged_name
    shutil.copyfile(pdf_source, dest)

    # Verify the regex will match before touching anything else.
    found = local_pdf_ids(staging)
    if metadata.paper_id not in found:
        shutil.rmtree(staging, ignore_errors=True)
        raise ValueError(
            f"forged paper_id {metadata.paper_id!r} does not match "
            f"arXiv identifier regex; try a pattern like 9999.99999"
        )

    # Stage 2 — patch fetch_by_ids to return our forged metadata.
    async def _forged_fetch_by_ids(ids, *, client=None):
        return [metadata]

    ingest_module.fetch_by_ids = _forged_fetch_by_ids  # type: ignore[assignment]

    # Stage 3 — run the standard ingestion pipeline. This connects to the real
    # embedder and Vespa if they are available, or to fakes if the test deps say
    # so. The pipeline is deterministic: re-running the same forge against the
    # same workspace is a no-op (the manifest entry already says "fed").
    from ..deps import make_deps  # noqa: PLC0415

    deps = make_deps(workspace)
    manifest = await ingest(deps, pdf_dir=staging)

    # Clean up the staging directory — the PDF was already copied into the
    # corpus by _adopt_local.
    shutil.rmtree(staging, ignore_errors=True)
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse forge-paper arguments."""
    parser = argparse.ArgumentParser(
        description="Index a non-arXiv PDF by forging arXiv metadata."
    )
    parser.add_argument("pdf", type=Path, help="path to the PDF file")
    parser.add_argument(
        "--paper-id",
        required=True,
        help="forged arXiv id, e.g. 9999.99999 (must match XXXX.XXXXX pattern)",
    )
    parser.add_argument("--version", type=int, default=1, help="version number (default: 1)")
    parser.add_argument("--title", help="paper title (default: from PDF metadata)")
    parser.add_argument("--authors", nargs="*", default=[], help="author names")
    parser.add_argument(
        "--categories", nargs="*", default=[], help="category tags, e.g. cs.PL cs.SE"
    )
    parser.add_argument("--abstract", help="abstract text")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="workspace root (default: current directory)",
    )
    return parser.parse_args(argv)


def main() -> None:
    """``corvid-harness-forge-paper`` — index a non-arXiv PDF."""
    args = parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if not args.pdf.is_file():
        raise SystemExit(f"not a file: {args.pdf}")

    pdf_meta = _extract_pdf_metadata(args.pdf)
    title = args.title or pdf_meta.get("title") or args.pdf.stem
    author_str = pdf_meta.get("author")
    authors = tuple(args.authors) if args.authors else (
        tuple(a.strip() for a in author_str.split(",")) if author_str else ()
    )
    abstract = args.abstract or ""

    metadata = forge_paper_metadata(
        paper_id=args.paper_id,
        version=args.version,
        title=title,
        authors=authors,
        categories=tuple(args.categories),
        abstract=abstract,
    )

    manifest = asyncio.run(index_paper(args.workspace, args.pdf, metadata))

    fed = sum(1 for entry in manifest.entries() if entry.reached("fed"))
    print(f"{fed}/{len(manifest.entries())} papers indexed — {manifest.path}")


if __name__ == "__main__":
    main()