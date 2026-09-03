"""The arXiv corpus: acquisition, extraction, and chunking.

Domain infrastructure sitting *beside* the agent harness, not inside the event spine. The
handover (``docs/handover/vespa-handover.md``) is explicit that bulk document content and
vectors stay in focused repositories while the event log carries only small lifecycle
signals; this package owns the former.

Pipeline order: :mod:`arxiv` fetches metadata and PDFs → :mod:`parsing` extracts sections
with PyMuPDF → :mod:`chunking` produces the units that get embedded and fed →
:mod:`manifest` records how far each paper got so a re-run resumes. :mod:`ingest` drives
the whole thing and is runnable without the agent, which is a hard constraint from the
handover: ingestion is deterministic Python, and skills are only adapters over it.
"""

from __future__ import annotations

from .chunking import CHUNKING_VERSION, chunk_document, embedding_input, split_text
from .design_docs import (
    DOC_CHUNKING_VERSION,
    DOC_PARSER_VERSION,
    DesignDocMetadata,
    DocChunk,
    chunk_design_doc,
    doc_embedding_input,
    read_design_docs,
)
from .manifest import CorpusManifest, ManifestEntry
from .models import Chunk, PaperMetadata, ParsedDocument, Section
from .parsing import PARSER_VERSION, parse_pdf

__all__ = [
    "CHUNKING_VERSION",
    "DOC_CHUNKING_VERSION",
    "DOC_PARSER_VERSION",
    "PARSER_VERSION",
    "Chunk",
    "CorpusManifest",
    "DesignDocMetadata",
    "DocChunk",
    "ManifestEntry",
    "PaperMetadata",
    "ParsedDocument",
    "Section",
    "chunk_design_doc",
    "chunk_document",
    "doc_embedding_input",
    "embedding_input",
    "parse_pdf",
    "read_design_docs",
    "split_text",
]
