"""Section-aware chunking: the transformation between parsed papers and embeddings.

One chunk per section, splitting a section that exceeds the size ceiling on paragraph
boundaries so a chunk never begins mid-sentence. The section path survives the split, so
every piece of a long Method section still knows it is the Method section.

The three constants below are calibration points, not settled values. Retrieval quality
moves with chunk size and overlap, and the only honest way to set them is to run the
evaluation harness and look. They are named and grouped here so tuning is one edit.

:data:`CHUNKING_VERSION` is recorded on every chunk. Changing any constant here changes
chunk boundaries, which invalidates every embedding already in Vespa — bump it, and the
mismatch becomes visible instead of silently degrading retrieval.
"""

from __future__ import annotations

from .models import Chunk, PaperMetadata, ParsedDocument

CHUNKING_VERSION = "2"
# Character budget per chunk, roughly four characters per token — about 600 tokens, small
# enough that a hit points at a specific claim rather than a whole section.
MAX_CHUNK_CHARS = 2400
# Tail of the previous chunk repeated at the head of the next, so a claim split across the
# boundary still appears whole in one of them.
OVERLAP_CHARS = 200
# Below this a trailing fragment is folded into the previous chunk instead of standing
# alone; a 50-character chunk embeds to noise.
MIN_CHUNK_CHARS = 200


def embedding_input(chunk: Chunk) -> str:
    """The text actually embedded for a chunk.

    Title and section travel with the content because a bare paragraph is ambiguous out of
    context — the same sentence means different things in Related Work and in Results. The
    template is part of the embedding contract: changing it invalidates stored vectors, so
    it lives behind :data:`CHUNKING_VERSION` like the boundaries do.
    """
    return f"Title: {chunk.title}\nSection: {chunk.section_path}\nContent: {chunk.text}"


def _split(text: str) -> list[str]:
    """Break an oversized section into overlapping pieces at paragraph boundaries."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]

    pieces: list[str] = []
    current = ""
    for paragraph in text.split("\n\n"):
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= MAX_CHUNK_CHARS or not current:
            current = candidate
            continue
        pieces.append(current)
        current = f"{current[-OVERLAP_CHARS:]}\n\n{paragraph}"

    if current:
        # A short tail joins the previous piece rather than becoming its own weak chunk.
        if pieces and len(current) < MIN_CHUNK_CHARS:
            pieces[-1] = f"{pieces[-1]}\n\n{current}"
        else:
            pieces.append(current)
    return pieces


def chunk_document(parsed: ParsedDocument, paper: PaperMetadata) -> list[Chunk]:
    """Turn a parsed paper into retrievable chunks, ordered as the paper reads.

    ``ordinal`` is assigned across the whole document rather than per section, so
    ``chunk_id`` is stable and the feed is idempotent: re-ingesting the same paper
    overwrites the same Vespa documents instead of accumulating duplicates.
    """
    chunks: list[Chunk] = []
    for section in parsed.sections:
        for piece in _split(section.text):
            if not piece.strip():
                continue
            ordinal = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{paper.versioned_id}#{ordinal}",
                    paper_id=paper.paper_id,
                    version=paper.version,
                    ordinal=ordinal,
                    title=paper.title,
                    section_path=section.path,
                    text=piece.replace("\ufffe", "\ufffd").replace("\uffff", "\ufffd"),
                    chunking_version=CHUNKING_VERSION,
                    parser_version=parsed.parser_version,
                )
            )
    return chunks


__all__ = [
    "CHUNKING_VERSION",
    "MAX_CHUNK_CHARS",
    "MIN_CHUNK_CHARS",
    "OVERLAP_CHARS",
    "chunk_document",
    "embedding_input",
]
