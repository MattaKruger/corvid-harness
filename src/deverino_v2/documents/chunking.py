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


def _units(text: str, *, fences: bool) -> list[str]:
    """The indivisible pieces a section is assembled from.

    Paragraphs, except that a fenced code block is one unit however long it is. Splitting
    mid-fence produces two chunks that each look like broken code, and the unbalanced fence
    also breaks any renderer downstream.
    """
    if not fences:
        return text.split("\n\n")

    units: list[str] = []
    buffer: list[str] = []
    in_fence = False
    for paragraph in text.split("\n\n"):
        buffer.append(paragraph)
        # An odd marker count flips the state; a paragraph holding a whole ```...``` block
        # has an even count and closes itself.
        if paragraph.count("```") % 2:
            in_fence = not in_fence
        if not in_fence:
            units.append("\n\n".join(buffer))
            buffer = []
    if buffer:
        # An unterminated fence: emit what is left rather than dropping it.
        units.append("\n\n".join(buffer))
    return units


def split_text(text: str, *, fences: bool = False) -> list[str]:
    """Break an oversized section into overlapping pieces at paragraph boundaries.

    ``fences=True`` treats a fenced code block as indivisible, which markdown design
    documents need and PDF-extracted papers do not. Defaulted off so paper chunk boundaries
    do not move and :data:`CHUNKING_VERSION` does not have to be bumped.
    """
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]

    pieces: list[str] = []
    current = ""
    for unit in _units(text, fences=fences):
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= MAX_CHUNK_CHARS or not current:
            current = candidate
            continue
        pieces.append(current)
        tail = current[-OVERLAP_CHARS:]
        # The overlap is a raw character slice, so it can cut a fence open. Dropped rather
        # than carried in that case: losing 200 characters of repeated context costs less
        # than a chunk whose code block never closes.
        if fences and tail.count("```") % 2:
            tail = ""
        current = f"{tail}\n\n{unit}" if tail else unit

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
        for piece in split_text(section.text):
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
    "split_text",
]
