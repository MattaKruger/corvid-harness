"""read_paper — read a paper the corpus already holds, section by section.

The two things ingestion writes are the two things this reads: the manifest entry (title,
abstract, categories) and the cached :class:`ParsedDocument` under ``<corpus>/parsed/``. No
embedder, no Vespa, no network. The paper on disk is the evidence and the index is only how it
was found, so this keeps answering while the index is down.

Two steps, the shape ``read_skill`` already establishes: a listing that names the addressable
parts, then a call that fetches one. Corpus papers run 12k to 203k characters over 3 to 107
sections, so the whole thing does not fit in a tool return.

Paths are rendered, not stored. ``drop_shared_root`` (``documents/parsing.py:84``) bails
whenever any section path lacks a ``" > "``, which is 85 of the 87 corpus papers, so the
paper's own title survives as a prefix on every other path. Repairing the parser would change
``section_path``, which feeds ``embedding_input`` (``documents/chunking.py:40``), and
invalidate embeddings already in the index. See
``docs/20260815-paper-to-implementation-workflow.md`` §4.2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deverino_v2.documents.ingest import corpus_root
from deverino_v2.documents.manifest import CorpusManifest, ManifestEntry
from deverino_v2.documents.models import ParsedDocument
from deverino_v2.skills import SkillContext

_OUTLINE_HINT = "call read_paper again with `section=` to read one"

# One section, capped. The largest section in the local corpus is 96,562 characters, roughly
# 24k tokens in a single tool return, and 97.3% of sections are under this. `_MAX_PAYLOAD`
# (`events/base.py:27`) does not cover it: that truncates what reaches the event log, and the
# model still receives the whole string.
_SECTION_CHARS = 8_000


def _resolve_entry(
    manifest: CorpusManifest, raw: str
) -> tuple[ManifestEntry | None, tuple[str, ...]]:
    """Resolve a versioned or bare arXiv id. Returns ``(entry, ambiguous_keys)``.

    A model supplies a bare id most of the time, so rejecting one would reject the common
    case. The traceability §5 step 2 asks for is met by the reply stating the version it read.
    """
    entry = manifest.get(raw)
    if entry is not None:
        return entry, ()
    matches = [e for e in manifest.entries() if e.paper.paper_id == raw]
    if len(matches) == 1:
        return matches[0], ()
    return None, tuple(sorted(e.key for e in matches))


def _rendered_paths(document: ParsedDocument) -> list[str]:
    """The addressable path per section: shared root stripped, repeats disambiguated.

    The rendered paths are the address space, so they have to be unique. 85 sections across 8
    corpus papers repeat a path (``}`` six times in ``2605.01920v1``, ``Base prompt:`` ten
    times in ``2605.10516v1``); without the suffix each of them answers an exact-path call
    with a candidate list whose every candidate does the same, and the section is unreachable.
    """
    paths = [section.path for section in document.sections]
    roots = {path.split(" > ", 1)[0] for path in paths}
    if len(roots) == 1 and len(paths) >= 2:
        paths = [
            path.split(" > ", 1)[1] if " > " in path else "Front Matter" for path in paths
        ]
    seen: dict[str, int] = {}
    rendered: list[str] = []
    for path in paths:
        seen[path] = seen.get(path, 0) + 1
        rendered.append(path if seen[path] == 1 else f"{path} ({seen[path]})")
    return rendered


def _match_section(paths: Sequence[str], wanted: str) -> list[int]:
    """Exact path first, then case-insensitive suffix on the rendered path.

    Exact wins outright so a path that is also the tail of a longer one stays addressable.
    Ordinals were measured and rejected: fewer than half the corpus's section leaves carry a
    numeric label, so ``"3.1"`` is unavailable in most papers.
    """
    exact = [i for i, path in enumerate(paths) if path == wanted]
    if exact:
        return exact
    needle = wanted.casefold()
    return [i for i, path in enumerate(paths) if path.casefold().endswith(needle)]


def _listing(
    document: ParsedDocument, paths: Sequence[str], indices: Sequence[int]
) -> str:
    """One line per section: the addressable path and its size.

    Shared by the outline, the no-match reply, and the ambiguous reply, so a reply that lists
    candidates is directly usable as the next call's argument.
    """
    return "\n".join(
        f"  {paths[i]}  ({len(document.sections[i].text):,} chars)" for i in indices
    )


def _header(entry: ManifestEntry) -> str:
    categories = ", ".join(entry.paper.categories[:3])
    header = f"{entry.paper.title}\n  arXiv:{entry.key}"
    if categories:
        header += f" [{categories}]"
    return header


def _outline(entry: ManifestEntry, document: ParsedDocument, paths: Sequence[str]) -> str:
    total = sum(len(section.text) for section in document.sections)
    lines = [f"{_header(entry)} · {len(paths)} sections · {total:,} chars"]
    if document.diagnostic is not None:
        # One line, and no branching beyond it. No paper in the corpus carries a diagnostic,
        # so the branch that matters is the per-section counts below: a parse that failed
        # structurally shows up there as one section holding most of the text.
        lines.append(f"  parse diagnostic: {document.diagnostic}")
    if entry.paper.abstract:
        lines.append(f"\n{entry.paper.abstract}")
    lines.append(f"\nSections ({_OUTLINE_HINT}):")
    lines.append(_listing(document, paths, range(len(paths))))
    return "\n".join(lines)


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Return a paper's outline, or one of its sections."""
    paper_id = str(arguments.get("paper_id") or "").strip()
    if not paper_id:
        msg = "read_paper requires paper_id"
        raise ValueError(msg)

    manifest = CorpusManifest(corpus_root(ctx.workspace)).load()
    entry, versions = _resolve_entry(manifest, paper_id)
    if versions:
        listed = "\n".join(f"  {key}" for key in versions)
        return (
            f"read_paper: {paper_id} is in the corpus under more than one version. Pass one "
            f"of these exactly:\n{listed}"
        )
    if entry is None:
        return (
            f"read_paper: {paper_id} is not in the corpus ({len(manifest.entries())} "
            "papers). Find papers with search_papers; the corpus is a fixed snapshot of what "
            "was ingested."
        )

    raw = manifest.read_parsed(entry.key)
    if raw is None:
        return (
            f"read_paper: no parsed text cached for arXiv:{entry.key} (stage: {entry.stage})."
            " Run `deverino-ingest` to parse it, or use search_papers with "
            f'paper_ids=["{entry.key}"] for whatever is indexed.'
        )
    document = ParsedDocument.model_validate(raw)
    paths = _rendered_paths(document)

    wanted = str(arguments.get("section") or "").strip()
    if not wanted:
        return _outline(entry, document, paths)

    matches = _match_section(paths, wanted)
    if not matches:
        listing = _listing(document, paths, range(len(paths)))
        return (
            f"read_paper: no section of arXiv:{entry.key} matches {wanted!r}. "
            f"Sections ({_OUTLINE_HINT}):\n{listing}"
        )
    if len(matches) > 1:
        return (
            f"read_paper: {wanted!r} matches more than one section of arXiv:{entry.key}. "
            f"Pass one of these paths exactly:\n{_listing(document, paths, matches)}"
        )

    index = matches[0]
    body = document.sections[index].text
    if len(body) > _SECTION_CHARS:
        body = (
            f"{body[:_SECTION_CHARS]}\n\n[truncated at {_SECTION_CHARS:,} of {len(body):,} "
            f'characters. Use search_papers with paper_ids=["{entry.key}"] to reach the rest '
            "of this section.]"
        )
    return f"{_header(entry)}\n\n{paths[index]}\n\n{body}"


__all__ = ["execute"]
