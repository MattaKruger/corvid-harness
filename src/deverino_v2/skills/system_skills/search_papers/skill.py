"""search_papers — retrieve from the indexed arXiv corpus.

A formatting adapter, and deliberately nothing more. Every decision that matters — which
rank profile a mode maps to, when a query gets embedded, how chunks group into papers —
belongs to :class:`deverino_v2.retrieval.RetrievalService`, which runs identically with no
agent in the process. The handover requires retrieval be a service before it is a skill
(``docs/handover/vespa-handover.md:365, :484``); this file is what "thin adapter" means.

Rendering is where the skill earns its place. The model sees titles, authors, and the
passages that actually matched, because a list of ``arXiv:2301.01234`` identifiers is not
something a reader or a model can reason about.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from deverino_v2.skills import SkillContext
from deverino_v2.vespa.models import PaperResult, QueryFilters, RankProfile

_log = logging.getLogger(__name__)

_MODES: tuple[RankProfile, ...] = ("hybrid", "dense", "bm25")
_DEFAULT_TOP_K = 5
_MAX_TOP_K = 20
# Passages shown per paper. More than a couple is scroll, not evidence.
_PASSAGES_PER_PAPER = 2
_PASSAGE_CHARS = 400

# The index stores the bare id in ``paper_id`` and the version beside it in ``version``
# (``vespa/app/schemas/paper_chunk.sd:9-19``), but every id the model has seen is versioned:
# results render ``arXiv:2605.19337v1`` and ``read_paper`` requires that form. Passing one
# through unchanged matched nothing at all, so the version is stripped here, at the boundary
# where a model-supplied id arrives.
_VERSION_SUFFIX = re.compile(r"v\d+$")


def _render(paper: PaperResult) -> str:
    authors = ", ".join(paper.authors[:4])
    if len(paper.authors) > 4:
        authors += " et al."
    categories = ", ".join(paper.categories[:3])
    header = f"{paper.title}\n  {authors} — arXiv:{paper.versioned_id}"
    if categories:
        header += f" [{categories}]"
    header += f" · score {paper.relevance:.3f}"

    passages = [
        f"  · {hit.section_path}: {hit.text[:_PASSAGE_CHARS].strip()}"
        for hit in paper.hits[:_PASSAGES_PER_PAPER]
        if hit.text.strip()
    ]
    return "\n".join([header, *passages])


async def execute(ctx: SkillContext, arguments: dict[str, Any]) -> str:
    """Search the corpus and render the results for the model."""
    query = str(arguments.get("query") or "").strip()
    if not query:
        msg = "search_papers requires query"
        raise ValueError(msg)

    raw_mode = str(arguments.get("mode") or "hybrid")
    if raw_mode not in _MODES:
        msg = f"unknown mode {raw_mode!r}; expected one of {', '.join(_MODES)}"
        raise ValueError(msg)
    # Model output is untrusted until validated; the membership check above is that
    # validation, so narrowing to the rank-profile literal here is sound.
    mode = raw_mode

    top_k = min(int(arguments.get("top_k") or _DEFAULT_TOP_K), _MAX_TOP_K)
    categories = tuple(str(item) for item in arguments.get("categories") or ())
    # ponytail: the version is dropped, not filtered on. The corpus holds one version per
    # paper, and a hit renders its own versioned id, so a scoped search that crossed versions
    # would say so. Add `version` to the clause if a second version is ever ingested.
    paper_ids = tuple(
        _VERSION_SUFFIX.sub("", str(item)) for item in arguments.get("paper_ids") or ()
    )
    filters = (
        QueryFilters(categories=categories, paper_ids=paper_ids)
        if categories or paper_ids
        else None
    )

    try:
        papers = await ctx.retrieval.search(
            query, mode=mode, filters=filters, top_k=top_k
        )
    except Exception as exc:  # noqa: BLE001 — an unreachable index is an answer, not a crash
        _log.warning("search_papers failed for %r: %s", query, exc)
        return (
            f"The paper index could not be reached ({type(exc).__name__}: {exc}). "
            "Run `docker compose up -d vespa` and `deverino-ingest` if the corpus has "
            "not been built."
        )

    if not papers:
        return (
            f"No papers in the corpus match {query!r}. The corpus is a fixed snapshot of "
            "what was ingested — this means the corpus lacks coverage, not that no such "
            "work exists."
        )

    body = "\n\n".join(_render(paper) for paper in papers)
    header = f"{len(papers)} paper(s) for {query!r} ({mode} ranking):"
    if mode != "bm25":
        # Nearest-neighbour search always returns its k nearest documents, so a query the
        # corpus does not cover comes back full of weak matches rather than empty. Said
        # here rather than cut off at a threshold: the scores are visible, and picking a
        # floor would be a guess dressed up as a filter.
        header += (
            "\n(Vector ranking always returns the nearest documents — a low score means"
            " the corpus does not cover the query, not that the paper answers it.)"
        )
    return f"{header}\n\n{body}"


__all__ = ["execute"]
