"""Which corpus a Vespa query addresses.

The index, the query builder, and the result models must agree on three things: the Vespa
document type, the field the grouping clause keys on, and the model a group node parses into.
They travel together so :class:`~corvid_harness.vespa.client.HttpVespaIndex` stays corpus-neutral
without three loose constructor arguments that could disagree with each other.

A frozen slotted dataclass rather than Pydantic: this is in-process wiring that crosses no
serialization boundary, per this repo's split between validated records and wiring types.

Adding a corpus is a constant here plus a schema. It is not a second client, a second service,
or a second event family. See
``docs/superpowers/specs/2026-08-22-design-doc-retrieval-design.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Self

from .models import DocResult, PaperResult, RankProfile


class GroupParser(Protocol):
    """A result model buildable from one node of Vespa's grouping tree."""

    @classmethod
    def from_group(
        cls, group: dict[str, Any], *, rank_profile: RankProfile, id_field: str
    ) -> Self: ...


class Filters(Protocol):
    """Metadata restrictions that render their own YQL fragments.

    The fragments belong to the filter model because the field names they reference belong to
    a corpus, and the client no longer knows which one it is querying.
    """

    def clauses(self) -> tuple[str, ...]: ...


class FeedDocument(Protocol):
    """A document ready for ``/document/v1``: a derived id and a fields body."""

    @property
    def document_id(self) -> str: ...

    def to_fields(self) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class CorpusSpec[R: GroupParser]:
    """One addressable corpus in the index."""

    document_type: str
    id_field: str
    result: type[R]


PAPERS: CorpusSpec[PaperResult] = CorpusSpec("paper_chunk", "paper_id", PaperResult)
DESIGN_DOCS: CorpusSpec[DocResult] = CorpusSpec("design_doc", "doc_id", DocResult)

__all__ = [
    "DESIGN_DOCS",
    "PAPERS",
    "CorpusSpec",
    "FeedDocument",
    "Filters",
    "GroupParser",
]
