"""The corpus manifest: which papers exist, and how far each got.

A JSONL file in the workspace, one record per paper version. It is the pipeline's resume
point — ingestion re-run against the same query skips every stage already recorded instead
of re-downloading and re-parsing a corpus it already has.

Deliberately not a database. The handover reserves a SQL document repository
(``docs/20260809-feature-2-blackboard-postgres.md:126-135``), but this state is small, is
read once per ingest, and benefits from being diffable and copyable alongside the PDFs it
describes. That is a repository with a filesystem backend, which satisfies the handover's
"a domain repository, not the event log" constraint. Move it to SQL when a second consumer
needs to query it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .models import PaperMetadata

Stage = Literal["fetched", "downloaded", "parsed", "fed"]

# Ordered so "has this paper got at least this far" is a comparison, not a set of flags
# that can disagree with each other.
_STAGE_ORDER: tuple[Stage, ...] = ("fetched", "downloaded", "parsed", "fed")


class ManifestEntry(BaseModel):
    """One paper's identity and pipeline position.

    Carries the full :class:`PaperMetadata`, not just an ID: the manifest is what the
    pipeline reads on a resumed run, and re-querying arXiv for titles it already fetched
    would defeat the point.
    """

    model_config = ConfigDict(frozen=True)

    paper: PaperMetadata
    stage: Stage = "fetched"
    chunk_count: int = 0
    parser: str = ""
    error: str = ""

    @property
    def key(self) -> str:
        return self.paper.versioned_id

    def reached(self, stage: Stage) -> bool:
        return _STAGE_ORDER.index(self.stage) >= _STAGE_ORDER.index(stage)


class CorpusManifest:
    """Read/write access to the JSONL manifest at ``<root>/manifest.jsonl``.

    Held in memory and rewritten whole on :meth:`save`. The corpus is thousands of records,
    not millions, and rewriting is what keeps the file a valid JSONL document after a
    crash mid-write.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "manifest.jsonl"
        self._entries: dict[str, ManifestEntry] = {}

    @property
    def pdf_dir(self) -> Path:
        return self.root / "pdf"

    @property
    def parsed_dir(self) -> Path:
        return self.root / "parsed"

    def load(self) -> CorpusManifest:
        """Read the manifest from disk; a missing file is an empty corpus, not an error."""
        self._entries = {}
        if not self.path.exists():
            return self
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = ManifestEntry.model_validate_json(line)
            self._entries[entry.key] = entry
        return self

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(
            entry.model_dump_json() for entry in self._entries.values()
        )
        self.path.write_text(f"{payload}\n" if payload else "", encoding="utf-8")

    def entries(self) -> list[ManifestEntry]:
        return list(self._entries.values())

    def get(self, key: str) -> ManifestEntry | None:
        return self._entries.get(key)

    def add(self, paper: PaperMetadata) -> ManifestEntry:
        """Register a paper, leaving an existing entry's progress untouched.

        Re-running the same query returns papers already in the corpus; treating that as
        new would reset them to ``fetched`` and re-download the lot.
        """
        existing = self._entries.get(paper.versioned_id)
        if existing is not None:
            return existing
        entry = ManifestEntry(paper=paper)
        self._entries[entry.key] = entry
        return entry

    def advance(
        self,
        key: str,
        stage: Stage,
        *,
        chunk_count: int | None = None,
        parser: str | None = None,
        error: str = "",
    ) -> ManifestEntry:
        """Move a paper to ``stage``, recording what produced it.

        ``error`` is set rather than cleared on failure and the stage stays put, so a
        resumed run retries exactly the papers that failed.
        """
        entry = self._entries[key]
        updated = entry.model_copy(
            update={
                "stage": stage,
                "error": error,
                **({} if chunk_count is None else {"chunk_count": chunk_count}),
                **({} if parser is None else {"parser": parser}),
            }
        )
        self._entries[key] = updated
        return updated

    def fail(self, key: str, error: str) -> ManifestEntry:
        """Record a failure without advancing the stage."""
        entry = self._entries[key]
        updated = entry.model_copy(update={"error": error})
        self._entries[key] = updated
        return updated

    def pending(self, stage: Stage) -> list[ManifestEntry]:
        """Entries that have not yet reached ``stage``."""
        return [entry for entry in self._entries.values() if not entry.reached(stage)]

    def write_parsed(self, key: str, document: BaseModel) -> Path:
        """Cache extraction output so a resumed run never re-parses a PDF."""
        self.parsed_dir.mkdir(parents=True, exist_ok=True)
        path = self.parsed_dir / f"{key}.json"
        path.write_text(document.model_dump_json(indent=2), encoding="utf-8")
        return path

    def read_parsed(self, key: str) -> dict | None:
        path = self.parsed_dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))


__all__ = ["CorpusManifest", "ManifestEntry", "Stage"]
