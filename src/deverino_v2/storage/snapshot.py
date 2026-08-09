"""SQL-backed snapshot store — the restart seam for durable projections.

Dialect-portable (SQLite for tests, Postgres for prod). Implements
:class:`~deverino_v2.blackboard.SnapshotStore` over the ``projection_snapshots``
table. A projection persists ``(name, last_offset, snapshot)`` on a batch
boundary (resolved decision #2); on startup it loads the snapshot and replays
``store.read(last_offset + 1)``.

The upsert is a portable select-then-update/insert (not a dialect-specific
``ON CONFLICT``), so the same code runs on SQLite and Postgres. Snapshots are
low-volume (a handful of projections), so the extra round-trip is negligible.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .models import ProjectionSnapshotRow


class SqlSnapshotStore:
    """``(name, last_offset, snapshot)`` persistence in a SQL store."""

    def __init__(self, sessionmaker: async_sessionmaker[AsyncSession]) -> None:
        self._sm = sessionmaker

    async def load(self, name: str) -> tuple[int, Any] | None:
        async with self._sm() as session:
            stmt = select(ProjectionSnapshotRow).where(ProjectionSnapshotRow.name == name)
            row = (await session.execute(stmt)).scalar_one_or_none()
        if row is None:
            return None
        return (row.last_offset, row.snapshot)

    async def save(self, name: str, last_offset: int, snapshot: Any) -> None:
        async with self._sm() as session:
            stmt = select(ProjectionSnapshotRow).where(ProjectionSnapshotRow.name == name)
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                session.add(
                    ProjectionSnapshotRow(
                        name=name, last_offset=last_offset, snapshot=snapshot
                    )
                )
            else:
                row.last_offset = last_offset
                row.snapshot = snapshot
            await session.commit()


__all__ = ["SqlSnapshotStore"]
