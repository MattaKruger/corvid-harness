"""Feature 2 — the SQL-backed blackboard (storage layer).

Dialect-portable: SQLite for tests (via ``aiosqlite``), Postgres for prod (via
``asyncpg`` + docker). Selected by ``make_deps`` when ``settings.database_url``
is set. Satisfies the same Protocols as the in-memory implementation in
:mod:`deverino_v2.blackboard`:

- :class:`SqlEventStore` implements :class:`~deverino_v2.blackboard.EventStoreProtocol`.
- :class:`SqlSnapshotStore` implements :class:`~deverino_v2.blackboard.SnapshotStore`.
- :class:`SqlBlackboard` is the facade (same shape as
  :class:`~deverino_v2.blackboard.InMemoryBlackboard`).

SQLAlchemy 2.0 async + Alembic (resolved decision #1). Schema is owned by Alembic
migrations (``migrations/``, Postgres prod) or ``Base.metadata.create_all``
(SQLite tests); the models here are the ORM mapping.
"""

from __future__ import annotations

from .event_store import SqlEventStore
from .models import Base
from .snapshot import SqlSnapshotStore
from .sql_blackboard import SqlBlackboard

__all__ = [
    "Base",
    "SqlBlackboard",
    "SqlEventStore",
    "SqlSnapshotStore",
]
