"""Create the durable event log.

Revision ID: 0001_feature_2a
Revises:
Create Date: 2026-08-09
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001_feature_2a"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    position = op.create_table(
        "event_log_position",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=False),
        sa.Column("last_offset", sa.BigInteger(), nullable=False),
        sa.CheckConstraint("id = 1", name="ck_event_log_position_singleton"),
    )
    op.bulk_insert(position, [{"id": 1, "last_offset": -1}])
    op.create_table(
        "events",
        sa.Column("offset", sa.BigInteger(), primary_key=True, autoincrement=False),
        sa.Column("type", sa.String(length=64), nullable=False),
        sa.Column(
            "event_id",
            postgresql.UUID(as_uuid=True),
            nullable=False,
            unique=True,
        ),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
    )
    op.create_index("ix_events_type", "events", ["type"])
    op.create_index("ix_events_session_id", "events", ["session_id"])


def downgrade() -> None:
    op.drop_index("ix_events_session_id", table_name="events")
    op.drop_index("ix_events_type", table_name="events")
    op.drop_table("events")
    op.drop_table("event_log_position")
