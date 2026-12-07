"""Append-only football research evidence."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "research",
        sa.Column("key", sa.String(160), primary_key=True),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("data", JSONB, nullable=False),
        schema="football",
    )
    op.create_index("ix_football_research_kind", "research", ["kind"], schema="football")


def downgrade() -> None:
    raise RuntimeError("Restore a reviewed backup to preserve immutable research history")
