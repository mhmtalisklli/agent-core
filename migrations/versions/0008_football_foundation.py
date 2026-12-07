"""Create isolated append-only football evidence and request accounting."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.schema import CreateSchema

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(CreateSchema("football"))
    op.create_table(
        "observations",
        sa.Column("identity", sa.String(64), primary_key=True),
        sa.Column("revision", sa.Integer, primary_key=True),
        sa.Column("competition", sa.String(64), nullable=False),
        sa.Column("season", sa.String(7), nullable=False),
        sa.Column("provider", sa.String(40), nullable=False),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", JSONB, nullable=False),
        schema="football",
    )
    for column in ("competition", "season", "observed_at"):
        op.create_index(
            f"ix_football_observations_{column}", "observations", [column], schema="football"
        )
    op.create_table(
        "request_usage",
        sa.Column("provider", sa.String(40), primary_key=True),
        sa.Column("day", sa.Date, primary_key=True),
        sa.Column("requests", sa.Integer, nullable=False),
        sa.Column("last_at", sa.DateTime(timezone=True), nullable=False),
        schema="football",
    )


def downgrade() -> None:
    raise RuntimeError("Restore a backup to preserve football observations")
