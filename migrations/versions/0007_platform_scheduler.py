"""Store schedules, occurrences and deduplicated platform events."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    date = sa.DateTime(timezone=True)
    op.create_table(
        "platform_schedules",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("fingerprint", sa.String(64), nullable=False),
        sa.Column("paused", sa.Boolean, nullable=False),
        sa.Column("next_at", date),
        sa.Column("last_at", date),
    )
    op.create_table(
        "platform_occurrences",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column(
            "schedule_id", sa.String(64), sa.ForeignKey("platform_schedules.id"), nullable=False
        ),
        sa.Column("scheduled_at", date, nullable=False),
        sa.Column("run_id", sa.Uuid, sa.ForeignKey("workflow_runs.id")),
        sa.Column("state", sa.String(24), nullable=False),
        sa.Column("attempt", sa.Integer, nullable=False),
        sa.Column("ready_at", date, nullable=False),
        sa.Column("deadline", date),
        sa.Column("policy", JSONB, nullable=False),
    )
    op.create_index("ix_platform_occurrences_schedule_id", "platform_occurrences", ["schedule_id"])
    op.create_table(
        "platform_events",
        sa.Column("key", sa.String(160), primary_key=True),
        sa.Column("kind", sa.String(48), nullable=False),
        sa.Column("source", sa.String(64), nullable=False),
        sa.Column("created_at", date, nullable=False),
        sa.Column("data", JSONB, nullable=False),
        sa.Column("notify", sa.Boolean, nullable=False),
    )
    op.create_index("ix_platform_events_kind", "platform_events", ["kind"])


def downgrade() -> None:
    raise RuntimeError("Restoring a pre-upgrade backup preserves the schedule audit boundary")
