"""Durable, time-bounded terminal run subscriptions."""

import sqlalchemy as sa
from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "communication_followups",
        sa.Column(
            "conversation_id",
            sa.Uuid(),
            sa.ForeignKey("communication_conversations.id"),
            primary_key=True,
        ),
        sa.Column("run_id", sa.Uuid(), sa.ForeignKey("workflow_runs.id"), primary_key=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True)),
    )
    op.create_index(
        "ix_communication_followups_expires_at", "communication_followups", ["expires_at"]
    )


def downgrade() -> None:
    op.drop_table("communication_followups")
