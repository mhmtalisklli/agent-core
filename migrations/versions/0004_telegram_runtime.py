"""Store transport metrics, callback message references, and managed artifacts."""

import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for name in ("last_poll_at", "last_delivery_at"):
        op.add_column("communication_accounts", sa.Column(name, sa.DateTime(timezone=True)))
    op.add_column("communication_messages", sa.Column("interaction_message_id", sa.String(128)))
    op.create_table(
        "communication_artifacts",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("media_type", sa.String(128), nullable=False),
        sa.Column("display_name", sa.String(128), nullable=False),
        sa.Column("size_bytes", sa.Integer, nullable=False),
        sa.Column("run_id", sa.Uuid, sa.ForeignKey("workflow_runs.id"), nullable=False),
        sa.Column(
            "operator_id", sa.Uuid, sa.ForeignKey("communication_operators.id"), nullable=False
        ),
        sa.Column("sha256", sa.String(64), nullable=False),
    )


def downgrade() -> None:
    raise RuntimeError("Revision 0004 has no lossless downgrade; restore a pre-upgrade backup")
