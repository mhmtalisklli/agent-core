"""Persist versioned graph snapshots, node attempts, cancellation and transition history."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("workflow_runs", sa.Column("workflow_definition", JSONB))
    op.add_column("workflow_runs", sa.Column("claim_id", sa.Uuid))
    op.add_column("workflow_runs", sa.Column("cancel_requested_at", sa.DateTime(timezone=True)))
    op.drop_constraint("workflow_runs_status_check", "workflow_runs", type_="check")
    op.create_check_constraint(
        "workflow_runs_status_check",
        "workflow_runs",
        "status IN ('queued','running','waiting_for_approval','succeeded','failed',"
        "'rejected','cancelled')",
    )
    op.add_column("execution_attempts", sa.Column("node_id", sa.String(64)))
    op.add_column("execution_attempts", sa.Column("retryable", sa.Boolean))
    op.add_column("execution_attempts", sa.Column("retry_at", sa.DateTime(timezone=True)))
    op.execute("UPDATE execution_attempts SET node_id = agent_id")
    op.alter_column("execution_attempts", "node_id", nullable=False)
    op.drop_constraint("execution_attempts_pkey", "execution_attempts", type_="primary")
    op.create_primary_key(
        "execution_attempts_pkey", "execution_attempts", ["run_id", "node_id", "attempt"]
    )
    op.create_index(
        "uq_execution_attempts_node_success",
        "execution_attempts",
        ["run_id", "node_id"],
        unique=True,
        postgresql_where=sa.text("status = 'succeeded'"),
    )
    op.create_table(
        "run_events",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("run_id", sa.Uuid, sa.ForeignKey("workflow_runs.id"), nullable=False),
        sa.Column("action", sa.String(32), nullable=False),
        sa.Column("actor", sa.String(64), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_run_events_run_id", "run_events", ["run_id"])


def downgrade() -> None:
    raise RuntimeError("Revision 0002 has no lossless downgrade; restore a pre-upgrade backup")
