"""Create application-owned workflow tables."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "workflow_runs",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("correlation_id", sa.Uuid, nullable=False),
        sa.Column("workflow_id", sa.String(64), nullable=False),
        sa.Column("workflow_version", sa.String(32), nullable=False),
        sa.Column("agent_definitions", JSONB, nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("input", JSONB, nullable=False),
        sa.Column("idempotency_key", sa.String(128), nullable=False, unique=True),
        sa.Column("output", JSONB),
        sa.Column("error_code", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('queued','running','waiting_for_approval','succeeded','failed','rejected')"
        ),
    )
    op.create_index("ix_workflow_runs_status", "workflow_runs", ["status"])
    op.create_table(
        "execution_attempts",
        sa.Column("run_id", sa.Uuid, sa.ForeignKey("workflow_runs.id"), primary_key=True),
        sa.Column("agent_id", sa.String(64), primary_key=True),
        sa.Column("attempt", sa.Integer, primary_key=True),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("error_code", sa.String(64)),
        sa.Column("duration_ms", sa.Integer),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("output", JSONB),
        sa.CheckConstraint("status IN ('running','succeeded','failed','interrupted')"),
        sa.CheckConstraint("attempt > 0"),
    )
    op.create_table(
        "approval_requests",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column(
            "run_id", sa.Uuid, sa.ForeignKey("workflow_runs.id"), nullable=False, unique=True
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("approved", sa.Boolean),
        sa.Column("decided_at", sa.DateTime(timezone=True)),
        sa.Column("decided_by", sa.Text),
        sa.CheckConstraint(
            "(approved IS NULL AND decided_at IS NULL AND decided_by IS NULL) OR "
            "(approved IS NOT NULL AND decided_at IS NOT NULL AND decided_by IS NOT NULL)"
        ),
    )
    op.create_table(
        "provider_usage",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("run_id", sa.Uuid, sa.ForeignKey("workflow_runs.id"), nullable=False),
        sa.Column("metadata", JSONB, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_provider_usage_run_id", "provider_usage", ["run_id"])


def downgrade() -> None:
    op.drop_table("provider_usage")
    op.drop_table("approval_requests")
    op.drop_table("execution_attempts")
    op.drop_table("workflow_runs")
