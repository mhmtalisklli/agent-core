"""Persist model-only resource reservations and diagnostics."""

import sqlalchemy as sa
from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_calls",
        sa.Column("id", sa.Uuid, primary_key=True),
        sa.Column("operator_id", sa.Uuid, nullable=False),
        sa.Column("correlation_id", sa.Uuid, nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("revision", sa.String(64), nullable=False),
        sa.Column("prompt_version", sa.String(64), nullable=False),
        sa.Column("reserved_tokens", sa.Integer, nullable=False),
        sa.Column("input_tokens", sa.Integer),
        sa.Column("output_tokens", sa.Integer),
        sa.Column("api_cost_usd", sa.Float),
        sa.Column("local_compute_ms", sa.Integer),
        sa.Column("duration_ms", sa.Integer),
        sa.Column("outcome", sa.String(64), nullable=False),
        sa.Column("fallback", sa.Boolean, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    for column in ("operator_id", "correlation_id", "created_at"):
        op.create_index(f"ix_model_calls_{column}", "model_calls", [column])


def downgrade() -> None:
    raise RuntimeError("Revision 0005 has no lossless downgrade; restore a pre-upgrade backup")
