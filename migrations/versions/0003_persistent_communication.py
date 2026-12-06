"""Persist operator communication, inbox, outbox and delivery attempts."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "communication_accounts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("provider", sa.String(length=128), nullable=False),
        sa.Column("external_id", sa.String(length=128), nullable=False),
        sa.Column("cursor", sa.String(length=128), nullable=True),
        sa.Column("next_send_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("provider", "external_id"),
    )
    op.create_table(
        "communication_operators",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("display_name", sa.String(length=128), nullable=False),
        sa.Column("capabilities", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("workflows", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "communication_conversations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("account_id", sa.Uuid(), nullable=False),
        sa.Column("operator_id", sa.Uuid(), nullable=False),
        sa.Column("sender_id", sa.String(length=128), nullable=False),
        sa.Column("recipient_id", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["account_id"],
            ["communication_accounts.id"],
        ),
        sa.ForeignKeyConstraint(
            ["operator_id"],
            ["communication_operators.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("account_id", "sender_id", "recipient_id"),
    )
    op.create_table(
        "communication_preferences",
        sa.Column("operator_id", sa.Uuid(), nullable=False),
        sa.Column("minimum_priority", sa.Integer(), nullable=False),
        sa.CheckConstraint("minimum_priority IN (10,20,30,40)"),
        sa.ForeignKeyConstraint(
            ["operator_id"],
            ["communication_operators.id"],
        ),
        sa.PrimaryKeyConstraint("operator_id"),
    )
    op.create_table(
        "communication_actions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("operator_id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("approval_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("approved", sa.Boolean(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["approval_id"],
            ["approval_requests.id"],
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["communication_conversations.id"],
        ),
        sa.ForeignKeyConstraint(
            ["operator_id"],
            ["communication_operators.id"],
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["workflow_runs.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "communication_messages",
        sa.Column("sequence", sa.BigInteger(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("account_id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=True),
        sa.Column("correlation_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column("direction", sa.String(length=12), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("dedup_key", sa.String(length=128), nullable=False),
        sa.Column("required_capability", sa.String(length=24), nullable=True),
        sa.Column("external_delivery_id", sa.String(length=128), nullable=True),
        sa.Column("content", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("claim_id", sa.Uuid(), nullable=True),
        sa.Column("retry_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "(direction='inbound' AND status IN ('received','processing','processed','rejected',"
            "'failed')) OR (direction='outbound' AND status IN "
            "('pending','sending','sent','failed','delivery_unknown','suppressed'))"
        ),
        sa.ForeignKeyConstraint(
            ["account_id"],
            ["communication_accounts.id"],
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["communication_conversations.id"],
        ),
        sa.ForeignKeyConstraint(
            ["run_id"],
            ["workflow_runs.id"],
        ),
        sa.PrimaryKeyConstraint("sequence"),
        sa.UniqueConstraint("account_id", "direction", "dedup_key"),
        sa.UniqueConstraint("id"),
    )
    op.create_index(
        "ix_communication_messages_history",
        "communication_messages",
        ["conversation_id", "sequence"],
        unique=False,
    )
    op.create_index(
        "ix_communication_messages_queue",
        "communication_messages",
        ["account_id", "status", "retry_at", "sequence"],
        unique=False,
    )
    op.create_table(
        "communication_deliveries",
        sa.Column("message_id", sa.Uuid(), nullable=False),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("outcome", sa.String(length=16), nullable=True),
        sa.ForeignKeyConstraint(
            ["message_id"],
            ["communication_messages.id"],
        ),
        sa.PrimaryKeyConstraint("message_id", "number"),
    )
    op.add_column("workflow_runs", sa.Column("owner_id", sa.Uuid(), nullable=True))
    op.add_column("workflow_runs", sa.Column("origin_ref", sa.Uuid(), nullable=True))
    op.create_index(
        op.f("ix_workflow_runs_origin_ref"), "workflow_runs", ["origin_ref"], unique=False
    )
    op.create_index(op.f("ix_workflow_runs_owner_id"), "workflow_runs", ["owner_id"], unique=False)


def downgrade() -> None:
    raise RuntimeError("Revision 0003 has no lossless downgrade; restore a pre-upgrade backup")
