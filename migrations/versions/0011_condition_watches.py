"""Store bounded conditions for owner notifications."""

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "communication_condition_watches",
        sa.Column(
            "conversation_id",
            sa.Uuid(),
            sa.ForeignKey("communication_conversations.id"),
            primary_key=True,
        ),
        sa.Column("condition", sa.String(24), primary_key=True),
        sa.Column("registered_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("resolved_at", sa.DateTime(timezone=True)),
    )


def downgrade() -> None:
    op.drop_table("communication_condition_watches")
