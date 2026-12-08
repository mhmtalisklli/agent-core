"""Add bounded history access paths for the local dashboard."""

from alembic import op

revision = "0013"
down_revision = "0012"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index(
        "ix_research_kind_created_at", "research", ["kind", "created_at"], schema="football"
    )
    op.create_index("ix_run_events_created_at", "run_events", ["created_at"])
    op.create_index("ix_platform_events_created_at", "platform_events", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_platform_events_created_at", table_name="platform_events")
    op.drop_index("ix_run_events_created_at", table_name="run_events")
    op.drop_index("ix_research_kind_created_at", table_name="research", schema="football")
