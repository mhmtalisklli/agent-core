"""Persist the owner's explicit preference for answer length."""

import sqlalchemy as sa
from alembic import op

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("communication_preferences", sa.Column("response_style", sa.String(12)))


def downgrade() -> None:
    op.drop_column("communication_preferences", "response_style")
