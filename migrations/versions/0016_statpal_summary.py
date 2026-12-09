"""Keep compact coverage indexes under the same retention as licensed data."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0016"
down_revision = "0015"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "statpal_observations",
        sa.Column(
            "summary", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")
        ),
        schema="football",
    )


def downgrade() -> None:
    op.drop_column("statpal_observations", "summary", schema="football")
