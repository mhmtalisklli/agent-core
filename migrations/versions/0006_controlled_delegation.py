"""Persist trusted task plans alongside their child workflow runs."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("workflow_runs", sa.Column("delegation", JSONB))


def downgrade() -> None:
    raise RuntimeError("Downgrading would discard persisted task plans")
