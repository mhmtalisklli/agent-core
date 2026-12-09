"""Isolate StatPal-licensed observations with scoped expiry deletion."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0015"
down_revision = "0014"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "statpal_observations",
        sa.Column("key", sa.String(64), primary_key=True),
        sa.Column("work", sa.String(64), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("competition", sa.String(32)),
        sa.Column("retrieved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("retain_until", sa.DateTime(timezone=True)),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        schema="football",
    )
    op.create_index(
        "ix_statpal_observations_scope",
        "statpal_observations",
        ["scope", "retrieved_at"],
        schema="football",
    )
    op.create_index(
        "ix_statpal_observations_retention",
        "statpal_observations",
        ["retain_until"],
        schema="football",
    )
    op.execute("""
        CREATE FUNCTION football.expire_statpal_observations()
        RETURNS bigint
        LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog
        AS $$
            WITH expired AS (
                DELETE FROM football.statpal_observations
                WHERE retain_until <= CURRENT_TIMESTAMP
                RETURNING 1
            )
            SELECT count(*) FROM expired;
        $$
    """)
    op.execute("REVOKE ALL ON FUNCTION football.expire_statpal_observations() FROM PUBLIC")


def downgrade() -> None:
    op.execute("DROP FUNCTION football.expire_statpal_observations()")
    op.drop_table("statpal_observations", schema="football")
