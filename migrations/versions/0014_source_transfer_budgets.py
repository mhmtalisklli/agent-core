"""Account for source response bytes and in-flight transfer reservations."""

import sqlalchemy as sa
from alembic import op

revision = "0014"
down_revision = "0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for column in ("received_bytes", "held_bytes"):
        op.add_column(
            "request_usage",
            sa.Column(column, sa.BigInteger(), server_default="0", nullable=False),
            schema="football",
        )
    op.execute(
        """
        UPDATE football.request_usage AS usage
        SET received_bytes = probes.wire_bytes
        FROM (
            SELECT (created_at AT TIME ZONE 'UTC')::date AS day,
                   SUM((data->>'wire_bytes')::bigint) AS wire_bytes
            FROM football.research
            WHERE kind = 'statpal_probe_receipt' AND jsonb_typeof(data->'wire_bytes') = 'number'
            GROUP BY 1
        ) AS probes
        WHERE usage.provider = 'statpal' AND usage.day = probes.day
        """
    )


def downgrade() -> None:
    for column in ("held_bytes", "received_bytes"):
        op.drop_column("request_usage", column, schema="football")
