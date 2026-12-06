from typing import Any

import psycopg
from psycopg import sql


def grant_runtime_permissions(
    connection: psycopg.Connection[Any],
    database: str,
    role: str,
) -> None:
    """Grant data access after application and checkpoint schema setup."""
    target = sql.Identifier(role)
    database_name = sql.Identifier(database)
    connection.execute(sql.SQL("REVOKE TEMP ON DATABASE {} FROM PUBLIC").format(database_name))
    connection.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(database_name, target))
    connection.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
    connection.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(target))
    connection.execute(
        sql.SQL(
            "GRANT SELECT, INSERT, UPDATE ON workflow_runs, execution_attempts, approval_requests,"
            " checkpoints, checkpoint_blobs, checkpoint_writes TO {}"
        ).format(target)
    )
    connection.execute(
        sql.SQL("GRANT SELECT, INSERT ON run_events, provider_usage TO {}").format(target)
    )
    connection.execute(sql.SQL("GRANT USAGE ON SEQUENCE run_events_id_seq TO {}").format(target))
