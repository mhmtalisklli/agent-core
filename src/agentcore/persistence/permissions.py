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
    connection.execute(sql.SQL("GRANT SELECT ON alembic_version TO {}").format(target))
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

    connection.execute(
        sql.SQL(
            "GRANT SELECT ON communication_accounts, communication_operators,"
            " communication_conversations TO {}"
        ).format(target)
    )
    connection.execute(
        sql.SQL(
            "GRANT UPDATE (cursor, next_send_at, last_poll_at, last_delivery_at)"
            " ON communication_accounts TO {}"
        ).format(target)
    )
    connection.execute(
        sql.SQL(
            "GRANT SELECT, INSERT, UPDATE ON communication_messages, communication_deliveries,"
            " communication_preferences, communication_followups,"
            " communication_condition_watches TO {}"
        ).format(target)
    )
    connection.execute(
        sql.SQL("GRANT SELECT, INSERT ON communication_artifacts TO {}").format(target)
    )
    connection.execute(
        sql.SQL("GRANT SELECT, INSERT ON communication_actions TO {}").format(target)
    )
    connection.execute(
        sql.SQL("GRANT USAGE ON SEQUENCE communication_messages_sequence_seq TO {}").format(target)
    )

    connection.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE ON model_calls TO {}").format(target))
    connection.execute(
        sql.SQL(
            "GRANT SELECT, INSERT, UPDATE ON platform_schedules, platform_occurrences TO {}"
        ).format(target)
    )
    connection.execute(sql.SQL("GRANT SELECT, INSERT ON platform_events TO {}").format(target))
    connection.execute(sql.SQL("GRANT USAGE ON SCHEMA football TO {}").format(target))
    connection.execute(
        sql.SQL("GRANT SELECT, INSERT ON football.observations TO {}").format(target)
    )
    connection.execute(
        sql.SQL("GRANT SELECT, INSERT, UPDATE ON football.request_usage TO {}").format(target)
    )
    connection.execute(sql.SQL("GRANT SELECT, INSERT ON football.research TO {}").format(target))
    connection.execute(
        sql.SQL("GRANT SELECT, INSERT ON football.statpal_observations TO {}").format(target)
    )
    connection.execute(
        sql.SQL("GRANT EXECUTE ON FUNCTION football.expire_statpal_observations() TO {}").format(
            target
        )
    )
