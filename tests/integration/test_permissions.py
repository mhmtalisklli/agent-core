import os
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import conninfo_to_dict
from psycopg.errors import InsufficientPrivilege
from pydantic import SecretStr
from test_workflows import RUNS, headers, wait_for_run

from agentcore.api.app import create_app
from agentcore.persistence.permissions import grant_runtime_permissions

pytestmark = pytest.mark.postgres


def test_runtime_can_execute_but_cannot_do_ddl_or_mutate_audit(settings):
    url = os.environ.get("AGENTCORE_TEST_RUNTIME_DATABASE_URL")
    if not url:
        pytest.skip("Set AGENTCORE_TEST_RUNTIME_DATABASE_URL to test restricted permissions")
    connection = conninfo_to_dict(url)
    if (
        connection.get("dbname") != "agentcore_test"
        or connection.get("user") != "agentcore_test_runtime"
    ):
        pytest.fail("Use the dedicated agentcore_test database and agentcore_test_runtime role")
    with psycopg.connect(settings.database_url.get_secret_value()) as owner:
        grant_runtime_permissions(owner, "agentcore_test", "agentcore_test_runtime")

    with psycopg.connect(url) as runtime:
        runtime.execute("SELECT run_id FROM communication_followups LIMIT 1")
        for statement in (
            "CREATE TABLE public.agentcore_permission_probe (id int)",
            "UPDATE run_events SET action = 'probe' WHERE false",
            "UPDATE communication_operators SET active = false WHERE false",
            "UPDATE communication_accounts SET external_id = 'probe' WHERE false",
            "DELETE FROM communication_messages WHERE false",
            "DELETE FROM communication_followups WHERE false",
            "UPDATE football.research SET data = '{}' WHERE false",
            "DELETE FROM football.research WHERE false",
        ):
            try:
                with pytest.raises(InsufficientPrivilege):
                    runtime.execute(statement)
            finally:
                runtime.rollback()

    runtime_settings = settings.model_copy(
        update={
            "database_url": SecretStr(url),
            "checkpoint_database_url": SecretStr(url),
        }
    )
    with TestClient(create_app(runtime_settings), headers=headers(settings)) as client:
        response = client.post(
            RUNS,
            json={
                "workflow_id": "document",
                "input": {"text": "Synthetic report"},
                "idempotency_key": str(uuid4()),
            },
        )
        assert response.status_code == 202
        result = wait_for_run(client, response.json()["id"], "succeeded")
        assert result["output"]["analysis"]["word_count"] == 2
