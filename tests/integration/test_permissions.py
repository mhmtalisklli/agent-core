import asyncio
import os
from datetime import UTC, datetime, timedelta
from itertools import count
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.conninfo import conninfo_to_dict
from psycopg.errors import InsufficientPrivilege
from pydantic import SecretStr
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from test_workflows import RUNS, headers, wait_for_run

from agentcore.api.app import create_app
from agentcore.domains.football.daily import research_queue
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
            "UPDATE platform_events SET data = '{}' WHERE false",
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


@pytest.mark.parametrize("compared", [True, False])
def test_background_research_rotates_and_resumes_without_mutating_rows(
    settings, monkeypatch, compared
):
    url = os.environ.get("AGENTCORE_TEST_RUNTIME_DATABASE_URL")
    if not url:
        pytest.skip("Set AGENTCORE_TEST_RUNTIME_DATABASE_URL to test restricted permissions")
    assert conninfo_to_dict(url)["dbname"] == "agentcore_test"
    assert conninfo_to_dict(url)["user"] == "agentcore_test_runtime"
    with psycopg.connect(settings.database_url.get_secret_value()) as owner:
        grant_runtime_permissions(owner, "agentcore_test", "agentcore_test_runtime")
    now = datetime(2026, 10, 6, 11, 30, tzinfo=UTC)
    ticks = count()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            current = now + timedelta(microseconds=next(ticks))
            return current if tz is None else current.astimezone(tz)

    monkeypatch.setattr(research_queue, "datetime", Clock)
    seen = []

    async def study(*_args, background, avoid_provider, **_kwargs):
        assert background
        seen.append(avoid_provider)
        provider = "gemini" if avoid_provider == "groq" else "groq"
        return {
            "analysis": {},
            "compared_findings": int(compared),
            "attempts": [{"outcome": "validated", "provider": provider}],
        }

    monkeypatch.setattr(research_queue, "study_batch", study)
    engine = create_engine(url.replace("postgresql://", "postgresql+psycopg://", 1))
    try:
        sessions = sessionmaker(engine)
        research = SimpleNamespace(repository=SimpleNamespace(sessions=sessions), router=object())
        dataset = uuid4().hex
        archive = {
            "metrics": {
                "dataset": dataset,
                "counts": {
                    "corners": {"by_league": {"eng_pl": {"reasons": ["held_out_gate_failed"]}}},
                },
            }
        }
        with sessions.begin() as db:
            research_queue.enqueue(db, archive, now)
            research_queue.enqueue(db, archive, now)
        assert asyncio.run(research_queue.drain(research, uuid4(), uuid4())) == {
            "completed": int(compared),
            "processed": 2 if compared else 1,
        }
        assert seen == ([None, "groq"] if compared else [None])
        assert asyncio.run(research_queue.drain(research, uuid4(), uuid4()))["processed"] == 0
        if not compared:
            with sessions() as db:
                job = f"football-research-job:v2:{dataset}:corners"
                assert research_queue.states(db)[job]["reason"] == "comparison_unverified"
    finally:
        engine.dispose()
