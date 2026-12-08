from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from agentcore.communication.models import OperatorRow
from agentcore.contracts import StartRun
from agentcore.dashboard.read import ReadStore, reader
from agentcore.domains.football.research.store import ResearchStore
from agentcore.local.dashboard import app_for
from agentcore.platform.schedule import Schedule
from agentcore.platform.scheduler import Scheduler

pytestmark = pytest.mark.postgres
URL = "http://127.0.0.1:8000"
CLIENT = {"X-AgentCore-Client": "dashboard"}


def test_loopback_control_reuses_owner_scope_and_service_transitions(settings, service):
    role = uuid4()
    task = service.submit(
        StartRun(
            workflow_id="deterministic", input={"values": [2, 4]}, idempotency_key=str(uuid4())
        ),
        owner_id=role,
    )
    with service.sessions.begin() as db:
        db.add(
            OperatorRow(
                id=role,
                display_name="Dashboard test",
                active=True,
                capabilities=["status", "runs", "submit", "cancel"],
                workflows=["deterministic"],
            )
        )
    plan = Schedule(
        id="dashboard_unit_plan",
        workflow="deterministic",
        input={"values": [2, 4]},
        manual_only=True,
    )
    scheduler = Scheduler(service, {plan.id: plan}, lambda: role)
    engine = reader(settings)
    store = ReadStore(engine)
    app = app_for(
        settings,
        service,
        scheduler,
        lambda: {"execution_ready": True},
        store,
        Path("frontend/dist"),
    )
    try:
        with TestClient(app, base_url=URL, client=("127.0.0.1", 50123)) as client:
            assert client.get("/api/control/tasks").status_code == 403
            assert (
                client.get(
                    "/api/control/tasks", headers=CLIENT | {"Host": "other.test:8000"}
                ).status_code
                == 403
            )
            assert (
                client.get(
                    "/api/control/tasks", headers=CLIENT | {"Origin": "http://localhost:8123"}
                ).status_code
                == 403
            )
            result = client.get(
                "/api/control/tasks", headers=CLIENT, params={"q": str(task.id), "size": 1}
            )
            assert result.json()["total"] == 1
            assert result.json()["items"][0]["id"] == str(task.id)
            assert result.headers["Cache-Control"] == "no-store"
            request = {
                "operation": "cancel",
                "target": str(task.id),
                "request_id": str(uuid4()),
                "confirm": True,
            }
            assert (
                client.post("/api/control/actions", json=request, headers=CLIENT).status_code == 403
            )
            origin = CLIENT | {"Origin": URL}
            assert (
                client.post("/api/control/actions", json=request, headers=origin).status_code == 401
            )
            authorized = origin | {
                "Authorization": f"Bearer {settings.operator_token.get_secret_value()}"
            }
            assert (
                client.post("/api/control/actions", json=request, headers=authorized).status_code
                == 200
            )
            assert service.get(task.id).status == "cancelled"
            assert (
                client.post(
                    "/api/control/actions",
                    json=request | {"operation": "pause", "target": plan.id},
                    headers=authorized,
                ).status_code
                == 200
            )
            assert client.get("/api/control/schedules", headers=CLIENT).json()[0]["paused"] is True
        with pytest.raises(DBAPIError, match="read-only"):
            with store.snapshot() as db:
                db.execute(text("UPDATE workflow_runs SET status = status WHERE false"))
    finally:
        engine.dispose()


def test_dashboard_reads_artifact_without_exposing_full_matrix_or_runtime_files(settings, service):
    settings = settings.model_copy(update={"football_enabled": True})
    key = f"factor-accountability:test-{uuid4().hex}"
    with service.sessions.begin() as db:
        ResearchStore.put(
            db,
            key,
            "factor_accountability",
            {
                "factors": [
                    {
                        "id": "venue_attack_defence",
                        "definition": "test definition",
                        "source": "canonical",
                    }
                ],
                "targets": {
                    "home_goals": {
                        "adaptive": {
                            "registered_groups": 1,
                            "consumed_groups": 1,
                            "available_groups": 1,
                            "numeric_columns": 2,
                            "factors": {
                                "venue_attack_defence": {
                                    "available": True,
                                    "consumed": True,
                                    "columns": {
                                        "home.goal": {
                                            "learned": True,
                                            "historical_observations": 42,
                                        }
                                    },
                                }
                            },
                        }
                    }
                },
            },
            datetime.now(UTC),
        )
    engine = reader(settings)
    app = app_for(settings, service, None, lambda: {}, ReadStore(engine), Path("frontend/dist"))
    try:
        with TestClient(app, base_url=URL, client=("127.0.0.1", 50123), headers=CLIENT) as client:
            endpoint = "/api/control/football/factors"
            summary = client.get(endpoint, params={"model": key, "size": 1})
            assert summary.status_code == 200
            assert summary.json()["targets"]["home_goals"]["numeric_columns"] == 2
            assert summary.json()["page"]["items"][0]["observed"] == 42
            details = client.get(f"{endpoint}/venue_attack_defence", params={"model": key})
            assert details.json()["measurements"]["home_goals"]["columns"]["home.goal"]["learned"]
            assert client.get("/.agentcore/runtime.env").status_code == 404
    finally:
        engine.dispose()
