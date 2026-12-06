import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.postgres import PostgresSaver
from sqlalchemy import update
from test_workflows import APPROVALS, RUNS, headers, submit, wait_for_run, wait_until

from agentcore.api.app import create_app
from agentcore.contracts import RunStatus, StartRun
from agentcore.persistence.models import RunRow
from agentcore.services.execution import AgentExecutor, ExecutionFailed
from agentcore.services.runs import ClaimLost
from agentcore.workflows.graph import WorkflowEngine
from agentcore.workflows.worker import WORKER_LOCK, Worker

pytestmark = pytest.mark.postgres


def enqueue(service, name="deterministic", data=None):
    return service.submit(
        StartRun(
            workflow_id=name,
            input=data or {"values": [5]},
            idempotency_key=str(uuid4()),
        )
    )


def test_nested_document_result_and_reused_agent(settings):
    with TestClient(create_app(settings), headers=headers(settings)) as client:
        response = client.post(
            RUNS,
            json={
                "workflow_id": "document",
                "workflow_version": "1.0.0",
                "input": {"text": "Alpha   beta alpha"},
                "idempotency_key": str(uuid4()),
            },
        )
        assert response.status_code == 202
        run_id = response.json()["id"]
        result = wait_for_run(client, run_id, "succeeded")
        assert result["output"] == {
            "title": "Document analysis",
            "tags": ["alpha", "beta"],
            "analysis": {"word_count": 3, "words": ["alpha", "beta", "alpha"]},
        }
        attempts = client.get(f"{RUNS}/{run_id}/attempts").json()
        repeated = [row for row in attempts if row["agent_id"] == "document_input"]
        assert [(row["node_id"], row["attempt"]) for row in repeated] == [
            ("normalize_first", 1),
            ("normalize_second", 1),
        ]


def test_pinned_config_survives_changed_toml(settings, service, tmp_path):
    submitted = enqueue(service)
    assert submitted.workflow_definition.nodes[1].agent_version == "1.0.0"
    assert submitted.agent_definitions[1].permissions == {"compute:sum"}
    agent_file = tmp_path / "agents.toml"
    source = Path(settings.agent_config).read_text()
    agent_file.write_text(source.replace('permissions = ["compute:sum"]', "active = false"))
    workflow_file = tmp_path / "workflows.toml"
    workflow_file.write_text(
        Path(settings.workflow_config)
        .read_text()
        .replace('version = "1.0.0"\nentrypoint', 'version = "2.0.0"\nentrypoint')
    )
    new_settings = settings.model_copy(
        update={"agent_config": agent_file, "workflow_config": workflow_file}
    )
    with TestClient(create_app(new_settings), headers=headers(new_settings)) as client:
        result = wait_for_run(client, str(submitted.id), "succeeded")
        assert result["workflow_version"] == "1.0.0"
        assert result["output"]["total"] == 5
        response = client.post(
            RUNS,
            json={
                "workflow_id": "deterministic",
                "input": {"values": [7]},
                "idempotency_key": str(uuid4()),
            },
        )
        assert response.status_code == 409


def test_missing_trusted_code_fails_without_attempts(settings, service, monkeypatch):
    enqueue(service)
    run = service.claim()
    original = service.registry.implementation

    def missing(definition):
        if definition.id == "processing":
            raise ValueError("missing pinned implementation")
        return original(definition)

    monkeypatch.setattr(service.registry, "implementation", missing)
    with PostgresSaver.from_conn_string(settings.checkpoint_dsn) as saver:
        with pytest.raises(ExecutionFailed, match="definition_version_unavailable"):
            WorkflowEngine(service, saver).execute(run)
    assert not service.attempts(run.id)
    service.settle(run, RunStatus.FAILED, error_code="definition_version_unavailable")


def test_invalid_output_is_persisted_as_nonretryable(service, monkeypatch):
    enqueue(service)
    run = service.claim()

    async def invalid(context, data):
        return {"total": "invalid", "count": 1}

    monkeypatch.setattr(service.registry, "implementation", lambda _: invalid)
    with pytest.raises(ExecutionFailed, match="validation_error"):
        AgentExecutor(service).execute(
            run, "processing", service.registry.resolve("processing"), run.input
        )
    assert [(item.status, item.retryable) for item in service.attempts(run.id)] == [
        ("failed", False)
    ]
    service.settle(run, RunStatus.FAILED, error_code="validation_error")


def test_cancel_queue_and_cancel_waiting(settings, service):
    queued = enqueue(service)
    with TestClient(create_app(settings), headers=headers(settings)) as client:
        approval_run = submit(client, "approval")
        wait_for_run(client, approval_run, "waiting_for_approval")
        pending = client.get(f"{APPROVALS}/pending").json()
        approval = next(item for item in pending if item["run_id"] == approval_run)
        response = client.post(f"{RUNS}/{approval_run}/cancel")
        assert response.status_code == 202 and response.json()["status"] == "cancelled"
        assert (
            client.post(
                f"{APPROVALS}/{approval['id']}/decision", json={"approved": True}
            ).status_code
            == 409
        )
        assert all(
            item["id"] != approval["id"] for item in client.get(f"{APPROVALS}/pending").json()
        )
        assert client.get(f"{RUNS}/{approval_run}/events").json()[-1]["actor"] == "local-operator"
    assert service.get(queued.id).status == RunStatus.SUCCEEDED
    queued = enqueue(service)
    assert service.cancel(queued.id, "local-operator").status == RunStatus.CANCELLED
    assert service.attempts(queued.id) == []


def test_running_cancellation_waits_for_work_boundary(settings, service, monkeypatch):
    queued = enqueue(service)
    entered, release = threading.Event(), threading.Event()
    original = service.registry.implementation

    def implementation(definition):
        if definition.id != "processing":
            return original(definition)

        async def slow(context, data):
            entered.set()
            assert release.wait(5)
            return await original(definition)(context, data)

        return slow

    monkeypatch.setattr(service.registry, "implementation", implementation)
    worker = Worker(settings, service)
    thread = threading.Thread(target=worker.run)
    thread.start()
    try:
        assert entered.wait(5)
        requested = service.cancel(queued.id, "local-operator")
        assert requested.status == RunStatus.RUNNING and requested.cancel_requested_at
        release.set()
        wait_until(lambda: service.get(queued.id).status == RunStatus.CANCELLED)
        assert [item.node_id for item in service.attempts(queued.id)] == [
            "input_validation",
            "processing",
        ]
    finally:
        release.set()
        worker.stop.set()
        thread.join(10)


def test_retention_preview_excludes_active_runs(settings, service):
    terminal, active = enqueue(service), enqueue(service)
    service.cancel(terminal.id, "local-operator")
    with service.sessions.begin() as session:
        session.execute(
            update(RunRow)
            .where(RunRow.id.in_([terminal.id, active.id]))
            .values(
                updated_at=datetime.now(UTC) - timedelta(days=45),
            )
        )
    client = TestClient(create_app(settings), headers=headers(settings))
    ids = {row["id"] for row in client.get("/api/v1/retention/preview").json()}
    assert str(terminal.id) in ids and str(active.id) not in ids
    assert service.get(terminal.id).status == RunStatus.CANCELLED
    service.cancel(active.id, "local-operator")


def test_locked_worker_recovers_from_database_disconnect(settings, service):
    with psycopg.connect(settings.checkpoint_dsn, autocommit=True) as admin:

        def holder():
            return admin.execute(
                "SELECT pid FROM pg_locks WHERE locktype='advisory' AND classid=0 AND objid=%s "
                "AND granted AND database = (SELECT oid FROM pg_database "
                "WHERE datname = current_database())",
                (WORKER_LOCK,),
            ).fetchone()

        admin.execute("SELECT pg_advisory_lock(%s)", (WORKER_LOCK,))
        first = Worker(settings, service)
        thread = threading.Thread(target=first.run)
        thread.start()
        try:
            assert not first.ready.wait(0.2)
            admin.execute("SELECT pg_advisory_unlock(%s)", (WORKER_LOCK,))
            assert first.ready.wait(5)
            old_pid = holder()[0]
            admin.execute("SELECT pg_terminate_backend(%s)", (old_pid,))
            wait_until(lambda: (row := holder()) and row[0] != old_pid)
            run = enqueue(service)
            wait_until(lambda: service.get(run.id).status == RunStatus.SUCCEEDED)
        finally:
            first.stop.set()
            thread.join(10)


def test_reconciled_claim_cannot_commit(service):
    queued = enqueue(service)
    old = service.claim()
    service.reconcile()
    replacement = service.claim()
    assert replacement.id == queued.id and replacement.claim_id != old.claim_id
    with pytest.raises(ClaimLost):
        service.settle(old, RunStatus.SUCCEEDED, output={})
    service.settle(replacement, RunStatus.FAILED, error_code="test_cleanup")


@pytest.mark.parametrize(
    "mode,first_status,number",
    [
        ("during_agent", "running", 2),
        ("after_result", "succeeded", 1),
        ("retry_delay", "failed", 2),
    ],
)
def test_process_exit_at_execution_boundary(settings, service, mode, first_status, number):
    import subprocess
    import sys

    queued = enqueue(service)
    result = subprocess.run(
        [sys.executable, "tests/integration/worker_fault.py", mode, "input_validation"],
        capture_output=True,
        timeout=12,
    )
    assert result.returncode == 71
    (first,) = service.attempts(queued.id)
    assert first.status == first_status
    if mode == "retry_delay":
        assert first.retryable and first.retry_at > first.finished_at
    with TestClient(create_app(settings), headers=headers(settings)) as client:
        wait_for_run(client, str(queued.id), "succeeded")
        attempts = service.attempts(queued.id)
        matching = [item for item in attempts if item.node_id == "input_validation"]
        assert len(matching) == number
        assert matching[-1].status == "succeeded"
        if mode == "during_agent":
            assert matching[0].status == "interrupted"
        if mode == "retry_delay":
            assert matching[-1].started_at >= first.retry_at


def test_approved_run_recovers_after_process_exit(settings, service):
    import subprocess
    import sys

    from agentcore.contracts import ApprovalDecision

    with TestClient(create_app(settings), headers=headers(settings)) as client:
        run_id = submit(client, "approval")
        wait_for_run(client, run_id, "waiting_for_approval")
        approval = next(item for item in service.pending() if str(item.run_id) == run_id)
    service.decide(approval.id, ApprovalDecision(approved=True), "local-operator")
    result = subprocess.run(
        [sys.executable, "tests/integration/worker_fault.py", "during_agent", "processing"],
        capture_output=True,
        timeout=12,
    )
    assert result.returncode == 71
    with TestClient(create_app(settings), headers=headers(settings)) as client:
        wait_for_run(client, run_id, "succeeded")
        states = [
            item["status"]
            for item in client.get(f"{RUNS}/{run_id}/attempts").json()
            if item["node_id"] == "processing"
        ]
        assert states == ["interrupted", "succeeded"]


def test_retry_budget_exhausted_after_process_exit(settings, service):
    import subprocess
    import sys

    queue = enqueue(service)
    with service.transaction() as repo:
        row = repo.run(queue.id, lock=True)
        pinned = queue.agent_definitions[0].model_dump(mode="json")
        pinned["policy"]["max_attempts"] = 1
        row.agent_definitions = [pinned, *row.agent_definitions[1:]]
    result = subprocess.run(
        [sys.executable, "tests/integration/worker_fault.py", "during_agent", "input_validation"],
        capture_output=True,
        timeout=12,
    )
    assert result.returncode == 71
    with TestClient(create_app(settings), headers=headers(settings)) as client:
        run = wait_for_run(client, str(queue.id), "failed")
        assert run["error_code"] == "attempt_budget_exhausted"
        assert [item.status for item in service.attempts(queue.id)] == ["interrupted"]


def test_trusted_router_selects_one_terminal_branch(settings, tmp_path):
    config = tmp_path / "workflows.toml"
    config.write_text("""
[[workflows]]
id = "routed"
version = "1.0.0"
entrypoint = "normalize"
[[workflows.nodes]]
id = "normalize"
source = "run"
agent = "document_input"
agent_version = "1.0.0"
router = "output_present@1"
routes = { present = "analyze", empty = "skip" }

[[workflows.nodes]]
id = "analyze"
agent = "document_analysis"
agent_version = "1.0.0"
terminal = true

[[workflows.nodes]]
id = "skip"
agent = "document_input"
agent_version = "1.0.0"
terminal = true
""")
    selected = settings.model_copy(update={"workflow_config": config})
    with TestClient(create_app(selected), headers=headers(selected)) as client:
        response = client.post(
            RUNS,
            json={
                "workflow_id": "routed",
                "input": {"text": "Alpha beta"},
                "idempotency_key": str(uuid4()),
            },
        )
        assert response.status_code == 202
        run_id = response.json()["id"]
        completed = wait_for_run(client, run_id, "succeeded")
        assert completed["output"] == {"words": ["alpha", "beta"], "word_count": 2}
        assert [row["node_id"] for row in client.get(f"{RUNS}/{run_id}/attempts").json()] == [
            "normalize",
            "analyze",
        ]
