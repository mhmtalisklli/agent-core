import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from agentcore.api.app import create_app
from agentcore.contracts import (
    AttemptStatus,
    ExecutionPolicy,
    RunStatus,
    StartRun,
)
from agentcore.persistence.models import AttemptRow, UsageRow
from agentcore.providers.base import (
    MockLLMProvider,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
)
from agentcore.services.execution import AgentExecutor, ExecutionFailed
from agentcore.services.runs import Conflict

pytestmark = pytest.mark.postgres
RUNS = "/api/v1/workflows/runs"
APPROVALS = "/api/v1/approvals"


def headers(settings):
    return {"Authorization": f"Bearer {settings.operator_token.get_secret_value()}"}


def wait_until(callback):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        value = callback()
        if value:
            return value
        time.sleep(0.02)
    pytest.fail("Expected state was not reached")


def submit(client, workflow="deterministic", key=None):
    response = client.post(
        RUNS,
        json={
            "workflow_id": workflow,
            "input": {"values": [1, 2, 4]},
            "idempotency_key": key or str(uuid4()),
        },
    )
    assert response.status_code == 202, response.json()
    return response.json()["id"]


def wait_for_run(client, run_id, status):
    def check():
        result = client.get(f"{RUNS}/{run_id}").json()
        if result["status"] == status:
            return result
        if result["status"] in {"failed", "rejected", "succeeded"}:
            pytest.fail(f"Unexpected terminal run state: {result['status']} {result['error_code']}")
        return None

    return wait_until(check)


def test_http_deterministic_workflow_and_validation(settings):
    with TestClient(create_app(settings), headers=headers(settings)) as client:
        wait_until(lambda: client.get("/ready").status_code == 200)
        assert client.get("/health").json() == {"status": "ok"}
        assert len({agent["id"] for agent in client.get("/api/v1/agents").json()}) == 6
        key = str(uuid4())
        run_id = submit(client, key=key)
        assert submit(client, key=key) == run_id
        result = wait_for_run(client, run_id, "succeeded")
        assert result["output"] == {"total": 7, "count": 3}
        attempts = client.get(f"{RUNS}/{run_id}/attempts").json()
        assert [item["agent_id"] for item in attempts] == [
            "input_validation",
            "processing",
            "result_validation",
        ]
        assert {item["status"] for item in attempts} == {"succeeded"}
        assert any(item["id"] == run_id for item in client.get(RUNS).json())
        assert client.get(f"{RUNS}/{uuid4()}").status_code == 404
        private_input = "never-echo-this-private-input"
        invalid = client.post(
            RUNS,
            json={
                "workflow_id": "deterministic",
                "input": {"values": [private_input]},
                "idempotency_key": str(uuid4()),
            },
        )
        assert invalid.status_code == 422
        assert private_input not in invalid.text


def test_api_rejects_unauthorized_requests(settings):
    client = TestClient(create_app(settings))
    assert client.get(RUNS).status_code == 401
    assert (
        client.post(
            RUNS,
            json={
                "workflow_id": "deterministic",
                "input": {"values": [1]},
                "idempotency_key": "denied",
            },
        ).status_code
        == 401
    )
    assert (
        client.post(f"{APPROVALS}/{uuid4()}/decision", json={"approved": True}).status_code == 401
    )
    assert client.get(f"{APPROVALS}/pending").status_code == 401


@pytest.mark.parametrize("approved, terminal", [(True, "succeeded"), (False, "rejected")])
def test_approval_resumes_after_restart(settings, approved, terminal):
    with TestClient(create_app(settings), headers=headers(settings)) as first:
        run_id = submit(first, "approval")
        wait_for_run(first, run_id, "waiting_for_approval")
        pending = first.get(f"{APPROVALS}/pending").json()
        approval_id = next(item["id"] for item in pending if item["run_id"] == run_id)
        assert len(first.get(f"{RUNS}/{run_id}/attempts").json()) == 1
    with TestClient(create_app(settings), headers=headers(settings)) as second:
        endpoint = f"{APPROVALS}/{approval_id}/decision"
        decision = {"approved": approved}
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(lambda _: second.post(endpoint, json=decision), range(2)))
        assert all(response.status_code == 200 for response in responses)
        assert responses[0].json() == responses[1].json()
        assert second.post(endpoint, json={"approved": not approved}).status_code == 409
        wait_for_run(second, run_id, terminal)
        assert len(second.get(f"{RUNS}/{run_id}/attempts").json()) == (3 if approved else 1)


def test_concurrent_submission_is_idempotent(service):
    data = StartRun(
        workflow_id="deterministic", input={"values": [1]}, idempotency_key=str(uuid4())
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(lambda _: service.submit(data), range(4)))
    assert len({run.id for run in runs}) == 1
    with pytest.raises(Conflict):
        service.submit(data.model_copy(update={"input": {"values": [2]}}))
    claimed = service.claim()
    assert claimed.id == runs[0].id
    service.settle(claimed, RunStatus.FAILED, error_code="test_cleanup")


def test_reconcile_interrupted_worker(settings, service):
    run = service.submit(
        StartRun(workflow_id="deterministic", input={"values": [7]}, idempotency_key=str(uuid4()))
    )
    claimed = service.claim()
    assert claimed.id == run.id
    with service.transaction() as repo:
        repo.add_attempt(
            AttemptRow(
                run_id=run.id,
                agent_id="input_validation",
                node_id="input_validation",
                attempt=1,
                status=AttemptStatus.RUNNING,
                started_at=datetime.now(UTC),
            )
        )
    with TestClient(create_app(settings), headers=headers(settings)) as restarted:
        wait_for_run(restarted, run.id, "succeeded")
        attempts = restarted.get(f"{RUNS}/{run.id}/attempts").json()
        assert attempts[0]["status"] == "interrupted"
        assert attempts[1]["attempt"] == 2


@pytest.mark.parametrize(
    "failure,code,count",
    [
        ("timeout", "timeout", 2),
        ("unavailable", "provider_unavailable", 2),
        ("unauthorized", "provider_unauthorized", 1),
        ("permission", "permission_denied", 1),
    ],
)
def test_attempt_policies(service, monkeypatch, capsys, failure, code, count):
    run = service.submit(
        StartRun(workflow_id="deterministic", input={"values": [3]}, idempotency_key=str(uuid4()))
    )
    claimed = service.claim()
    assert claimed.id == run.id
    definition = service.registry.resolve("processing").model_copy(
        update={"policy": ExecutionPolicy(timeout_seconds=0.01, retry_delay_seconds=0)}
    )
    sentinel = "exception-contained-private-value"

    async def fail(context, data):
        if failure == "timeout":
            await asyncio.sleep(10)
        if failure == "permission":
            raise PermissionError(sentinel)
        raise ProviderError(ProviderErrorCode(failure))

    monkeypatch.setattr(service.registry, "implementation", lambda _: fail)
    from agentcore.observability.events import handler

    monkeypatch.setattr(handler, "stream", __import__("sys").stderr)
    with pytest.raises(ExecutionFailed, match=code):
        AgentExecutor(service).execute(claimed, "processing", definition, claimed.input)
    attempts = service.attempts(run.id)
    assert len(attempts) == count
    assert {attempt.error_code for attempt in attempts} == {code}
    logs = capsys.readouterr().err
    assert sentinel not in logs
    assert all(json.loads(line)["error_code"] == code for line in logs.splitlines())
    assert len(logs.splitlines()) == count
    service.settle(claimed, RunStatus.FAILED, error_code=code)


def test_mock_usage_persists_unknown_tokens(service):
    run = service.submit(
        StartRun(workflow_id="deterministic", input={"values": [5]}, idempotency_key=str(uuid4()))
    )
    request = ProviderRequest(model="mock", model_version="1", prompt="sample", prompt_version="2")
    usage = asyncio.run(MockLLMProvider().generate(request)).usage
    service.record_usage(run.id, usage)
    with service.sessions.begin() as session:
        row = session.scalar(select(UsageRow).where(UsageRow.run_id == run.id))
        assert row.metadata_json["input_tokens"] is None
        assert row.metadata_json["api_cost_usd"] == 0
        assert row.metadata_json["prompt_version"] == "2"
    claimed = service.claim()
    assert claimed.id == run.id
    service.settle(claimed, RunStatus.FAILED, error_code="test_cleanup")


def test_api_presents_configured_timezone_without_changing_storage(settings, service):
    selected = settings.model_copy(update={"presentation_timezone": "Europe/Istanbul"})
    with TestClient(create_app(selected), headers=headers(selected)) as client:
        run_id = submit(client)
        completed = wait_for_run(client, run_id, "succeeded")
        assert completed["updated_at"].endswith("+03:00")
        stored = service.get(UUID(run_id))
        assert stored.updated_at.utcoffset().total_seconds() == 0
        assert datetime.fromisoformat(completed["updated_at"]) == stored.updated_at
