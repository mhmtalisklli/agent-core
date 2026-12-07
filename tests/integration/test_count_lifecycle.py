from datetime import UTC, datetime
from pathlib import Path
from threading import Thread
from uuid import uuid4

import pytest
from test_workflows import wait_until

from agentcore.communication.contracts import (
    Capability,
    CommunicationAccount,
    OperatorBinding,
    OperatorIdentity,
)
from agentcore.communication.engine import CommunicationEngine, provision_operator
from agentcore.communication.mock import MockCommunicationProvider
from agentcore.contracts import ApprovalDecision, RunStatus, StartRun
from agentcore.domains.football.daily.count_lifecycle import (
    ACTIVATION,
    Candidate,
    available,
    gate,
    threshold_support,
)
from agentcore.domains.football.repositories import FootballRepository
from agentcore.domains.football.research.store import ResearchStore
from agentcore.domains.football.services import FootballService
from agentcore.local.service import runs_for
from agentcore.master.service import MasterAgent
from agentcore.workflows.worker import Worker


def test_shadow_gate_requires_enough_observations_and_improvement():
    assert not gate([(5, 20, 5)] * 99, 6, 100)
    assert not gate([(5, 5, 5)] * 100, 6, 100)
    assert gate([(5, 20, 5)] * 100, 6, 100)
    assert not threshold_support([(0.1, 1, 0)] * 99 + [(0.1, 1, 1)], 1)
    assert threshold_support([(0.1, 1, 0)] * 90 + [(0.1, 1, 1)] * 10, 1)


@pytest.mark.postgres
def test_only_owner_approval_activates_category_and_notifies(settings, service):
    engine = service.sessions.kw["bind"]
    football = FootballService(
        FootballRepository(service.sessions), Path("config/football/catalog.toml")
    )
    runs = runs_for(settings, engine, football=football)
    operator = OperatorIdentity(
        display_name="Synthetic owner",
        capabilities=frozenset({Capability.RUNS, Capability.APPROVALS, Capability.DECIDE}),
    )
    account = CommunicationAccount(provider="mock", external_id=str(uuid4()))
    binding = OperatorBinding(
        account_id=account.id, operator_id=operator.id, sender_id="owner", recipient_id="private"
    )
    provision_operator(runs.sessions, account, operator, binding)
    signature = uuid4().hex * 2
    key = f"count-candidate:corners:eng_pl:{signature}"
    candidate = Candidate(
        category="corners",
        league="eng_pl",
        dataset=signature,
        weights=(1.5, 0, 0, 0, 0, 0),
        baseline=5,
        threshold=5,
        train=200,
        validation=70,
        test=70,
    )
    now = datetime.now(UTC)
    with runs.sessions.begin() as db:
        ResearchStore.put(db, key, "count_candidate", candidate.model_dump(mode="json"), now)
        ResearchStore.put(
            db,
            f"synthetic:{signature}",
            "count_performance",
            {"candidate": key, "passed": True, "settled": 100},
            now,
        )
    run = runs.submit(
        StartRun(workflow_id=ACTIVATION, input={"candidate": key}, idempotency_key=signature),
        owner_id=operator.id,
        actor="scheduler",
    )
    worker = Worker(settings, runs)
    thread = Thread(target=worker.run)
    thread.start()
    try:
        wait_until(lambda: runs.get(run.id).status == RunStatus.WAITING)
        with runs.sessions() as db:
            assert not next(
                active
                for token, _, active in available(db, datetime.now(UTC))["eng_pl"]
                if token == key
            )
        provider = MockCommunicationProvider(account)
        communication = CommunicationEngine(engine, provider, MasterAgent(runs))
        with communication.start():
            assert communication.project_notifications() == 1 and communication.deliver_next()
        assert "korner" in provider.delivered[0].content.text.lower()
        assert len(provider.delivered[0].content.actions) == 2
        (approval,) = [item for item in runs.owned_approvals(operator.id) if item.run_id == run.id]
        runs.decide(approval.id, ApprovalDecision(approved=True), str(operator.id))
        wait_until(lambda: runs.get(run.id).status == RunStatus.SUCCEEDED)
        with runs.sessions() as db:
            assert next(
                active
                for token, _, active in available(db, datetime.now(UTC))["eng_pl"]
                if token == key
            )
    finally:
        worker.stop.set()
        thread.join(10)
