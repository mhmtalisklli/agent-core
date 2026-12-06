from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.agents.registry import AgentRegistry
from agentcore.contracts import (
    AgentDefinition,
    AgentOutput,
    ApprovalDecision,
    ApprovalRequest,
    AttemptStatus,
    ExecutionAttempt,
    ProviderUsage,
    RunStatus,
    StartRun,
    WorkflowDefinition,
    WorkflowRun,
)
from agentcore.persistence.models import ApprovalRow, RunRow, UsageRow
from agentcore.persistence.repository import PostgresRepository, Repository


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


WORKFLOWS = {
    "deterministic": WorkflowDefinition(id="deterministic"),
    "approval": WorkflowDefinition(id="approval", requires_approval=True),
}


def set_status(row: RunRow, status: RunStatus) -> None:
    RunStatus(row.status).transition(status)
    row.status = status
    row.updated_at = datetime.now(UTC)


class RunService:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        registry: AgentRegistry,
        repository: Callable[[Session], Repository] = PostgresRepository,
    ) -> None:
        self.sessions = sessions
        self.registry = registry
        self.repository = repository

    @contextmanager
    def transaction(self) -> Iterator[Repository]:
        with self.sessions.begin() as session:
            yield self.repository(session)

    def ready(self) -> None:
        with self.sessions.begin() as session:
            session.execute(text("SELECT 1 FROM workflow_runs LIMIT 1"))

    def agents(self) -> list[AgentDefinition]:
        return self.registry.list()

    def submit(self, data: StartRun) -> WorkflowRun:
        with self.transaction() as repo:
            workflow = WORKFLOWS.get(data.workflow_id)
            if workflow is None:
                raise NotFound("Workflow not found")
            try:
                definitions = [self.registry.resolve(agent_id) for agent_id in workflow.agent_ids]
            except (KeyError, ValueError):
                raise Conflict("A workflow agent is unavailable") from None
            now = datetime.now(UTC)
            row = repo.insert_run(
                RunRow(
                    id=uuid4(),
                    correlation_id=uuid4(),
                    workflow_id=workflow.id,
                    workflow_version=workflow.version,
                    agent_definitions=[item.model_dump(mode="json") for item in definitions],
                    status=RunStatus.QUEUED,
                    input=data.input.model_dump(mode="json"),
                    idempotency_key=data.idempotency_key,
                    created_at=now,
                    updated_at=now,
                )
            )
            if row.workflow_id != data.workflow_id or row.input != data.input.model_dump(
                mode="json"
            ):
                raise Conflict("Idempotency key was used for different input")
            return WorkflowRun.model_validate(row)

    def list_runs(self) -> list[WorkflowRun]:
        with self.transaction() as repo:
            return [WorkflowRun.model_validate(row) for row in repo.runs()]

    def get(self, run_id: UUID) -> WorkflowRun:
        with self.transaction() as repo:
            return WorkflowRun.model_validate(self._run(repo, run_id))

    def attempts(self, run_id: UUID) -> list[ExecutionAttempt]:
        with self.transaction() as repo:
            self._run(repo, run_id)
            return [ExecutionAttempt.model_validate(row) for row in repo.attempts(run_id)]

    def pending(self) -> list[ApprovalRequest]:
        with self.transaction() as repo:
            return [ApprovalRequest.model_validate(row) for row in repo.pending_approvals()]

    def decide(self, approval_id: UUID, decision: ApprovalDecision, actor: str) -> ApprovalRequest:
        with self.transaction() as repo:
            row = repo.approval(approval_id, lock=True)
            if row is None:
                raise NotFound("Approval not found")
            if row.approved is not None:
                if row.approved != decision.approved:
                    raise Conflict("Approval already has a different decision")
                return ApprovalRequest.model_validate(row)
            run = self._run(repo, row.run_id, lock=True)
            set_status(run, RunStatus.QUEUED)
            row.approved = decision.approved
            row.decided_at = datetime.now(UTC)
            row.decided_by = actor
            return ApprovalRequest.model_validate(row)

    def claim(self) -> WorkflowRun | None:
        with self.transaction() as repo:
            row = repo.next_run()
            if row is None:
                return None
            set_status(row, RunStatus.RUNNING)
            return WorkflowRun.model_validate(row)

    def reconcile(self) -> None:
        with self.transaction() as repo:
            for attempt in repo.interrupted_attempts():
                attempt.status = AttemptStatus.INTERRUPTED
                attempt.error_code = "worker_interrupted"
                attempt.finished_at = datetime.now(UTC)
            for run in repo.runs(RunStatus.RUNNING):
                set_status(run, RunStatus.QUEUED)

    def approval_for(self, run_id: UUID) -> ApprovalRequest | None:
        with self.transaction() as repo:
            row = repo.run_approval(run_id)
            return ApprovalRequest.model_validate(row) if row else None

    def settle(
        self,
        run_id: UUID,
        status: RunStatus,
        *,
        output: AgentOutput | None = None,
        error_code: str | None = None,
    ) -> None:
        with self.transaction() as repo:
            row = self._run(repo, run_id, lock=True)
            set_status(row, status)
            row.output = output.model_dump(mode="json") if output else None
            row.error_code = error_code
            if status == RunStatus.WAITING and repo.run_approval(run_id) is None:
                repo.add_approval(
                    ApprovalRow(id=uuid4(), run_id=run_id, created_at=datetime.now(UTC))
                )

    def record_usage(self, run_id: UUID, usage: ProviderUsage) -> None:
        with self.transaction() as repo:
            self._run(repo, run_id)
            repo.add_usage(
                UsageRow(
                    id=uuid4(),
                    run_id=run_id,
                    metadata_json=usage.model_dump(mode="json"),
                    created_at=datetime.now(UTC),
                )
            )

    @staticmethod
    def _run(repo: Repository, run_id: UUID, *, lock: bool = False) -> RunRow:
        row = repo.run(run_id, lock=lock)
        if row is None:
            raise NotFound("Run not found")
        return row
