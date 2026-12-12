from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4, uuid5

from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.agents.registry import AgentRegistry
from agentcore.contracts import (
    TERMINAL_STATUSES,
    AgentDefinition,
    ApprovalDecision,
    ApprovalRequest,
    AttemptStatus,
    ExecutionAttempt,
    Payload,
    ProviderUsage,
    RetentionCandidate,
    RunEvent,
    RunStatus,
    StartRun,
    TaskPlan,
    WorkflowRun,
)
from agentcore.persistence.models import ApprovalRow, RunEventRow, RunRow, UsageRow
from agentcore.persistence.repository import PostgresRepository, Repository
from agentcore.platform.schedule import RunLane, Schedule
from agentcore.workflows.mapping import mapped_input
from agentcore.workflows.registry import WorkflowRegistry

EXECUTION_SLICE_EXPIRED = "execution_slice_expired"


class NotFound(Exception):
    pass


class Conflict(Exception):
    pass


class InvalidInput(Exception):
    pass


class ClaimLost(Exception):
    pass


class CancellationRequested(Exception):
    pass


def event(repo: Repository, row: RunRow, action: str, actor: str = "worker") -> None:
    repo.add_event(
        RunEventRow(
            run_id=row.id,
            action=action,
            actor=actor,
            status=row.status,
            created_at=datetime.now(UTC),
        )
    )


def set_status(
    repo: Repository,
    row: RunRow,
    status: RunStatus,
    action: str,
    actor: str = "worker",
) -> None:
    RunStatus(row.status).transition(status)
    row.status = status
    row.updated_at = datetime.now(UTC)
    if status != RunStatus.RUNNING:
        row.claim_id = None
    event(repo, row, action, actor)


class RunService:
    def __init__(
        self,
        sessions: sessionmaker[Session],
        registry: AgentRegistry,
        workflows: WorkflowRegistry,
        repository: Callable[[Session], Repository] = PostgresRepository,
    ) -> None:
        self.sessions = sessions
        self.registry = registry
        self.workflows = workflows
        self.repository = repository

    @contextmanager
    def transaction(self) -> Iterator[Repository]:
        with self.sessions.begin() as session:
            yield self.repository(session)

    def ready(self) -> None:
        with self.sessions.begin() as session:
            session.execute(text("SELECT claim_id FROM workflow_runs LIMIT 1"))

    def agents(self) -> list[AgentDefinition]:
        return self.registry.list()

    def submit(
        self,
        data: StartRun,
        *,
        actor: str = "local-operator",
        correlation_id: UUID | None = None,
        owner_id: UUID | None = None,
        origin_ref: UUID | None = None,
    ) -> WorkflowRun:
        with self.transaction() as repo:
            return self._submit(repo, data, actor, correlation_id, owner_id, origin_ref)

    def submit_plan(
        self, request_id: UUID, owner: UUID, correlation: UUID, tasks: tuple[TaskPlan, ...]
    ) -> list[WorkflowRun]:
        if not 1 <= len(tasks) <= 3 or any(task.owner_id != owner for task in tasks):
            raise InvalidInput("Invalid delegation boundary")
        with self.transaction() as repo:
            results = []
            for index, task in enumerate(tasks):
                child_id = uuid5(request_id, str(index))
                if (
                    task.task_id != child_id
                    or task.request_id != request_id
                    or task.group_size != len(tasks)
                ):
                    raise InvalidInput("Invalid child identity")
                results.append(
                    self._submit(
                        repo,
                        StartRun(
                            workflow_id=task.workflow,
                            workflow_version=task.version,
                            input=task.input,
                            idempotency_key=f"delegation:{child_id}",
                        ),
                        str(owner),
                        correlation,
                        owner,
                        request_id,
                        task,
                    )
                )
            return results

    def owned_delegation(self, request_id: UUID, owner: UUID) -> list[WorkflowRun]:
        with self.transaction() as repo:
            rows = repo.delegation(request_id, owner)
            if not rows:
                raise NotFound("Delegation not found")
            return [WorkflowRun.model_validate(row) for row in rows]

    def _submit(
        self,
        repo: Repository,
        data: StartRun,
        actor: str,
        correlation_id: UUID | None,
        owner_id: UUID | None,
        origin_ref: UUID | None,
        task: TaskPlan | None = None,
    ) -> WorkflowRun:
        existing = repo.by_key(data.idempotency_key)
        if existing is not None:
            self._verify_plan(existing, task, correlation_id)
            return self._repeat(existing, data, owner_id)
        try:
            workflow = self.workflows.resolve(data.workflow_id, data.workflow_version)
        except KeyError:
            raise NotFound("Workflow version not found") from None
        definitions = {
            (node.agent, node.agent_version): self.registry.resolve(
                node.agent or "",
                node.agent_version or "",
            )
            for node in workflow.nodes
            if node.kind == "agent"
        }
        if not all(item.active for item in definitions.values()):
            raise Conflict("A workflow agent version is inactive")
        entry = next(node for node in workflow.nodes if node.id == workflow.entrypoint)
        if entry.kind == "agent":
            try:
                definition = definitions[entry.agent, entry.agent_version]
                self.registry.schemas.validate(
                    definition.input_schema,
                    mapped_input(entry, data.input, {}),
                )
            except ValueError:
                raise InvalidInput("Input failed workflow entrypoint validation") from None
        now = datetime.now(UTC)
        run_id = uuid4()
        row = repo.insert_run(
            RunRow(
                id=run_id,
                correlation_id=correlation_id or uuid4(),
                owner_id=owner_id,
                origin_ref=origin_ref,
                delegation=task.model_dump(mode="json") if task else None,
                workflow_id=workflow.id,
                workflow_version=workflow.version,
                workflow_definition=workflow.model_dump(mode="json"),
                agent_definitions=[item.model_dump(mode="json") for item in definitions.values()],
                status=RunStatus.QUEUED,
                input=data.input,
                idempotency_key=data.idempotency_key,
                created_at=now,
                updated_at=now,
            )
        )
        if row.id == run_id:
            event(repo, row, "submitted", actor)
        self._verify_plan(row, task, correlation_id)
        return self._repeat(row, data, owner_id)

    @staticmethod
    def _verify_plan(row: RunRow, task: TaskPlan | None, correlation: UUID | None) -> None:
        if task is not None and (
            row.delegation != task.model_dump(mode="json") or row.correlation_id != correlation
        ):
            raise Conflict("Delegation identity or plan differs")

    @staticmethod
    def _repeat(row: RunRow, data: StartRun, owner_id: UUID | None) -> WorkflowRun:
        if (
            row.owner_id != owner_id
            or row.workflow_id != data.workflow_id
            or row.input != data.input
            or data.workflow_version not in {None, row.workflow_version}
        ):
            raise Conflict("Idempotency key was used for a different request")
        return WorkflowRun.model_validate(row)

    def owned_runs(self, owner_id: UUID, *, failed: bool = False) -> list[WorkflowRun]:
        with self.transaction() as repo:
            return [
                WorkflowRun.model_validate(row) for row in repo.owned_runs(owner_id, failed=failed)
            ]

    def owned_run(self, run_id: UUID, owner_id: UUID) -> WorkflowRun:
        run = self.get(run_id)
        if run.owner_id != owner_id:
            raise NotFound("Run not found")
        return run

    def owned_approvals(self, owner_id: UUID) -> list[ApprovalRequest]:
        with self.transaction() as repo:
            return [ApprovalRequest.model_validate(row) for row in repo.owned_approvals(owner_id)]

    def owned_usage(self, owner_id: UUID) -> list[ProviderUsage]:
        with self.transaction() as repo:
            return [
                ProviderUsage.model_validate(row.metadata_json)
                for row in repo.owned_usage(owner_id)
            ]

    def owned_approval(self, approval_id: UUID, owner_id: UUID) -> ApprovalRequest:
        with self.transaction() as repo:
            row = repo.approval(approval_id)
            if row is None or self._run(repo, row.run_id).owner_id != owner_id:
                raise NotFound("Approval not found")
            return ApprovalRequest.model_validate(row)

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

    def events(self, run_id: UUID) -> list[RunEvent]:
        with self.transaction() as repo:
            self._run(repo, run_id)
            return [RunEvent.model_validate(row) for row in repo.events(run_id)]

    def retention(self, days: int) -> list[RetentionCandidate]:
        with self.transaction() as repo:
            cutoff = datetime.now(UTC) - timedelta(days=days)
            return [RetentionCandidate.model_validate(row) for row in repo.retention(cutoff)]

    def cancel(self, run_id: UUID, actor: str, *, only_queued: bool = False) -> WorkflowRun:
        with self.transaction() as repo:
            row = self._run(repo, run_id, lock=True)
            if only_queued and row.status != RunStatus.QUEUED:
                raise Conflict("Run has left the queue")
            if row.status == RunStatus.CANCELLED or row.cancel_requested_at is not None:
                return WorkflowRun.model_validate(row)
            if row.status in TERMINAL_STATUSES:
                raise Conflict("Run has already finished")
            row.cancel_requested_at = datetime.now(UTC)
            if row.status == RunStatus.RUNNING:
                event(repo, row, "cancel_requested", actor)
            else:
                set_status(repo, row, RunStatus.CANCELLED, "cancelled", actor)
            return WorkflowRun.model_validate(row)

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
            if run.status != RunStatus.WAITING:
                raise Conflict("Run is no longer waiting for approval")
            action = "approval_granted" if decision.approved else "approval_denied"
            set_status(repo, run, RunStatus.QUEUED, action, actor)
            row.approved = decision.approved
            row.decided_at = datetime.now(UTC)
            row.decided_by = actor
            return ApprovalRequest.model_validate(row)

    def claim(self, lane: RunLane | None = None) -> WorkflowRun | None:
        with self.transaction() as repo:
            row = repo.next_run(lane)
            if row is None:
                return None
            row.claim_id = uuid4()
            set_status(repo, row, RunStatus.RUNNING, "claimed")
            return WorkflowRun.model_validate(row)

    def execution_budget(self, run: WorkflowRun) -> int | None:
        with self.transaction() as repo:
            policy = repo.schedule_policy(self._run(repo, run.id))
            return Schedule.model_validate(policy).max_duration_seconds if policy else None

    def defer_claim(self, run: WorkflowRun) -> bool:
        """Yield at a safe checkpoint while retaining the same run and attempts."""
        with self.transaction() as repo:
            row = self.assert_claim(repo, run, allow_cancel=True)
            policy = repo.schedule_policy(row)
            if row.cancel_requested_at or not policy:
                return False
            slices = sum(item.action == EXECUTION_SLICE_EXPIRED for item in repo.events(run.id))
            if slices + 1 >= Schedule.model_validate(policy).max_attempts:
                return False
            set_status(repo, row, RunStatus.QUEUED, EXECUTION_SLICE_EXPIRED)
            return True

    def reconcile(self, lane: RunLane | None = None) -> None:
        with self.transaction() as repo:
            for candidate in repo.runs(RunStatus.RUNNING, lane):
                run = self._run(repo, candidate.id, lock=True)
                for attempt in repo.attempts(run.id):
                    if attempt.status == AttemptStatus.RUNNING:
                        attempt.status = AttemptStatus.INTERRUPTED
                        attempt.error_code = "worker_interrupted"
                        attempt.retryable = True
                        attempt.finished_at = datetime.now(UTC)
                status = RunStatus.CANCELLED if run.cancel_requested_at else RunStatus.QUEUED
                set_status(repo, run, status, "reconciled")

    def approval_for(self, run_id: UUID) -> ApprovalRequest | None:
        with self.transaction() as repo:
            row = repo.run_approval(run_id)
            return ApprovalRequest.model_validate(row) if row else None

    def assert_claim(
        self,
        repo: Repository,
        run: WorkflowRun,
        *,
        allow_cancel: bool = False,
    ) -> RunRow:
        row = self._run(repo, run.id, lock=True)
        if row.status != RunStatus.RUNNING or not run.claim_id or row.claim_id != run.claim_id:
            raise ClaimLost
        if row.cancel_requested_at and not allow_cancel:
            raise CancellationRequested
        return row

    def settle(
        self,
        run: WorkflowRun,
        status: RunStatus,
        *,
        output: Payload | None = None,
        error_code: str | None = None,
    ) -> None:
        with self.transaction() as repo:
            row = self.assert_claim(repo, run, allow_cancel=True)
            if row.cancel_requested_at:
                status, output, error_code = RunStatus.CANCELLED, None, None
            set_status(repo, row, status, "settled")
            row.output = output
            row.error_code = error_code
            if status == RunStatus.WAITING and repo.run_approval(run.id) is None:
                repo.add_approval(
                    ApprovalRow(id=uuid4(), run_id=run.id, created_at=datetime.now(UTC))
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
