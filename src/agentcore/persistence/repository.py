from collections.abc import Sequence
from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from agentcore.contracts import AttemptStatus, RunStatus
from agentcore.persistence.models import ApprovalRow, AttemptRow, RunRow, UsageRow


class Repository(Protocol):
    def insert_run(self, run: RunRow) -> RunRow: ...
    def run(self, run_id: UUID, *, lock: bool = False) -> RunRow | None: ...
    def runs(self, status: RunStatus | None = None) -> Sequence[RunRow]: ...
    def next_run(self) -> RunRow | None: ...
    def attempts(self, run_id: UUID, agent_id: str | None = None) -> Sequence[AttemptRow]: ...
    def interrupted_attempts(self) -> Sequence[AttemptRow]: ...
    def add_attempt(self, attempt: AttemptRow) -> None: ...
    def approval(self, approval_id: UUID, *, lock: bool = False) -> ApprovalRow | None: ...
    def run_approval(self, run_id: UUID) -> ApprovalRow | None: ...
    def pending_approvals(self) -> Sequence[ApprovalRow]: ...
    def add_approval(self, approval: ApprovalRow) -> None: ...
    def add_usage(self, usage: UsageRow) -> None: ...


class PostgresRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def insert_run(self, run: RunRow) -> RunRow:
        values = {column.name: getattr(run, column.name) for column in RunRow.__table__.columns}
        statement = (
            insert(RunRow)
            .values(**values)
            .on_conflict_do_nothing(index_elements=[RunRow.idempotency_key])
        )
        self.session.execute(statement)
        return self.session.scalars(
            select(RunRow).where(RunRow.idempotency_key == run.idempotency_key)
        ).one()

    def run(self, run_id: UUID, *, lock: bool = False) -> RunRow | None:
        statement = select(RunRow).where(RunRow.id == run_id)
        return self.session.scalar(statement.with_for_update() if lock else statement)

    def runs(self, status: RunStatus | None = None) -> Sequence[RunRow]:
        statement = select(RunRow).order_by(RunRow.created_at.desc(), RunRow.id)
        if status is not None:
            statement = statement.where(RunRow.status == status)
        else:
            statement = statement.limit(100)
        return self.session.scalars(statement).all()

    def next_run(self) -> RunRow | None:
        return self.session.scalar(
            select(RunRow)
            .where(RunRow.status == RunStatus.QUEUED)
            .order_by(RunRow.created_at, RunRow.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )

    def attempts(self, run_id: UUID, agent_id: str | None = None) -> Sequence[AttemptRow]:
        statement = select(AttemptRow).where(AttemptRow.run_id == run_id)
        if agent_id is not None:
            statement = statement.where(AttemptRow.agent_id == agent_id)
        return self.session.scalars(
            statement.order_by(AttemptRow.started_at, AttemptRow.agent_id, AttemptRow.attempt)
        ).all()

    def interrupted_attempts(self) -> Sequence[AttemptRow]:
        return self.session.scalars(
            select(AttemptRow).where(AttemptRow.status == AttemptStatus.RUNNING)
        ).all()

    def add_attempt(self, attempt: AttemptRow) -> None:
        self.session.add(attempt)

    def approval(self, approval_id: UUID, *, lock: bool = False) -> ApprovalRow | None:
        statement = select(ApprovalRow).where(ApprovalRow.id == approval_id)
        return self.session.scalar(statement.with_for_update() if lock else statement)

    def run_approval(self, run_id: UUID) -> ApprovalRow | None:
        return self.session.scalar(select(ApprovalRow).where(ApprovalRow.run_id == run_id))

    def pending_approvals(self) -> Sequence[ApprovalRow]:
        return self.session.scalars(
            select(ApprovalRow)
            .where(ApprovalRow.approved.is_(None))
            .order_by(ApprovalRow.created_at, ApprovalRow.id)
            .limit(100)
        ).all()

    def add_approval(self, approval: ApprovalRow) -> None:
        self.session.add(approval)

    def add_usage(self, usage: UsageRow) -> None:
        self.session.add(usage)
