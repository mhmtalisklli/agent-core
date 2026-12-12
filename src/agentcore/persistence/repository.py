from collections.abc import Sequence
from datetime import datetime
from typing import Protocol
from uuid import UUID

from sqlalchemy import Integer, and_, cast, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from sqlalchemy.sql import Select

from agentcore.contracts import TERMINAL_STATUSES, AttemptStatus, Payload, RunStatus
from agentcore.persistence.models import ApprovalRow, AttemptRow, RunEventRow, RunRow, UsageRow
from agentcore.platform.models import OccurrenceRow
from agentcore.platform.schedule import CRITICAL_PRIORITY, RunLane


class Repository(Protocol):
    def delegation(self, request_id: UUID, owner_id: UUID) -> Sequence[RunRow]: ...
    def owned_runs(self, owner_id: UUID, *, failed: bool = False) -> Sequence[RunRow]: ...
    def owned_approvals(self, owner_id: UUID) -> Sequence[ApprovalRow]: ...
    def owned_usage(self, owner_id: UUID) -> Sequence[UsageRow]: ...
    def insert_run(self, run: RunRow) -> RunRow: ...
    def by_key(self, key: str) -> RunRow | None: ...
    def add_event(self, event: RunEventRow) -> None: ...
    def events(self, run_id: UUID) -> Sequence[RunEventRow]: ...
    def retention(self, cutoff: datetime) -> Sequence[RunRow]: ...
    def run(self, run_id: UUID, *, lock: bool = False) -> RunRow | None: ...
    def runs(
        self, status: RunStatus | None = None, lane: RunLane | None = None
    ) -> Sequence[RunRow]: ...
    def next_run(self, lane: RunLane | None = None) -> RunRow | None: ...
    def schedule_policy(self, run: RunRow) -> Payload | None: ...
    def attempts(self, run_id: UUID, node_id: str | None = None) -> Sequence[AttemptRow]: ...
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

    def delegation(self, request_id: UUID, owner_id: UUID) -> Sequence[RunRow]:
        return self.session.scalars(
            select(RunRow)
            .where(
                RunRow.origin_ref == request_id,
                RunRow.owner_id == owner_id,
                RunRow.delegation["task_id"].astext.is_not(None),
            )
            .order_by(RunRow.created_at, RunRow.id)
        ).all()

    def owned_runs(self, owner_id: UUID, *, failed: bool = False) -> Sequence[RunRow]:
        query = select(RunRow).where(RunRow.owner_id == owner_id)
        if failed:
            query = query.where(RunRow.status == RunStatus.FAILED)
        return self.session.scalars(
            query.order_by(RunRow.updated_at.desc(), RunRow.id).limit(20)
        ).all()

    def owned_approvals(self, owner_id: UUID) -> Sequence[ApprovalRow]:
        return self.session.scalars(
            select(ApprovalRow)
            .join(RunRow, RunRow.id == ApprovalRow.run_id)
            .where(
                RunRow.owner_id == owner_id,
                RunRow.status == RunStatus.WAITING,
                ApprovalRow.approved.is_(None),
            )
            .order_by(ApprovalRow.created_at)
            .limit(20)
        ).all()

    def owned_usage(self, owner_id: UUID) -> Sequence[UsageRow]:
        return self.session.scalars(
            select(UsageRow)
            .join(RunRow, RunRow.id == UsageRow.run_id)
            .where(RunRow.owner_id == owner_id)
            .order_by(UsageRow.created_at.desc(), UsageRow.id)
            .limit(100)
        ).all()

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

    def by_key(self, key: str) -> RunRow | None:
        return self.session.scalar(select(RunRow).where(RunRow.idempotency_key == key))

    def add_event(self, event: RunEventRow) -> None:
        self.session.add(event)

    def events(self, run_id: UUID) -> Sequence[RunEventRow]:
        return self.session.scalars(
            select(RunEventRow).where(RunEventRow.run_id == run_id).order_by(RunEventRow.id)
        ).all()

    def retention(self, cutoff: datetime) -> Sequence[RunRow]:
        return self.session.scalars(
            select(RunRow)
            .where(
                RunRow.status.in_(TERMINAL_STATUSES),
                RunRow.updated_at < cutoff,
            )
            .order_by(RunRow.updated_at, RunRow.id)
            .limit(100)
        ).all()

    def run(self, run_id: UUID, *, lock: bool = False) -> RunRow | None:
        statement = select(RunRow).where(RunRow.id == run_id)
        return self.session.scalar(statement.with_for_update() if lock else statement)

    @staticmethod
    def _prioritized(statement: Select[RunRow], lane: RunLane | None) -> Select[RunRow]:
        priority = func.coalesce(cast(OccurrenceRow.policy["priority"].astext, Integer), 20)
        statement = statement.outerjoin(
            OccurrenceRow,
            and_(
                OccurrenceRow.id == RunRow.correlation_id,
                OccurrenceRow.run_id == RunRow.id,
            ),
        )
        if lane is not None:
            statement = statement.where(
                priority >= CRITICAL_PRIORITY
                if lane == "critical"
                else priority < CRITICAL_PRIORITY
            )
        return statement.order_by(priority.desc())

    def runs(
        self, status: RunStatus | None = None, lane: RunLane | None = None
    ) -> Sequence[RunRow]:
        statement = select(RunRow)
        if lane is not None:
            statement = self._prioritized(statement, lane)
        statement = statement.order_by(RunRow.created_at.desc(), RunRow.id)
        if status is not None:
            statement = statement.where(RunRow.status == status)
        else:
            statement = statement.limit(100)
        return self.session.scalars(statement).all()

    def next_run(self, lane: RunLane | None = None) -> RunRow | None:
        return self.session.scalar(
            self._prioritized(select(RunRow).where(RunRow.status == RunStatus.QUEUED), lane)
            .order_by(RunRow.created_at, RunRow.id)
            .limit(1)
            .with_for_update(of=RunRow, skip_locked=True)
        )

    def schedule_policy(self, run: RunRow) -> Payload | None:
        return self.session.scalar(
            select(OccurrenceRow.policy).where(
                OccurrenceRow.id == run.correlation_id, OccurrenceRow.run_id == run.id
            )
        )

    def attempts(self, run_id: UUID, node_id: str | None = None) -> Sequence[AttemptRow]:
        statement = select(AttemptRow).where(AttemptRow.run_id == run_id)
        if node_id is not None:
            statement = statement.where(AttemptRow.node_id == node_id)
        return self.session.scalars(
            statement.order_by(AttemptRow.started_at, AttemptRow.node_id, AttemptRow.attempt)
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
            .join(RunRow, RunRow.id == ApprovalRow.run_id)
            .where(ApprovalRow.approved.is_(None), RunRow.status == RunStatus.WAITING)
            .order_by(ApprovalRow.created_at, ApprovalRow.id)
            .limit(100)
        ).all()

    def add_approval(self, approval: ApprovalRow) -> None:
        self.session.add(approval)

    def add_usage(self, usage: UsageRow) -> None:
        self.session.add(usage)
