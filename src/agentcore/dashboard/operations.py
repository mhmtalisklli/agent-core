from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

from pydantic import Field, JsonValue
from sqlalchemy import Select, String, and_, cast, func, literal, or_, select, union_all

from agentcore.communication.contracts import Capability
from agentcore.communication.models import OperatorRow
from agentcore.contracts import Contract, RunStatus, WorkflowDefinition
from agentcore.dashboard.contracts import ActionRequest, ActionResult, Page, PageQuery, Period
from agentcore.dashboard.privacy import safe_json, safe_text
from agentcore.dashboard.read import ReadStore, like, page_of, slice_of, utc_range
from agentcore.persistence.models import AttemptRow, ModelCallRow, RunEventRow, RunRow
from agentcore.platform.models import OccurrenceRow, PlatformEventRow, ScheduleRow
from agentcore.platform.scheduler import Scheduler
from agentcore.providers.premium_budget import kill
from agentcore.services.runs import Conflict, InvalidInput, NotFound, RunService


class RunQuery(PageQuery):
    state: RunStatus | None = None
    workflow: str | None = Field(default=None, max_length=64)
    agent: str | None = Field(default=None, max_length=64)


class AgentQuery(PageQuery):
    state: str | None = Field(default=None, max_length=24)


class OccurrenceQuery(PageQuery):
    state: str | None = Field(default=None, max_length=24)
    schedule: str | None = Field(default=None, max_length=64)


class ActivityQuery(PageQuery, Period):
    severity: str | None = Field(default=None, max_length=16)
    agent: str | None = Field(default=None, max_length=64)
    workflow: str | None = Field(default=None, max_length=64)
    task: UUID | None = None
    correlation: UUID | None = None
    provider: str | None = Field(default=None, max_length=32)
    category: str | None = Field(default=None, max_length=64)


class RunCard(Contract):
    id: UUID
    workflow: str
    version: str
    status: str
    created_at: datetime
    updated_at: datetime
    correlation_id: UUID
    error: str | None
    schedule: str | None = None
    priority: int | None = None
    started_at: datetime | None = None
    elapsed_seconds: int | None = None
    attempt_count: int = 0


class RunDetail(Contract):
    run: RunCard
    input: JsonValue
    output: JsonValue
    nodes: list[JsonValue]
    attempts: list[JsonValue]
    events: list[JsonValue]
    actions: list[str]


class AgentCard(Contract):
    id: str
    version: str
    implementation: str
    permissions: list[str]
    state: str
    workflow: str | None = None
    run_id: UUID | None = None
    started_at: datetime | None = None
    elapsed_seconds: int | None = None
    last_heartbeat: datetime | None = None
    last_activity: datetime | None = None
    last_success: datetime | None = None
    next_at: datetime | None = None
    next_schedule: str | None = None
    provider: str | None = None
    model: str | None = None
    model_observed_at: datetime | None = None
    calls: int = 0
    successful: int = 0
    failed: int = 0


class AgentDetail(Contract):
    agent: AgentCard
    errors: list[JsonValue]
    recent: list[JsonValue]


class Activity(Contract):
    id: str
    at: datetime
    source: str
    event: str
    severity: str
    status: str | None = None
    workflow: str | None = None
    agent: str | None = None
    task: str | None = None
    correlation: str | None = None
    provider: str | None = None
    category: str | None = None


class ScheduleCard(Contract):
    id: str
    workflow: str
    paused: bool
    enabled: bool
    manual: bool
    priority: int
    next_at: datetime | None
    last_at: datetime | None
    policy: str
    retries: int


class Occurrence(Contract):
    id: UUID
    schedule: str
    workflow: str | None
    state: str
    run_id: UUID | None
    at: datetime
    ready_at: datetime
    deadline: datetime | None
    attempt: int
    priority: int | None


def attempt_data(row: AttemptRow) -> JsonValue:
    return {
        "node": row.node_id,
        "agent": row.agent_id,
        "attempt": row.attempt,
        "status": row.status,
        "started_at": row.started_at.isoformat(),
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
        "retry_at": row.retry_at.isoformat() if row.retry_at else None,
        "retryable": row.retryable,
        "duration_ms": row.duration_ms,
        "error": safe_text(row.error_code) if row.error_code else None,
        "output": safe_json(row.output),
    }


class Operations:
    def __init__(
        self,
        store: ReadStore,
        runs: RunService,
        scheduler: Scheduler | None,
        research_events: Select[Any] | None = None,
    ) -> None:
        self.store, self.runs, self.scheduler = store, runs, scheduler
        self.research_events = research_events

    def _cards(self, entries: list[RunRow], db: Any) -> list[RunCard]:
        ids = [row.id for row in entries]
        attempts = {
            key: (start, count)
            for key, start, count in db.execute(
                select(AttemptRow.run_id, func.min(AttemptRow.started_at), func.count())
                .where(AttemptRow.run_id.in_(ids))
                .group_by(AttemptRow.run_id)
            )
        }
        scopes = {
            row.run_id: row
            for row in db.scalars(select(OccurrenceRow).where(OccurrenceRow.run_id.in_(ids)))
        }
        now = datetime.now(UTC)
        items = []
        for row in entries:
            started, count = attempts.get(row.id, (None, 0))
            occurrence = scopes.get(row.id)
            plan = (
                self.scheduler.plans.get(occurrence.schedule_id)
                if self.scheduler and occurrence
                else None
            )
            finish = now if row.status == "running" else row.updated_at
            items.append(
                RunCard(
                    id=row.id,
                    workflow=row.workflow_id,
                    version=row.workflow_version,
                    status=row.status,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                    correlation_id=row.correlation_id,
                    error=row.error_code,
                    schedule=occurrence.schedule_id if occurrence else None,
                    priority=plan.priority if plan else None,
                    started_at=started,
                    elapsed_seconds=max(0, int((finish - started).total_seconds()))
                    if started
                    else None,
                    attempt_count=count,
                )
            )
        return items

    def tasks(self, opts: RunQuery) -> Page[RunCard]:
        query = select(RunRow)
        if opts.state:
            query = query.where(RunRow.status == opts.state)
        if opts.workflow:
            query = query.where(RunRow.workflow_id == opts.workflow)
        if opts.agent:
            query = query.where(
                select(AttemptRow.run_id)
                .where(
                    AttemptRow.run_id == RunRow.id,
                    AttemptRow.agent_id == opts.agent,
                )
                .exists()
            )
        if opts.q.strip():
            term = like(opts.q)
            query = query.where(
                or_(
                    RunRow.workflow_id.ilike(term),
                    RunRow.error_code.ilike(term),
                    cast(RunRow.id, String).ilike(term),
                )
            )
        column = {
            "status": RunRow.status,
            "workflow": RunRow.workflow_id,
            "updated_at": RunRow.updated_at,
        }.get(opts.sort, RunRow.created_at)
        query = query.order_by(
            column.asc() if opts.direction == "asc" else column.desc(), RunRow.id
        )
        with self.store.snapshot() as db:
            rows: Page[RunRow] = page_of(db, query, opts, lambda row: row)
            return Page(
                items=self._cards(rows.items, db), total=rows.total, page=opts.page, size=opts.size
            )

    def task(self, key: UUID) -> RunDetail:
        with self.store.snapshot() as db:
            row = db.get(RunRow, key)
            if row is None:
                raise NotFound("Task not found")
            run = self._cards([row], db)[0]
            if row.workflow_definition:
                nodes = WorkflowDefinition.model_validate(row.workflow_definition).nodes
            else:
                definition = self.runs.workflows.definitions.get((run.workflow, run.version))
                nodes = definition.nodes if definition else ()
            attempts = list(
                db.scalars(
                    select(AttemptRow)
                    .where(AttemptRow.run_id == key)
                    .order_by(AttemptRow.started_at, AttemptRow.node_id)
                    .limit(100)
                )
            )
            events = list(
                db.scalars(
                    select(RunEventRow)
                    .where(RunEventRow.run_id == key)
                    .order_by(RunEventRow.created_at.desc())
                    .limit(100)
                )
            )
            actions = []
            if (
                row.status in {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.WAITING}
                and not row.cancel_requested_at
            ):
                actions.append("cancel")
            if row.status == RunStatus.FAILED and run.schedule and self.scheduler:
                actions.append("retry")
            return RunDetail(
                run=run,
                input=safe_json(row.input),
                output=safe_json(row.output),
                nodes=[
                    {
                        "id": node.id,
                        "kind": node.kind,
                        "agent": node.agent,
                        "next": node.next,
                        "routes": dict(node.routes),
                    }
                    for node in nodes
                ],
                attempts=[attempt_data(entry) for entry in attempts],
                events=[
                    {
                        "event": entry.action,
                        "status": entry.status,
                        "at": entry.created_at.isoformat(),
                    }
                    for entry in events
                ],
                actions=actions,
            )

    def schedules(self) -> list[ScheduleCard]:
        if not self.scheduler:
            return []
        with self.store.snapshot() as db:
            states = {row.id: row for row in db.scalars(select(ScheduleRow))}
            return sorted(
                (
                    ScheduleCard(
                        id=plan.id,
                        workflow=plan.workflow,
                        paused=bool(row and row.paused),
                        enabled=plan.enabled,
                        manual=plan.manual_only,
                        priority=plan.priority,
                        next_at=row.next_at if row else None,
                        last_at=row.last_at if row else None,
                        policy=plan.missed,
                        retries=plan.max_attempts - 1,
                    )
                    for plan in self.scheduler.plans.values()
                    for row in [states.get(plan.id)]
                ),
                key=lambda item: (
                    not item.enabled or item.paused,
                    item.next_at is None,
                    item.next_at,
                    item.id,
                ),
            )

    def occurrences(self, opts: OccurrenceQuery) -> Page[Occurrence]:
        query = select(OccurrenceRow)
        if opts.schedule:
            query = query.where(OccurrenceRow.schedule_id == opts.schedule)
        if opts.state:
            query = query.where(OccurrenceRow.state == opts.state)
        if opts.q.strip():
            query = query.where(OccurrenceRow.schedule_id.ilike(like(opts.q)))
        column = {
            "schedule": OccurrenceRow.schedule_id,
            "state": OccurrenceRow.state,
            "attempt": OccurrenceRow.attempt,
        }.get(opts.sort, OccurrenceRow.scheduled_at)
        query = query.order_by(
            column.asc() if opts.direction == "asc" else column.desc(), OccurrenceRow.id
        )
        plans = self.scheduler.plans if self.scheduler else {}

        def item(row: OccurrenceRow) -> Occurrence:
            plan = plans.get(row.schedule_id)
            return Occurrence(
                id=row.id,
                schedule=row.schedule_id,
                workflow=plan.workflow if plan else None,
                state=row.state,
                run_id=row.run_id,
                at=row.scheduled_at,
                ready_at=row.ready_at,
                deadline=row.deadline,
                attempt=row.attempt,
                priority=plan.priority if plan else None,
            )

        with self.store.snapshot() as db:
            return page_of(db, query, opts, item)

    def agents(self, opts: AgentQuery, ready: bool) -> Page[AgentCard]:
        now = datetime.now(UTC)
        schedules = [
            item for item in self.schedules() if item.enabled and not item.paused and item.next_at
        ]
        by_agent: dict[str, str] = {}
        for scheduled in schedules:
            workflow = self.runs.workflows.resolve(scheduled.workflow, None)
            for node in workflow.nodes:
                if node.agent:
                    by_agent.setdefault(node.agent, scheduled.id)
        by_schedule = {item.id: item for item in schedules}
        with self.store.snapshot() as db:
            stats = {
                row.agent: row
                for row in db.execute(
                    select(
                        AttemptRow.agent_id.label("agent"),
                        func.count().label("calls"),
                        func.count().filter(AttemptRow.status == "succeeded").label("successful"),
                        func.count().filter(AttemptRow.status == "failed").label("failed"),
                        func.max(AttemptRow.finished_at)
                        .filter(AttemptRow.status == "succeeded")
                        .label("last_success"),
                        func.max(
                            func.coalesce(AttemptRow.finished_at, AttemptRow.started_at)
                        ).label("last_activity"),
                    ).group_by(AttemptRow.agent_id)
                )
            }
            active = {
                attempt.agent_id: (attempt, run)
                for attempt, run in db.execute(
                    select(AttemptRow, RunRow)
                    .join(RunRow, RunRow.id == AttemptRow.run_id)
                    .where(AttemptRow.status == "running", RunRow.status == "running")
                    .order_by(AttemptRow.started_at)
                )
            }
            agents = []
            for configured in self.runs.agents():
                measured, current = stats.get(configured.id), active.get(configured.id)
                attempt, run = current if current else (None, None)
                next_plan = by_schedule.get(by_agent.get(configured.id, ""))
                call = None
                if attempt and run:
                    call = db.scalar(
                        select(ModelCallRow)
                        .where(
                            ModelCallRow.correlation_id == run.correlation_id,
                            ModelCallRow.created_at >= attempt.started_at,
                        )
                        .order_by(ModelCallRow.created_at.desc())
                        .limit(1)
                    )
                agents.append(
                    AgentCard(
                        id=configured.id,
                        version=configured.version,
                        implementation=configured.implementation,
                        permissions=sorted(configured.permissions),
                        state="unavailable"
                        if not ready or not configured.active
                        else "active"
                        if current
                        else "idle",
                        workflow=run.workflow_id if run else None,
                        run_id=run.id if run else None,
                        started_at=attempt.started_at if attempt else None,
                        elapsed_seconds=int((now - attempt.started_at).total_seconds())
                        if attempt
                        else None,
                        last_activity=measured.last_activity if measured else None,
                        last_success=measured.last_success if measured else None,
                        next_at=next_plan.next_at if next_plan else None,
                        next_schedule=next_plan.id if next_plan else None,
                        provider=call.provider
                        if call
                        else configured.provider.provider
                        if configured.provider
                        else None,
                        model=call.model
                        if call
                        else configured.provider.model
                        if configured.provider
                        else None,
                        model_observed_at=call.created_at if call else None,
                        calls=measured.calls if measured else 0,
                        successful=measured.successful if measured else 0,
                        failed=measured.failed if measured else 0,
                    )
                )
        q = opts.q.strip().casefold()
        result = [
            row
            for row in agents
            if (not opts.state or row.state == opts.state)
            and (
                not q
                or q in f"{row.id} {row.implementation} {' '.join(row.permissions)}".casefold()
            )
        ]
        if opts.sort in {"calls", "failed", "successful", "id", "state"}:
            result.sort(
                key=lambda row: (getattr(row, opts.sort), row.id), reverse=opts.direction == "desc"
            )
        else:
            result.sort(key=lambda row: (row.state != "active", row.state == "unavailable", row.id))
        return slice_of(result, opts)

    def agent(self, key: str, ready: bool) -> AgentDetail:
        entry = next(
            (row for row in self.agents(AgentQuery(size=100), ready).items if row.id == key), None
        )
        if entry is None:
            raise NotFound("Agent not found")
        with self.store.snapshot() as db:
            query = (
                select(AttemptRow)
                .where(AttemptRow.agent_id == key)
                .order_by(AttemptRow.started_at.desc())
            )
            errors = [
                attempt_data(row)
                for row in db.scalars(query.where(AttemptRow.status == "failed").limit(20))
            ]
            recent = [attempt_data(row) for row in db.scalars(query.limit(20))]
        return AgentDetail(agent=entry, errors=errors, recent=recent)

    def summary(self) -> dict[str, Any]:
        now = datetime.now(UTC)
        with self.store.snapshot() as db:
            counts = dict(
                db.execute(select(RunRow.status, func.count()).group_by(RunRow.status))
                .tuples()
                .all()
            )
            trend = db.execute(
                select(
                    func.date_trunc("hour", RunEventRow.created_at).label("hour"),
                    RunEventRow.status,
                    func.count().label("count"),
                )
                .where(
                    RunEventRow.created_at >= now - timedelta(hours=24),
                    RunEventRow.action == "settled",
                )
                .group_by("hour", RunEventRow.status)
                .order_by("hour")
            )
            return {"counts": counts, "trend": [dict(row._mapping) for row in trend]}

    def perform(self, request: ActionRequest, actor: str) -> ActionResult:
        scheduler = self.scheduler
        if scheduler is None or (owner := scheduler.owner()) is None:
            raise Conflict("No authorized local owner")
        with self.runs.sessions() as db:
            authorized = db.get(OperatorRow, owner)
            if authorized is None or not authorized.active:
                raise Conflict("No authorized local owner")
            capabilities = set(authorized.capabilities)
        if request.operation == "cancel" or request.operation == "retry":
            try:
                key = UUID(request.target)
            except ValueError:
                raise InvalidInput("Invalid task identity") from None
            self.runs.owned_run(key, owner)
            if request.operation == "cancel":
                if Capability.CANCEL not in capabilities:
                    raise NotFound("Operation not authorized")
                result = self.runs.cancel(key, actor)
                return ActionResult(
                    operation=request.operation, target=request.target, run_id=result.id
                )
            if (
                Capability.SUBMIT not in capabilities
                or self.runs.get(key).status != RunStatus.FAILED
            ):
                raise Conflict("Task cannot be retried")
            with self.store.snapshot() as db:
                scope = db.scalar(
                    select(OccurrenceRow.schedule_id).where(OccurrenceRow.run_id == key).limit(1)
                )
            if scope is None:
                raise Conflict("No supported retry for this task")
            submitted = scheduler.control(scope, "run", owner, request.request_id)
            return ActionResult(
                operation=request.operation, target=request.target, run_id=UUID(submitted)
            )
        if Capability.SUBMIT not in capabilities:
            raise NotFound("Operation not authorized")
        if request.operation == "stop_premium":
            if request.target != "premium":
                raise InvalidInput("Invalid premium target")
            kill(self.runs.sessions, actor)
        else:
            scheduler.control(request.target, request.operation, owner, request.request_id)
        return ActionResult(operation=request.operation, target=request.target)

    def activity(self, opts: ActivityQuery) -> Page[Activity]:
        null = literal(None, String)
        run, call, attempt, event, platform = (
            RunRow,
            ModelCallRow,
            AttemptRow,
            RunEventRow,
            PlatformEventRow,
        )
        platform_task = cast(platform.data["run_id"].astext, String)
        items = union_all(
            select(
                literal("run:") + cast(event.id, String),
                event.created_at,
                literal("workflow"),
                event.action,
                event.status,
                run.workflow_id,
                null,
                cast(run.id, String),
                cast(run.correlation_id, String),
                null,
                null,
            ).join(run, run.id == event.run_id),
            select(
                literal("attempt:")
                + cast(attempt.run_id, String)
                + literal(":")
                + attempt.node_id
                + literal(":")
                + cast(attempt.attempt, String),
                func.coalesce(attempt.finished_at, attempt.started_at),
                literal("agent"),
                attempt.node_id,
                attempt.status,
                run.workflow_id,
                attempt.agent_id,
                cast(run.id, String),
                cast(run.correlation_id, String),
                null,
                null,
            ).join(run, run.id == attempt.run_id),
            select(
                literal("model:") + cast(call.id, String),
                call.created_at,
                literal("provider"),
                call.model,
                call.outcome,
                run.workflow_id,
                null,
                cast(run.id, String),
                cast(call.correlation_id, String),
                call.provider,
                null,
            ).outerjoin(run, run.correlation_id == call.correlation_id),
            select(
                literal("platform:") + platform.key,
                platform.created_at,
                platform.source,
                platform.kind,
                platform.data["status"].astext,
                platform.data["workflow"].astext,
                null,
                platform_task,
                platform.data["correlation_id"].astext,
                null,
                platform.data["category"].astext,
            ).where(platform.kind != "model_http_observed"),
            *([self.research_events] if self.research_events is not None else []),
        ).cte("entry", nesting=True)
        # Unique field aliases are required because several unions project literal NULL columns.
        cols = list(items.c)
        view = select(
            *(
                col.label(label)
                for col, label in zip(
                    cols,
                    (
                        "id",
                        "at",
                        "source",
                        "event",
                        "status",
                        "workflow",
                        "agent",
                        "task",
                        "correlation",
                        "provider",
                        "category",
                    ),
                    strict=True,
                )
            )
        ).subquery()
        c = view.c
        warning = or_(
            c.status.in_(
                ("timeout", "unavailable", "interrupted", "rate_limited", "retry", "skipped")
            ),
            c.event.in_(("service_degraded", "provider_unavailable", "quota_exhausted")),
        )
        error = or_(
            c.status.in_(("failed", "invalid_output", "rejected")), c.event == "workflow_failed"
        )
        query = select(view)
        start, end = utc_range(opts)
        if start:
            query = query.where(c.at >= start)
        if end:
            query = query.where(c.at < end)
        if opts.severity == "error":
            query = query.where(error)
        if opts.severity == "warning":
            query = query.where(warning)
        if opts.severity == "info":
            query = query.where(and_(~func.coalesce(error, False), ~func.coalesce(warning, False)))
        for key in ("agent", "workflow", "task", "correlation", "provider", "category"):
            if value := getattr(opts, key):
                query = query.where(c[key] == str(value))
        if opts.q.strip():
            term = like(opts.q)
            query = query.where(
                or_(
                    *(
                        c[key].ilike(term)
                        for key in ("event", "source", "status", "workflow", "agent", "correlation")
                    )
                )
            )
        query = query.add_columns(error.label("is_error"), warning.label("is_warning"))
        with self.store.snapshot() as db:
            total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
            page = db.execute(
                query.order_by(c.at.asc() if opts.direction == "asc" else c.at.desc(), c.id)
                .offset(opts.offset)
                .limit(opts.size)
            ).mappings()
            values = []
            for row in page:
                data = {
                    key: safe_text(value) if isinstance(value, str) else value
                    for key, value in row.items()
                    if key not in {"is_error", "is_warning"}
                }
                values.append(
                    Activity.model_validate(
                        data
                        | {
                            "severity": "error"
                            if row["is_error"]
                            else "warning"
                            if row["is_warning"]
                            else "info"
                        }
                    )
                )
            return Page(items=values, total=total, page=opts.page, size=opts.size)
