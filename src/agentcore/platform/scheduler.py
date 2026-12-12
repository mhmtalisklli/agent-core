from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from threading import Event
from time import monotonic
from uuid import UUID, uuid5
from zoneinfo import ZoneInfo

from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from agentcore.contracts import TERMINAL_STATUSES, Payload, RunStatus, StartRun, WorkflowRun
from agentcore.observability.events import worker_event
from agentcore.persistence.models import AttemptRow, RunEventRow, RunRow
from agentcore.platform.events import EventKind, record
from agentcore.platform.models import OccurrenceRow, PlatformEventRow, ScheduleRow
from agentcore.platform.schedule import CRITICAL_PRIORITY, Schedule
from agentcore.services.runs import (
    EXECUTION_SLICE_EXPIRED,
    Conflict,
    InvalidInput,
    NotFound,
    RunService,
)

NAMESPACE = UUID("a1327894-43fc-4389-a4de-8fd5304a7437")
LOCK = 912570461


@dataclass(frozen=True)
class MissingOutput:
    schedule: str
    due: datetime
    input: Payload


class Scheduler:
    def __init__(
        self,
        runs: RunService,
        plans: dict[str, Schedule],
        owner: Callable[[], UUID | None],
        *,
        poll_seconds: float = 2,
        cooldown_seconds: int = 900,
        missing_output: Callable[[Session, datetime], MissingOutput | None] | None = None,
    ) -> None:
        self.runs, self.plans, self.owner = runs, plans, owner
        self.poll_seconds, self.cooldown = poll_seconds, timedelta(seconds=cooldown_seconds)
        self.ready = Event()
        self.missing_output = missing_output
        self._next_output_probe: datetime | None = None
        self.last_tick_ms: float | None = None
        self.heartbeat_at: datetime | None = None
        for plan in plans.values():
            runs.workflows.resolve(plan.workflow, None)

    def _sync(self, db: Session, now: datetime) -> None:
        for plan in self.plans.values():
            row = db.get(ScheduleRow, plan.id)
            fingerprint = plan.fingerprint()
            if row is None:
                db.add(
                    ScheduleRow(
                        id=plan.id, fingerprint=fingerprint, paused=False, next_at=plan.first(now)
                    )
                )
            elif fingerprint != row.fingerprint:
                row.fingerprint, row.next_at = fingerprint, plan.first(now)
        db.flush()

    def run(self, stop: Event) -> None:
        while not stop.is_set():
            started = monotonic()
            try:
                self.tick(datetime.now(UTC))
                self.heartbeat_at = datetime.now(UTC)
                self.ready.set()
            except (SQLAlchemyError, ValueError, Conflict, InvalidInput, NotFound):
                self.ready.clear()
                worker_event("scheduler_unavailable")
            self.last_tick_ms = round((monotonic() - started) * 1000, 2)
            stop.wait(self.poll_seconds)
        self.ready.clear()

    def _lock(self, db: Session) -> None:
        db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": LOCK})

    def tick(self, now: datetime) -> None:
        owner = self.owner()
        expired_queue = []
        with self.runs.sessions.begin() as db:
            if not db.scalar(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": LOCK}):
                return
            self._sync(db, now)
            active = db.scalars(
                select(OccurrenceRow)
                .where(
                    OccurrenceRow.state.in_(("active", "retry")),
                    OccurrenceRow.schedule_id.in_(self.plans),
                )
                .order_by(OccurrenceRow.scheduled_at)
                .limit(100)
            ).all()
            for item in active:
                if item.state == "retry":
                    previous = db.get(RunRow, item.run_id) if item.run_id else None
                    schedule = db.get(ScheduleRow, item.schedule_id)
                    enabled = self.plans[item.schedule_id].enabled
                    if (
                        previous
                        and owner == previous.owner_id
                        and item.ready_at <= now
                        and schedule
                        and not schedule.paused
                        and enabled
                    ):
                        assert owner is not None
                        self._dispatch(db, item, owner, now)
                elif item.run_id:
                    run = db.get(RunRow, item.run_id)
                    if run is None:
                        continue
                    plan = Schedule.model_validate(item.policy)
                    critical = plan.priority >= CRITICAL_PRIORITY
                    if critical and db.scalar(
                        select(RunEventRow.id)
                        .where(
                            RunEventRow.run_id == run.id,
                            RunEventRow.action == EXECUTION_SLICE_EXPIRED,
                        )
                        .limit(1)
                    ):
                        self._overdue(db, item, run, now, "execution")
                    if run.status in TERMINAL_STATUSES:
                        self._complete(db, item, run, now)
                    elif (
                        run.status == RunStatus.QUEUED
                        and run.updated_at + timedelta(seconds=plan.max_queue_seconds) <= now
                    ):
                        if critical:
                            self._overdue(db, item, run, now, "queue")
                        else:
                            expired_queue.append(run.id)
            for plan in sorted(self.plans.values(), key=lambda p: (-p.priority, p.id)):
                row = db.get(ScheduleRow, plan.id)
                assert row is not None
                due = row.next_at
                if not (owner and plan.enabled and not row.paused and due and due <= now):
                    continue
                if self._busy(db, plan.id):
                    continue
                selected, following = self._due(plan, due, now)
                row.next_at = following
                if selected:
                    key = uuid5(NAMESPACE, f"{plan.id}:{selected.astimezone(UTC).isoformat()}")
                    self._start(db, plan, key, selected, owner, now)
                    row.last_at = now
                elif plan.missed == "skip":
                    missed = uuid5(NAMESPACE, f"missed:{plan.id}:{due.isoformat()}")
                    record(
                        db,
                        f"schedule-missed:{missed}",
                        EventKind.MISSED,
                        plan.id,
                        now,
                        {
                            "scheduled_at": due.isoformat(),
                            "workflow": plan.workflow,
                            "status": "skipped",
                            "owner": str(owner),
                            "severity": "critical"
                            if plan.priority >= CRITICAL_PRIORITY
                            else "normal",
                        },
                        notify=plan.priority >= CRITICAL_PRIORITY,
                    )
            if (
                owner
                and self.missing_output
                and (self._next_output_probe is None or self._next_output_probe <= now)
            ):
                if missing := self.missing_output(db, now):
                    self._recover_output(db, missing, owner, now)
                self._next_output_probe = now + timedelta(minutes=1)
        for run_id in expired_queue:
            try:
                self.runs.cancel(run_id, "scheduler", only_queued=True)
            except Conflict:
                continue

    def _recover_output(
        self, db: Session, missing: MissingOutput, owner: UUID, now: datetime
    ) -> None:
        plan = self.plans.get(missing.schedule)
        row = db.get(ScheduleRow, missing.schedule) if plan else None
        if not plan or not plan.enabled or row is None or row.paused:
            return
        key = uuid5(NAMESPACE, f"missing-output:{plan.id}:{missing.due.isoformat()}")
        if db.get(OccurrenceRow, key) or self._busy(db, plan.id):
            return
        run = self._start(
            db, plan.model_copy(update={"input": missing.input}), key, missing.due, owner, now
        )
        record(
            db,
            f"missing-output:{key}",
            EventKind.MISSING_OUTPUT,
            plan.id,
            now,
            {
                "run": str(run),
                "severity": "critical",
                "workflow": plan.workflow,
                "scheduled_at": missing.due.isoformat(),
            },
            notify=True,
        )

    @staticmethod
    def _overdue(db: Session, item: OccurrenceRow, run: RunRow, now: datetime, stage: str) -> None:
        record(
            db,
            f"overdue:{item.id}:{stage}",
            EventKind.OVERDUE,
            item.schedule_id,
            now,
            {
                "run": str(run.id),
                "stage": stage,
                "severity": "critical",
                "workflow": run.workflow_id,
            },
            notify=True,
        )

    @staticmethod
    def _due(
        plan: Schedule, due: datetime, now: datetime
    ) -> tuple[datetime | None, datetime | None]:
        if plan.missed == "catch_up":
            if plan.interval_seconds:
                step = timedelta(seconds=plan.interval_seconds)
                skipped = max(0, (now - due) // step - plan.catch_up_limit + 1)
                due += skipped * step
            elif plan.cron:
                due = max(due, plan.catch_up_floor(now))
            return due, plan.following(due)
        if plan.interval_seconds:
            difference = (now - due) // timedelta(seconds=plan.interval_seconds)
            latest = due + timedelta(seconds=difference * plan.interval_seconds)
        else:
            latest = due
            for _ in range(1500):
                following = plan.following(latest)
                if following is None or following > now:
                    break
                latest = following
            else:
                return (due if plan.missed == "latest" else None), plan.following(now)
        selected = (
            None
            if plan.missed == "skip" and (now - latest > timedelta(seconds=plan.grace_seconds))
            else latest
        )
        return selected, plan.following(latest)

    @staticmethod
    def _busy(db: Session, name: str) -> bool:
        return bool(
            db.scalar(
                select(OccurrenceRow.id)
                .where(
                    OccurrenceRow.schedule_id == name,
                    OccurrenceRow.state.in_(("active", "retry")),
                )
                .limit(1)
            )
        )

    def _start(
        self, db: Session, plan: Schedule, key: UUID, due: datetime, owner: UUID, now: datetime
    ) -> UUID:
        item = db.get(OccurrenceRow, key)
        if item is None:
            item = OccurrenceRow(
                id=key,
                schedule_id=plan.id,
                scheduled_at=due,
                state="active",
                attempt=0,
                ready_at=now,
                policy=plan.model_dump(mode="json"),
            )
            db.add(item)
            self._dispatch(db, item, owner, now)
        assert item.run_id is not None
        return item.run_id

    def _dispatch(self, db: Session, item: OccurrenceRow, owner: UUID, now: datetime) -> None:
        plan = Schedule.model_validate(item.policy)
        item.attempt += 1
        run = self.runs._submit(
            self.runs.repository(db),
            StartRun(
                workflow_id=plan.workflow,
                input=plan.input,
                idempotency_key=f"schedule:{item.id}:{item.attempt}",
            ),
            "scheduler",
            item.id,
            owner,
            None,
        )
        item.run_id, item.state = run.id, "active"
        item.deadline = now + timedelta(seconds=plan.max_queue_seconds)
        record(
            db,
            f"trigger:{item.id}:{item.attempt}",
            EventKind.TRIGGERED,
            plan.id,
            now,
            {"run": str(run.id)},
        )

    def _complete(self, db: Session, item: OccurrenceRow, run: RunRow, now: datetime) -> None:
        plan = Schedule.model_validate(item.policy)
        succeeded = run.status == RunStatus.SUCCEEDED
        timed_out = bool(
            plan.resume_after_deadline
            and run.status == RunStatus.CANCELLED
            and db.scalar(
                select(RunEventRow.id)
                .where(
                    RunEventRow.run_id == run.id,
                    RunEventRow.actor == "scheduler",
                    RunEventRow.action.in_(("cancel_requested", "cancelled")),
                )
                .limit(1)
            )
        )
        completed_checkpoint = False
        if timed_out:
            completed = db.scalars(select(AttemptRow).where(AttemptRow.run_id == run.id)).all()
            # Old, wall-clock cancellations can only prove completion of a terminal graph.
            nodes = (run.workflow_definition or {}).get("nodes", [])
            completed_checkpoint = (
                len(nodes) == 1
                and nodes[0].get("terminal") is True
                and len(completed) == 1
                and completed[0].node_id == nodes[0].get("id")
                and completed[0].status == "succeeded"
                and completed[0].output is not None
            )
            succeeded = completed_checkpoint
        if succeeded:
            item.state = "succeeded"
        elif (run.status == RunStatus.FAILED or timed_out) and item.attempt < plan.max_attempts:
            item.state = "retry"
            item.ready_at = now + timedelta(seconds=plan.retry_seconds)
        else:
            item.state = run.status
        critical = plan.priority >= CRITICAL_PRIORITY
        if critical and run.error_code == EXECUTION_SLICE_EXPIRED:
            self._overdue(db, item, run, now, "execution")
        terminal_kind = (
            EventKind.COMPLETED
            if succeeded
            else (EventKind.CANCELLED if run.status == RunStatus.CANCELLED else EventKind.FAILED)
        )
        record(
            db,
            f"terminal:{run.id}",
            terminal_kind,
            plan.id,
            now,
            {
                "run": str(run.id),
                "owner": str(run.owner_id),
                "workflow": run.workflow_id,
                "status": run.status,
                "severity": "critical" if critical and not succeeded else "normal",
                "scheduler_deadline": timed_out,
                "completed_checkpoint": completed_checkpoint,
            },
            notify=(
                not succeeded
                and item.state != "retry"
                and (terminal_kind == EventKind.CANCELLED or critical or item.attempt > 1)
            ),
        )
        if succeeded and run.output:
            fingerprint = run.output.get("fingerprint") if plan.notify_on_change else None
            previous = self._previous(db, EventKind.REPORT, plan.id) if fingerprint else None
            changed = isinstance(fingerprint, str) and (
                previous is None or previous.data.get("fingerprint") != fingerprint
            )
            if plan.notify_on_success or changed:
                record(
                    db,
                    f"report:{run.id}",
                    EventKind.REPORT,
                    plan.id,
                    now,
                    {"run": str(run.id), "fingerprint": fingerprint},
                    notify=True,
                )
            self._observe(db, item, run, now)

    def _previous(self, db: Session, kind: EventKind, source: str) -> PlatformEventRow | None:
        return db.scalar(
            select(PlatformEventRow)
            .where(PlatformEventRow.source == source, PlatformEventRow.kind == kind)
            .order_by(PlatformEventRow.created_at.desc(), PlatformEventRow.key.desc())
            .limit(1)
        )

    def _observe(self, db: Session, item: OccurrenceRow, run: RunRow, now: datetime) -> None:
        output = run.output or {}
        owner: Payload = {"run": str(run.id), "owner": str(run.owner_id)}
        source = item.schedule_id
        workflow = run.workflow_id
        if workflow == "football_advanced_counts" and run.owner_id is not None:
            candidates = output.get("promotion_ready")
            if isinstance(candidates, list):
                for candidate in candidates:
                    if not isinstance(candidate, str) or not candidate.startswith(
                        "count-candidate:"
                    ):
                        continue
                    key = "count-promotion:" + sha256(candidate.encode()).hexdigest()
                    if self.runs.repository(db).by_key(key) is None:
                        self.runs._submit(
                            self.runs.repository(db),
                            StartRun(
                                workflow_id="football_count_promotion",
                                input={"candidate": candidate},
                                idempotency_key=key,
                            ),
                            "scheduler",
                            run.correlation_id,
                            run.owner_id,
                            None,
                        )
        if workflow == "system_monitor":
            last = self._previous(db, EventKind.HEALTH, source)
            status = output["status"]
            health = output.get("evidence")
            provider = health.get("ollama_ready") if isinstance(health, dict) else None
            record(
                db,
                f"health:{run.id}",
                EventKind.HEALTH,
                source,
                now,
                {"status": status, "ollama": provider},
            )
            if (
                provider is not None
                and last
                and type(last.data.get("ollama")) is bool
                and last.data["ollama"] is not provider
            ):
                event = EventKind.PROVIDER_RECOVERED if provider else EventKind.PROVIDER_UNAVAILABLE
                record(
                    db,
                    f"provider:{run.id}",
                    event,
                    source,
                    now,
                    owner,
                    notify=status == last.data.get("status"),
                )
            if status == "degraded" and (last is None or last.data["status"] != status):
                previous_alert = self._previous(db, EventKind.DEGRADED, source)
                if previous_alert is None or now - previous_alert.created_at >= self.cooldown:
                    record(
                        db,
                        f"degraded:{run.id}",
                        EventKind.DEGRADED,
                        source,
                        now,
                        {**owner, "severity": output.get("severity")},
                        notify=True,
                    )
            if status == "healthy" and last and last.data["status"] == "degraded":
                record(
                    db, f"recovered:{run.id}", EventKind.RECOVERED, source, now, owner, notify=True
                )
        if workflow == "model_research":
            last = self._previous(db, EventKind.CATALOG, source)
            observations = output.get("observations")
            prices: Payload = {}
            if isinstance(observations, list):
                for entry in observations:
                    if isinstance(entry, dict) and entry.get("provider") == "openrouter":
                        prices[str(entry["model"])] = [
                            entry.get("input_usd_per_token"),
                            entry.get("output_usd_per_token"),
                        ]
            verification = output.get("verification", {})
            previous_verification = last.data.get("verification") if last else None
            if verification and verification != previous_verification:
                record(
                    db,
                    f"eligibility:{run.id}",
                    EventKind.ELIGIBILITY,
                    source,
                    now,
                    {**owner, "verification": verification},
                    notify=True,
                )
            previous = last.data.get("prices") if last else None
            frontier = output.get("frontier")
            eligible = frontier.get("eligible", []) if isinstance(frontier, dict) else []
            previous_eligible = last.data.get("eligible", []) if last else []
            new_eligible = isinstance(eligible, list) and any(
                item not in previous_eligible
                for item in eligible
                if isinstance(previous_eligible, list)
            )
            record(
                db,
                f"catalog:{run.id}",
                EventKind.CATALOG,
                source,
                now,
                {
                    "fingerprint": output["fingerprint"],
                    "prices": prices or previous,
                    "eligible": eligible,
                    "verification": verification,
                },
            )
            if isinstance(previous, dict) and any(
                previous[key] != prices[key] for key in previous.keys() & prices.keys()
            ):
                record(db, f"price:{run.id}", EventKind.PRICE, source, now, owner, notify=True)
            discovered = any(
                value == ["0", "0"] and (not isinstance(previous, dict) or key not in previous)
                for key, value in prices.items()
            )
            if new_eligible or discovered or plan_digest(item):
                record(
                    db, f"discovery:{run.id}", EventKind.NEW_MODEL, source, now, owner, notify=True
                )
        if workflow == "model_evaluation":
            last = self._previous(db, EventKind.EVALUATED, source)
            evidence: Payload = {
                **owner,
                "correct": output["correct"],
                "dataset": output["dataset"],
                "available": output["available"],
                "model": output["model"],
                "provider": output["provider"],
                "revision": output["model_revision"],
            }
            record(
                db, f"evaluation:{run.id}", EventKind.EVALUATED, source, now, evidence, notify=True
            )
            errors = output.get("error_codes")
            if isinstance(errors, dict) and {"rate_limited", "budget_exhausted"} & errors.keys():
                alert = self._previous(db, EventKind.QUOTA, source)
                if alert is None or now - alert.created_at >= self.cooldown:
                    record(db, f"quota:{run.id}", EventKind.QUOTA, source, now, owner, notify=True)
            if (
                last
                and all(
                    last.data.get(key) == evidence[key]
                    for key in ("dataset", "model", "provider", "revision")
                )
                and last.data.get("available") is True
                and evidence["available"] is True
                and int(str(evidence["correct"])) <= int(str(last.data["correct"])) - 2
            ):
                record(
                    db,
                    f"regression:{run.id}",
                    EventKind.REGRESSION,
                    source,
                    now,
                    owner,
                    notify=True,
                )

    def latest_report(
        self, workflow: str, owner: UUID, *, input_contains: Payload | None = None
    ) -> WorkflowRun | None:
        with self.runs.sessions() as db:
            query = select(RunRow).where(
                RunRow.workflow_id == workflow,
                RunRow.owner_id == owner,
                RunRow.status == RunStatus.SUCCEEDED,
            )
            if input_contains:
                query = query.where(RunRow.input.contains(input_contains))
            row = db.scalar(query.order_by(RunRow.updated_at.desc()).limit(1))
            return WorkflowRun.model_validate(row) if row else None

    def control(self, name: str, action: str, owner: UUID, request: UUID) -> str:
        plan = self.plans.get(name)
        if plan is None or self.owner() != owner:
            raise NotFound("Schedule not found")
        now = datetime.now(UTC)
        with self.runs.sessions.begin() as db:
            self._lock(db)
            self._sync(db, now)
            row = db.get(ScheduleRow, name)
            assert row is not None
            if action in {"pause", "resume"}:
                row.paused = action == "pause"
            elif action == "run":
                if not plan.enabled:
                    raise Conflict("Schedule disabled in local configuration")
                key = uuid5(request, name)
                if not db.get(OccurrenceRow, key) and self._busy(db, name):
                    raise Conflict("Schedule already active")
                result = self._start(db, plan, key, now, owner, now)
                row.last_at = now
                return str(result)
            count = db.scalar(
                select(func.count())
                .select_from(OccurrenceRow)
                .where(OccurrenceRow.schedule_id == name)
            )
            state = "etkin" if plan.enabled and not row.paused else "duraklatılmış"
            zone = ZoneInfo(plan.timezone)
            next_at = (
                row.next_at.astimezone(zone).isoformat(timespec="seconds") if row.next_at else "yok"
            )
            last_at = (
                row.last_at.astimezone(zone).isoformat(timespec="seconds") if row.last_at else "yok"
            )
            return (
                f"{name} · {plan.workflow} · {state}"
                f" · sonraki {next_at} · son {last_at} · geçmiş {count}"
            )


def plan_digest(item: OccurrenceRow) -> bool:
    raw = item.policy.get("input")
    return isinstance(raw, dict) and raw.get("digest") is True
