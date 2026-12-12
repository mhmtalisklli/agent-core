from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from agentcore.platform.events import EventKind
from agentcore.platform.models import OccurrenceRow, PlatformEventRow
from agentcore.platform.schedule import Schedule
from agentcore.platform.scheduler import Scheduler
from agentcore.services.runs import Conflict, NotFound

pytestmark = pytest.mark.postgres


def schedule():
    return Schedule(
        id=f"test_{uuid4().hex}",
        workflow="deterministic",
        input={"values": [1, 2]},
        interval_seconds=15,
    )


def test_scheduler_restart_claim_overlap_and_owner(service):
    owner = uuid4()
    plan = schedule()
    now = datetime.now(UTC)
    first = Scheduler(service, {plan.id: plan}, lambda: owner)
    first.tick(now)
    restarted = Scheduler(service, {plan.id: plan}, lambda: owner)
    later = now + timedelta(seconds=16)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda scheduler: scheduler.tick(later), (first, restarted)))
    restarted.tick(later + timedelta(minutes=1))
    with service.sessions() as db:
        rows = db.scalars(select(OccurrenceRow).where(OccurrenceRow.schedule_id == plan.id)).all()
        assert len(rows) == 1 and rows[0].attempt == 1
        assert (
            db.scalar(
                select(func.count())
                .select_from(PlatformEventRow)
                .where(
                    PlatformEventRow.source == plan.id, PlatformEventRow.kind == EventKind.TRIGGERED
                )
            )
            == 1
        )
    with pytest.raises(Conflict):
        restarted.control(plan.id, "run", owner, uuid4())
    with pytest.raises(NotFound):
        restarted.control(plan.id, "pause", uuid4(), uuid4())


def test_pause_resume_and_manual_replay(service):
    owner = uuid4()
    plan = schedule()
    now = datetime.now(UTC)
    scheduler = Scheduler(service, {plan.id: plan}, lambda: owner)
    assert "duraklatılmış" in scheduler.control(plan.id, "pause", owner, uuid4())
    scheduler.tick(now + timedelta(minutes=1))
    with service.sessions() as db:
        assert db.scalar(select(OccurrenceRow).where(OccurrenceRow.schedule_id == plan.id)) is None
    assert "etkin" in scheduler.control(plan.id, "resume", owner, uuid4())
    request = uuid4()
    first = scheduler.control(plan.id, "run", owner, request)
    assert scheduler.control(plan.id, "run", owner, request) == first


def test_verified_health_transitions_are_deduped(service):
    from agentcore.persistence.models import RunRow
    from agentcore.platform.events import record

    owner = uuid4()
    plan = schedule()
    scheduler = Scheduler(service, {plan.id: plan}, lambda: owner)
    now = datetime.now(UTC)
    run_id = scheduler.control(plan.id, "run", owner, uuid4())
    with service.sessions.begin() as db:
        occurrence = db.scalar(select(OccurrenceRow).where(OccurrenceRow.schedule_id == plan.id))
        for offset, state in enumerate(("healthy", "degraded", "degraded", "healthy", "degraded")):
            measured = RunRow(
                id=uuid4(),
                owner_id=owner,
                workflow_id="system_monitor",
                output={"status": state, "evidence": {"ollama_ready": state == "healthy"}},
            )
            scheduler._observe(db, occurrence, measured, now + timedelta(seconds=offset))
        record(db, "replay:" + run_id, EventKind.TRIGGERED, plan.id, now, {})
        record(db, "replay:" + run_id, EventKind.TRIGGERED, plan.id, now, {})
    with service.sessions() as db:
        kinds = db.scalars(
            select(PlatformEventRow.kind).where(
                PlatformEventRow.source == plan.id, PlatformEventRow.notify.is_(True)
            )
        ).all()
        assert kinds.count(EventKind.DEGRADED) == 1
        assert kinds.count(EventKind.RECOVERED) == 1
        assert (
            db.scalar(
                select(func.count())
                .select_from(PlatformEventRow)
                .where(PlatformEventRow.key == "replay:" + run_id)
            )
            == 1
        )


@pytest.mark.anyio
async def test_specialist_reports_and_budget_before_model_io(settings, service):
    from agentcore.contracts import AgentContext
    from agentcore.platform.specialists import EvaluationInput, HealthInput, Specialists
    from agentcore.providers.catalog import ModelCatalog, ProviderRegistry
    from agentcore.providers.router import ModelRouter

    engine = service.sessions.kw["bind"]
    registry = ProviderRegistry()
    catalog = ModelCatalog.load(settings.model_catalog)
    specialists = Specialists(settings, engine, lambda: {"execution_ready": False}, None)
    context = AgentContext(
        run_id=uuid4(),
        correlation_id=uuid4(),
        permissions=frozenset({"platform:health", "platform:evaluate"}),
    )
    assert (await specialists.health(context, HealthInput())).status == "degraded"
    specialists.models = ModelRouter(settings, service.sessions, catalog, registry)
    with pytest.raises(ValueError, match="token budget"):
        await specialists.evaluate(context, EvaluationInput(cases=1, token_budget=4096))
    with pytest.raises(PermissionError):
        await specialists.health(
            context.model_copy(update={"permissions": frozenset()}), HealthInput()
        )


def test_report_fingerprint_notifies_only_on_change(service):
    from agentcore.contracts import RunStatus
    from agentcore.persistence.models import RunRow

    owner = uuid4()
    plan = schedule().model_copy(update={"notify_on_change": True})
    scheduler = Scheduler(service, {plan.id: plan}, lambda: owner)
    now = datetime.now(UTC)
    scheduler.control(plan.id, "run", owner, uuid4())
    with service.sessions.begin() as db:
        occurrence = db.scalar(select(OccurrenceRow).where(OccurrenceRow.schedule_id == plan.id))
        for offset, result in enumerate(("one", "one", "two", "two")):
            run = RunRow(
                id=uuid4(),
                owner_id=owner,
                status=RunStatus.SUCCEEDED,
                workflow_id="deterministic",
                output={"fingerprint": result},
            )
            scheduler._complete(db, occurrence, run, now + timedelta(seconds=offset))
        reports = db.scalars(
            select(PlatformEventRow)
            .where(
                PlatformEventRow.source == plan.id,
                PlatformEventRow.kind == EventKind.REPORT,
            )
            .order_by(PlatformEventRow.created_at)
        ).all()
        assert [row.data["fingerprint"] for row in reports] == ["one", "two"]


def test_sleep_during_research_preserves_verification_and_checkpoint(settings, service):
    from langgraph.checkpoint.postgres import PostgresSaver

    from agentcore.contracts import RunStatus
    from agentcore.persistence.models import RunRow
    from agentcore.services.execution import AgentExecutor
    from agentcore.workflows.graph import WorkflowEngine

    owner = uuid4()
    plan = schedule().model_copy(update={"priority": 40, "max_attempts": 2})
    scheduler = Scheduler(service, {plan.id: plan}, lambda: owner)
    run_id = scheduler.control(plan.id, "run", owner, uuid4())
    run = service.claim("critical")
    assert run and str(run.id) in run_id
    assert run.workflow_definition
    research = run.workflow_definition.nodes[0]
    agent = next(
        definition for definition in run.agent_definitions if definition.id == research.agent
    )
    AgentExecutor(service).execute(run, research.id, agent, run.input)
    parked = datetime(2026, 12, 10, 5, 3, 8, tzinfo=UTC)
    with service.sessions.begin() as db:
        db.get(RunRow, run.id).updated_at = parked
        item = db.get(OccurrenceRow, run.correlation_id)
        item.deadline = parked + timedelta(seconds=30)
    after_resume = parked + timedelta(seconds=997)
    scheduler.tick(after_resume)
    assert service.get(run.id).cancel_requested_at is None
    assert service.defer_claim(run)
    replacement = service.claim("critical")
    assert replacement and replacement.id == run.id and replacement.claim_id != run.claim_id
    with PostgresSaver.from_conn_string(settings.checkpoint_dsn) as saver:
        status, output = WorkflowEngine(service, saver).execute(replacement, 190)
    assert (status, output) == (RunStatus.SUCCEEDED, {"total": 3, "count": 2})
    service.settle(replacement, status, output=output)
    scheduler.tick(after_resume + timedelta(seconds=1))
    attempts = service.attempts(run.id)
    assert len(attempts) == len(run.workflow_definition.nodes)
    assert all(a.status == "succeeded" for a in attempts)
    with service.sessions() as db:
        overdue = db.scalar(
            select(PlatformEventRow).where(
                PlatformEventRow.kind == EventKind.OVERDUE, PlatformEventRow.source == plan.id
            )
        )
        assert overdue and overdue.notify and overdue.data["stage"] == "execution"


def test_queue_sla_and_reserved_slot_do_not_cancel_claimed_work(service):
    from agentcore.contracts import RunStatus
    from agentcore.persistence.models import RunRow

    owner = uuid4()
    manual = {"interval_seconds": None, "manual_only": True}
    standard = schedule().model_copy(update=manual)
    critical = schedule().model_copy(update=manual | {"priority": 40, "max_queue_seconds": 30})
    scheduler = Scheduler(service, {standard.id: standard, critical.id: critical}, lambda: owner)
    scheduler.control(standard.id, "run", owner, uuid4())
    scheduler.control(critical.id, "run", owner, uuid4())
    now = datetime.now(UTC)
    scheduler.tick(now + timedelta(seconds=31))
    first = service.claim("critical")
    assert first and first.status == RunStatus.RUNNING
    service.reconcile("standard")
    assert service.get(first.id).status == RunStatus.RUNNING
    scheduler.tick(now + timedelta(seconds=500))
    assert service.get(first.id).cancel_requested_at is None
    scheduler.tick(now + timedelta(seconds=502))
    with service.sessions() as db:
        states = {
            item.schedule_id: item.state
            for item in db.scalars(
                select(OccurrenceRow).where(
                    OccurrenceRow.schedule_id.in_((standard.id, critical.id))
                )
            )
        }
        notices = set(
            db.scalars(
                select(PlatformEventRow.kind).where(
                    PlatformEventRow.source.in_(states), PlatformEventRow.notify.is_(True)
                )
            )
        )
        assert states[critical.id] == "active" and states[standard.id] == "cancelled"
        assert {EventKind.OVERDUE, EventKind.CANCELLED} <= notices
        assert db.get(RunRow, first.id).claim_id == first.claim_id
    service.settle(first, RunStatus.SUCCEEDED, output={"total": 3, "count": 2})


def test_missing_business_output_runs_once_and_alerts(settings, service):
    from agentcore.platform.scheduler import MissingOutput

    owner = uuid4()
    now = datetime.now(UTC)
    plan = schedule().model_copy(
        update={"priority": 40, "interval_seconds": None, "manual_only": True}
    )
    action = MissingOutput(plan.id, now - timedelta(hours=1), plan.input)
    scheduler = Scheduler(service, {plan.id: plan}, lambda: owner, missing_output=lambda *_: action)
    scheduler.tick(now)
    claimed = service.claim("critical")
    assert claimed
    from agentcore.contracts import RunStatus

    service.settle(claimed, RunStatus.SUCCEEDED, output={"total": 3, "count": 2})
    scheduler.tick(now + timedelta(minutes=2))
    with service.sessions() as db:
        assert (
            len(db.scalars(select(OccurrenceRow).where(OccurrenceRow.schedule_id == plan.id)).all())
            == 1
        )
        notice = db.scalar(
            select(PlatformEventRow).where(
                PlatformEventRow.source == plan.id,
                PlatformEventRow.kind == EventKind.MISSING_OUTPUT,
            )
        )
        assert notice and notice.notify and notice.data["severity"] == "critical"
