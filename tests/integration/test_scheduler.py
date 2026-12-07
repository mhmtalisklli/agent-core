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
