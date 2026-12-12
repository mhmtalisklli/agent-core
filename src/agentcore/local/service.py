from __future__ import annotations

import signal
from datetime import timedelta
from functools import partial
from pathlib import Path
from threading import Event, Thread
from typing import Any
from uuid import UUID

from sqlalchemy import Engine, create_engine, func, select, text
from sqlalchemy.orm import sessionmaker

from agentcore.communication.artifacts import ArtifactStore
from agentcore.communication.engine import CommunicationEngine
from agentcore.communication.models import AccountRow, ConversationRow, MessageRow, OperatorRow
from agentcore.domains.football.repositories import FootballRepository
from agentcore.domains.football.services import FootballService
from agentcore.domains.football.statpal_access import TRIAL_PATH
from agentcore.domains.football.statpal_store import StatPalObservationRow
from agentcore.examples.catalog import load_agents
from agentcore.local.control import Control
from agentcore.local.dashboard import serve_dashboard
from agentcore.master.dialogue import Dialogue
from agentcore.master.intents import TurkishInterpreter
from agentcore.master.service import MasterAgent
from agentcore.platform.schedule import Schedule
from agentcore.platform.schedule import load as load_schedules
from agentcore.platform.scheduler import Scheduler
from agentcore.platform.specialists import Specialists, model_router
from agentcore.providers.catalog import ModelCatalog
from agentcore.providers.router import ModelRouter
from agentcore.services.runs import RunService
from agentcore.settings import Settings
from agentcore.telegram.api import TelegramAPI, TelegramError, read_token
from agentcore.telegram.provider import TelegramCommunicationProvider, account_for, verify_bot
from agentcore.workflows.registry import WorkflowRegistry
from agentcore.workflows.worker import Worker

CONNECTIVITY_LABELS = {
    "unknown": "bilinmiyor",
    "healthy": "sağlıklı",
    "degraded": "aksıyor",
    "disconnected": "bağlı değil",
}


def provider_label(provider: TelegramCommunicationProvider) -> str:
    return CONNECTIVITY_LABELS[provider.connectivity]


def database_for(settings: Settings) -> Engine:
    return create_engine(
        settings.sqlalchemy_url,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args={"connect_timeout": 5, "options": "-c timezone=UTC"},
    )


def football_for(settings: Settings, engine: Engine) -> FootballService | None:
    if not settings.football_enabled:
        return None
    return FootballService(
        FootballRepository(
            sessionmaker(engine), settings.football_daily_requests, settings.pitchapi_daily_requests
        ),
        settings.football_catalog,
    )


def schedule_plans(settings: Settings, database: Engine) -> dict[str, Schedule]:
    plans = load_schedules(settings.scheduler_catalog)
    if settings.football_enabled:
        football = load_schedules(Path("config/football/schedules.toml"))
        if not TRIAL_PATH.is_file():
            with sessionmaker(database)() as db:
                retention_pending = db.scalar(
                    select(StatPalObservationRow.key)
                    .where(StatPalObservationRow.retain_until.is_not(None))
                    .limit(1)
                )
            if not retention_pending:
                football.pop("football_statpal_acquisition", None)
        if plans.keys() & football.keys():
            raise ValueError("Duplicate extension schedule IDs")
        plans.update(football)
    if settings.scheduler_cloud_catalog:
        catalog = ModelCatalog.load(settings.scheduler_cloud_catalog)
        for candidate in catalog.for_agent("cloud_evaluation"):
            name = f"evaluate_{candidate.id}"
            if name in plans:
                raise ValueError("Duplicate evaluation schedule")
            plans[name] = Schedule(
                id=name,
                workflow="model_evaluation",
                manual_only=True,
                input={"cloud": True, "candidate": candidate.id, "cases": 3, "token_budget": 15000},
            )
    if settings.football_enabled and settings.football_public_analysis:
        for provider in ("gemini", "groq"):
            key = f"football_analysis_{provider}"
            plans[key] = Schedule(
                id=key,
                workflow="football_analysis",
                manual_only=True,
                input={"explainer": provider},
            )
    return plans


def runs_for(
    settings: Settings,
    engine: Engine,
    specialists: Specialists | None = None,
    football: FootballService | None = None,
) -> RunService:
    domains = [
        (key, value)
        for key, value in (("platform", specialists), ("football", football))
        if value is not None
    ]
    agents = load_agents(
        settings.agent_config,
        tuple(
            (Path("config") / key / "agents.toml", extension.register) for key, extension in domains
        ),
    )
    return RunService(
        sessionmaker(engine),
        agents,
        WorkflowRegistry.load(
            settings.workflow_config,
            agents,
            tuple(Path("config") / key / "workflows.toml" for key, _ in domains),
        ),
    )


def diagnostics(database: Engine, settings: Settings) -> dict[str, Any]:
    with sessionmaker(database)() as db:
        schema = db.scalar(text("SELECT version_num FROM alembic_version"))
        result: dict[str, Any] = {"postgresql": "ready", "schema_revision": schema}
        if settings.telegram_account_id is not None:
            account = db.get(AccountRow, settings.telegram_account_id)
            if account is not None:
                counts = db.execute(
                    select(MessageRow.direction, MessageRow.status, func.count())
                    .where(MessageRow.account_id == account.id)
                    .group_by(MessageRow.direction, MessageRow.status)
                )
                result["queues"] = {
                    f"{direction}:{state}": count for direction, state, count in counts
                }
                result["last_poll"] = (
                    account.last_poll_at.isoformat() if account.last_poll_at else None
                )
                result["last_delivery"] = (
                    account.last_delivery_at.isoformat() if account.last_delivery_at else None
                )
        return result


def telegram_loop(
    settings: Settings,
    database: Engine,
    runs: RunService,
    worker: Worker,
    stop: Event,
    state: dict[str, Any],
    router: ModelRouter | None = None,
    scheduler: Scheduler | None = None,
    football: FootballService | None = None,
) -> None:
    if not settings.telegram_enabled:
        state["connectivity"] = "disabled"
        stop.wait()
        return
    failures = 0
    while not stop.is_set():
        try:
            with TelegramAPI(
                read_token(settings.telegram_token_file),
                connect_timeout=settings.telegram_connect_timeout,
                read_timeout=settings.telegram_read_timeout,
            ) as api:
                bot = verify_bot(api)
                account = account_for(bot, settings.telegram_account_id)
                artifacts = ArtifactStore(settings.artifact_directory, runs)
                provider = TelegramCommunicationProvider(
                    api,
                    settings,
                    bot,
                    account,
                    read_artifact=artifacts.read,
                )
                interpreter = None
                if settings.model_enabled:
                    try:
                        if router is None:
                            router = model_router(settings, database)
                        if router is None:
                            raise ValueError("Missing model router")
                        prompt = settings.model_prompt.read_text()
                        research_prompt = Path("prompts/master/intent/research-v1.txt").read_text()
                        interpreter = TurkishInterpreter(router, f"{prompt}\n{research_prompt}")
                    except (ValueError, OSError):
                        state["model_configuration"] = "invalid"
                    else:
                        state["model_configuration"] = "enabled"
                master = MasterAgent(
                    runs,
                    worker.ready.is_set,
                    report=artifacts.report,
                    provider_status=partial(provider_label, provider),
                    interpreter=interpreter,
                    scheduler=scheduler,
                    football=football,
                )
                communication = CommunicationEngine(
                    database,
                    provider,
                    master,
                    max_attempts=settings.telegram_max_attempts,
                    summary_hour=settings.daily_activity_summary_hour,
                    dialogue=Dialogue(
                        router,
                        settings.football_public_analysis,
                    )
                    if interpreter is not None and router is not None
                    else None,
                    send_interval=timedelta(seconds=settings.telegram_send_interval),
                )
                state["bot"] = bot.username
                last_poll = None
                with communication.start():
                    state["poller_owned"] = True
                    state.pop("error", None)
                    while not stop.is_set():
                        communication.poll()
                        if provider.last_poll and provider.last_poll != last_poll:
                            last_poll = provider.last_poll
                            communication.record_poll(last_poll)
                        for _ in range(20):
                            if not communication.process_next():
                                break
                        communication.project_notifications()
                        communication.deliver_next()
                        failures = 0
                        state.update(
                            connectivity=provider.connectivity,
                            error=provider.poll_error,
                            communication_ready=provider.connectivity == "healthy",
                            model_health=(
                                interpreter.router.last_health if interpreter else "disabled"
                            ),
                        )
                        stop.wait(0.2)
        except TelegramError as error:
            state.update(connectivity="disconnected", error=error.kind)
            if error.kind in {"invalid_token", "forbidden", "webhook_conflict"}:
                stop.wait()
                return
        except (OSError, ValueError):
            state.update(connectivity="disconnected", error="configuration_unavailable")
            stop.wait()
            return
        except Exception:
            state.update(connectivity="disconnected", error="worker_unavailable_or_locked")
        finally:
            state.update(communication_ready=False, poller_owned=False)
        failures += 1
        stop.wait(min(settings.telegram_retry_ceiling, 2 ** min(failures, 8)))


def scheduler_owner(settings: Settings, database: Engine) -> UUID | None:
    with sessionmaker(database)() as db:
        operators = db.scalars(
            select(OperatorRow)
            .join(ConversationRow, ConversationRow.operator_id == OperatorRow.id)
            .where(
                ConversationRow.account_id == settings.telegram_account_id,
                OperatorRow.active.is_(True),
            )
            .distinct()
            .limit(2)
        ).all()
        if len(operators) == 1 and {"status", "runs", "submit"} <= set(operators[0].capabilities):
            return operators[0].id
        return None


def serve(settings: Settings, control: Control) -> None:
    database = database_for(settings)
    stop = Event()
    state: dict[str, Any] = {"communication_ready": False, "poller_owned": False}
    scheduler: Scheduler | None = None
    try:
        router = model_router(settings, database)
    except (ValueError, OSError):
        router = None
        state["model_configuration"] = "invalid"

    def ready() -> dict[str, bool]:
        return {
            "application_ready": not stop.is_set(),
            "execution_ready": all(worker.ready.is_set() for worker in workers),
            "communication_ready": not settings.telegram_enabled
            or bool(state["communication_ready"]),
            "scheduler_ready": bool(scheduler and scheduler.ready.is_set()),
        }

    specialists = (
        Specialists(settings, database, ready, router) if settings.scheduler_enabled else None
    )
    football = football_for(settings, database)
    if football and settings.football_public_analysis:
        from agentcore.platform.standing_review import StandingReview
        from agentcore.providers.openrouter_premium import OpenRouterPremium

        football.research.router = router
        football.research.standing_review = StandingReview(
            football.repository.sessions,
            OpenRouterPremium(control.directory / "model-keys" / "openrouter-premium"),
        )
    runs = runs_for(settings, database, specialists, football)
    worker = Worker(settings, runs, lane="standard" if specialists else None)
    workers = [worker]
    if specialists:
        workers.append(Worker(settings, runs, lane="critical"))
    threads = [
        Thread(target=execution_worker.run, name=f"workflow-execution-{execution_worker.lane}")
        for execution_worker in workers
    ]
    schedule_thread = None
    if specialists:
        scheduler = Scheduler(
            runs,
            schedule_plans(settings, database),
            partial(scheduler_owner, settings, database),
            poll_seconds=settings.scheduler_poll_seconds,
            cooldown_seconds=settings.scheduler_cooldown_seconds,
            missing_output=football.daily_research.missing_output if football else None,
        )
        schedule_thread = Thread(target=scheduler.run, args=(stop,), name="platform-scheduler")

    def snapshot() -> dict[str, Any]:
        return {
            "status": "running",
            **state,
            **ready(),
            "scheduler_tick_ms": scheduler.last_tick_ms if scheduler else None,
            "worker_heartbeat": worker.heartbeat_at.isoformat() if worker.heartbeat_at else None,
            "critical_worker_heartbeat": (
                workers[1].heartbeat_at.isoformat()
                if len(workers) > 1 and workers[1].heartbeat_at
                else None
            ),
            "scheduler_heartbeat": scheduler.heartbeat_at.isoformat()
            if scheduler and scheduler.heartbeat_at
            else None,
        }

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    try:
        with control.serve(stop, snapshot), serve_dashboard(settings, runs, scheduler, snapshot):
            for thread in threads:
                thread.start()
            if schedule_thread:
                schedule_thread.start()
            try:
                telegram_loop(
                    settings, database, runs, worker, stop, state, router, scheduler, football
                )
            finally:
                stop.set()
                for execution_worker in workers:
                    execution_worker.stop.set()
                if schedule_thread:
                    schedule_thread.join()
                for thread in threads:
                    thread.join()
    finally:
        database.dispose()
