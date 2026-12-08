from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from threading import Thread
from typing import Annotated
from uuid import UUID
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import sessionmaker

from agentcore.contracts import (
    AgentDefinition,
    ApprovalDecision,
    ApprovalRequest,
    Contract,
    ExecutionAttempt,
    RetentionCandidate,
    RunEvent,
    StartRun,
    WorkflowRun,
)
from agentcore.examples.catalog import load_agents
from agentcore.security.auth import authorize
from agentcore.services.runs import Conflict, InvalidInput, NotFound, RunService
from agentcore.settings import Settings
from agentcore.workflows.registry import WorkflowRegistry
from agentcore.workflows.worker import Worker


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()  # type: ignore[call-arg]
    registry = load_agents(settings.agent_config)
    workflows = WorkflowRegistry.load(settings.workflow_config, registry)
    engine = create_engine(
        settings.sqlalchemy_url,
        pool_pre_ping=True,
        hide_parameters=True,
        connect_args={"options": "-c timezone=UTC", "connect_timeout": 5},
    )
    service = RunService(sessionmaker(engine), registry, workflows)
    worker = Worker(settings, service)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        thread = Thread(target=worker.run, name="agentcore-worker")
        thread.start()
        try:
            yield
        finally:
            worker.stop.set()
            thread.join()
            engine.dispose()

    return api(
        settings,
        service,
        worker.ready.is_set,
        FastAPI(title="AgentCore", version="0.1.0", lifespan=lifespan),
    )


def api(
    settings: Settings, service: RunService, worker_ready: Callable[[], bool], app: FastAPI
) -> FastAPI:
    timezone = ZoneInfo(settings.presentation_timezone)

    def present[T: Contract](value: T) -> T:
        return value.model_copy(
            update={
                key: item.astimezone(timezone) for key, item in value if isinstance(item, datetime)
            }
        )

    bearer = HTTPBearer(auto_error=False)

    def operator(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> str:
        return authorize(credentials, settings.operator_token)

    def domain_error(status: int) -> Callable[[Request, Exception], JSONResponse]:
        def handle(_: Request, error: Exception) -> JSONResponse:
            return JSONResponse(status_code=status, content={"detail": str(error)})

        return handle

    app.add_exception_handler(NotFound, domain_error(404))
    app.add_exception_handler(Conflict, domain_error(409))
    app.add_exception_handler(InvalidInput, domain_error(422))

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        issues = [{"loc": list(item["loc"]), "type": item["type"]} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": issues})

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_: Request, error: SQLAlchemyError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", responses={503: {"description": "Worker or database unavailable"}})
    def ready() -> JSONResponse:
        if worker_ready():
            service.ready()
            return JSONResponse({"status": "ready"})
        return JSONResponse({"status": "unavailable"}, status_code=503)

    protected = [Depends(operator)]

    @app.get("/api/v1/agents", dependencies=protected)
    def agents() -> list[AgentDefinition]:
        return service.agents()

    @app.post("/api/v1/workflows/runs", status_code=202, dependencies=protected)
    def submit(data: StartRun) -> WorkflowRun:
        return present(service.submit(data))

    @app.get("/api/v1/workflows/runs", dependencies=protected)
    def runs() -> list[WorkflowRun]:
        return [present(run) for run in service.list_runs()]

    @app.get("/api/v1/workflows/runs/{run_id}", dependencies=protected)
    def run(run_id: UUID) -> WorkflowRun:
        return present(service.get(run_id))

    @app.get("/api/v1/workflows/runs/{run_id}/attempts", dependencies=protected)
    def attempts(run_id: UUID) -> list[ExecutionAttempt]:
        return [present(attempt) for attempt in service.attempts(run_id)]

    @app.get("/api/v1/approvals/pending", dependencies=protected)
    def approvals() -> list[ApprovalRequest]:
        return [present(approval) for approval in service.pending()]

    @app.post("/api/v1/approvals/{approval_id}/decision")
    def decide(
        approval_id: UUID,
        decision: ApprovalDecision,
        actor: Annotated[str, Depends(operator)],
    ) -> ApprovalRequest:
        return present(service.decide(approval_id, decision, actor))

    @app.post("/api/v1/workflows/runs/{run_id}/cancel", status_code=202)
    def cancel(
        run_id: UUID,
        actor: Annotated[str, Depends(operator)],
    ) -> WorkflowRun:
        return present(service.cancel(run_id, actor))

    @app.get("/api/v1/workflows/runs/{run_id}/events", dependencies=protected)
    def events(run_id: UUID) -> list[RunEvent]:
        return [present(event) for event in service.events(run_id)]

    @app.get("/api/v1/retention/preview", dependencies=protected)
    def retention() -> list[RetentionCandidate]:
        return [present(candidate) for candidate in service.retention(settings.retention_days)]

    return app
