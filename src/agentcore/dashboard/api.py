from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles

from agentcore.contracts import RunStatus
from agentcore.dashboard.contracts import ActionRequest, ActionResult, Page, Period, SystemStatus
from agentcore.dashboard.efficiency import summary as efficiency_summary
from agentcore.dashboard.operations import (
    Activity,
    ActivityQuery,
    AgentCard,
    AgentDetail,
    AgentQuery,
    Occurrence,
    OccurrenceQuery,
    Operations,
    RunCard,
    RunDetail,
    RunQuery,
    ScheduleCard,
)
from agentcore.dashboard.read import Sample
from agentcore.dashboard.runtime import Runtime
from agentcore.dashboard.usage import Call, Usage, UsageQuery
from agentcore.security.auth import authorize

ROOT = "/api/control"
POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self' data:; font-src 'self'; frame-ancestors 'none'; "
    "base-uri 'none'; form-action 'none'"
)


def loopback(peer: str) -> bool:
    try:
        return ip_address(peer).is_loopback
    except ValueError:
        return False


def install(
    app: FastAPI,
    runtime: Runtime,
    operations: Operations,
    usage: Usage,
    assets: Path,
    football_summary: Callable[[], dict[str, Any]] | None = None,
) -> None:
    port = runtime.settings.dashboard_port
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    bearer = HTTPBearer(auto_error=False)
    summary_cache: Sample[dict[str, Any]] = Sample(8)

    @app.middleware("http")
    async def local_only(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        host = request.headers.get("host", "").lower()
        if request.client is None or not loopback(request.client.host) or host not in hosts:
            return JSONResponse({"detail": "Loopback host required"}, status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and origin != f"http://{host}":
            return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
        if request.url.path.startswith(ROOT + "/"):
            if request.headers.get("x-agentcore-client") != "dashboard":
                return JSONResponse({"detail": "Local dashboard request required"}, status_code=403)
            if request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}:
                return JSONResponse({"detail": "Cross-origin request not allowed"}, status_code=403)
            if request.method != "GET" and origin != f"http://{host}":
                return JSONResponse(
                    {"detail": "Same-origin confirmation required"}, status_code=403
                )
        response = await call_next(request)
        for key, value in {
            "Content-Security-Policy": POLICY,
            "X-Frame-Options": "DENY",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        }.items():
            response.headers[key] = value
        if not request.url.path.startswith("/assets/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    if (assets / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=assets / "assets"), name="dashboard-assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        page = assets / "index.html"
        if not page.is_file():
            raise HTTPException(503, "Kontrol Merkezi derlemesi bulunamadı.")
        return FileResponse(page, media_type="text/html")

    @app.get(f"{ROOT}/system")
    def system() -> SystemStatus:
        return runtime.status()

    def overview() -> dict[str, Any]:
        status = runtime.status()
        ready = bool(runtime.snapshot().get("execution_ready"))
        agents = operations.agents(AgentQuery(size=100), ready)
        counts = operations.summary()
        active = operations.tasks(RunQuery(size=5, state=RunStatus.RUNNING))
        activities = operations.activity(ActivityQuery(size=8))
        api_usage = usage.daily(runtime.model_catalogs())
        return {
            "at": datetime.now(UTC),
            "system": status,
            "agents": agents.total,
            "agent_states": {
                name: sum(item.state == name for item in agents.items)
                for name in ("active", "idle", "unavailable")
            },
            "tasks": counts,
            "active_tasks": active.items,
            "activity": activities.items,
            "schedules": [
                item
                for item in operations.schedules()
                if item.enabled and not item.paused and item.next_at
            ][:8],
            "football": football_summary() if football_summary else None,
            "api_usage": api_usage["providers"],
        }

    @app.get(f"{ROOT}/overview")
    def main() -> dict[str, Any]:
        return summary_cache.get(overview)

    @app.get(f"{ROOT}/agents")
    def agents(opts: Annotated[AgentQuery, Query()]) -> Page[AgentCard]:
        return operations.agents(opts, bool(runtime.snapshot().get("execution_ready")))

    @app.get(f"{ROOT}/agents/{{key}}")
    def agent(key: str) -> AgentDetail:
        return operations.agent(key, bool(runtime.snapshot().get("execution_ready")))

    @app.get(f"{ROOT}/tasks")
    def tasks(opts: Annotated[RunQuery, Query()]) -> Page[RunCard]:
        return operations.tasks(opts)

    @app.get(f"{ROOT}/tasks/{{key}}")
    def task(key: UUID) -> RunDetail:
        return operations.task(key)

    @app.get(f"{ROOT}/schedules")
    def schedules() -> list[ScheduleCard]:
        return operations.schedules()

    @app.get(f"{ROOT}/occurrences")
    def occurrences(opts: Annotated[OccurrenceQuery, Query()]) -> Page[Occurrence]:
        return operations.occurrences(opts)

    @app.get(f"{ROOT}/activity")
    def activity(opts: Annotated[ActivityQuery, Query()]) -> Page[Activity]:
        return operations.activity(opts)

    @app.get(f"{ROOT}/usage")
    def providers(period: Annotated[Period, Query()]) -> dict[str, Any]:
        return usage.snapshot(runtime.model_catalogs(), period)

    @app.get(f"{ROOT}/efficiency")
    def efficiency(period: Annotated[Period, Query()]) -> dict[str, Any]:
        return efficiency_summary(usage.store, period)

    @app.get(f"{ROOT}/calls")
    def ledger(opts: Annotated[UsageQuery, Query()]) -> Page[Call]:
        return usage.ledger(opts)

    @app.get(f"{ROOT}/calls/{{key}}")
    def call(key: UUID) -> dict[str, Any] | None:
        return usage.call(str(key))

    @app.post(f"{ROOT}/actions")
    def action(
        data: ActionRequest,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> ActionResult:
        actor = authorize(credentials, runtime.settings.operator_token)
        return operations.perform(data, actor)
