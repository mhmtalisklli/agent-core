import socket
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from typing import Any

import uvicorn
from fastapi import FastAPI

from agentcore.api.app import api
from agentcore.dashboard.api import install
from agentcore.dashboard.operations import Operations
from agentcore.dashboard.read import ReadStore, reader
from agentcore.dashboard.runtime import Runtime
from agentcore.dashboard.usage import Usage
from agentcore.domains.football.dashboard.api import FootballDashboard
from agentcore.observability.events import worker_event
from agentcore.platform.scheduler import Scheduler
from agentcore.services.runs import RunService
from agentcore.settings import Settings


def app_for(
    settings: Settings,
    runs: RunService,
    scheduler: Scheduler | None,
    snapshot: Callable[[], dict[str, Any]],
    store: ReadStore,
    assets: Path,
) -> FastAPI:
    app = api(
        settings,
        runs,
        lambda: bool(snapshot().get("execution_ready")),
        FastAPI(
            title="AgentCore Local Control Center",
            docs_url=None,
            redoc_url=None,
            openapi_url=None,
        ),
    )
    football = FootballDashboard(store, settings) if settings.football_enabled else None
    install(
        app,
        Runtime(store, settings, snapshot),
        Operations(store, runs, scheduler, football.activity() if football else None),
        Usage(store),
        assets,
        football_summary=football.summary if football else None,
    )
    if football:
        football.install(app)
    return app


@contextmanager
def serve_dashboard(
    settings: Settings,
    runs: RunService,
    scheduler: Scheduler | None,
    snapshot: Callable[[], dict[str, Any]],
) -> Iterator[None]:
    if not settings.dashboard_enabled:
        yield
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind(("127.0.0.1", settings.dashboard_port))
            listener.listen(64)
        except OSError:
            worker_event("dashboard_listener_unavailable")
            yield
            return
        engine = reader(settings)
        try:
            app = app_for(
                settings, runs, scheduler, snapshot, ReadStore(engine), Path("frontend/dist")
            )
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    access_log=False,
                    proxy_headers=False,
                    log_level="warning",
                    timeout_graceful_shutdown=3,
                    timeout_keep_alive=5,
                    limit_concurrency=20,
                )
            )
            thread = Thread(
                target=server.run, kwargs={"sockets": [listener]}, name="local-control-center"
            )
            thread.start()
            try:
                yield
            finally:
                server.should_exit = True
                thread.join(7)
        finally:
            engine.dispose()
