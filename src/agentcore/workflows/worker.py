from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Event
from time import monotonic

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langsmith import tracing_context
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from agentcore.contracts import RunStatus
from agentcore.observability.events import execution_event, worker_event
from agentcore.platform.schedule import RunLane
from agentcore.services.execution import ExecutionFailed
from agentcore.services.runs import (
    EXECUTION_SLICE_EXPIRED,
    CancellationRequested,
    ClaimLost,
    RunService,
)
from agentcore.settings import Settings
from agentcore.workflows.graph import WorkflowEngine

WORKER_LOCK = 628_319_497
CRITICAL_LOCK = 628_319_498
LANE_COORDINATION_LOCK = 628_319_499


@dataclass
class Worker:
    settings: Settings
    service: RunService
    ready: Event = field(default_factory=Event)
    stop: Event = field(default_factory=Event)
    failed: Event = field(default_factory=Event)
    heartbeat_at: datetime | None = field(default=None, init=False)
    lane: RunLane | None = None

    def run(self) -> None:
        failures = 0
        while not self.stop.is_set():
            started = monotonic()
            try:
                self._session()
                failures = 0
            except (psycopg.OperationalError, DBAPIError, ClaimLost) as error:
                if isinstance(error, DBAPIError) and not (
                    error.connection_invalidated or isinstance(error.orig, psycopg.OperationalError)
                ):
                    worker_event("worker_database_failure")
                    self.failed.set()
                    return
                failures = 1 if monotonic() - started >= 30 else failures + 1
                worker_event("worker_connection_interrupted")
                if failures >= 5:
                    self.failed.set()
                    return
            except Exception:
                worker_event("worker_unavailable")
                self.failed.set()
                return
            finally:
                self.ready.clear()
            self.stop.wait(max(0.1, min(2.0, self.settings.poll_seconds * 2**failures)))

    def _session(self) -> None:
        with psycopg.connect(
            self.settings.database_url.get_secret_value(),
            autocommit=True,
            connect_timeout=5,
        ) as lock_connection:
            group_sql = (
                "SELECT pg_try_advisory_lock_shared(%s)"
                if self.lane is not None
                else "SELECT pg_try_advisory_lock(%s)"
            )
            group = lock_connection.execute(group_sql, (LANE_COORDINATION_LOCK,)).fetchone()
            if not group or not group[0]:
                return
            granted = lock_connection.execute(
                "SELECT pg_try_advisory_lock(%s)",
                (CRITICAL_LOCK if self.lane == "critical" else WORKER_LOCK,),
            ).fetchone()
            if not granted or not granted[0]:
                return
            with PostgresSaver.from_conn_string(self.settings.checkpoint_dsn) as saver:
                self.service.ready()
                saver.get_tuple({"configurable": {"thread_id": "readiness-probe"}})
                self.service.reconcile(self.lane)
                engine = WorkflowEngine(self.service, saver)
                self.ready.set()
                while not self.stop.is_set():
                    lock_connection.execute("SELECT 1")
                    self.heartbeat_at = datetime.now(UTC)
                    run = self.service.claim(self.lane)
                    if run is None:
                        self.stop.wait(self.settings.poll_seconds)
                        continue
                    start = monotonic()
                    error_code = None
                    try:
                        with tracing_context(enabled=False):
                            status, output = engine.execute(run, self.service.execution_budget(run))
                    except (psycopg.Error, SQLAlchemyError, ClaimLost):
                        raise
                    except CancellationRequested:
                        status, output = RunStatus.CANCELLED, None
                    except Exception as error:
                        status, output = RunStatus.FAILED, None
                        error_code = (
                            error.code if isinstance(error, ExecutionFailed) else "workflow_error"
                        )
                    lock_connection.execute("SELECT 1")
                    self.heartbeat_at = datetime.now(UTC)
                    if error_code == EXECUTION_SLICE_EXPIRED and self.service.defer_claim(run):
                        continue
                    self.service.settle(run, status, output=output, error_code=error_code)
                    finished = self.service.get(run.id)
                    execution_event(
                        run_id=run.id,
                        correlation_id=run.correlation_id,
                        workflow_id=run.workflow_id,
                        execution_status=finished.status,
                        duration_ms=int((monotonic() - start) * 1000),
                        error_code=finished.error_code,
                    )
