from dataclasses import dataclass, field
from threading import Event
from time import monotonic

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from langsmith import tracing_context
from sqlalchemy.exc import SQLAlchemyError

from agentcore.contracts import RunStatus
from agentcore.observability.events import execution_event, worker_event
from agentcore.services.execution import ExecutionFailed
from agentcore.services.runs import RunService
from agentcore.settings import Settings
from agentcore.workflows.graph import WorkflowEngine

WORKER_LOCK = 628_319_497


@dataclass
class Worker:
    settings: Settings
    service: RunService
    ready: Event = field(default_factory=Event)
    stop: Event = field(default_factory=Event)
    failed: Event = field(default_factory=Event)

    def run(self) -> None:
        try:
            with (
                psycopg.connect(
                    self.settings.database_url.get_secret_value(),
                    autocommit=True,
                    connect_timeout=5,
                ) as lock_connection,
                PostgresSaver.from_conn_string(self.settings.checkpoint_dsn) as saver,
            ):
                granted = lock_connection.execute(
                    "SELECT pg_try_advisory_lock(%s)", (WORKER_LOCK,)
                ).fetchone()
                if not granted or not granted[0]:
                    worker_event("worker_lock_unavailable")
                    self.failed.set()
                    return
                self.service.ready()
                saver.get_tuple({"configurable": {"thread_id": "readiness-probe"}})
                self.service.reconcile()
                engine = WorkflowEngine(self.service, saver)
                self.ready.set()
                while not self.stop.is_set():
                    lock_connection.execute("SELECT 1")
                    run = self.service.claim()
                    if run is None:
                        self.stop.wait(self.settings.poll_seconds)
                        continue
                    start = monotonic()
                    error_code = None
                    try:
                        with tracing_context(enabled=False):
                            status, output = engine.execute(run)
                    except (psycopg.Error, SQLAlchemyError):
                        raise
                    except Exception as error:
                        output = None
                        status = RunStatus.FAILED
                        error_code = (
                            error.code if isinstance(error, ExecutionFailed) else "workflow_error"
                        )
                    self.service.settle(run.id, status, output=output, error_code=error_code)
                    execution_event(
                        run_id=run.id,
                        correlation_id=run.correlation_id,
                        workflow_id=run.workflow_id,
                        execution_status=status,
                        duration_ms=int((monotonic() - start) * 1000),
                        error_code=error_code,
                    )
        except Exception:
            worker_event("worker_unavailable")
            self.failed.set()
        finally:
            self.ready.clear()
