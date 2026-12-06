import json
import logging
from datetime import UTC, datetime
from uuid import UUID

logger = logging.getLogger("agentcore.events")
logger.propagate = False
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(message)s"))
logger.addHandler(handler)
logger.setLevel(logging.INFO)


def execution_event(
    *,
    run_id: UUID,
    correlation_id: UUID,
    workflow_id: str,
    execution_status: str,
    agent_id: str | None = None,
    node_id: str | None = None,
    attempt: int | None = None,
    duration_ms: int | None = None,
    error_code: str | None = None,
) -> None:
    level = "WARNING" if error_code else "INFO"
    logger.log(
        logging.WARNING if error_code else logging.INFO,
        json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "level": level,
                "run_id": str(run_id),
                "correlation_id": str(correlation_id),
                "workflow_id": workflow_id,
                "agent_id": agent_id,
                "node_id": node_id,
                "attempt": attempt,
                "duration_ms": duration_ms,
                "execution_status": execution_status,
                "error_code": error_code,
            }
        ),
    )


def worker_event(error_code: str) -> None:
    logger.warning(
        json.dumps(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "level": "WARNING",
                "execution_status": "unavailable",
                "error_code": error_code,
            }
        )
    )
