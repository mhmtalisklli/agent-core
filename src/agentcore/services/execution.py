import asyncio
import time
from datetime import UTC, datetime

from agentcore.contracts import (
    AgentContext,
    AgentDefinition,
    AgentExecutionResult,
    AgentOutput,
    AttemptStatus,
    WorkflowRun,
)
from agentcore.observability.events import execution_event
from agentcore.persistence.models import AttemptRow
from agentcore.providers.base import ProviderError
from agentcore.services.runs import RunService


class ExecutionFailed(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


def classify(error: Exception) -> tuple[str, bool]:
    if isinstance(error, TimeoutError):
        return "timeout", True
    if isinstance(error, ProviderError):
        return f"provider_{error.code}", error.retryable
    if isinstance(error, PermissionError):
        return "permission_denied", False
    if isinstance(error, ValueError):
        return "validation_error", False
    return "agent_error", False


class AgentExecutor:
    def __init__(self, service: RunService) -> None:
        self.service = service

    def execute(
        self,
        run: WorkflowRun,
        definition: AgentDefinition,
        previous: AgentOutput | None,
    ) -> AgentExecutionResult:
        with self.service.transaction() as repo:
            attempts = repo.attempts(run.id, definition.id)
            for attempt in attempts:
                if attempt.status == AttemptStatus.SUCCEEDED:
                    return AgentExecutionResult.model_validate(attempt.output)
            index = max((attempt.attempt for attempt in attempts), default=0)
            if attempts and attempts[-1].status == AttemptStatus.FAILED:
                code = attempts[-1].error_code or "agent_error"
                if code not in {"timeout", "provider_unavailable", "provider_rate_limited"}:
                    raise ExecutionFailed(code)
        context = AgentContext(
            run_id=run.id, correlation_id=run.correlation_id, permissions=definition.permissions
        )
        agent = self.service.registry.implementation(definition)
        for number in range(index + 1, definition.policy.max_attempts + 1):
            with self.service.transaction() as repo:
                repo.add_attempt(
                    AttemptRow(
                        run_id=run.id,
                        agent_id=definition.id,
                        attempt=number,
                        status=AttemptStatus.RUNNING,
                        started_at=datetime.now(UTC),
                    )
                )
            started = time.monotonic()
            result = None
            error_code = None
            retryable = False
            try:
                output = asyncio.run(
                    asyncio.wait_for(
                        agent(context, run.input, previous),
                        timeout=definition.policy.timeout_seconds,
                    )
                )
                if definition.id == "input_validation" and isinstance(output, AgentOutput):
                    raise ValueError("Expected validated input")
                if definition.id != "input_validation" and not isinstance(output, AgentOutput):
                    raise ValueError("Expected structured agent output")
                result = AgentExecutionResult(output=output)
            except Exception as error:
                error_code, retryable = classify(error)
            duration = int((time.monotonic() - started) * 1000)
            status = AttemptStatus.SUCCEEDED if result else AttemptStatus.FAILED
            with self.service.transaction() as repo:
                row = next(
                    item for item in repo.attempts(run.id, definition.id) if item.attempt == number
                )
                row.status = status
                row.error_code = error_code
                row.duration_ms = duration
                row.finished_at = datetime.now(UTC)
                row.output = result.model_dump(mode="json") if result else None
            execution_event(
                run_id=run.id,
                correlation_id=run.correlation_id,
                workflow_id=run.workflow_id,
                execution_status=status,
                agent_id=definition.id,
                attempt=number,
                duration_ms=duration,
                error_code=error_code,
            )
            if result:
                return result
            if not retryable or number == definition.policy.max_attempts:
                raise ExecutionFailed(error_code or "agent_error")
            time.sleep(definition.policy.retry_delay_seconds)
        raise ExecutionFailed("attempt_budget_exhausted")
