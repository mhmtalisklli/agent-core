import asyncio
import time
from datetime import UTC, datetime, timedelta

from agentcore.contracts import (
    AgentContext,
    AgentDefinition,
    AgentExecutionResult,
    AttemptStatus,
    Payload,
    WorkflowRun,
)
from agentcore.observability.events import execution_event
from agentcore.persistence.models import AttemptRow
from agentcore.providers.base import ProviderError
from agentcore.services.runs import EXECUTION_SLICE_EXPIRED, RunService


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
        node_id: str,
        definition: AgentDefinition,
        payload: Payload,
        deadline: float | None = None,
    ) -> AgentExecutionResult:
        with self.service.transaction() as repo:
            self.service.assert_claim(repo, run)
            attempts = repo.attempts(run.id, node_id)
            latest = max(attempts, key=lambda item: item.attempt, default=None)
            if latest and latest.status == AttemptStatus.SUCCEEDED:
                return AgentExecutionResult.model_validate(latest.output)
            if latest and not latest.retryable:
                raise ExecutionFailed(latest.error_code or "retry_classification_unavailable")
            index = latest.attempt if latest else 0
            retry_at = latest.retry_at if latest else None
            exhausted_code = (
                latest.error_code if latest and latest.status == AttemptStatus.FAILED else None
            ) or "attempt_budget_exhausted"
        context = AgentContext(
            run_id=run.id,
            workflow_id=run.workflow_id,
            correlation_id=run.correlation_id,
            permissions=definition.permissions,
            provider=definition.provider,
            prompt_version=definition.prompt_version,
        )
        agent = self.service.registry.implementation(definition)
        schemas = self.service.registry.schemas
        for number in range(index + 1, definition.policy.max_attempts + 1):
            while retry_at and (remaining := (retry_at - datetime.now(UTC)).total_seconds()) > 0:
                with self.service.transaction() as repo:
                    self.service.assert_claim(repo, run)
                delay = min(remaining, 0.1)
                if deadline is not None:
                    delay = min(delay, deadline - time.monotonic())
                if delay <= 0:
                    raise ExecutionFailed(EXECUTION_SLICE_EXPIRED)
                time.sleep(delay)
            timeout = float(definition.policy.timeout_seconds)
            window = deadline - time.monotonic() if deadline is not None else timeout
            if window <= 0:
                raise ExecutionFailed(EXECUTION_SLICE_EXPIRED)
            with self.service.transaction() as repo:
                self.service.assert_claim(repo, run)
                repo.add_attempt(
                    AttemptRow(
                        run_id=run.id,
                        agent_id=definition.id,
                        node_id=node_id,
                        attempt=number,
                        status=AttemptStatus.RUNNING,
                        started_at=datetime.now(UTC),
                    )
                )
            started = time.monotonic()
            result = None
            error_code = None
            retryable = None
            try:
                data = schemas.validate(definition.input_schema, payload)
                output = asyncio.run(
                    asyncio.wait_for(
                        agent(context, data),
                        timeout=min(window, timeout),
                    )
                )
                result = AgentExecutionResult(
                    output=schemas.validate(definition.output_schema, output)
                )
            except TimeoutError:
                error_code = EXECUTION_SLICE_EXPIRED if window < timeout else "timeout"
                retryable = True
            except Exception as error:
                error_code, retryable = classify(error)
            duration = int((time.monotonic() - started) * 1000)
            status = AttemptStatus.SUCCEEDED if result else AttemptStatus.FAILED
            finished = datetime.now(UTC)
            retry_at = (
                finished + timedelta(seconds=definition.policy.retry_delay_seconds)
                if (retryable and number < definition.policy.max_attempts)
                else None
            )
            with self.service.transaction() as repo:
                self.service.assert_claim(repo, run, allow_cancel=True)
                row = next(
                    item for item in repo.attempts(run.id, node_id) if item.attempt == number
                )
                row.status = status
                row.error_code = error_code
                row.retryable = retryable
                row.retry_at = retry_at
                row.duration_ms = duration
                row.finished_at = finished
                row.output = result.model_dump(mode="json") if result else None
            execution_event(
                run_id=run.id,
                correlation_id=run.correlation_id,
                workflow_id=run.workflow_id,
                execution_status=status,
                agent_id=definition.id,
                node_id=node_id,
                attempt=number,
                duration_ms=duration,
                error_code=error_code,
            )
            if result:
                return result
            if error_code == EXECUTION_SLICE_EXPIRED:
                raise ExecutionFailed(error_code)
            if not retryable or number == definition.policy.max_attempts:
                raise ExecutionFailed(error_code or "agent_error")
        raise ExecutionFailed(exhausted_code)
