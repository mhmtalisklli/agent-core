from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictInt


class Contract(BaseModel):
    model_config = ConfigDict(
        extra="forbid", from_attributes=True, frozen=True, hide_input_in_errors=True
    )


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING = "waiting_for_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"

    def transition(self, target: RunStatus) -> None:
        allowed = {
            self.QUEUED: {self.RUNNING},
            self.RUNNING: {self.QUEUED, self.WAITING, self.SUCCEEDED, self.FAILED, self.REJECTED},
            self.WAITING: {self.QUEUED},
        }
        if target not in allowed.get(self, set()):
            raise ValueError(f"Invalid transition from {self} to {target}")


class AttemptStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class ExecutionPolicy(Contract):
    timeout_seconds: float = Field(default=5, gt=0, le=60)
    max_attempts: int = Field(default=2, ge=1, le=5)
    retry_delay_seconds: float = Field(default=0.1, ge=0, le=5)


class AgentDefinition(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    implementation: str
    active: bool = True
    permissions: frozenset[str] = frozenset()
    policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)


class AgentContext(Contract):
    run_id: UUID
    correlation_id: UUID
    permissions: frozenset[str]

    def require(self, permission: str) -> None:
        if permission not in self.permissions:
            raise PermissionError("Agent permission denied")


BoundedInt = Annotated[StrictInt, Field(ge=-1_000_000, le=1_000_000)]


class AgentInput(Contract):
    values: tuple[BoundedInt, ...] = Field(min_length=1, max_length=1000)


class AgentOutput(Contract):
    total: StrictInt
    count: StrictInt


class AgentExecutionResult(Contract):
    output: AgentInput | AgentOutput


class WorkflowDefinition(Contract):
    id: str
    version: str = "1.0.0"
    agent_ids: tuple[str, ...] = ("input_validation", "processing", "result_validation")
    requires_approval: bool = False


class StartRun(Contract):
    workflow_id: str
    input: AgentInput
    idempotency_key: str = Field(min_length=1, max_length=128)


class WorkflowRun(Contract):
    id: UUID
    correlation_id: UUID
    workflow_id: str
    workflow_version: str
    agent_definitions: tuple[AgentDefinition, ...]
    status: RunStatus
    input: AgentInput
    idempotency_key: str
    output: AgentOutput | None = None
    error_code: str | None = None
    created_at: datetime
    updated_at: datetime


class ExecutionAttempt(Contract):
    run_id: UUID
    agent_id: str
    attempt: int
    status: AttemptStatus
    error_code: str | None = None
    duration_ms: int | None = None
    started_at: datetime
    finished_at: datetime | None = None


class ApprovalDecision(Contract):
    approved: bool


class ApprovalRequest(Contract):
    id: UUID
    run_id: UUID
    created_at: datetime
    approved: bool | None = None
    decided_at: datetime | None = None
    decided_by: str | None = None


class ProviderUsage(Contract):
    provider: str
    model: str
    model_version: str
    prompt_version: str
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    api_cost_usd: float | None = Field(default=None, ge=0)
    local_compute_ms: int | None = Field(default=None, ge=0)
