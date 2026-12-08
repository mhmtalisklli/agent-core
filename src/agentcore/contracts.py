from __future__ import annotations

import json
from datetime import datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator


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
    CANCELLED = "cancelled"

    def transition(self, target: RunStatus) -> None:
        allowed = {
            self.QUEUED: {self.RUNNING, self.CANCELLED},
            self.RUNNING: {
                self.QUEUED,
                self.WAITING,
                self.SUCCEEDED,
                self.FAILED,
                self.REJECTED,
                self.CANCELLED,
            },
            self.WAITING: {self.QUEUED, self.CANCELLED},
        }
        if target not in allowed.get(self, set()):
            raise ValueError(f"Invalid transition from {self} to {target}")


class AttemptStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class ExecutionPolicy(Contract):
    timeout_seconds: float = Field(default=5, gt=0, le=300)
    max_attempts: int = Field(default=2, ge=1, le=5)
    retry_delay_seconds: float = Field(default=0.1, ge=0, le=5)


TERMINAL_STATUSES = (RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.REJECTED, RunStatus.CANCELLED)
type Payload = dict[str, JsonValue]


def finite_json(payload: Payload) -> Payload:
    json.dumps(payload, allow_nan=False)
    return payload


class ProviderConfiguration(Contract):
    provider: Literal["mock", "ollama", "gemini", "groq", "openrouter"]
    model: str
    model_version: str


class AgentDefinition(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    implementation: str
    implementation_version: str = "1.0.0"
    input_schema: str = "legacy_unversioned"
    output_schema: str = "legacy_unversioned"
    provider: ProviderConfiguration | None = None
    prompt_version: str | None = None
    active: bool = True
    permissions: frozenset[str] = frozenset()
    policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)


class AgentContext(Contract):
    run_id: UUID
    workflow_id: str = ""
    correlation_id: UUID
    permissions: frozenset[str]
    provider: ProviderConfiguration | None = None
    prompt_version: str | None = None

    def require(self, permission: str) -> None:
        if permission not in self.permissions:
            raise PermissionError("Agent permission denied")


class AgentExecutionResult(Contract):
    output: Payload


class WorkflowNode(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    kind: Literal["agent", "approval"] = "agent"
    agent: str | None = None
    agent_version: str | None = None
    next: str | None = None
    terminal: bool = False
    source: Literal["run", "previous"] = "previous"
    mapping: dict[str, str] = Field(default_factory=dict)
    router: str | None = None
    routes: dict[str, str] = Field(default_factory=dict)


class WorkflowDefinition(Contract):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    entrypoint: str
    active: bool = True
    nodes: tuple[WorkflowNode, ...] = Field(min_length=1, max_length=20)


class StartRun(Contract):
    workflow_id: str
    workflow_version: str | None = None
    input: Payload
    idempotency_key: str = Field(min_length=1, max_length=128)

    _validate_json = field_validator("input")(finite_json)


class TaskPlan(Contract):
    task_id: UUID
    request_id: UUID
    owner_id: UUID
    objective: str = Field(min_length=1, max_length=160)
    workflow: str
    version: str
    input: Payload
    dependencies: tuple[str, ...]
    max_nodes: int = Field(gt=0, le=16)
    group_size: int = Field(ge=1, le=3)
    output_contracts: tuple[str, ...] = Field(min_length=1)
    completion: Literal["validated_terminal_output"] = "validated_terminal_output"


class WorkflowRun(Contract):
    id: UUID
    owner_id: UUID | None = Field(default=None, exclude=True)
    correlation_id: UUID
    workflow_id: str
    workflow_version: str
    agent_definitions: tuple[AgentDefinition, ...]
    workflow_definition: WorkflowDefinition | None = None
    cancel_requested_at: datetime | None = None
    claim_id: UUID | None = Field(default=None, exclude=True)
    status: RunStatus
    input: Payload
    idempotency_key: str
    output: Payload | None = None
    error_code: str | None = None
    created_at: datetime
    updated_at: datetime


class ExecutionAttempt(Contract):
    run_id: UUID
    agent_id: str
    node_id: str
    retryable: bool | None = None
    retry_at: datetime | None = None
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


class RunEvent(Contract):
    id: int
    run_id: UUID
    action: str
    actor: str
    status: RunStatus
    created_at: datetime


class RetentionCandidate(Contract):
    id: UUID
    status: RunStatus
    updated_at: datetime
