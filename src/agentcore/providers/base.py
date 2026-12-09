from enum import StrEnum
from typing import Literal, Protocol
from uuid import UUID

from pydantic import Field, JsonValue

from agentcore.contracts import Contract, ProviderUsage


class ProviderErrorCode(StrEnum):
    UNAVAILABLE = "unavailable"
    RATE_LIMITED = "rate_limited"
    INVALID_REQUEST = "invalid_request"
    TIMEOUT = "timeout"
    INVALID_OUTPUT = "invalid_output"
    BUDGET = "budget_exhausted"
    BUSY = "busy"
    NO_PROGRESS = "no_progress"
    UNAUTHORIZED = "unauthorized"


class ProviderError(Exception):
    def __init__(self, code: ProviderErrorCode) -> None:
        super().__init__(code)
        self.code = code

    @property
    def retryable(self) -> bool:
        return self.code in {ProviderErrorCode.UNAVAILABLE, ProviderErrorCode.RATE_LIMITED}


class ChatMessage(Contract):
    role: Literal["system", "user", "assistant"]
    content: str


class DataClass(StrEnum):
    PUBLIC = "public"
    SYNTHETIC = "synthetic"
    INTERNAL = "internal"
    PRIVATE = "private"
    SECRET = "secret"


class ProviderRequest(Contract):
    model: str
    model_version: str
    prompt: str = ""
    messages: tuple[ChatMessage, ...] = ()
    schema_: dict[str, JsonValue] | None = None
    correlation_id: UUID | None = None
    data_class: DataClass = DataClass.PRIVATE
    public_sharing_approved: bool = False
    required_capabilities: frozenset[Literal["structured"]] = frozenset({"structured"})
    explicit_model: str | None = None
    synthetic_tool_probe: bool = False
    native_read_plan: bool = False
    budget_class: Literal[
        "interactive", "scheduled_research", "background_research", "evaluation"
    ] = "interactive"
    temperature: float = Field(default=0, ge=0, le=1)
    context_limit: int = Field(default=4096, ge=512, le=8192)
    output_limit: int = Field(default=256, ge=32, le=1024)
    timeout_seconds: float = Field(default=20, gt=0, le=60)
    prompt_version: str
    purpose: str = Field(default="", max_length=64)
    evidence_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    research_task: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @property
    def externally_shareable(self) -> bool:
        return self.data_class == DataClass.SYNTHETIC or (
            self.data_class == DataClass.PUBLIC and self.public_sharing_approved
        )


class ProviderResponse(Contract):
    content: dict[str, JsonValue]
    usage: ProviderUsage


class LLMProvider(Protocol):
    async def generate(self, request: ProviderRequest) -> ProviderResponse: ...


class MockLLMProvider:
    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        return ProviderResponse(
            content={"message": "mock response"},
            usage=ProviderUsage(
                provider="mock",
                model=request.model,
                model_version=request.model_version,
                prompt_version=request.prompt_version,
                api_cost_usd=0,
            ),
        )
