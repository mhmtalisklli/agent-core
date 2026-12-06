from enum import StrEnum
from typing import Protocol

from pydantic import JsonValue

from agentcore.contracts import Contract, ProviderUsage


class ProviderErrorCode(StrEnum):
    UNAVAILABLE = "unavailable"
    RATE_LIMITED = "rate_limited"
    INVALID_REQUEST = "invalid_request"
    UNAUTHORIZED = "unauthorized"


class ProviderError(Exception):
    def __init__(self, code: ProviderErrorCode) -> None:
        super().__init__(code)
        self.code = code

    @property
    def retryable(self) -> bool:
        return self.code in {ProviderErrorCode.UNAVAILABLE, ProviderErrorCode.RATE_LIMITED}


class ProviderRequest(Contract):
    model: str
    model_version: str
    prompt: str
    prompt_version: str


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
