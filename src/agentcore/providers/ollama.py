import json
from collections.abc import Mapping
from typing import Any

import httpx
from pydantic import TypeAdapter, ValidationError

from agentcore.contracts import Payload, ProviderUsage
from agentcore.providers.base import (
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
)

LOCAL_ENDPOINT = "http://127.0.0.1:11435"
payload_schema = TypeAdapter(Payload)


class OllamaLLMProvider:
    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.transport = transport

    async def _api(
        self, method: str, path: str, timeout: float, **kwargs: Any
    ) -> Mapping[str, Any]:
        try:
            async with httpx.AsyncClient(
                base_url=LOCAL_ENDPOINT,
                transport=self.transport,
                trust_env=False,
                timeout=timeout,
            ) as client:
                response = await client.request(method, path, **kwargs)
                response.raise_for_status()
                data = response.json()
        except httpx.TimeoutException:
            raise ProviderError(ProviderErrorCode.TIMEOUT) from None
        except httpx.HTTPStatusError as error:
            statuses = {400: ProviderErrorCode.INVALID_REQUEST, 429: ProviderErrorCode.RATE_LIMITED}
            raise ProviderError(
                statuses.get(error.response.status_code, ProviderErrorCode.UNAVAILABLE)
            ) from None
        except httpx.HTTPError:
            raise ProviderError(ProviderErrorCode.UNAVAILABLE) from None
        except ValueError:
            raise ProviderError(ProviderErrorCode.INVALID_OUTPUT) from None
        if not isinstance(data, dict):
            raise ProviderError(ProviderErrorCode.INVALID_OUTPUT)
        return data

    async def revision(self, model: str, expected: str) -> str:
        data = await self._api("GET", "/api/tags", 2)
        models = data.get("models")
        if isinstance(models, list):
            for item in models:
                if isinstance(item, dict) and item.get("name") == model:
                    digest = item.get("digest")
                    if isinstance(digest, str) and digest.removeprefix("sha256:").startswith(
                        expected
                    ):
                        return digest.removeprefix("sha256:")
        raise ProviderError(ProviderErrorCode.UNAVAILABLE)

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        revision = await self.revision(request.model, request.model_version)
        data = await self._api(
            "POST",
            "/api/chat",
            request.timeout_seconds,
            json={
                "model": request.model,
                "messages": [item.model_dump() for item in request.messages]
                or [
                    {"role": "user", "content": request.prompt},
                ],
                "stream": False,
                "think": False,
                "format": request.schema_ or "json",
                "keep_alive": "5m",
                "options": {
                    "temperature": request.temperature,
                    "num_ctx": request.context_limit,
                    "num_predict": request.output_limit,
                },
            },
        )

        def metric(key: str) -> int | None:
            value = data.get(key)
            return value if type(value) is int and value >= 0 else None

        elapsed = metric("total_duration")
        usage = ProviderUsage(
            provider="ollama",
            model=request.model,
            model_version=revision,
            prompt_version=request.prompt_version,
            input_tokens=metric("prompt_eval_count"),
            output_tokens=metric("eval_count"),
            api_cost_usd=0,
            local_compute_ms=elapsed // 1_000_000 if elapsed is not None else None,
        )
        content = data.get("message")
        try:
            if not isinstance(content, dict):
                raise ValueError
            value = payload_schema.validate_python(json.loads(content["content"]))
        except (ValueError, TypeError, KeyError, ValidationError):
            raise InvalidModelOutput(usage) from None
        return ProviderResponse(content=value, usage=usage)


class InvalidModelOutput(ProviderError):
    def __init__(self, usage: ProviderUsage) -> None:
        super().__init__(ProviderErrorCode.INVALID_OUTPUT)
        self.usage = usage
