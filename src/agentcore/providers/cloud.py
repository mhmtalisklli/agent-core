import json
import os
import stat
from pathlib import Path
from time import monotonic
from typing import Any, Literal

import httpx
from pydantic import SecretStr

from agentcore.contracts import ProviderUsage
from agentcore.providers.base import (
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
)
from agentcore.providers.discovery import price
from agentcore.providers.ollama import InvalidModelOutput, payload_schema

type CloudName = Literal["gemini", "groq", "openrouter", "deepseek", "bedrock", "huggingface"]
ENDPOINTS = {
    "gemini": "https://generativelanguage.googleapis.com",
    "groq": "https://api.groq.com",
    "openrouter": "https://openrouter.ai",
    "deepseek": "https://api.deepseek.com",
    "bedrock": "https://bedrock-runtime.us-east-1.amazonaws.com",
    "huggingface": "https://router.huggingface.co",
}


class CloudProvider:
    def __init__(
        self,
        provider: CloudName,
        key_file: Path,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.provider, self.key_file, self.transport = provider, key_file, transport
        self.quota: dict[str, int] = {}
        self.failures = 0
        self.blocked_until = 0.0

    def _key(self) -> SecretStr:
        try:
            fd = os.open(self.key_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                meta = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(meta.st_mode)
                    or meta.st_uid != os.getuid()
                    or meta.st_mode & 0o077
                ):
                    raise ValueError
                raw = stream.read(513).decode("ascii").strip()
                if not 16 <= len(raw) <= 512 or any(character.isspace() for character in raw):
                    raise ValueError
                return SecretStr(raw)
        except (OSError, ValueError):
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED) from None

    async def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        key = self._key().get_secret_value()
        headers = (
            {"x-goog-api-key": key}
            if self.provider == "gemini"
            else {
                "Authorization": f"Bearer {key}",
            }
        )
        try:
            async with httpx.AsyncClient(
                base_url=ENDPOINTS[self.provider],
                headers=headers,
                trust_env=False,
                follow_redirects=False,
                timeout=timeout,
                transport=self.transport,
            ) as client:
                response = await client.request(method, path, json=data)
                for name in ("x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens"):
                    raw = response.headers.get(name, "")
                    if raw.isascii() and raw.isdecimal() and len(raw) <= 12:
                        self.quota[name] = int(raw)
                request_limit = response.headers.get("x-ratelimit-remaining-requests")
                if response.status_code == 429 or (method == "POST" and request_limit == "0"):
                    retry = response.headers.get("retry-after", "")
                    self.blocked_until = monotonic() + (
                        min(int(retry), 86400) if retry.isdecimal() and len(retry) < 8 else 60
                    )
                response.raise_for_status()
                value = response.json()
        except httpx.TimeoutException:
            raise ProviderError(ProviderErrorCode.TIMEOUT) from None
        except httpx.HTTPStatusError as fault:
            errors = {
                400: ProviderErrorCode.INVALID_REQUEST,
                401: ProviderErrorCode.UNAUTHORIZED,
                402: ProviderErrorCode.UNAUTHORIZED,
                403: ProviderErrorCode.UNAUTHORIZED,
                429: ProviderErrorCode.RATE_LIMITED,
            }
            raise ProviderError(
                errors.get(fault.response.status_code, ProviderErrorCode.UNAVAILABLE)
            ) from None
        except (httpx.HTTPError, ValueError):
            raise ProviderError(ProviderErrorCode.UNAVAILABLE) from None
        if not isinstance(value, dict):
            raise ProviderError(ProviderErrorCode.INVALID_OUTPUT)
        return value

    async def check_catalog_access(self) -> None:
        if self.provider not in {"gemini", "groq"}:
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
        path = "/v1beta/models" if self.provider == "gemini" else "/openai/v1/models"
        result = await self._request("GET", path, timeout=8)
        key = "models" if self.provider == "gemini" else "data"
        if not isinstance(result.get(key), list):
            raise ProviderError(ProviderErrorCode.INVALID_OUTPUT)

    async def verify_free(self, request: ProviderRequest) -> None:
        # Gemini and Groq inference keys do not prove the billing tier in their documented APIs.
        if self.provider != "openrouter" or not request.model.endswith(":free"):
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
        key = await self._request("GET", "/api/v1/key", timeout=3)
        data = key.get("data")
        if not isinstance(data, dict) or data.get("is_free_tier") is not True:
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
        catalog = await self._request("GET", "/api/v1/models", timeout=3)
        models = catalog.get("data")
        if isinstance(models, list):
            for entry in models:
                if not isinstance(entry, dict) or entry.get("id") != request.model:
                    continue
                pricing = entry.get("pricing")
                features = entry.get("supported_parameters")
                if (
                    isinstance(pricing, dict)
                    and isinstance(features, list)
                    and ("structured_outputs" in features or "response_format" in features)
                ):
                    if {"prompt", "completion"} <= pricing.keys() and all(
                        price(value) == 0 for value in pricing.values()
                    ):
                        return
        raise ProviderError(ProviderErrorCode.UNAUTHORIZED)

    def wire_request(self, request: ProviderRequest) -> tuple[str, dict[str, Any]]:
        if any(part in {"", ".", ".."} for part in request.model.split("/")) or any(
            character in request.model for character in ("?", "#", "%", "\\")
        ):
            raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
        if self.provider == "bedrock":
            text = [{"text": m.content} for m in request.messages if m.role == "system"]
            return f"/model/{request.model}/converse", {
                "system": text,
                "messages": [
                    {"role": m.role, "content": [{"text": m.content}]}
                    for m in request.messages
                    if m.role != "system"
                ],
                "inferenceConfig": {
                    "maxTokens": request.output_limit,
                    "temperature": request.temperature,
                },
            }
        if self.provider == "gemini":
            return f"/v1beta/models/{request.model}:generateContent", {
                "systemInstruction": {
                    "parts": [
                        {"text": message.content}
                        for message in request.messages
                        if message.role == "system"
                    ]
                },
                "contents": [
                    {
                        "role": "model" if message.role == "assistant" else "user",
                        "parts": [{"text": message.content}],
                    }
                    for message in request.messages
                    if message.role != "system"
                ],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": request.schema_,
                    "maxOutputTokens": request.output_limit,
                    "temperature": request.temperature,
                },
            }
        body = {
            "model": request.model,
            "messages": [message.model_dump() for message in request.messages],
            "temperature": request.temperature,
            "max_completion_tokens": request.output_limit,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "agentcore_intent",
                    "schema": request.schema_,
                    "strict": True,
                },
            },
        }
        if self.provider == "openrouter":
            body["provider"] = {
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {"prompt": 0, "completion": 0, "request": 0},
            }
        paths = {
            "openrouter": "/api/v1/chat/completions",
            "groq": "/openai/v1/chat/completions",
            "deepseek": "/chat/completions",
            "huggingface": "/v1/chat/completions",
        }
        if self.provider == "deepseek":
            body["response_format"] = {"type": "json_object"}
            body["max_tokens"] = body.pop("max_completion_tokens")
        path = paths[self.provider]
        return path, body

    async def generate(self, request: ProviderRequest) -> ProviderResponse:
        if not request.externally_shareable:
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
        if monotonic() < self.blocked_until:
            raise ProviderError(ProviderErrorCode.RATE_LIMITED)
        try:
            await self.verify_free(request)
            path, body = self.wire_request(request)
            reply = await self._request("POST", path, timeout=request.timeout_seconds, data=body)
        except ProviderError as error:
            if error.retryable or error.code == ProviderErrorCode.TIMEOUT:
                self.failures += 1
                if self.failures >= 3:
                    self.blocked_until = max(self.blocked_until, monotonic() + 60)
            raise
        self.failures = 0
        return self.decode(request, reply)

    def decode(self, request: ProviderRequest, reply: dict[str, Any]) -> ProviderResponse:
        gemini = self.provider == "gemini"
        raw = reply.get("usageMetadata" if gemini else "usage")
        metrics = raw if isinstance(raw, dict) else {}

        def metric(key: str) -> int | None:
            value = metrics.get(key)
            return value if type(value) is int and value >= 0 else None

        bedrock = self.provider == "bedrock"
        usage = ProviderUsage(
            provider=self.provider,
            model=request.model,
            model_version=request.model_version,
            prompt_version=request.prompt_version,
            input_tokens=metric(
                "inputTokens" if bedrock else "promptTokenCount" if gemini else "prompt_tokens"
            ),
            output_tokens=metric(
                "outputTokens"
                if bedrock
                else "candidatesTokenCount"
                if gemini
                else "completion_tokens"
            ),
            api_cost_usd=0,
        )
        try:
            content = (
                reply["candidates"][0]["content"]["parts"][0]["text"]
                if gemini
                else (
                    reply["output"]["message"]["content"][0]["text"]
                    if bedrock
                    else reply["choices"][0]["message"]["content"]
                )
            )
            parsed = payload_schema.validate_python(json.loads(content))
        except (KeyError, IndexError, TypeError, ValueError):
            raise InvalidModelOutput(usage) from None
        return ProviderResponse(content=parsed, usage=usage)
