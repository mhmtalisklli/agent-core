import json
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any, Literal

import httpx
from pydantic import SecretStr

from agentcore.contracts import ProviderUsage
from agentcore.providers.base import (
    DataClass,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
)
from agentcore.providers.discovery import price
from agentcore.providers.eligibility import FREE_MODELS, Eligibility, status
from agentcore.providers.ollama import InvalidModelOutput, payload_schema
from agentcore.providers.quota import http_attempt, observe
from agentcore.security.secret_files import isolated_openrouter_key, read_private_key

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
        self.inference_requests = 0
        self.metadata_requests = 0
        self.failures = 0
        self.blocked_until = 0.0

    def _key(self) -> SecretStr:
        try:
            if self.provider == "openrouter" and self.key_file.name == "openrouter":
                return isolated_openrouter_key(self.key_file, premium=False)
            return read_private_key(self.key_file)
        except ValueError:
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED) from None

    async def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        data: dict[str, Any] | None = None,
        credential: SecretStr | None = None,
    ) -> dict[str, Any]:
        key = (credential or self._key()).get_secret_value()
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
                attempt = http_attempt.get()
                if method == "POST":
                    self.inference_requests += 1
                    if attempt is not None:
                        attempt.inference += 1
                else:
                    self.metadata_requests += 1
                    if attempt is not None:
                        attempt.metadata += 1
                response = await client.request(method, path, json=data)
                for name in ("x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens"):
                    raw = response.headers.get(name, "")
                    if raw.isascii() and raw.isdecimal() and len(raw) <= 12:
                        self.quota[name] = int(raw)
                if attempt is not None and (method == "POST" or response.status_code == 429):
                    detail = None
                    if self.provider == "gemini" and response.status_code == 429:
                        try:
                            detail = response.json()
                        except ValueError:
                            pass
                    attempt.quota = observe(
                        self.provider,
                        response.headers,
                        response.status_code,
                        detail,
                        datetime.now(UTC),
                    )
                if response.status_code == 429 and attempt is None:
                    self.blocked_until = monotonic() + 60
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

    async def verify_free(
        self, request: ProviderRequest, *, credential: SecretStr | None = None
    ) -> Eligibility:
        if self.provider in FREE_MODELS:
            eligible = status(self.provider, self.key_file, credential or self._key())
            if (
                eligible != Eligibility.OWNER_VERIFIED
                or request.model not in FREE_MODELS[self.provider]
            ):
                raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
            return eligible
        # Gemini and Groq inference keys do not prove the billing tier in their documented APIs.
        if self.provider != "openrouter" or not request.model.endswith(":free"):
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
        credential = credential or self._key()
        key = await self._request("GET", "/api/v1/key", timeout=3, credential=credential)
        data = key.get("data")
        if not isinstance(data, dict) or data.get("is_free_tier") is not True:
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
        catalog = await self._request("GET", "/api/v1/models", timeout=3, credential=credential)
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
                        return Eligibility.API_VERIFIED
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
        tool = {
            "name": "record_number",
            "description": "Return one synthetic integer for protocol validation.",
            "parameters": {
                "type": "object",
                "properties": {"number": {"type": "integer"}},
                "required": ["number"],
            },
        }
        if self.provider == "gemini":
            generation: dict[str, Any] = {
                "maxOutputTokens": request.output_limit,
                "temperature": request.temperature,
            }
            if request.schema_ is not None and not request.synthetic_tool_probe:
                generation.update(
                    responseMimeType="application/json", responseJsonSchema=request.schema_
                )
            gemini_body: dict[str, Any] = {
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
                "generationConfig": generation,
            }
            if request.synthetic_tool_probe:
                gemini_body["tools"] = [{"functionDeclarations": [tool]}]
                gemini_body["toolConfig"] = {
                    "functionCallingConfig": {
                        "mode": "ANY",
                        "allowedFunctionNames": ["record_number"],
                    }
                }
            return f"/v1beta/models/{request.model}:generateContent", gemini_body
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
                    "strict": (
                        self.provider != "groq"
                        or request.model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
                    )
                    and is_closed_schema(request.schema_),
                },
            },
        }
        if request.schema_ is None or request.synthetic_tool_probe:
            body.pop("response_format")
        if request.synthetic_tool_probe:
            body["tools"] = [{"type": "function", "function": tool}]
            body["tool_choice"] = {"type": "function", "function": {"name": "record_number"}}
        if self.provider == "groq" and request.model.startswith("openai/gpt-oss-"):
            body["reasoning_effort"] = "low"
            if not request.schema_ or request.native_read_plan:
                body["reasoning_format"] = "hidden"
            if request.native_read_plan:
                body.pop("response_format", None)
                body["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": "submit_read_plan",
                            "description": "Propose read-only tools without executing them.",
                            "parameters": request.schema_,
                        },
                    }
                ]
                body["tool_choice"] = {"type": "function", "function": {"name": "submit_read_plan"}}
        if self.provider == "openrouter":
            body["provider"] = {
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {"prompt": 0, "completion": 0, "request": 0},
            }
            if request.model == "nvidia/nemotron-3.5-super-vl:free" and request.schema_:
                body["reasoning"] = {"enabled": False, "exclude": True}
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
        if request.native_read_plan and (
            self.provider != "groq"
            or request.model != "openai/gpt-oss-20b"
            or request.schema_ is None
            or request.synthetic_tool_probe
        ):
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
        if request.synthetic_tool_probe and request.data_class != DataClass.SYNTHETIC:
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
        if not request.externally_shareable:
            raise ProviderError(ProviderErrorCode.UNAUTHORIZED)
        if monotonic() < self.blocked_until:
            raise ProviderError(ProviderErrorCode.RATE_LIMITED)
        try:
            credential = self._key() if self.provider in {*FREE_MODELS, "openrouter"} else None
            eligibility = await self.verify_free(request, credential=credential)
            if (attempt := http_attempt.get()) is not None:
                attempt.eligibility = eligibility.value
            path, body = self.wire_request(request)
            reply = await self._request(
                "POST", path, timeout=request.timeout_seconds, data=body, credential=credential
            )
        except ProviderError as error:
            if error.retryable and error.code != ProviderErrorCode.RATE_LIMITED:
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
        reported = price(metrics.get("cost"))
        if reported is not None:
            if (attempt := http_attempt.get()) is not None:
                attempt.quota["provider_confirmed_zero_cost"] = reported == 0
            if reported != 0:
                self.blocked_until = float("inf")
                raise ProviderError(ProviderErrorCode.UNAUTHORIZED)

        def metric(key: str) -> int | None:
            value = metrics.get(key)
            return value if type(value) is int and value >= 0 else None

        bedrock = self.provider == "bedrock"
        output = metric(
            "outputTokens" if bedrock else "candidatesTokenCount" if gemini else "completion_tokens"
        )
        if output is not None and gemini:
            output += metric("thoughtsTokenCount") or 0
        usage = ProviderUsage(
            provider=self.provider,
            model=request.model,
            model_version=observed_revision(reply, request.model_version),
            prompt_version=request.prompt_version,
            input_tokens=metric(
                "inputTokens" if bedrock else "promptTokenCount" if gemini else "prompt_tokens"
            ),
            output_tokens=output,
            api_cost_usd=0,
        )
        try:
            if request.native_read_plan:
                calls = reply["choices"][0]["message"]["tool_calls"]
                if len(calls) != 1 or calls[0]["function"]["name"] != "submit_read_plan":
                    raise ValueError("Unexpected plan function")
                parsed = payload_schema.validate_python(
                    json.loads(calls[0]["function"]["arguments"])
                )
            elif request.synthetic_tool_probe:
                if gemini:
                    parts = reply["candidates"][0]["content"]["parts"]
                    call = next(part["functionCall"] for part in parts if "functionCall" in part)
                    parsed = payload_schema.validate_python(
                        {
                            "name": call["name"],
                            "arguments": call["args"],
                        }
                    )
                else:
                    call = reply["choices"][0]["message"]["tool_calls"][0]["function"]
                    parsed = payload_schema.validate_python(
                        {
                            "name": call["name"],
                            "arguments": json.loads(call["arguments"]),
                        }
                    )
            else:
                if gemini:
                    parts = reply["candidates"][0]["content"]["parts"]
                    content = "".join(
                        p["text"] for p in parts if "text" in p and not p.get("thought")
                    )
                else:
                    content = (
                        reply["output"]["message"]["content"][0]["text"]
                        if bedrock
                        else reply["choices"][0]["message"]["content"]
                    )
                parsed = payload_schema.validate_python(
                    {"text": content} if request.schema_ is None else json.loads(content)
                )
        except (KeyError, IndexError, TypeError, ValueError, StopIteration):
            raise InvalidModelOutput(usage) from None
        return ProviderResponse(content=parsed, usage=usage)


def is_closed_schema(value: object) -> bool:
    if not isinstance(value, dict):
        return False
    if value.get("type") == "object":
        properties, required = value.get("properties"), value.get("required")
        return (
            isinstance(properties, dict)
            and isinstance(required, list)
            and value.get("additionalProperties") is False
            and set(properties) == set(required)
            and all(is_closed_schema(item) for item in properties.values())
        )
    if value.get("type") == "array":
        return is_closed_schema(value.get("items"))
    return "type" in value or "enum" in value


def observed_revision(reply: dict[str, Any], fallback: str) -> str:
    value = reply.get("modelVersion") or reply.get("model")
    return value if isinstance(value, str) and 0 < len(value) <= 64 else fallback
