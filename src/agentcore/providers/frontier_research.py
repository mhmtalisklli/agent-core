"""Read-only model discovery and a bounded free-only synthetic eligibility probe."""

import asyncio

import httpx

from agentcore.contracts import Payload
from agentcore.master.intents import intent_schema
from agentcore.providers.base import DataClass, ProviderError, ProviderRequest
from agentcore.providers.catalog import ProviderRegistry
from agentcore.providers.discovery import DiscoveredModel


async def official_weights() -> list[Payload]:
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=4) as client:

        async def fetch(publisher: str) -> list[Payload]:
            try:
                response = await client.get(
                    "https://huggingface.co/api/models",
                    params={
                        "author": publisher,
                        "limit": 24,
                        "sort": "lastModified",
                        "full": "true",
                    },
                )
                response.raise_for_status()
                models = response.json()
            except (httpx.HTTPError, ValueError):
                return []
            if not isinstance(models, list):
                return []
            output: list[Payload] = []
            for item in models[:24]:
                if not isinstance(item, dict) or not isinstance(model := item.get("id"), str):
                    continue
                if not model.startswith(publisher + "/"):
                    continue
                name = model.lower()
                if not any(term in name for term in ("ergo", "v4", "distill", "gguf")):
                    continue
                tags = item.get("tags")
                tags = tags if isinstance(tags, list) else []
                license_id = next(
                    (
                        tag[8:]
                        for tag in tags
                        if isinstance(tag, str) and tag.startswith("license:")
                    ),
                    None,
                )
                output.append(
                    {
                        "provider": "huggingface_hub",
                        "model": model,
                        "manufacturer": publisher,
                        "revision": item.get("sha"),
                        "license": license_id,
                        "availability": "weights catalog only",
                        "enabled": False,
                        "free_inference": False,
                        "hardware_fit": "unverified",
                    }
                )
            return output

        results = await asyncio.gather(
            *(fetch(publisher) for publisher in ("Amazon-FMR", "deepseek-ai"))
        )
    return [item for family in results for item in family]


async def free_frontier_observation(
    registry: ProviderRegistry,
    models: list[DiscoveredModel],
) -> Payload:
    candidates = [
        item
        for item in models
        if item.zero_price_candidate
        and item.structured
        and item.manufacturer in {"Amazon", "DeepSeek"}
    ]
    if not candidates:
        return {"state": "no_target_free_candidate", "eligible": [], "benchmarks": []}
    cloud = registry.cloud["openrouter"]
    eligible: list[str] = []
    for item in candidates[:2]:
        request = ProviderRequest(
            model=item.model,
            model_version=item.revision or "unversioned",
            prompt_version="frontier-audit-v1",
            data_class=DataClass.SYNTHETIC,
            schema_=intent_schema(),
            timeout_seconds=4,
        )
        try:
            async with asyncio.timeout(5):
                await cloud.verify_free(request)
        except (TimeoutError, ProviderError):
            continue
        eligible.append(item.model)
    return {
        "state": "eligible" if eligible else "unverified",
        "eligible": [item for item in eligible],
        "benchmarks": [],
        "evaluation": "requires reviewed synthetic evaluation route",
    }
