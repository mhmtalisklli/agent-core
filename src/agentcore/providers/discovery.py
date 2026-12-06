"""Read-only provider catalog discovery. Results cannot become runtime routes."""

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Literal

import httpx
from pydantic import Field

from agentcore.contracts import Contract


class DiscoveredModel(Contract):
    model: str
    revision: str | None = None
    manufacturer: str
    provider: Literal["openrouter"] = "openrouter"
    license: str | None = None
    input_usd_per_token: Decimal | None
    output_usd_per_token: Decimal | None
    context_window: int | None
    structured: bool | None
    reasoning: bool | None
    tools: bool | None
    zero_price_candidate: bool
    account_eligibility: Literal["unverified"] = "unverified"
    requests_per_minute: int | None = None
    requests_per_day: int | None = None
    enabled: Literal[False] = False
    verified_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def price(value: object) -> Decimal | None:
    if not isinstance(value, (str, int, float)) or isinstance(value, bool):
        return None
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() and amount >= 0 else None


def parse_openrouter(payload: object, *, free_only: bool = False) -> list[DiscoveredModel]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("Unexpected OpenRouter catalog")
    candidates = []
    for entry in payload["data"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            continue
        identifier = entry["id"]
        family = identifier.split("/", 1)[0]
        manufacturer = {"deepseek": "DeepSeek", "amazon": "Amazon"}.get(family, family)
        if not identifier.startswith(("deepseek/deepseek-v4", "amazon/ergo")) and not (
            free_only and identifier.endswith(":free") and "/" in identifier
        ):
            continue
        prices = entry.get("pricing")
        prices = prices if isinstance(prices, dict) else {}
        parameters = entry.get("supported_parameters")
        features = (
            set(filter(lambda value: isinstance(value, str), parameters))
            if isinstance(parameters, list)
            else None
        )
        zero = (
            identifier.endswith(":free")
            and {"prompt", "completion"} <= prices.keys()
            and all(price(value) == 0 for value in prices.values())
        )
        if free_only and (
            not zero or not features or not ({"structured_outputs", "response_format"} & features)
        ):
            continue
        length = entry.get("context_length")
        candidates.append(
            DiscoveredModel(
                model=identifier,
                manufacturer=manufacturer,
                input_usd_per_token=price(prices.get("prompt")),
                output_usd_per_token=price(prices.get("completion")),
                context_window=length if type(length) is int and length > 0 else None,
                reasoning=bool({"reasoning", "include_reasoning"} & features)
                if features is not None
                else None,
                structured=bool({"structured_outputs", "response_format"} & features)
                if features is not None
                else None,
                tools="tools" in features if features is not None else None,
                zero_price_candidate=zero,
                requests_per_minute=20 if zero else None,
                requests_per_day=50 if zero else None,
            )
        )
    return sorted(candidates, key=lambda item: item.model)


def discover_openrouter(*, free_only: bool = False) -> list[DiscoveredModel]:
    with httpx.Client(trust_env=False, follow_redirects=False, timeout=8) as client:
        response = client.get("https://openrouter.ai/api/v1/models")
        response.raise_for_status()
        return parse_openrouter(response.json(), free_only=free_only)
