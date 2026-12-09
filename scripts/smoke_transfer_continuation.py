"""Exercise the new flat contracts with synthetic inputs on attested free providers."""

import asyncio
import json
from pathlib import Path
from time import monotonic

from pydantic import TypeAdapter

from agentcore.local.control import replace_private
from agentcore.platform.transfer_continuation import (
    INSTRUCTION,
    STATISTICAL,
    Packet,
    StatisticalReview,
)
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.catalog import ProviderRegistry
from agentcore.providers.premium_budget import BudgetRejected
from agentcore.providers.quota import HttpAttempt, http_attempt


async def main() -> None:
    packets = TypeAdapter(list[Packet]).validate_json(
        Path("config/premium/transfer-019-2.json").read_bytes()
    )
    argument = StatisticalReview(
        evidence="early-block",
        second_evidence="none",
        method="Poisson with shared exposure",
        hypothesis="A common exposure can reduce variance in a small region.",
        requirements="Count labels and minutes within the frozen early block.",
        feasibility="local",
        test="Compare average log loss on the same later fixtures against a regional mean.",
        risk="Selected fixtures can hide the errors of missing labels.",
    )
    registry = ProviderRegistry()
    outcomes = []
    for provider, model in (("groq", "openai/gpt-oss-20b"), ("gemini", "gemini-3.5-flash-lite")):
        adapter = registry.cloud[provider]
        for seed in (packets[0], packets[-1]):
            prepared = Packet.model_validate(
                seed.model_dump()
                | {
                    "objective": "Evaluate the synthetic candidate on a frozen later block "
                    "without claiming experimental results.",
                    "deliverable": "Use short sentences and cite one supplied evidence ID.",
                    "facts": [
                        {
                            "id": "early-block",
                            "statement": "The first synthetic group has full exposure labels.",
                            "source": "Synthetic smoke fixture",
                        },
                        {
                            "id": "later-block",
                            "statement": "The later synthetic group has no results available yet.",
                            "source": "Synthetic smoke fixture",
                        },
                    ],
                }
            )
            packet = prepared.request(
                projections=dict.fromkeys(STATISTICAL, argument)
                if seed.scope == "independent"
                else None
            )
            request = ProviderRequest(
                model=model,
                model_version="unversioned",
                prompt_version="task019-2-free-smoke-v1",
                data_class=DataClass.SYNTHETIC,
                budget_class="evaluation",
                output_limit=900,
                schema_=packet.schema_,
                messages=(
                    ChatMessage(role="system", content=INSTRUCTION),
                    ChatMessage(
                        role="user",
                        content=json.dumps(
                            {
                                "objective": packet.objective,
                                "expected_deliverable": packet.deliverable,
                                "evidence": packet.evidence,
                            }
                        ),
                    ),
                ),
            )
            start = monotonic()
            attempt = HttpAttempt()
            token = http_attempt.set(attempt)
            result = {
                "provider": provider,
                "model": model,
                "contract": seed.scope,
                "cost_usd": None,
            }
            try:
                response = await adapter.generate(request)
                prepared.validate_reply(json.dumps(response.content), packet.evidence)
            except (BudgetRejected, ProviderError) as error:
                result["outcome"] = str(error)
            else:
                result.update(
                    outcome="validated",
                    cost_usd=response.usage.api_cost_usd,
                    input_tokens=response.usage.input_tokens,
                    output_tokens=response.usage.output_tokens,
                )
            finally:
                http_attempt.reset(token)
            result.update(
                elapsed_ms=round((monotonic() - start) * 1000),
                eligibility=attempt.eligibility,
                requests=attempt.inference,
            )
            outcomes.append(result)
            print(json.dumps(result), flush=True)
    replace_private(
        Path(".agentcore/task019-2/free-smoke-v1.json"), json.dumps(outcomes, indent=2).encode()
    )


if __name__ == "__main__":
    asyncio.run(main())
