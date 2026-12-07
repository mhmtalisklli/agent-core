"""Run a small comparable, quota-accounted synthetic suite using local credentials."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
from time import monotonic
from uuid import uuid4

from sqlalchemy.orm import sessionmaker

from agentcore.contracts import Payload
from agentcore.local.cli import local_settings
from agentcore.local.service import database_for
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.catalog import ModelCatalog, ModelConfig, ProviderRegistry
from agentcore.providers.router import ModelRouter

TARGETS = (
    ("ollama", "qwen3:4b-instruct", "0edcdef34593"),
    ("gemini", "gemini-3.8-flash", "unversioned"),
    ("gemini", "gemini-3.5-flash-lite", "unversioned"),
    ("groq", "openai/gpt-oss-20b", "unversioned"),
    ("openrouter", "nvidia/nemotron-3.5-super-vl:free", "unversioned"),
    ("openrouter", "liquid/lfm-3-1.7b:free", "unversioned"),
)
INTENT: Payload = {
    "type": "object",
    "properties": {
        "kind": {"type": "string"},
        "values": {"type": "array", "items": {"type": "integer"}},
        "count": {"type": "integer"},
    },
    "required": ["kind", "values", "count"],
    "additionalProperties": False,
}
PLAN: Payload = {
    "type": "object",
    "properties": {
        "total": {"type": "integer"},
        "steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["total", "steps"],
    "additionalProperties": False,
}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target")
    parser.add_argument(
        "--output", type=Path, default=Path("evaluations/task009-owner-models.json")
    )
    args = parser.parse_args()
    settings = local_settings()
    database = database_for(settings)
    registry = ProviderRegistry()
    cases = json.loads(Path("evaluations/turkish-development-v1.json").read_text())
    selected = [cases[i] for i in (0, 4, 8)]
    reports = []
    try:
        for provider, model, revision in TARGETS:
            if args.target and model != args.target:
                continue
            entry = ModelConfig(
                id="probe",
                provider=provider,
                model=model,
                revision=revision,
                agents=frozenset({"evaluation"}),
                capabilities=frozenset({"structured"}),
                context_limit=2048,
                output_limit=768,
                timeout_seconds=16,
            )
            catalog = ModelCatalog(
                strategy="EXPLICIT_MODEL",
                external_policy="synthetic_only",
                models=(entry,),
                routes={"evaluation": ("probe",)},
                fallback_enabled=False,
            )
            router = ModelRouter(settings, sessionmaker(database), catalog, registry)
            actor = uuid4()
            suite = [
                (
                    "intent",
                    case["text"],
                    INTENT,
                    {
                        "kind": case["kind"],
                        "count": case["args"].get("count", 0),
                        "values": case["args"].get("input", {}).get("values", []),
                    },
                )
                for case in selected
            ]
            suite.append(
                (
                    "reason_plan",
                    (
                        "15 ile -4'ü topla. Sayıları doğrulama ve toplama işlemini sırayla planla. "
                        "steps alanında yalnız 'validate' sonra 'sum' değerlerini kullan."
                    ),
                    PLAN,
                    {"total": 11, "steps": ["validate", "sum"]},
                )
            )
            if provider in {"gemini", "groq"}:
                suite += [
                    (
                        "text",
                        "Reply with the single Turkish word Merhaba.",
                        None,
                        {"text": "Merhaba"},
                    ),
                    (
                        "tool",
                        "Call record_number exactly once with number 7.",
                        None,
                        {"name": "record_number", "arguments": {"number": 7}},
                    ),
                ]
            outcomes = []
            for label, prompt, schema, expected in suite:
                correlation = uuid4()
                request = ProviderRequest(
                    model=model,
                    model_version=revision,
                    explicit_model="probe",
                    prompt_version="task009-synthetic-v1",
                    data_class=DataClass.SYNTHETIC,
                    correlation_id=correlation,
                    schema_=schema,
                    synthetic_tool_probe=label == "tool",
                    messages=(
                        ChatMessage(
                            role="system",
                            content=(
                                "For intent classify only: clarify (incomplete), run (sum), agents "
                                "(list agents). Extract exact values or []. Use count 0 if absent. "
                                "For other tasks follow the current request."
                            ),
                        ),
                        ChatMessage(role="user", content=prompt),
                    ),
                )
                start = monotonic()
                row = {"case": label}
                try:
                    result = await router.interpret(
                        actor, request, lambda value: value, agent="evaluation", single_attempt=True
                    )
                except ProviderError as error:
                    row.update(error=error.code, match=False)
                else:
                    row.update(
                        match=result == expected,
                        intent_correct=label == "intent"
                        and result.get("kind") == expected.get("kind"),
                    )
                from sqlalchemy import select

                from agentcore.persistence.models import ModelCallRow

                with sessionmaker(database)() as db:
                    usage = db.scalar(
                        select(ModelCallRow).where(ModelCallRow.correlation_id == correlation)
                    )
                    if usage:
                        row.update(
                            input_tokens=usage.input_tokens,
                            output_tokens=usage.output_tokens,
                            api_usd=usage.api_cost_usd,
                            revision=usage.revision,
                        )
                row["ms"] = round((monotonic() - start) * 1000)
                outcomes.append(row)
            durations = sorted(row["ms"] for row in outcomes)
            report = {
                "provider": provider,
                "model": model,
                "revision": revision,
                "cases": outcomes,
                "p50_ms": median(durations),
                "p95_ms": durations[(95 * len(durations) - 1) // 100],
            }
            reports.append(report)
            print(json.dumps(report), flush=True)
    finally:
        database.dispose()
    args.output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    asyncio.run(main())
