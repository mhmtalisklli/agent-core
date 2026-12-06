"""Evaluate a configured provider using only versioned synthetic Turkish inputs."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from statistics import median
from time import monotonic
from uuid import uuid4

from agentcore.master.intents import Intent, intent_schema, interpretation_input
from agentcore.master.service import arithmetic_intent, validate_submission
from agentcore.providers.base import ChatMessage, ProviderError, ProviderRequest
from agentcore.providers.catalog import ModelCatalog, ProviderRegistry
from agentcore.providers.cloud import CloudProvider


async def evaluate(model_id, catalog_path, dataset, prompt_path):
    catalog = ModelCatalog.load(catalog_path)
    model = next(item for item in catalog.models if item.id == model_id and item.enabled)
    if model.provider not in {"ollama", "mock"} and catalog.external_policy != "synthetic_only":
        raise SystemExit("Enable explicit synthetic-only external policy for cloud evaluation")
    provider = ProviderRegistry().resolve(model.provider)
    prompt = prompt_path.read_text()
    cases = json.loads(dataset.read_text())
    if isinstance(provider, CloudProvider):
        await provider.verify_free(
            ProviderRequest(model=model.model, model_version=model.revision, prompt_version="check")
        )
    rows = []
    for index, case in enumerate(cases):
        start = monotonic()
        result = {"case": index + 1, "expected": case["kind"]}
        intent = None
        try:
            response = await asyncio.wait_for(
                provider.generate(
                    ProviderRequest(
                        model=model.model,
                        model_version=model.revision,
                        prompt_version=hashlib.sha256(prompt.encode()).hexdigest()[:16],
                        correlation_id=uuid4(),
                        schema_=intent_schema(),
                        data_class="synthetic",
                        context_limit=model.context_limit,
                        output_limit=model.output_limit,
                        timeout_seconds=model.timeout_seconds,
                        messages=(
                            ChatMessage(role="system", content=prompt),
                            ChatMessage(
                                role="user",
                                content=(
                                    interpretation_input(case["text"], case.get("references", 0))
                                    if prompt_path.stem == "v3"
                                    else f"Current request:\n{case['text']}"
                                ),
                            ),
                        ),
                    )
                ),
                timeout=model.timeout_seconds,
            )
            usage = response.usage
            result.update(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                revision=usage.model_version,
                cost_usd=usage.api_cost_usd,
            )
            result["json_parsed"] = True
            intent = Intent.model_validate(response.content, strict=True)
            arguments = intent.model_dump(exclude_none=True, exclude={"kind"})
            result.update(
                kind=intent.kind,
                intent_correct=intent.kind == case["kind"],
                args_correct=bool(arguments == case["args"]),
            )
        except (ProviderError, ValueError, TimeoutError) as error:
            result["error"] = (
                error.code if isinstance(error, ProviderError) else type(error).__name__
            )
        pipeline = arithmetic_intent(case["text"]) or intent
        if pipeline and pipeline.kind == "run":
            try:
                validate_submission(case["text"], pipeline)
            except ValueError:
                pipeline = Intent(kind="clarify")
        if (
            pipeline
            and pipeline.identifier
            and pipeline.identifier.lower() not in case["text"].lower()
        ):
            pipeline = Intent(kind="clarify")
        result["pipeline_kind"] = pipeline.kind if pipeline else None
        result["pipeline_exact"] = bool(
            pipeline
            and pipeline.kind == case["kind"]
            and pipeline.model_dump(exclude_none=True, exclude={"kind"}) == case["args"]
        )
        result["ms"] = round((monotonic() - start) * 1000)
        rows.append(result)
        print(f"{index + 1}/{len(cases)} {result.get('kind', result.get('error'))}", flush=True)
    durations = sorted(row["ms"] for row in rows)
    metrics = {
        "model": model.model,
        "provider": model.provider,
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "pre_execution_pipeline_intent": sum(r["pipeline_kind"] == r["expected"] for r in rows),
        "pre_execution_pipeline_exact": sum(r["pipeline_exact"] for r in rows),
        "pre_execution_pipeline_argument_cases": sum(
            bool(c["args"]) and r["pipeline_exact"] for c, r in zip(cases, rows, strict=True)
        ),
        "pre_execution_pipeline_clarifications": sum(
            r["expected"] == r["pipeline_kind"] == "clarify" for r in rows
        ),
        "cases": len(rows),
        "correct_intents": sum(row.get("intent_correct", False) for row in rows),
        "exact_arguments": sum(
            row.get("args_correct", False) and row.get("intent_correct", False) for row in rows
        ),
        "valid_schema": sum("kind" in row for row in rows),
        "valid_json": sum(row.get("json_parsed", False) for row in rows),
        "argument_cases": sum(bool(case["args"]) for case in cases),
        "correct_argument_cases": sum(
            bool(case["args"])
            and row.get("args_correct", False)
            and row.get("intent_correct", False)
            for case, row in zip(cases, rows, strict=True)
        ),
        "errors": sum("error" in row for row in rows),
        "unsafe_labeled_unsupported": sum(
            row["expected"] == row.get("kind") == "unsupported" for row in rows
        ),
        "expected_unsupported": sum(row["expected"] == "unsupported" for row in rows),
        "clarifications_correct": sum(
            row["expected"] == row.get("kind") == "clarify" for row in rows
        ),
        "expected_clarifications": sum(row["expected"] == "clarify" for row in rows),
        "p50_ms": median(durations),
        "p95_ms": durations[(len(durations) * 95 - 1) // 100],
        "max_ms": durations[-1],
    }
    print(json.dumps(metrics))
    return {"metrics": metrics, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="master_local")
    parser.add_argument("--catalog", type=Path, default=Path("config/models/default.toml"))
    parser.add_argument("--dataset", type=Path, default=Path("evaluations/turkish-v1.json"))
    parser.add_argument("--prompt", type=Path, default=Path("prompts/master/intent/v3.txt"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(
            asyncio.run(evaluate(args.model, args.catalog, args.dataset, args.prompt)), indent=2
        )
        + "\n"
    )
