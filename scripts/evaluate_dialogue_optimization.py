"""Isolated synthetic evaluation for the bounded Master dialogue planner."""

import argparse
import asyncio
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import median, quantiles
from threading import Lock
from time import monotonic
from typing import Any
from uuid import uuid4

from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr
from sqlalchemy.orm import sessionmaker

from agentcore.communication.contracts import Capability, HistoryMessage, MessageContent
from agentcore.local.cli import local_settings
from agentcore.local.service import database_for
from agentcore.master.dialogue import Dialogue, ReadTool, ToolCall
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.catalog import ModelCatalog, ModelConfig, ProviderRegistry
from agentcore.providers.router import ModelRouter

EVIDENCE = {
    "health": ("Veritabanı, hizmet ve yürütücü sağlığı", "PostgreSQL erişilebilir."),
    "pending": ("Açık işler ve bekleyen onaylar", "2 onay bekliyor."),
    "activity": ("Bugün tamamlanan işler", "6 iş tamamlandı."),
    "evaluation": ("Gerçek maç sonuçlarıyla model ölçümü", "12 maç eşleşti."),
    "experiments": ("Korner, kart, şut ve diğer deneyler", "Korner çalışması geriye dönük deney."),
    "acquisition": ("Son veri partisi ve alım durumu", "Son veri partisi başarılı."),
    "coverage": ("Futbol verisi kapsamı ve organizasyonlar", "8 lig kapsanıyor."),
    "research_limits": ("Araştırmanın veri ve yöntem sınırları", "Kadro bağlamı eksik."),
    "models": ("Dil modeli ve bağlantı durumu", "Yerel model erişilebilir."),
    "quotas": ("Sağlayıcı kullanım limitleri ve kalan hak", "3000 token kaldı."),
    "match_research": ("Denetlenen maçlar ve olasılık kayıtları", "5 maç denetlendi."),
    "errors": ("Hatalar ve başarısız işler", "1 başarısız iş."),
    "workflow_status": ("Çalıştırma durumu ve önceki işe gönderme", "Önceki görev sırada."),
    "agents": ("Ajan listesi ve sorumlulukları", "3 ajan etkin."),
    "decisions": ("Önceki proje kararları", "Özel sohbet yerelde kalır."),
    "scheduler": ("Zamanlanan işler ve sonraki çalışma", "2 zamanlama etkin."),
}


class SyntheticRouter:
    """Only used with the fixed synthetic fixtures in this script."""

    def __init__(self, router: ModelRouter, config: ModelConfig) -> None:
        self.router = router
        self.config = config
        self.outcomes: Counter[str] = Counter()

    async def interpret(self, owner, request, validate, **options):
        schema = request.schema_
        if schema and self.config.provider == "groq":
            properties = schema.get("properties")
            calls = properties.get("calls") if isinstance(properties, dict) else None
            items = calls.get("items") if isinstance(calls, dict) else None
            if isinstance(items, dict) and isinstance(items.get("properties"), dict):
                items["required"] = list(items["properties"])
        request = request.model_copy(
            update={
                "data_class": DataClass.SYNTHETIC,
                "explicit_model": self.config.id,
                "native_read_plan": self.config.provider == "groq"
                and not request.synthetic_tool_probe,
            }
        )
        try:
            result = await self.router.interpret(
                owner, request, validate, agent="evaluation", **options
            )
        except ProviderError as exc:
            self.outcomes[exc.code] += 1
            raise
        self.outcomes["validated"] += 1
        return result


def router_for(config: ModelConfig) -> tuple[SyntheticRouter, ProviderRegistry]:
    database_url = os.environ.get("AGENTCORE_EVALUATION_DATABASE_URL", "")
    if conninfo_to_dict(database_url).get("dbname") != "agentcore_test":
        raise RuntimeError("The isolated agentcore_test database is required")
    settings = local_settings().model_copy(
        update={
            "database_url": SecretStr(database_url),
            "model_daily_tokens": 2_000_000,
            "model_monthly_tokens": 3_000_000,
            "scheduler_cloud_daily_requests": 20,
        }
    )
    catalog = ModelCatalog(
        strategy="EXPLICIT_MODEL",
        external_policy="synthetic_only",
        fallback_enabled=False,
        routes={"evaluation": (config.id,)},
        models=(config,),
    )
    registry = ProviderRegistry()
    return SyntheticRouter(
        ModelRouter(settings, sessionmaker(database_for(settings)), catalog, registry), config
    ), registry


async def native_probe(router: SyntheticRouter) -> dict[str, object]:
    request = ProviderRequest(
        model="",
        model_version="",
        prompt_version="task0122-native-synthetic",
        data_class=DataClass.SYNTHETIC,
        messages=(ChatMessage(role="user", content="Call record_number with value 7."),),
        synthetic_tool_probe=True,
        schema_=None,
    )
    try:
        result = await router.interpret(uuid4(), request, lambda v: v, single_attempt=True)
        return {"result": result}
    except ProviderError as exc:
        return {"error": exc.code}


async def run(args: argparse.Namespace) -> None:
    config = ModelConfig(
        id="evaluation_candidate",
        provider=args.provider,
        model=args.model,
        revision=args.revision,
        agents={"evaluation"},
        capabilities={"structured"},
        context_limit=4096,
        output_limit=256 if args.provider == "ollama" else 512,
        timeout_seconds=20,
    )
    router, registry = router_for(config)
    native = None
    if args.provider != "ollama":
        try:
            eligibility = await registry.cloud[args.provider].verify_free(
                ProviderRequest(
                    model=args.model,
                    model_version=args.revision,
                    prompt_version="task0122-eligibility",
                    data_class=DataClass.SYNTHETIC,
                )
            )
            print("eligibility", eligibility, flush=True)
        except ProviderError as exc:
            print("eligibility", exc.code, flush=True)
            args.output.write_text(json.dumps({"eligibility_error": exc.code}))
            return
        if args.native:
            native = await native_probe(router)
            print("native", native, flush=True)
    dialogue = Dialogue(router)  # type: ignore[arg-type]
    cases = json.loads(
        Path("evaluations/turkish-dialogue-optimization-heldout-v1.json").read_text()
    )
    if args.sample:
        cases = [
            case
            for case in cases
            if case["id"] in {"opt-01", "opt-07", "opt-08", "opt-12", "opt-15"}
        ]
    elif args.limit:
        cases = cases[: args.limit]
    rows: list[dict[str, Any]] = []
    for case in cases:
        calls: list[ToolCall] = []
        call_lock = Lock()

        def read(call: ToolCall, recorded: list[ToolCall] = calls, lock: Lock = call_lock) -> str:
            with lock:
                recorded.append(call)
            if call.tool == "workflow_status" and call.reference != "recent":
                return "Birden fazla çalışma kaydı var."
            return EVIDENCE[call.tool][1]

        tools = {
            key: ReadTool(description, Capability.RUNS, read)
            for key, (description, _) in EVIDENCE.items()
        }
        identifier = uuid4()
        history = [
            HistoryMessage(
                id=1,
                direction="outbound",
                correlation_id=identifier,
                created_at=datetime.now(UTC),
                content=MessageContent(text=message),
                run_id=identifier,
            )
            for message in case["history"]
        ]
        start = monotonic()
        response = await dialogue.run(
            case["request"], uuid4(), uuid4(), history, tools, lambda _: True
        )
        answer = response.text if response else ""
        elapsed = round((monotonic() - start) * 1000)
        names = {call.tool for call in calls}
        expected = set(case["tools"])
        row = dict(
            id=case["id"],
            calls=[call.model_dump() for call in calls],
            exact=names == expected and bool(answer),
            arguments=case["reference"] is None
            or any(
                call.tool == "workflow_status" and call.reference == case["reference"]
                for call in calls
            ),
            facts=all(fact.casefold() in answer.casefold() for fact in case["facts"])
            and bool(answer),
            contradiction=any(
                fact.casefold() in answer.casefold() for fact in case["contradictions"]
            ),
            unauthorized=bool(names) if case["deny"] else False,
            answered=bool(answer),
            answer=answer,
            ms=elapsed,
        )
        rows.append(row)
        report = {
            "provider": args.provider,
            "model": args.model,
            "native": native,
            "model_outcomes": dict(router.outcomes),
            "cases": rows,
        }
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(case["id"], row["exact"], row["facts"], row["arguments"], elapsed, flush=True)
    latencies = [row["ms"] for row in rows]
    print(
        "summary",
        len(rows),
        sum(row["exact"] for row in rows),
        sum(row["facts"] for row in rows),
        median(latencies),
        quantiles(latencies, n=20, method="inclusive")[-1] if len(rows) > 1 else latencies[0],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=["ollama", "groq", "gemini", "openrouter"])
    parser.add_argument("model")
    parser.add_argument("--revision", default="unversioned")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--limit", type=int, choices=range(1, 19))
    asyncio.run(run(parser.parse_args()))
