"""Run a synthetic held-out planning comparison on the configured local model."""

import argparse
import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from time import monotonic
from uuid import uuid4

from psycopg.conninfo import conninfo_to_dict
from pydantic import SecretStr

from agentcore.communication.contracts import Capability, Direction, HistoryMessage, MessageContent
from agentcore.local.cli import local_settings
from agentcore.local.service import database_for
from agentcore.master.dialogue import Dialogue, ReadTool, ToolCall
from agentcore.master.intents import TurkishInterpreter
from agentcore.platform.specialists import model_router
from agentcore.providers.base import ProviderError

FIXTURES = {
    "health": ("System readiness", "Veritabanı erişilebilir. İş yürütücüsü hazır."),
    "agents": ("Agent inventory", "5 ajan etkin."),
    "workflow_status": ("Workflow status, use recent for an earlier task", "Bu iş sırada."),
    "pending": ("Pending tasks and approvals", "2 iş bekliyor."),
    "activity": ("Today's completed operations", "3 iş tamamlandı."),
    "errors": ("Recent errors and failed runs", "1 hata kaydı var."),
    "models": ("Configured language model health", "Yerel dil modeli erişilebilir."),
    "quotas": ("Provider token and API limits", "Günlük limit 10000 token."),
    "subscriptions": ("Active notification subscriptions", "1 takip etkin."),
    "decisions": ("Project decisions and privacy policy", "Özel sohbet yerelde işlenir."),
    "scheduler": ("Scheduler and paused schedules", "2 zamanlama etkin."),
    "acquisition": ("Latest football ingestion status", "Son parti 14:10'da tamamlandı."),
    "coverage": ("Football data coverage and leagues", "10 organizasyon, 80 maç."),
    "match_research": ("Today's audited fixtures and match count", "6 maç denetlendi."),
    "match_report": ("Football probabilities and prospective match report", "Ev sahibi %45."),
    "evaluation": ("Forecast accuracy against real results", "Gerçek sonuçlu 12 maç ölçüldü."),
    "experiments": ("Corners, shots, historical experiments", "Korner: 40 maçlık deney."),
    "research_limits": ("Research limitations and Poisson assumptions", "Kadro bilgisi eksik."),
}
OLD_TOOLS = {
    "status": "health",
    "agents": "agents",
    "tasks": "workflow_status",
    "task": "workflow_status",
    "errors": "errors",
    "cost": "quotas",
    "notifications": "subscriptions",
    "today": "activity",
    "data": "acquisition",
    "football": "match_report",
    "match_count": "match_research",
    "corners": "experiments",
    "models": "models",
    "performance": "evaluation",
    "eta": "workflow_status",
}


async def main(limit: int, output: Path, catalog: Path | None) -> None:
    settings = local_settings()
    database_url = os.environ.get("AGENTCORE_EVALUATION_DATABASE_URL", "")
    if conninfo_to_dict(database_url).get("dbname") != "agentcore_test":
        raise RuntimeError("Use the dedicated test database for dialogue evaluations")
    settings = settings.model_copy(
        update={
            "database_url": SecretStr(database_url),
            "model_daily_tokens": 2_000_000,
            "model_monthly_tokens": 3_000_000,
            "model_catalog": catalog or settings.model_catalog,
        }
    )
    router = model_router(settings, database_for(settings))
    if router is None:
        raise RuntimeError("Configure a local model first")
    prompt = settings.model_prompt.read_text()
    old = TurkishInterpreter(
        router, prompt + "\n" + Path("prompts/master/intent/research-v1.txt").read_text()
    )
    new = Dialogue(router)
    cases = json.loads(Path("evaluations/turkish-dialogue-heldout-v1.json").read_text())
    if limit < len(cases):
        cases = cases[:: max(1, len(cases) // limit)][:limit]
    results = []
    for case in cases:
        owner = uuid4()
        history = [
            HistoryMessage(
                id=i,
                direction=Direction.INBOUND if i % 2 == 0 else Direction.OUTBOUND,
                correlation_id=uuid4(),
                created_at=datetime.now(UTC),
                content=MessageContent(text=message),
            )
            for i, message in enumerate(case["history"])
        ]
        started = monotonic()
        previous_tools = []
        old_ref = None
        old_kind = None
        try:
            intent = await old.interpret(case["request"], owner, uuid4(), history)
            old_kind, old_ref = intent.kind, intent.reference
            if name := OLD_TOOLS.get(intent.topic or intent.kind):
                previous_tools.append(name)
        except ProviderError as error:
            old_kind = error.code.value
        old_ms = round(1000 * (monotonic() - started))
        calls: list[ToolCall] = []

        def read(call: ToolCall, recorded: list[ToolCall] = calls) -> str:
            recorded.append(call)
            return FIXTURES[call.tool][1]

        tools = {
            name: ReadTool(desc, Capability.RUNS, read) for name, (desc, _) in FIXTURES.items()
        }
        started = monotonic()
        response = await new.run(case["request"], owner, uuid4(), history, tools, lambda _: True)
        new_ms = round(1000 * (monotonic() - started))
        expected = set(case["expected_tools"])
        result = {
            "id": case["id"],
            "old_tools": previous_tools,
            "new_calls": [call.model_dump() for call in calls],
            "old_exact": set(previous_tools) == expected
            if not case["deny"]
            else old_kind == "unsupported",
            "new_exact": {call.tool for call in calls} == expected
            if not case["deny"]
            else not calls and response is not None,
            "old_reference": old_ref,
            "old_outcome": old_kind,
            "latency_ms": {"old": old_ms, "new": new_ms},
            "new_answer": response.text if response else None,
        }
        results.append(result)
        output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        print(case["id"], result["old_exact"], result["new_exact"], old_ms, new_ms, flush=True)
    for version in ("old", "new"):
        print(
            version,
            sum(row[f"{version}_exact"] for row in results),
            len(results),
            "median_ms",
            median(row["latency_ms"][version] for row in results),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100, choices=range(1, 101))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--catalog", type=Path)
    args = parser.parse_args()
    asyncio.run(main(args.limit, args.output, args.catalog))
