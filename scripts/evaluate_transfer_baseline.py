"""Measure Master and football review behavior on the locked synthetic set."""

import argparse
import asyncio
import json
import os
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from os import environ
from pathlib import Path
from statistics import median
from time import monotonic
from typing import Literal
from uuid import uuid4

from psycopg.conninfo import conninfo_to_dict
from pydantic import Field, JsonValue, SecretStr, TypeAdapter
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from agentcore.communication.contracts import Capability
from agentcore.contracts import Contract, Payload
from agentcore.domains.football.daily.reasoning import (
    ERROR_METHODS,
    TOPICS,
    Case,
    Fact,
    study_batch,
)
from agentcore.local.cli import local_settings
from agentcore.local.control import private_open, replace_private
from agentcore.local.service import database_for, football_for
from agentcore.master.dialogue import Dialogue, ReadTool
from agentcore.persistence.models import ModelCallRow
from agentcore.platform.events import EventKind, record
from agentcore.platform.specialists import model_router
from agentcore.providers.premium_budget import TRANSFER_EXPERIMENT


class Example(Contract):
    id: str
    dimension: str
    kind: Literal["research", "tool"]
    target: str | None = None
    text: str
    candidates: list[str] = Field(min_length=2)
    expected: list[str] = Field(min_length=1)


class Outcome(Contract):
    id: str
    dimension: str
    valid: bool
    outcome: str
    matched_reference: bool
    selected: list[str]
    latency_ms: int
    provider_calls: int
    input_tokens: int
    output_tokens: int
    observed_failures: list[str]


class Measurement(Contract):
    summary: Payload
    outcomes: list[Outcome]


BASELINE = Path(".agentcore/task019/transfer-baseline-v1.json")
TOOLS = {
    "acquisition": "Veri sağlayıcılarından futbol verisi edinimi ve son güncelleme",
    "activity": "Bugün ya da seçilen dönemde yapılan işlerin ve olayların özeti",
    "agents": "Çalışan ajanlar ve durumları",
    "coverage": "Futbol verisinin sezon, organizasyon ve kategori kapsamı",
    "errors": "Son doğrulanmış hata kayıtları",
    "evaluation": "Orijinal tahminlerin bağımsız geriye dönük veya ileriye dönük performansı",
    "experiments": "Tarihsel deneyler ve araştırma aşamaları",
    "health": "Yerel servislerin ve işleyişin sağlığı",
    "models": "Çalışan yapay zekâ modelleri ve sürümleri",
    "quotas": "Sağlayıcıların kota ve token kapasitesi",
    "scheduler": "Zamanlayıcı planları ve son zamanlanmış çalışma",
    "workflow_status": "Son iş akışı yürütmesinin durumu",
}


def baseline_for(corpus: str, samples: list[Example], compare: bool) -> Measurement | None:
    if not compare:
        if BASELINE.exists():
            raise RuntimeError("A baseline is already frozen. Use --compare after the change.")
        return None
    with private_open(BASELINE, os.O_RDONLY, "rb") as stream:
        baseline = Measurement.model_validate_json(stream.read(120_000))
    if baseline.summary.get("corpus_sha256") != corpus or [
        (row.id, row.dimension) for row in baseline.outcomes
    ] != [(row.id, row.dimension) for row in samples]:
        raise RuntimeError("The saved baseline does not match the frozen case set")
    return baseline


async def main(compare: bool) -> None:
    source = Path("evaluations/task019-transfer-heldout-v1.json").read_bytes()
    frozen = sha256(source).hexdigest()
    samples = TypeAdapter(list[Example]).validate_json(source)
    baseline = baseline_for(frozen, samples, compare)
    phase = "comparison" if baseline else "baseline"
    production = local_settings()
    url = environ.get("AGENTCORE_TEST_DATABASE_URL")
    if not url:
        raise RuntimeError("Use a dedicated PostgreSQL evaluation database")
    target = conninfo_to_dict(url)
    if (target.get("dbname"), target.get("user")) != ("agentcore_test", "agentcore_test"):
        raise RuntimeError("The evaluation requires the dedicated test database and role")
    settings = production.model_copy(
        update={
            "database_url": SecretStr(url),
            "model_daily_tokens": 40_000,
            "model_monthly_tokens": 40_000,
        }
    )
    engine = database_for(settings)
    football = football_for(settings, engine)
    router = model_router(settings, engine)
    if not football or not router:
        raise RuntimeError("A locally configured model is required")
    router.catalog = router.catalog.model_copy(
        update={
            "strategy": "LOCAL_ONLY",
            "external_policy": "deny",
            "fallback_enabled": False,
        }
    )
    football.research.router = router
    owner = uuid4()
    outcomes: list[Outcome] = []
    models: set[tuple[str, str, str]] = set()
    for item in samples:
        correlation = uuid4()
        start = monotonic()
        selected: list[str] = []
        valid = False
        status = "no_verified_response"
        if item.kind == "tool":
            tools = {
                name: ReadTool(
                    TOOLS[name], Capability.STATUS, lambda call: f"Sentetik kayıt {call.tool}"
                )
                for name in item.candidates
            }
            turn = await Dialogue(router).run(
                item.text, owner, correlation, [], tools, lambda _: True
            )
            if turn:
                selected, valid = list(turn.calls), True
                status = "validated"
        else:
            hypotheses = TOPICS | ERROR_METHODS
            evidence: Payload = {
                "categories": [item.target],
                "question": item.text,
                "tests": {
                    name: {"relationship": hypotheses[name], "measured": True}
                    for name in item.candidates
                },
            }
            cutoff = datetime.now(UTC)
            receipt = await study_batch(
                football.research,
                owner,
                correlation,
                f"task019-{phase}:{item.id}:{correlation.hex}:0",
                cutoff,
                [Case(1, item.id, (Fact(evidence),))],
                "validation",
                public=True,
                background=True,
            )
            status = str(receipt.get("status", "no_verified_response"))
            if isinstance(analysis := receipt.get("analysis"), dict):
                findings = analysis.get("findings")
                if isinstance(findings, list) and findings and isinstance(findings[0], dict):
                    selected, valid = [str(findings[0]["test"])], True
        elapsed = round((monotonic() - start) * 1000)
        with router.sessions() as db:
            usage = list(
                db.scalars(select(ModelCallRow).where(ModelCallRow.correlation_id == correlation))
            )
        models.update((row.provider, row.model, row.revision) for row in usage)
        outcome = Outcome(
            id=item.id,
            dimension=item.dimension,
            valid=valid,
            outcome=status,
            matched_reference=valid and set(selected) == set(item.expected),
            selected=selected,
            latency_ms=elapsed,
            provider_calls=len(usage),
            input_tokens=sum(row.input_tokens or 0 for row in usage),
            output_tokens=sum(row.output_tokens or 0 for row in usage),
            observed_failures=[row.outcome for row in usage if row.outcome != "validated"],
        )
        outcomes.append(outcome)
        print(item.id, valid, outcome.matched_reference, elapsed, flush=True)

    dimensions = Counter(item.dimension for item in outcomes)
    correctness = Counter(item.dimension for item in outcomes if item.matched_reference)
    metered = [item for item in outcomes if item.provider_calls]
    summary: Payload = {
        "corpus_sha256": frozen,
        "run_at": datetime.now(UTC).isoformat(),
        "provider": "local Ollama",
        "model_revisions": [list[JsonValue](item) for item in sorted(models)],
        "production_budget_unchanged": True,
        "isolated_local_budget_tokens": 40_000,
        "cases": len(outcomes),
        "valid": sum(item.valid for item in outcomes),
        "grounded_selection": sum(item.matched_reference for item in outcomes),
        "physical_calls": sum(item.provider_calls for item in outcomes),
        "input_tokens": sum(item.input_tokens for item in metered),
        "output_tokens": sum(item.output_tokens for item in metered),
        "median_ms": median(item.latency_ms for item in metered) if metered else None,
        "dimensions": {
            name: {"cases": n, "matches": correctness[name]} for name, n in dimensions.items()
        },
        "cost": "0 USD",
    }
    if baseline:
        pairs = list(zip(baseline.outcomes, outcomes, strict=True))
        summary["paired_selection"] = {
            "baseline_correct": sum(before.matched_reference for before, _ in pairs),
            "improved": sum(
                not before.matched_reference and after.matched_reference for before, after in pairs
            ),
            "regressed": sum(
                before.matched_reference and not after.matched_reference for before, after in pairs
            ),
        }
    data = Measurement(summary=summary, outcomes=outcomes).model_dump_json(indent=2).encode()
    if baseline:
        replace_private(BASELINE.with_name(f"transfer-comparison-{owner.hex}.json"), data)
    else:
        with private_open(BASELINE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, "wb") as stream:
            stream.write(data)
    production_db = database_for(production)
    with sessionmaker(production_db).begin() as db:
        record(
            db,
            f"premium:transfer-{phase}:{frozen[:16]}:{owner.hex}",
            EventKind.PREMIUM,
            "local-evaluation",
            datetime.now(UTC),
            {"entry": f"transfer_{phase}", "experiment": TRANSFER_EXPERIMENT, "summary": summary},
        )
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    production_db.dispose()
    engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Compare with the frozen baseline")
    asyncio.run(main(parser.parse_args().compare))
