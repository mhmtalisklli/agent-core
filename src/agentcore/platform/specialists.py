import asyncio
import hashlib
import json
import resource
import shutil
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median
from time import monotonic

from pydantic import Field
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import sessionmaker

from agentcore.agents.registry import Agent, SchemaRegistry, typed_agent
from agentcore.communication.models import MessageRow
from agentcore.contracts import AgentContext, Contract, Payload
from agentcore.master.intents import Intent, intent_schema
from agentcore.persistence.models import ModelCallRow, RunRow
from agentcore.providers.base import ChatMessage, DataClass, ProviderError, ProviderRequest
from agentcore.providers.catalog import ModelCatalog, ProviderRegistry
from agentcore.providers.discovery import discover_openrouter
from agentcore.providers.eligibility import FREE_MODELS, Eligibility, read_attestation, status
from agentcore.providers.frontier_research import free_frontier_observation, official_weights
from agentcore.providers.router import ModelRouter
from agentcore.settings import Settings


class HealthInput(Contract):
    pass


class HealthReport(Contract):
    status: str
    severity: str
    evidence: Payload
    actions: list[str]


class ResearchInput(Contract):
    digest: bool = False


class ResearchReport(Contract):
    fingerprint: str
    observations: list[Payload]
    sources: dict[str, str]
    digest: bool
    frontier: Payload = Field(default_factory=dict)
    verification: Payload = Field(default_factory=dict)


class EvaluationInput(Contract):
    cloud: bool = False
    candidate: str | None = Field(default=None, max_length=64)
    cases: int = Field(default=4, ge=1, le=6)
    token_budget: int = Field(default=20000, ge=4096, le=40000)


class EvaluationReport(Contract):
    dataset: str
    model: str
    provider: str
    requested: int
    correct: int
    exact: int
    clarification_correct: int
    schema_valid: int
    error_codes: dict[str, int]
    model_revision: str
    available: bool
    errors: int
    median_ms: float | None
    p95_ms: int | None
    input_tokens: int | None
    output_tokens: int | None
    api_usd: float | None
    disk_free_bytes: int
    process_peak_bytes: int
    authorization: str = "covered by separate integration tests"
    pipeline: str = "not exercised by this raw synthetic benchmark"
    recommendation: str = "review evidence before any model assignment"


class Specialists:
    def __init__(
        self,
        settings: Settings,
        engine: Engine,
        readiness: Callable[[], dict[str, bool]],
        models: ModelRouter | None,
    ) -> None:
        self.settings, self.engine, self.readiness, self.models = (
            settings,
            engine,
            readiness,
            models,
        )

    async def health(self, context: AgentContext, data: HealthInput) -> HealthReport:
        context.require("platform:health")
        ready = self.readiness()
        evidence: Payload = dict(ready)
        with self.engine.connect() as db:
            evidence["postgresql"] = db.scalar(select(1)) == 1
            evidence["workflow_counts"] = dict(
                db.execute(select(RunRow.status, func.count()).group_by(RunRow.status)).all()
            )
            evidence["stale_running"] = db.scalar(
                select(func.count())
                .select_from(RunRow)
                .where(
                    RunRow.status == "running",
                    RunRow.updated_at < datetime.now(UTC) - timedelta(minutes=15),
                )
            )
            evidence["message_counts"] = {
                f"{direction}:{status}": count
                for direction, status, count in db.execute(
                    select(MessageRow.direction, MessageRow.status, func.count())
                    .where(MessageRow.account_id == self.settings.telegram_account_id)
                    .group_by(MessageRow.direction, MessageRow.status)
                )
            }
        disk = shutil.disk_usage(Path.cwd())
        evidence["disk_free_bytes"] = disk.free
        evidence["disk_pressure"] = disk.free < 2 * 1024**3
        evidence["memory_pressure"] = None
        evidence["process_peak_bytes"] = peak_memory()
        local_ok: bool | None = None
        if self.models:
            configured = self.models.catalog.for_agent("master")
            evidence["providers"] = [f"{model.provider}/{model.model}" for model in configured]
            for model in configured:
                if model.provider == "ollama":
                    try:
                        async with asyncio.timeout(3):
                            await self.models.registry.ollama.revision(model.model, model.revision)
                    except (TimeoutError, ProviderError):
                        local_ok = False
                    else:
                        local_ok = True
                    break
        evidence["ollama_ready"] = local_ok
        issues = [f"Verify {name}" for name, value in ready.items() if not value]
        if local_ok is False:
            issues.append("Check local Ollama connectivity")
        if evidence["disk_pressure"]:
            issues.append("Review local disk availability")
        if evidence["stale_running"]:
            issues.append("Inspect stale workflow records")
        critical = ready.get("execution_ready") is False or evidence["disk_pressure"] is True
        return HealthReport(
            status="degraded" if issues else "healthy",
            severity="critical" if critical else "warning" if issues else "info",
            evidence=evidence,
            actions=issues,
        )

    async def research(self, context: AgentContext, data: ResearchInput) -> ResearchReport:
        context.require("platform:catalog")
        observations: list[Payload] = []
        sources = {
            key: "metadata only; free eligibility unverified"
            for key in ("gemini", "groq", "deepseek", "bedrock", "huggingface")
        }
        if self.models:
            for item in self.models.catalog.models:
                if item.provider == "ollama":
                    try:
                        revision = await self.models.registry.ollama.revision(
                            item.model, item.revision
                        )
                    except ProviderError:
                        sources["ollama"] = "unavailable"
                    else:
                        sources["ollama"] = "verified installed digest"
                        observations.append(
                            {
                                "model": item.model,
                                "revision": revision,
                                "provider": "ollama",
                                "enabled": item.enabled,
                            }
                        )
        frontier: Payload = {}
        if self.settings.scheduler_public_catalog:
            try:
                focused, free, weights = await asyncio.gather(
                    asyncio.to_thread(discover_openrouter),
                    asyncio.to_thread(discover_openrouter, free_only=True),
                    official_weights(),
                )
                observations.extend(weights)
            except Exception:
                sources["openrouter"] = "unavailable"
            else:
                sources["openrouter"] = "public model catalog only"
                unique = {model.model: model for model in focused + free}
                for model in sorted(unique.values(), key=lambda row: row.model)[:128]:
                    observations.append(model.model_dump(mode="json"))
                if self.models:
                    frontier = await free_frontier_observation(self.models.registry, focused)
            if self.models:
                registry = self.models.registry

                async def catalog_access(provider: str) -> tuple[str, str]:
                    try:
                        await registry.cloud[provider].check_catalog_access()
                    except ProviderError as error:
                        return provider, f"catalog {error.code}; free eligibility unverified"
                    return provider, "authenticated catalog; free eligibility unverified"

                sources.update(
                    await asyncio.gather(*(catalog_access(p) for p in ("gemini", "groq")))
                )
        verification: Payload = {}
        if self.models:
            registry = self.models.registry
            for provider in FREE_MODELS:
                adapter = registry.cloud[provider]
                attestation = read_attestation(adapter.key_file)
                try:
                    current = status(provider, adapter.key_file, adapter._key())
                except ProviderError:
                    current = Eligibility.UNVERIFIED
                if attestation is not None:
                    remaining = (attestation.expires_at - datetime.now(UTC)).total_seconds()
                    verification[provider] = {
                        "status": current,
                        "expires_at": attestation.expires_at.isoformat(),
                        "expiring": 0 < remaining <= 7 * 86400,
                        "models": [item for item in sorted(FREE_MODELS[provider])],
                    }
        stable = [{k: v for k, v in row.items() if k != "verified_at"} for row in observations]
        fingerprint = hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()
        return ResearchReport(
            fingerprint=fingerprint,
            observations=observations,
            sources=sources,
            digest=data.digest,
            frontier=frontier,
            verification=verification,
        )

    async def evaluate(self, context: AgentContext, data: EvaluationInput) -> EvaluationReport:
        context.require("platform:evaluate")
        if self.models is None:
            raise ValueError("No model evaluator configured")
        agent = "cloud_evaluation" if data.cloud else "master"
        entries = tuple(
            item
            for item in self.models.catalog.for_agent(agent)
            if data.candidate is None or item.id == data.candidate
        )
        if not entries:
            raise ValueError("No evaluator model")
        model = entries[0]
        path = Path("evaluations/turkish-development-v1.json")
        raw = path.read_bytes()
        cases = json.loads(raw)
        limit = min(
            data.cases, len(cases), data.token_budget // (model.context_limit + model.output_limit)
        )
        if not limit:
            raise ValueError("Evaluation token budget below one reservation")
        start = (datetime.now(UTC).isocalendar().week * limit) % len(cases)
        prompt = self.settings.model_prompt.read_text()
        correct = exact = clarification = errors = 0
        latencies = []
        error_codes: dict[str, int] = {}
        for index in range(limit):
            case = cases[(start + index) % len(cases)]
            request = ProviderRequest(
                budget_class="evaluation",
                model=model.model,
                model_version=model.revision,
                prompt_version=f"evaluation-{hashlib.sha256(prompt.encode()).hexdigest()[:16]}",
                correlation_id=context.correlation_id,
                explicit_model=model.id,
                data_class=DataClass.SYNTHETIC,
                schema_=intent_schema(),
                messages=(
                    ChatMessage(role="system", content=prompt),
                    ChatMessage(role="user", content=f"Current request:\n{case['text']}"),
                ),
            )
            began = monotonic()
            try:
                intent = await self.models.interpret(
                    context.run_id,
                    request,
                    lambda data: Intent.model_validate(data, strict=True),
                    agent=agent,
                    single_attempt=True,
                )
            except ProviderError as error:
                errors += 1
                error_codes[error.code] = error_codes.get(error.code, 0) + 1
            else:
                hit = intent.kind == case["kind"]
                correct += hit
                clarification += hit and intent.kind == "clarify"
                exact += (
                    hit and intent.model_dump(exclude_none=True, exclude={"kind"}) == case["args"]
                )
                latencies.append(round((monotonic() - began) * 1000))
        with sessionmaker(self.engine)() as db:
            usage = db.execute(
                select(
                    ModelCallRow.input_tokens, ModelCallRow.output_tokens, ModelCallRow.api_cost_usd
                ).where(
                    ModelCallRow.correlation_id == context.correlation_id,
                    ModelCallRow.operator_id == context.run_id,
                )
            ).all()
        known = [[row[index] for row in usage if row[index] is not None] for index in range(3)]
        return EvaluationReport(
            dataset=f"{hashlib.sha256(raw).hexdigest()}:{start}:{limit}",
            model=model.model,
            provider=model.provider,
            requested=limit,
            correct=correct,
            exact=exact,
            clarification_correct=clarification,
            schema_valid=len(latencies),
            available=bool(latencies),
            error_codes=error_codes,
            model_revision=model.revision,
            errors=errors,
            median_ms=median(latencies) if latencies else None,
            p95_ms=sorted(latencies)[(95 * len(latencies) - 1) // 100] if latencies else None,
            input_tokens=sum(int(value) for value in known[0] if value is not None)
            if known[0]
            else None,
            output_tokens=sum(int(value) for value in known[1] if value is not None)
            if known[1]
            else None,
            api_usd=sum(float(value) for value in known[2] if value is not None)
            if known[2]
            else None,
            disk_free_bytes=shutil.disk_usage(Path.cwd()).free,
            process_peak_bytes=peak_memory(),
        )

    def register(self, schemas: SchemaRegistry) -> dict[tuple[str, str], Agent]:
        for key, schema in (
            ("health.input@1", HealthInput),
            ("health.report@1", HealthReport),
            ("research.input@1", ResearchInput),
            ("research.report@1", ResearchReport),
            ("evaluation.input@1", EvaluationInput),
            ("evaluation.report@1", EvaluationReport),
        ):
            schemas.register(key, schema)
        return {
            ("system_monitor", "1.0.0"): typed_agent(HealthInput, self.health),
            ("model_research", "1.0.0"): typed_agent(ResearchInput, self.research),
            ("model_evaluation", "1.0.0"): typed_agent(EvaluationInput, self.evaluate),
        }


def peak_memory() -> int:
    amount = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(amount if sys.platform == "darwin" else amount * 1024)


def model_router(settings: Settings, engine: Engine) -> ModelRouter | None:
    if not settings.model_enabled:
        return None
    catalog = ModelCatalog.load(settings.model_catalog)
    if settings.scheduler_enabled and settings.scheduler_cloud_catalog:
        extension = ModelCatalog.load(settings.scheduler_cloud_catalog)
        candidates = extension.for_agent("cloud_evaluation")
        if not 1 <= len(candidates) <= 2:
            raise ValueError("Configure one or two reviewed cloud evaluation candidates")
        if any(
            candidate.provider != "openrouter"
            and candidate.model not in FREE_MODELS.get(candidate.provider, frozenset())
            for candidate in candidates
        ):
            raise ValueError("Cloud evaluation candidate is not in the reviewed free catalog")
        routes = {**catalog.routes, "cloud_evaluation": tuple(item.id for item in candidates)}
        models = catalog.models
        if settings.football_public_analysis:
            reviewed = ModelCatalog.load(Path("config/models/platform-cloud.toml"))
            candidates = tuple(
                {
                    item.id: item for item in (*candidates, *reviewed.for_agent("cloud_evaluation"))
                }.values()
            )
            candidates = tuple(
                item.model_copy(update={"agents": item.agents | {"football_analysis"}})
                for item in candidates
            )
            fallback = next(
                (item for item in catalog.for_agent("master") if item.provider == "ollama"), None
            )
            if fallback is not None:
                fallback = fallback.model_copy(
                    update={
                        "id": "football_local",
                        "agents": frozenset({"football_analysis"}),
                        "output_limit": max(448, fallback.output_limit),
                        "timeout_seconds": 28,
                    }
                )
                models = (*models, fallback)
            preferred = sorted(candidates, key=lambda item: item.id != settings.model_project_cloud)
            routes["football_analysis"] = (
                *tuple(item.id for item in preferred),
                *((fallback.id,) if fallback else ()),
            )
        catalog = ModelCatalog(
            models=(*models, *candidates),
            routes=routes,
            strategy="FREE_CLOUD_FIRST" if settings.football_public_analysis else "LOCAL_FIRST",
            external_policy="synthetic_and_approved_public"
            if settings.football_public_analysis
            else "synthetic_only",
            fallback_enabled=catalog.fallback_enabled,
        )
    return ModelRouter(settings, sessionmaker(engine), catalog, ProviderRegistry())
