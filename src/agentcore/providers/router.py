import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from threading import BoundedSemaphore
from time import monotonic
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import case, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Payload, ProviderUsage
from agentcore.persistence.models import ModelCallRow
from agentcore.providers.base import ChatMessage, ProviderError, ProviderErrorCode, ProviderRequest
from agentcore.providers.catalog import ModelCatalog, ModelConfig, ProviderRegistry
from agentcore.providers.ollama import InvalidModelOutput
from agentcore.settings import Settings


class ModelRouter:
    def __init__(
        self,
        settings: Settings,
        sessions: sessionmaker[Session],
        catalog: ModelCatalog,
        registry: ProviderRegistry,
    ) -> None:
        self.settings, self.sessions, self.catalog, self.registry = (
            settings,
            sessions,
            catalog,
            registry,
        )
        self._slot = BoundedSemaphore(1)
        self.last_health = "bilinmiyor"
        self.latency_ms: dict[str, int] = {}

    def _boundaries(self, now: datetime) -> tuple[datetime, datetime]:
        current = now.astimezone(ZoneInfo(self.settings.presentation_timezone))
        day = current.replace(hour=0, minute=0, second=0, microsecond=0)
        return day, day.replace(day=1)

    def _reserve(
        self,
        owner: UUID,
        request: ProviderRequest,
        model: ModelConfig,
        fallback: bool,
        *,
        research_priority: bool = False,
        evaluation: bool = False,
    ) -> UUID:
        now = datetime.now(UTC)
        day, month = self._boundaries(now)
        ceiling = request.context_limit + request.output_limit
        daily_limit = self.settings.model_daily_tokens
        if evaluation:
            daily_limit -= min(6000, daily_limit // 5)
        elif not research_priority:
            daily_limit -= min(3500, daily_limit // 10)
        identifier = uuid4()
        with self.sessions.begin() as session:
            session.execute(text("SELECT pg_advisory_xact_lock(610037601)"))
            charge = case(
                (
                    ModelCallRow.input_tokens.is_not(None)
                    & ModelCallRow.output_tokens.is_not(None),
                    ModelCallRow.input_tokens + ModelCallRow.output_tokens,
                ),
                else_=ModelCallRow.reserved_tokens,
            )
            daily, monthly = session.execute(
                select(
                    func.coalesce(func.sum(charge).filter(ModelCallRow.created_at >= day), 0),
                    func.coalesce(func.sum(charge), 0),
                ).where(ModelCallRow.created_at >= month)
            ).one()
            if daily + ceiling > daily_limit or (
                monthly + ceiling > self.settings.model_monthly_tokens
            ):
                raise ProviderError(ProviderErrorCode.BUDGET)
            if model.provider not in {"ollama", "mock"}:
                calls = session.scalar(
                    select(func.count())
                    .select_from(ModelCallRow)
                    .where(ModelCallRow.provider == model.provider, ModelCallRow.created_at >= day)
                )
                call_limit = self.settings.scheduler_cloud_daily_requests
                if not research_priority:
                    call_limit = max(1, call_limit - 1)
                if calls is not None and calls >= call_limit:
                    raise ProviderError(ProviderErrorCode.BUDGET)
            session.add(
                ModelCallRow(
                    id=identifier,
                    operator_id=owner,
                    correlation_id=request.correlation_id or uuid4(),
                    provider=model.provider,
                    model=model.model,
                    revision=model.revision,
                    prompt_version=request.prompt_version,
                    reserved_tokens=ceiling,
                    fallback=fallback,
                    outcome="reserved",
                    created_at=now,
                )
            )
        return identifier

    def _record(
        self,
        identifier: UUID,
        usage: ProviderUsage | None,
        duration: int,
        outcome: str,
    ) -> None:
        with self.sessions.begin() as session:
            row = session.get(ModelCallRow, identifier)
            assert row is not None
            row.duration_ms, row.outcome = duration, outcome
            if usage:
                row.revision = usage.model_version
                row.input_tokens, row.output_tokens = usage.input_tokens, usage.output_tokens
                row.api_cost_usd, row.local_compute_ms = usage.api_cost_usd, usage.local_compute_ms

    async def interpret[T](
        self,
        owner: UUID,
        request: ProviderRequest,
        validate: Callable[[Payload], T],
        *,
        agent: str = "master",
        single_attempt: bool = False,
    ) -> T:
        if not self._slot.acquire(blocking=False):
            raise ProviderError(ProviderErrorCode.BUSY)
        try:
            models = self.candidates(agent, request)
            priority = request.budget_class == "scheduled_research" and (
                request.externally_shareable or request.data_class == "internal"
            )
            last = ProviderErrorCode.UNAVAILABLE
            for index in range(
                min(
                    2 if self.catalog.fallback_enabled and not single_attempt else 1,
                    len(models) + 1,
                )
            ):
                if not models:
                    break
                model = models[min(index, len(models) - 1)]
                context_limit = (
                    min(model.context_limit, request.context_limit)
                    if priority
                    else model.context_limit
                )
                output_limit = (
                    min(model.output_limit, request.output_limit)
                    if priority
                    else model.output_limit
                )
                if index and last not in {
                    ProviderErrorCode.INVALID_OUTPUT,
                    ProviderErrorCode.TIMEOUT,
                    ProviderErrorCode.UNAVAILABLE,
                    ProviderErrorCode.RATE_LIMITED,
                    ProviderErrorCode.UNAUTHORIZED,
                }:
                    break
                if index and len(models) == 1 and last != ProviderErrorCode.INVALID_OUTPUT:
                    break
                if sum(len(m.content.encode()) for m in request.messages) > context_limit - 256:
                    raise ProviderError(ProviderErrorCode.INVALID_REQUEST)
                configured = request.model_copy(
                    update={
                        "model": model.model,
                        "model_version": model.revision,
                        "context_limit": context_limit,
                        "output_limit": output_limit,
                        "timeout_seconds": model.timeout_seconds,
                    }
                )
                if index and last == ProviderErrorCode.INVALID_OUTPUT:
                    instruction = ChatMessage(
                        role="system",
                        content="Emit only one JSON object matching the provided schema.",
                    )
                    configured = configured.model_copy(
                        update={
                            "messages": (instruction, *configured.messages),
                        }
                    )
                reservation = self._reserve(
                    owner,
                    configured,
                    model,
                    bool(index),
                    research_priority=priority,
                    evaluation=request.budget_class == "evaluation",
                )
                start = monotonic()
                usage = None
                try:
                    async with asyncio.timeout(model.timeout_seconds):
                        response = await self.registry.resolve(model.provider).generate(configured)
                    usage = response.usage
                    try:
                        result = validate(response.content)
                    except ValueError:
                        raise ProviderError(ProviderErrorCode.INVALID_OUTPUT) from None
                except (TimeoutError, ProviderError) as error:
                    last = (
                        error.code
                        if isinstance(error, ProviderError)
                        else ProviderErrorCode.TIMEOUT
                    )
                    if isinstance(error, InvalidModelOutput):
                        usage = error.usage
                    if last != ProviderErrorCode.INVALID_OUTPUT:
                        self.last_health = "erişilemiyor"
                    self._record(reservation, usage, int((monotonic() - start) * 1000), last)
                else:
                    self.last_health = "hazır"
                    elapsed = int((monotonic() - start) * 1000)
                    self.latency_ms[model.id] = elapsed
                    self._record(reservation, usage, elapsed, "validated")
                    return result
            raise ProviderError(last)
        finally:
            self._slot.release()

    def candidates(self, agent: str, request: ProviderRequest) -> tuple[ModelConfig, ...]:
        local = {"ollama", "mock"}
        strategy = self.catalog.strategy
        allow_external = (
            request.externally_shareable
            and (
                self.catalog.external_policy == "synthetic_and_approved_public"
                or (
                    self.catalog.external_policy == "synthetic_only"
                    and request.data_class == "synthetic"
                )
            )
            and strategy != "LOCAL_ONLY"
        )
        items = [
            model
            for model in self.catalog.for_agent(agent)
            if (model.provider in local or allow_external)
            and request.required_capabilities <= model.capabilities
            and (
                model.provider in local
                or self.registry.cloud[model.provider].blocked_until <= monotonic()
            )
        ]
        if strategy == "EXPLICIT_MODEL" or request.explicit_model is not None:
            return tuple(model for model in items if model.id == request.explicit_model)
        if strategy in {"LOCAL_FIRST", "FREE_CLOUD_FIRST"}:
            items.sort(
                key=lambda model: (model.provider in local) == (strategy == "FREE_CLOUD_FIRST")
            )
        if strategy == "PERFORMANCE_BASED":
            items.sort(
                key=lambda model: (
                    model.quality_score if model.quality_score is not None else -1,
                    -self.latency_ms.get(model.id, 60_000),
                ),
                reverse=True,
            )
        return tuple(items)

    def describe(self, command: str, owner: UUID) -> str:
        if command == "models":
            entries = [
                f"{model.id}: {model.provider}/{model.model} ({model.revision})"
                for model in (
                    *self.catalog.for_agent("master"),
                    *self.catalog.for_agent("cloud_evaluation"),
                )
            ]
            return "\n".join(entries) or "Etkin model yok."
        if command == "modelstatus":
            return f"Son inference sağlığı: {self.last_health}. Politika: FREE_ONLY."
        if command == "quota":
            quotas = [
                f"{name}: {provider.quota}"
                for name, provider in self.registry.cloud.items()
                if provider.quota
            ]
            return (
                f"Token tavanı günlük {self.settings.model_daily_tokens}, "
                f"aylık {self.settings.model_monthly_tokens}. API bütçesi günlük/aylık 0 USD. "
                + ("; ".join(quotas) if quotas else "Sağlayıcı kotası bilinmiyor.")
            )
        with self.sessions.begin() as session:
            rows = session.execute(
                select(
                    ModelCallRow.model,
                    func.count(),
                    func.avg(ModelCallRow.duration_ms),
                )
                .where(ModelCallRow.operator_id == owner, ModelCallRow.duration_ms.is_not(None))
                .group_by(ModelCallRow.model)
            ).all()
        return (
            "\n".join(
                f"{model}: {count} çağrı, ortalama {duration:.0f} ms"
                for model, count, duration in rows
            )
            or "Ölçülmüş model çağrısı yok."
        )

    def summary(self, owner: UUID, *, today: bool) -> str:
        query = select(ModelCallRow).where(ModelCallRow.operator_id == owner)
        if today:
            start, _ = self._boundaries(datetime.now(UTC))
            query = query.where(ModelCallRow.created_at >= start)
        with self.sessions.begin() as session:
            rows = session.scalars(query.order_by(ModelCallRow.created_at.desc()).limit(100)).all()
            if not rows:
                return "Model çağrı kaydı yok; token ve ücret bilinmiyor."

            def fmt(values: list[int | float | None]) -> str:
                known = [value for value in values if value is not None]
                missing = len(values) - len(known)
                if not known:
                    return "bilinmiyor"
                return f"{sum(known):g}" + (f" ({missing} bilinmiyor)" if missing else "")

            return (
                f"Model çağrısı (son {len(rows)} kayıt): "
                f"girdi {fmt([row.input_tokens for row in rows])}, "
                f"çıktı {fmt([row.output_tokens for row in rows])} token. "
                f"API USD: {fmt([row.api_cost_usd for row in rows])}; "
                f"yerel işlem: {fmt([row.local_compute_ms for row in rows])} ms."
            )
