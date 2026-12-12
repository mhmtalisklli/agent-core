import asyncio
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from threading import BoundedSemaphore
from time import monotonic
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import case, func, select, text
from sqlalchemy.orm import Session, sessionmaker

from agentcore.contracts import Contract, Payload, ProviderUsage
from agentcore.persistence.models import ModelCallRow
from agentcore.platform.events import EventKind, record
from agentcore.providers.base import ProviderError, ProviderErrorCode, ProviderRequest
from agentcore.providers.catalog import ModelCatalog, ModelConfig, ProviderRegistry
from agentcore.providers.efficiency import (
    cached,
    circuit_identity,
    circuit_open_until,
    decision,
    identity_for_model,
    request_identity,
    save_cache,
    single_flight,
    task_usage,
)
from agentcore.providers.ollama import InvalidModelOutput
from agentcore.providers.premium_budget import premium_mode
from agentcore.providers.quota import (
    OPENROUTER_RPD,
    OPENROUTER_RPM,
    HttpAttempt,
    capacity,
    http_attempt,
    observations,
    windows,
)
from agentcore.settings import Settings


class RoutedAttempt(Contract):
    provider: str
    model: str
    outcome: str
    latency_ms: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    inference_requests: int = 0
    metadata_requests: int = 0
    quota: dict[str, int] = {}
    quota_observation: Payload = {}
    free_eligibility: str | None = None
    api_cost_usd: float | None = None
    fallback_from: str | None = None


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
        self._background_slot = BoundedSemaphore(1)
        self._local_slot = BoundedSemaphore(1)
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
        background: bool = False,
    ) -> UUID:
        now = datetime.now(UTC)
        day, month = self._boundaries(now)
        estimated_input = sum(len(message.content.encode()) + 24 for message in request.messages)
        if request.schema_:
            from json import dumps

            estimated_input += len(dumps(request.schema_, separators=(",", ":")).encode())
        ceiling = min(request.context_limit, estimated_input + 512) + request.output_limit
        daily_limit = self.settings.model_daily_tokens
        if evaluation:
            daily_limit -= min(6000, daily_limit // 5)
        elif not research_priority:
            daily_limit -= min(3500, daily_limit // 10)
        identifier = uuid4()
        with self.sessions.begin() as session:
            session.execute(text("SELECT pg_advisory_xact_lock(610037601)"))
            local = model.provider in {"ollama", "mock"}
            charge = case(
                (
                    ModelCallRow.input_tokens.is_not(None)
                    & ModelCallRow.output_tokens.is_not(None),
                    ModelCallRow.input_tokens + ModelCallRow.output_tokens,
                ),
                else_=ModelCallRow.reserved_tokens,
            )
            if local or evaluation:
                scope = (
                    ModelCallRow.prompt_version.startswith("evaluation-")
                    if evaluation and not local
                    else ModelCallRow.provider.in_(("ollama", "mock"))
                )
                daily, monthly = session.execute(
                    select(
                        func.coalesce(func.sum(charge).filter(ModelCallRow.created_at >= day), 0),
                        func.coalesce(func.sum(charge), 0),
                    ).where(ModelCallRow.created_at >= month, scope)
                ).one()
                if daily + ceiling > daily_limit or (
                    monthly + ceiling > self.settings.model_monthly_tokens
                ):
                    raise ProviderError(ProviderErrorCode.BUDGET)
            call_limit = self.settings.scheduler_cloud_daily_requests
            if not local and call_limit is not None:
                calls, research_calls, dialogue_calls = session.execute(
                    select(
                        func.count(),
                        func.count().filter(
                            ModelCallRow.prompt_version.startswith("football-study-")
                            | ModelCallRow.prompt_version.startswith("public-football-history")
                        ),
                        func.count().filter(ModelCallRow.prompt_version.startswith("master-")),
                    ).where(ModelCallRow.provider == model.provider, ModelCallRow.created_at >= day)
                ).one()
                # Keep a request available until each production use has run today.
                if not research_priority and not research_calls:
                    call_limit -= 1
                if (evaluation or research_priority) and not dialogue_calls:
                    call_limit -= 1
                if calls >= max(0 if evaluation else 1, call_limit):
                    raise ProviderError(ProviderErrorCode.BUDGET)
            if not local and not capacity(
                session,
                model.provider,
                model.model,
                now,
                ceiling,
                background=background or evaluation,
            ):
                raise ProviderError(ProviderErrorCode.RATE_LIMITED)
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
        http: HttpAttempt,
        request: ProviderRequest,
        agent: str,
        scope: str,
    ) -> None:
        with self.sessions.begin() as session:
            row = session.get(ModelCallRow, identifier)
            assert row is not None
            row.duration_ms, row.outcome = duration, outcome
            if usage:
                row.revision = usage.model_version
                row.input_tokens, row.output_tokens = usage.input_tokens, usage.output_tokens
                row.api_cost_usd, row.local_compute_ms = usage.api_cost_usd, usage.local_compute_ms
            record(
                session,
                f"inference-attempt:{identifier}",
                EventKind.INFERENCE_ATTEMPT,
                row.provider,
                datetime.now(UTC),
                {
                    "call": str(identifier),
                    "circuit": scope,
                    "outcome": outcome,
                    "agent": agent,
                    "purpose": request.purpose or request.prompt_version,
                    "prompt": request.prompt_version,
                    "model": row.model,
                    "revision": row.revision,
                    "task": request.research_task,
                    "latency_ms": duration,
                    "input_tokens": row.input_tokens,
                    "output_tokens": row.output_tokens,
                    "cost_usd": row.api_cost_usd,
                    "inference": http.inference,
                    "fallback": row.fallback,
                    "dispatched": bool(http.inference)
                    or row.provider in {"ollama", "mock"}
                    and outcome != "busy",
                    "charged_tokens": row.input_tokens + row.output_tokens
                    if row.input_tokens is not None and row.output_tokens is not None
                    else row.reserved_tokens,
                },
            )
            if row.provider not in {"ollama", "mock"}:
                record(
                    session,
                    f"model-http:{identifier}",
                    EventKind.MODEL_HTTP,
                    row.provider,
                    datetime.now(UTC),
                    {
                        "model": row.model,
                        "inference": http.inference,
                        "metadata": http.metadata,
                        "eligibility": http.eligibility,
                        "quota": http.quota,
                    },
                )

    async def interpret[T](
        self,
        owner: UUID,
        request: ProviderRequest,
        validate: Callable[[Payload], T],
        *,
        agent: str = "master",
        single_attempt: bool = False,
        trace: Callable[[RoutedAttempt], None] | None = None,
        avoid_provider: str | None = None,
    ) -> T:
        key = request_identity(owner, request, avoid_provider)
        guard_key = request.research_task or key
        with single_flight(self.sessions, guard_key) as acquired:
            if not acquired:
                decision(
                    self.sessions,
                    "duplicate_in_flight",
                    request.purpose or request.prompt_version,
                    agent=agent,
                    prompt=request.prompt_version,
                )
                raise ProviderError(ProviderErrorCode.BUSY)
            with single_flight(self.sessions, key if guard_key != key else None) as equivalent:
                if not equivalent:
                    decision(
                        self.sessions,
                        "duplicate_in_flight",
                        request.purpose or request.prompt_version,
                        agent=agent,
                        prompt=request.prompt_version,
                    )
                    raise ProviderError(ProviderErrorCode.BUSY)
                return await self._interpret(
                    owner,
                    request,
                    validate,
                    agent=agent,
                    single_attempt=single_attempt,
                    trace=trace,
                    avoid_provider=avoid_provider,
                    key=key,
                )

    async def _interpret[T](
        self,
        owner: UUID,
        request: ProviderRequest,
        validate: Callable[[Payload], T],
        *,
        agent: str,
        single_attempt: bool,
        trace: Callable[[RoutedAttempt], None] | None,
        avoid_provider: str | None,
        key: str | None,
    ) -> T:
        background = request.budget_class == "background_research"
        slot = self._background_slot if background else self._slot
        if not slot.acquire(blocking=False):
            raise ProviderError(ProviderErrorCode.BUSY)
        try:
            models = self.candidates(agent, request)
            if avoid_provider:
                if background:
                    models = tuple(model for model in models if model.provider != avoid_provider)
                models = tuple(
                    sorted(
                        models,
                        key=lambda m: (
                            m.provider in {"ollama", "mock"},
                            m.provider == avoid_provider,
                        ),
                    )
                )
            priority = request.budget_class in {"scheduled_research", "background_research"} and (
                request.externally_shareable or request.data_class == "internal"
            )
            last = ProviderErrorCode.UNAVAILABLE
            allow_fallback = self.catalog.fallback_enabled and not single_attempt
            seen: set[tuple[str, str, str]] = set()
            for index, model in enumerate(models if allow_fallback else models[:1]):
                identity = (model.provider, model.model, model.revision)
                if identity in seen:
                    decision(
                        self.sessions,
                        "duplicate_fallback",
                        request.purpose or request.prompt_version,
                        agent=agent,
                        prompt=request.prompt_version,
                    )
                    continue
                seen.add(identity)
                context_limit = min(model.context_limit, request.context_limit)
                output_limit = min(model.output_limit, request.output_limit)
                if index and last not in {
                    ProviderErrorCode.INVALID_OUTPUT,
                    ProviderErrorCode.TIMEOUT,
                    ProviderErrorCode.UNAVAILABLE,
                    ProviderErrorCode.RATE_LIMITED,
                    ProviderErrorCode.UNAUTHORIZED,
                    ProviderErrorCode.BUDGET,
                    ProviderErrorCode.INVALID_REQUEST,
                }:
                    break
                previous = str(last) if index else None
                if sum(len(m.content.encode()) for m in request.messages) > context_limit - 256:
                    last = ProviderErrorCode.INVALID_REQUEST
                    if trace:
                        trace(
                            RoutedAttempt(
                                provider=model.provider,
                                model=model.model,
                                outcome=last,
                                fallback_from=previous,
                            )
                        )
                    continue
                configured = request.model_copy(
                    update={
                        "model": model.model,
                        "model_version": model.revision,
                        "context_limit": context_limit,
                        "output_limit": output_limit,
                        "timeout_seconds": model.timeout_seconds,
                    }
                )
                scope = circuit_identity(configured, model.provider)
                now = datetime.now(UTC)
                cache_key = identity_for_model(key, configured, model.provider) if key else None
                with self.sessions() as db:
                    hit = cached(db, cache_key, now) if cache_key else None
                    until = circuit_open_until(db, scope, now)
                purpose = request.purpose or request.prompt_version
                if hit is not None:
                    try:
                        result = validate(hit)
                    except ValueError:
                        pass
                    else:
                        decision(
                            self.sessions,
                            "cache_hit",
                            purpose,
                            provider=model.provider,
                            model=model.model,
                            agent=agent,
                            prompt=request.prompt_version,
                            extra={
                                "saved_input_tokens": sum(
                                    len(message.content.encode()) for message in configured.messages
                                )
                                // 4
                            },
                        )
                        if trace:
                            trace(
                                RoutedAttempt(
                                    provider=model.provider,
                                    model=model.model,
                                    outcome="cache_hit",
                                    fallback_from=previous,
                                )
                            )
                        return result
                if until and until > now:
                    decision(
                        self.sessions,
                        "circuit_open",
                        purpose,
                        provider=model.provider,
                        model=model.model,
                        agent=agent,
                        prompt=request.prompt_version,
                        extra={"recovery_at": until.isoformat(), "circuit": scope},
                    )
                    last = ProviderErrorCode.INVALID_OUTPUT
                    if trace:
                        trace(
                            RoutedAttempt(
                                provider=model.provider,
                                model=model.model,
                                outcome="circuit_open",
                                fallback_from=previous,
                            )
                        )
                    continue
                with single_flight(self.sessions, scope if until else None) as probe:
                    if not probe:
                        last = ProviderErrorCode.INVALID_OUTPUT
                        decision(
                            self.sessions,
                            "circuit_probe_busy",
                            purpose,
                            provider=model.provider,
                            model=model.model,
                            agent=agent,
                            prompt=request.prompt_version,
                        )
                        continue
                    dispatched = await self._dispatch(
                        owner,
                        configured,
                        model,
                        validate,
                        agent=agent,
                        trace=trace,
                        previous=previous,
                        fallback=bool(index),
                        priority=priority,
                        background=background,
                        scope=scope,
                        cache_key=cache_key,
                    )
                    if not isinstance(dispatched, ProviderError):
                        return dispatched
                    last = dispatched.code
            raise ProviderError(last)
        finally:
            slot.release()

    async def _dispatch[T](
        self,
        owner: UUID,
        configured: ProviderRequest,
        model: ModelConfig,
        validate: Callable[[Payload], T],
        *,
        agent: str,
        trace: Callable[[RoutedAttempt], None] | None,
        previous: str | None,
        fallback: bool,
        priority: bool,
        background: bool,
        scope: str,
        cache_key: str | None,
    ) -> T | ProviderError:
        if configured.research_task:
            with self.sessions() as db:
                calls, tokens = task_usage(db, configured.research_task)
            if calls >= 6 or tokens + configured.context_limit + configured.output_limit > 16_384:
                decision(
                    self.sessions,
                    "research_loop_stopped",
                    configured.purpose,
                    provider=model.provider,
                    model=model.model,
                    agent=agent,
                    prompt=configured.prompt_version,
                    extra={"requests": calls, "tokens": tokens},
                )
                return ProviderError(ProviderErrorCode.NO_PROGRESS)
        try:
            reservation = self._reserve(
                owner,
                configured,
                model,
                fallback,
                research_priority=priority,
                evaluation=configured.budget_class == "evaluation",
                background=background,
            )
        except ProviderError as error:
            last = error.code
            if trace:
                trace(
                    RoutedAttempt(
                        provider=model.provider,
                        model=model.model,
                        outcome=last,
                        fallback_from=previous,
                    )
                )
            return error
        provider = self.registry.cloud.get(model.provider)
        attempt = HttpAttempt()
        token = http_attempt.set(attempt)
        local_slot = provider is None and self._local_slot.acquire(blocking=False)
        start = monotonic()
        usage = None
        outcome = "interrupted"
        try:
            if provider is None and not local_slot:
                raise ProviderError(ProviderErrorCode.BUSY)
            async with asyncio.timeout(model.timeout_seconds):
                response = await self.registry.resolve(model.provider).generate(configured)
            usage = response.usage
            try:
                result = validate(response.content)
            except ValueError:
                raise ProviderError(ProviderErrorCode.INVALID_OUTPUT) from None
        except (TimeoutError, ProviderError) as error:
            last = error.code if isinstance(error, ProviderError) else ProviderErrorCode.TIMEOUT
            if isinstance(error, InvalidModelOutput):
                usage = error.usage
            if last != ProviderErrorCode.INVALID_OUTPUT:
                self.last_health = "erişilemiyor"
            outcome = last
            return ProviderError(last)
        else:
            self.last_health = "hazır"
            outcome = "validated"
            if cache_key:
                with self.sessions.begin() as db:
                    save_cache(db, cache_key, model.provider, response.content, datetime.now(UTC))
            return result
        finally:
            if local_slot:
                self._local_slot.release()
            http_attempt.reset(token)
            elapsed = int((monotonic() - start) * 1000)
            if outcome == "validated":
                self.latency_ms[model.id] = elapsed
            self._record(reservation, usage, elapsed, outcome, attempt, configured, agent, scope)
            if trace:
                trace(
                    RoutedAttempt(
                        provider=model.provider,
                        model=model.model,
                        outcome=outcome,
                        latency_ms=elapsed,
                        input_tokens=usage.input_tokens if usage else None,
                        output_tokens=usage.output_tokens if usage else None,
                        api_cost_usd=usage.api_cost_usd if usage else None,
                        inference_requests=attempt.inference,
                        metadata_requests=attempt.metadata,
                        quota=dict(provider.quota) if provider else {},
                        quota_observation=attempt.quota,
                        free_eligibility=attempt.eligibility,
                        fallback_from=previous,
                    )
                )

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
            if allow_external and agent == "football_analysis" and strategy == "FREE_CLOUD_FIRST":
                measured = self._recent_quality(request.prompt_version)

                def rank(model: ModelConfig) -> tuple[bool, float, int, int]:
                    cloud = self.registry.cloud.get(model.provider)
                    quality, latency = measured.get(
                        (model.provider, model.model), (model.quality_score or 0.75, 12_000)
                    )
                    return (
                        model.provider in local,
                        -quality,
                        latency,
                        -(cloud.quota.get("x-ratelimit-remaining-requests", 1) if cloud else 0),
                    )

                items.sort(key=rank)
        if strategy == "PERFORMANCE_BASED":
            items.sort(
                key=lambda model: (
                    model.quality_score if model.quality_score is not None else -1,
                    -self.latency_ms.get(model.id, 60_000),
                ),
                reverse=True,
            )
        return tuple(items)

    def _recent_quality(self, prompt_version: str) -> dict[tuple[str, str], tuple[float, int]]:
        with self.sessions() as session:
            rows = session.execute(
                select(
                    ModelCallRow.provider,
                    ModelCallRow.model,
                    func.count(),
                    func.count().filter(ModelCallRow.outcome == "validated"),
                    func.avg(ModelCallRow.duration_ms).filter(ModelCallRow.outcome == "validated"),
                )
                .where(
                    ModelCallRow.created_at >= datetime.now(UTC) - timedelta(days=7),
                    ModelCallRow.prompt_version == prompt_version,
                )
                .group_by(ModelCallRow.provider, ModelCallRow.model)
            )
            return {(p, m): ((ok + 3) / (n + 4), int(ms or 12_000)) for p, m, n, ok, ms in rows}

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
            with self.sessions() as db:
                mode = premium_mode(db)
            label = (
                "önce ücretsiz, gerektiğinde onaylı ücretli inceleme"
                if (mode == "FREE_FIRST")
                else "yalnız ücretsiz rutin çıkarım"
            )
            return f"Son yapay zekâ bağlantısı {self.last_health}. Politika {label}."
        if command == "quota":
            now = datetime.now(UTC)
            lines = [
                "OpenRouter ücretsiz hesap ortak kotası"
                f" · {OPENROUTER_RPM}/dk, {OPENROUTER_RPD}/gün."
            ]
            with self.sessions.begin() as db:
                for name in ("groq", "gemini"):
                    latest: dict[str, Payload] = {}
                    for entry in observations(db, name, now):
                        quota = entry.data.get("quota")
                        model = entry.data.get("model")
                        if (
                            isinstance(quota, dict)
                            and isinstance(model, str)
                            and quota.get("limits")
                        ):
                            latest.setdefault(model, quota)
                    for model, quota in latest.items():
                        for item in windows(quota):
                            reset = item.reset_at
                            unit = "istek" if item.unit == "requests" else "token"
                            period = "gün" if item.window == "day" else "dk"
                            lines.append(
                                f"{name}/{model} · {item.limit} {unit}/{period}, "
                                f"son ölçümde kalan {item.remaining}"
                                + (f", yenileme {reset}." if reset else ".")
                            )
                    if not latest:
                        lines.append(f"{name} · Sayısal hesap kotası API'den gözlenmedi.")
            lines.append("Olağan çıkarım için günlük ve aylık dış API bütçesi 0 USD.")
            return "\n".join(lines)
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
