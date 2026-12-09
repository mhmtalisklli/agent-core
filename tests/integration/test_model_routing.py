import asyncio
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select

from agentcore.contracts import ProviderUsage
from agentcore.master.intents import Intent
from agentcore.persistence.models import ModelCallRow
from agentcore.platform.events import EventKind, record
from agentcore.providers.base import ChatMessage, ProviderError, ProviderRequest, ProviderResponse
from agentcore.providers.catalog import ModelCatalog, ProviderRegistry
from agentcore.providers.quota import capacity, observe
from agentcore.providers.router import ModelRouter

pytestmark = pytest.mark.postgres


def catalog():
    return ModelCatalog.model_validate(
        {
            "models": [
                {
                    "id": "local",
                    "provider": "mock",
                    "model": "local",
                    "revision": "a" * 12,
                    "agents": ["master"],
                    "capabilities": ["structured"],
                    "context_limit": 4096,
                    "output_limit": 256,
                    "timeout_seconds": 0.5,
                }
            ],
            "routes": {"master": ["local"]},
        }
    )


def request():
    return ProviderRequest(
        model="",
        model_version="",
        prompt_version="test",
        correlation_id=uuid4(),
        messages=(ChatMessage(role="user", content="Synthetic"),),
    )


def test_router_does_not_repeat_rejected_context_and_keeps_unknown_usage(settings, service):
    class Fake:
        async def generate(self, request):
            nonlocal calls
            calls += 1
            return ProviderResponse(
                content={"kind": "shell" if calls == 1 else "status"},
                usage=ProviderUsage(
                    provider="mock",
                    model=request.model,
                    model_version=request.model_version,
                    prompt_version=request.prompt_version,
                ),
            )

    calls = 0
    registry = ProviderRegistry()
    registry.providers["mock"] = Fake()
    owner = uuid4()
    ample = settings.model_copy(
        update={"model_daily_tokens": 10_000_000, "model_monthly_tokens": 20_000_000}
    )
    router = ModelRouter(ample, service.sessions, catalog(), registry)
    with pytest.raises(ProviderError, match="invalid_output"):
        asyncio.run(router.interpret(owner, request(), Intent.model_validate))
    assert calls == 1
    result = asyncio.run(router.interpret(owner, request(), Intent.model_validate))
    assert result.kind == "status" and calls == 2
    with service.sessions.begin() as session:
        rows = session.scalars(
            select(ModelCallRow)
            .where(ModelCallRow.operator_id == owner)
            .order_by(ModelCallRow.created_at)
        ).all()
        assert [(row.outcome, row.fallback, row.input_tokens) for row in rows] == [
            ("invalid_output", False, None),
            ("validated", False, None),
        ]


def test_budget_and_concurrency_refuse_without_model_io(settings, service):
    original = settings.model_copy(update={"model_daily_tokens": 1})
    router = ModelRouter(original, service.sessions, catalog(), ProviderRegistry())
    with pytest.raises(ProviderError, match="budget_exhausted"):
        asyncio.run(router.interpret(uuid4(), request(), Intent.model_validate))
    router._slot.acquire()
    try:
        with pytest.raises(ProviderError, match="busy"):
            asyncio.run(router.interpret(uuid4(), request(), Intent.model_validate))
    finally:
        router._slot.release()


def test_eligible_research_rotates_across_providers_before_local_fallback(
    settings, service, monkeypatch
):
    from agentcore.providers.base import DataClass, ProviderErrorCode

    class Fake:
        def __init__(self, provider, failure=None):
            self.provider = provider
            self.failure = failure

        async def generate(self, request):
            if self.provider != "mock":
                assert request.externally_shareable
            if self.failure:
                raise ProviderError(self.failure)
            return ProviderResponse(
                content={"kind": "status"},
                usage=ProviderUsage(
                    provider=self.provider,
                    model=request.model,
                    model_version=request.model_version,
                    prompt_version=request.prompt_version,
                    api_cost_usd=0,
                ),
            )

    local = catalog().models[0].model_copy(update={"agents": frozenset({"football_analysis"})})
    cloud = [
        local.model_copy(
            update={"id": provider, "provider": provider, "model": f"sample-{provider}"}
        )
        for provider in ("groq", "gemini", "openrouter")
    ]
    configured = ModelCatalog(
        strategy="FREE_CLOUD_FIRST",
        external_policy="synthetic_and_approved_public",
        models=(*cloud, local),
        routes={"football_analysis": ("groq", "gemini", "openrouter", local.id)},
    )
    registry = ProviderRegistry()
    registry.providers.update(
        groq=Fake("groq", ProviderErrorCode.RATE_LIMITED),
        gemini=Fake("gemini", ProviderErrorCode.UNAVAILABLE),
        openrouter=Fake("openrouter"),
        mock=Fake("mock"),
    )
    ample = settings.model_copy(
        update={"model_daily_tokens": 100_000, "model_monthly_tokens": 500_000}
    )
    router = ModelRouter(ample, service.sessions, configured, registry)
    monkeypatch.setattr(
        router, "_boundaries", lambda now: (now + timedelta(days=1), now + timedelta(days=1))
    )
    public = request().model_copy(
        update={"data_class": DataClass.PUBLIC, "public_sharing_approved": True}
    )
    trace = []
    owner = uuid4()
    assert (
        asyncio.run(
            router.interpret(
                owner, public, Intent.model_validate, agent="football_analysis", trace=trace.append
            )
        ).kind
        == "status"
    )
    assert [(item.provider, item.outcome) for item in trace] == [
        ("groq", "rate_limited"),
        ("gemini", "unavailable"),
        ("openrouter", "validated"),
    ]
    assert trace[-1].fallback_from == "unavailable"
    assert [model.provider for model in router.candidates("football_analysis", request())] == [
        "mock"
    ]


def test_daily_reserve_protects_research_inside_existing_hard_cap(settings, service, monkeypatch):
    limits = settings.model_copy(update={"model_daily_tokens": 600, "model_monthly_tokens": 600})
    router = ModelRouter(limits, service.sessions, catalog(), ProviderRegistry())
    # Future boundaries isolate this test from unrelated ledger entries in the shared test database.
    monkeypatch.setattr(
        router, "_boundaries", lambda now: (now + timedelta(days=1), now + timedelta(days=1))
    )
    configured = request().model_copy(update={"context_limit": 512, "output_limit": 64})
    model = catalog().for_agent("master")[0]
    with pytest.raises(ProviderError, match="budget_exhausted"):
        router._reserve(uuid4(), configured, model, False)
    token = router._reserve(uuid4(), configured, model, False, research_priority=True)
    with service.sessions() as db:
        assert db.get(ModelCallRow, token).reserved_tokens == 576


def test_verified_cloud_capacity_above_old_default_and_after_reset(settings, service):
    router = ModelRouter(settings, service.sessions, catalog(), ProviderRegistry())
    owner = uuid4()
    # The quota observation is model-scoped and may survive a previous local test run.
    model = (
        catalog()
        .for_agent("master")[0]
        .model_copy(update={"provider": "groq", "model": f"quota-test-{owner.hex}"})
    )
    for _ in range(13):
        router._reserve(owner, request(), model, False, background=True)
    now = datetime.now(UTC)
    observation = observe(
        "groq",
        {
            "x-ratelimit-limit-requests": "1000",
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": "2m0.24s",
            "retry-after": "120",
        },
        429,
        None,
        now,
    )
    with service.sessions.begin() as db:
        record(
            db,
            f"quota-test:{owner}",
            EventKind.MODEL_HTTP,
            "groq",
            now,
            {"model": model.model, "quota": observation},
        )
        assert not capacity(db, "groq", model.model, now, 512, background=False)
        assert capacity(db, "groq", "other-free-model", now, 512, background=False)
        assert capacity(db, "groq", model.model, now + timedelta(seconds=121), 512, background=True)
