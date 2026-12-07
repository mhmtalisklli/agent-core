import asyncio
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import select

from agentcore.contracts import ProviderUsage
from agentcore.master.intents import Intent
from agentcore.persistence.models import ModelCallRow
from agentcore.providers.base import ChatMessage, ProviderError, ProviderRequest, ProviderResponse
from agentcore.providers.catalog import ModelCatalog, ProviderRegistry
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


def test_router_repairs_once_and_keeps_unknown_usage(settings, service):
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
            ("validated", True, None),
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
