import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import delete, select

from agentcore.platform.events import EventKind
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.base import (
    ChatMessage,
    DataClass,
    ProviderError,
    ProviderErrorCode,
    ProviderRequest,
    ProviderResponse,
)
from agentcore.providers.catalog import ModelCatalog, ModelConfig, ProviderRegistry
from agentcore.providers.efficiency import digest
from agentcore.providers.premium_budget import (
    Authorization,
    BudgetRejected,
    Limits,
    PremiumLedger,
    PremiumResearch,
    Pricing,
    kill,
    quote,
)
from agentcore.providers.router import ModelRouter


@pytest.fixture(autouse=True)
def clean_simulated_receipts(service):
    yield
    with service.sessions.begin() as db:
        db.execute(
            delete(PlatformEventRow).where(
                PlatformEventRow.kind == EventKind.PREMIUM,
                PlatformEventRow.source == "simulated",
            )
        )


def sample():
    now = datetime.now(UTC)
    request = PremiumResearch(
        task=uuid4().hex,
        agent="test_advisor",
        kind="statistical_investigation",
        objective="Compare a historical count model",
        evidence={"rows": 100},
        deliverable="One measured finding",
        schema_={"type": "object", "properties": {"result": {"type": "string"}}},
        justification="Independent review of unexplained variation",
        provider="simulated",
        model="approved-model",
        output_cap=512,
        reasoning_cap=256,
        externally_permitted=True,
    )
    pricing = Pricing(
        provider=request.provider,
        model=request.model,
        verified_at=now,
        source="mock:reviewed-price",
        input_per_million=Decimal("2"),
        output_per_million=Decimal("5"),
        reasoning_per_million=Decimal("5"),
        request_fee=Decimal("0.01"),
        surcharge=Decimal("0.08"),
        hard_limits_verified=True,
    )
    return now, request, pricing


def authorized(service, now, request, limits=None):
    return PremiumLedger(
        service.sessions,
        Authorization(
            experiment=uuid4().hex,
            expires_at=now + timedelta(days=2),
            provider_models=frozenset({(request.provider, request.model)}),
            limits=limits or Limits(),
        ),
    )


@pytest.mark.parametrize("level", ["task", "daily", "total"])
def test_atomic_premium_ceiling_across_simultaneous_requests(service, level):
    now, request, price = sample()
    cost = quote(request, price, now).maximum_usd
    budget = authorized(service, now, request, Limits(**{level: cost}))
    barrier = Barrier(2)

    def attempt(index: int) -> str:
        job = request.model_copy(update={"objective": f"Unique comparison {index}"})
        barrier.wait(timeout=3)
        try:
            budget.reserve(job, price, now=now, equivalent_result=False)
        except BudgetRejected as rejected:
            return rejected.reason
        return "reserved"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(attempt, range(2))) == sorted(["reserved", f"{level}_budget"])


def test_premium_unknown_price_and_new_dispatch_are_rejected(service):
    now, request, price = sample()
    with pytest.raises(BudgetRejected, match="premium_disabled"):
        PremiumLedger(service.sessions).reserve(request, price, now=now, equivalent_result=False)
    budget = authorized(service, now, request)
    with pytest.raises(BudgetRejected, match="unknown_pricing"):
        budget.reserve(request, None, now=now, equivalent_result=False)
    with pytest.raises(BudgetRejected, match="pricing_model_mismatch"):
        budget.reserve(
            request, price.model_copy(update={"model": "other"}), now=now, equivalent_result=False
        )
    with pytest.raises(BudgetRejected, match="reusable_result"):
        budget.reserve(request, price, now=now, equivalent_result=True)


def test_timeout_reservation_survives_restart_then_can_be_reconciled(service):
    async def exercise():
        now, request, price = sample()
        cost = quote(request, price, now).maximum_usd
        budget = authorized(service, now, request, Limits(task=cost))

        async def dispatch(_: PremiumResearch):
            raise TimeoutError

        with pytest.raises(TimeoutError):
            await budget.run(request, price, dispatch, equivalent_result=False)
        resumed = PremiumLedger(service.sessions, budget.authorization)
        with pytest.raises(BudgetRejected, match="duplicate_objective"):
            resumed.reserve(request, price, now=now, equivalent_result=False)
        second = request.model_copy(update={"objective": "Try another version"})
        with pytest.raises(BudgetRejected, match="task_budget"):
            resumed.reserve(second, price, now=now, equivalent_result=False)
        with service.sessions() as db:
            row = db.scalar(
                select(PlatformEventRow).where(
                    PlatformEventRow.kind == EventKind.PREMIUM,
                    PlatformEventRow.data["experiment"].astext == budget.authorization.experiment,
                )
            )
            assert row.data["receipt"] == "cost_unconfirmed"
            key = row.key
        resumed.reconcile(key, Decimal("0"), usage={"tokens": 9}, valid=False)
        assert resumed.reserve(second, price, now=now, equivalent_result=False)

    asyncio.run(exercise())


def test_premium_emergency_stop_persists_and_cancels_unclaimed_only(service):
    from agentcore.providers.premium_budget import STOP

    now, request, price = sample()
    budget = authorized(service, now, request)
    first = budget.reserve(request, price, now=now, equivalent_result=False)
    budget.claim(first, now)
    second = budget.reserve(
        request.model_copy(update={"objective": "second"}), price, now=now, equivalent_result=False
    )
    try:
        kill(service.sessions, "test-local-operator")
        restart = PremiumLedger(service.sessions, budget.authorization)
        with pytest.raises(BudgetRejected, match="emergency_stop"):
            restart.claim(second, now)
        with pytest.raises(BudgetRejected, match="emergency_stop"):
            restart.reserve(request, price, now=now, equivalent_result=False)
        with service.sessions() as db:
            assert db.get(PlatformEventRow, first).data["state"] == "dispatched"
            assert db.get(PlatformEventRow, second).data["state"] == "cancelled"
    finally:
        with service.sessions.begin() as db:
            row = db.get(PlatformEventRow, STOP)
            if row:
                db.delete(row)


class Fake:
    calls = 0

    def __init__(self, *, invalid=False, released=None, entered=None):
        self.invalid = invalid
        self.released = released
        self.entered = entered

    async def generate(self, request):
        from agentcore.contracts import ProviderUsage

        self.calls += 1
        if self.entered:
            self.entered.set()
        if self.released:
            await self.released.wait()
        return ProviderResponse(
            content={"answer": "invalid" if self.invalid else "valid"},
            usage=ProviderUsage(
                provider="mock",
                model=request.model,
                model_version="frozen",
                prompt_version=request.prompt_version,
                api_cost_usd=0,
                input_tokens=45,
                output_tokens=8,
            ),
        )


def fake_router(settings, service, provider):
    model = ModelConfig(
        id="cache_model",
        manufacturer="mock",
        provider="mock",
        model=f"mock-{uuid4().hex}",
        revision="aaaaaaaaaaaa",
        agents=frozenset({"master", "research"}),
        capabilities=frozenset({"structured"}),
        context_limit=4096,
        output_limit=512,
        timeout_seconds=4,
    )
    catalog = ModelCatalog(models=(model,), routes={"master": (model.id,), "research": (model.id,)})
    registry = ProviderRegistry()
    registry.providers["mock"] = provider
    return ModelRouter(settings, service.sessions, catalog, registry)


def inference(purpose=None):
    return ProviderRequest(
        model="",
        model_version="",
        data_class=DataClass.SYNTHETIC,
        prompt_version="test-frozen-schema",
        purpose=purpose or uuid4().hex,
        evidence_fingerprint=digest({"observation": 1}),
        schema_={"type": "object"},
        messages=(ChatMessage(role="user", content="Test only"),),
    )


def validate(response):
    if response.get("answer") != "valid":
        raise ValueError("Invalid result")
    return response["answer"]


def test_shareable_cache_and_single_flight_survive_router_restart(service, settings):
    async def exercise():
        provider = Fake(released=asyncio.Event(), entered=asyncio.Event())
        router = fake_router(settings, service, provider)
        restarted = ModelRouter(settings, service.sessions, router.catalog, router.registry)
        request = inference()
        owner = uuid4()
        running = asyncio.create_task(router.interpret(owner, request, validate))
        await asyncio.wait_for(provider.entered.wait(), 1)
        try:
            with pytest.raises(ProviderError) as busy:
                await restarted.interpret(owner, request, validate, agent="research")
            assert busy.value.code == ProviderErrorCode.BUSY
        finally:
            provider.released.set()
            assert await running == "valid"
        assert await restarted.interpret(owner, request, validate, agent="research") == "valid"
        assert provider.calls == 1
        new_data = request.model_copy(update={"evidence_fingerprint": digest({"observation": 2})})
        assert await restarted.interpret(owner, new_data, validate) == "valid"
        assert provider.calls == 2
        private = request.model_copy(update={"data_class": DataClass.PRIVATE})
        assert await restarted.interpret(owner, private, validate) == "valid"
        assert provider.calls == 3


def test_invalid_output_opens_persisted_circuit_only_for_its_task(service, settings):
    async def exercise():
        from agentcore.providers.efficiency import COOLDOWN

        provider = Fake(invalid=True)
        router = fake_router(settings, service, provider)
        model = router.catalog.models[0]
        request = inference()
        owner = uuid4()
        for _ in range(3):
            with pytest.raises(ProviderError) as error:
                await router.interpret(owner, request, validate)
            assert error.value.code == ProviderErrorCode.INVALID_OUTPUT
        restarted = ModelRouter(settings, service.sessions, router.catalog, router.registry)
        with pytest.raises(ProviderError):
            await restarted.interpret(owner, request, validate)
        assert provider.calls == 3
        provider.invalid = False
        other = request.model_copy(update={"purpose": "independent_fixture_analysis"})
        assert await restarted.interpret(owner, other, validate) == "valid"
        with service.sessions.begin() as db:
            for row in db.scalars(
                select(PlatformEventRow).where(
                    PlatformEventRow.kind == EventKind.INFERENCE_ATTEMPT,
                    PlatformEventRow.data["model"].astext == model.model,
                    PlatformEventRow.data["purpose"].astext == request.purpose,
                )
            ):
                row.created_at -= COOLDOWN + timedelta(seconds=1)
        assert await restarted.interpret(owner, request, validate) == "valid"
        assert provider.calls == 5

    asyncio.run(exercise())
