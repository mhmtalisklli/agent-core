import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from pydantic import SecretStr
from sqlalchemy import delete

from agentcore.platform.models import PlatformEventRow
from agentcore.platform.on_demand_review import OnDemandReview, ReviewJob
from agentcore.providers.base import ProviderError, ProviderErrorCode
from agentcore.providers.openrouter_premium import KeyStatus, OpenRouterPremium, Receipt
from agentcore.providers.premium_budget import (
    ON_DEMAND_EXPERIMENT,
    BudgetRejected,
    financial_rows,
    premium_mode,
    set_premium_mode,
)
from agentcore.providers.router import ModelRouter

pytestmark = pytest.mark.postgres
MODEL = "test/research-model"
ENDPOINT = "test"


class World:
    def __init__(self, sessions):
        self.sessions = sessions
        self.owner = uuid4()
        self.job = ReviewJob.model_validate(
            {
                "reason": "Independent methodological review of a synthetic statistical test.",
                "evidence_kind": "synthetic",
                "packet": {
                    "version": "transfer-019-v1",
                    "scope": "statistics",
                    "objective": f"Compare one synthetic estimator {uuid4()}",
                    "deliverable": "One reproducible hypothesis with verification and risk.",
                    "facts": [
                        {
                            "id": f"fixture-{i}",
                            "statement": f"Invented evidence {i}",
                            "source": "Synthetic",
                        }
                        for i in range(3)
                    ],
                },
            }
        )
        self.saved = {
            "summary": "Compare a baseline and adjusted estimator on a sealed population.",
            "findings": [
                {
                    "title": "Compare both variants",
                    "status": "hypothesis",
                    "priority": "high",
                    "references": ["fixture-0"],
                    "recommendation": "Record the paired log loss.",
                    "verification": "Replay reserved dates after freezing both forecasts.",
                    "risk": "An unsealed cohort could duplicate training data.",
                }
            ],
            "unresolved": [],
        }

        async def free(owner, request, validate, *, agent):
            assert owner == self.owner and request.externally_shareable
            assert agent == "football_analysis"
            return validate(self.saved)

        self.router = Mock(spec=ModelRouter)
        self.router.catalog = Mock()
        self.router.catalog.for_agent.return_value = [True]
        self.router.candidates.return_value = [Mock(provider="ollama")]
        self.router.interpret = AsyncMock(side_effect=free)
        self.adapter = Mock(spec=OpenRouterPremium)
        self.adapter.credential.return_value = SecretStr("synthetic-isolated-profile")
        self.adapter.key_status = AsyncMock(side_effect=self.key_status)
        self.adapter.zdr_catalog = AsyncMock(
            return_value={
                "data": [
                    {
                        "model_id": MODEL,
                        "tag": ENDPOINT,
                        "provider_name": "Synthetic Gateway",
                        "name": f"Synthetic Gateway | {MODEL}-fixed",
                        "status": 0,
                        "safety_retention": False,
                        "context_length": 65_536,
                        "max_completion_tokens": 16_384,
                        "supported_parameters": [
                            "structured_outputs",
                            "response_format",
                            "reasoning",
                            "max_tokens",
                        ],
                        "pricing": {"prompt": ".000003", "completion": ".00001", "request": "0"},
                    }
                ]
            }
        )
        self.adapter.send = AsyncMock(side_effect=self.send)
        self.adapter.generation_cost = AsyncMock(return_value=Decimal(".018"))
        self.review = OnDemandReview(sessions, self.router, self.adapter)
        self.approve = Mock()
        self.cost = Decimal(".018")

    def key_status(self, _):
        with self.sessions() as db:
            ledger = financial_rows(db, "reservation")
            paid = sum(
                (
                    Decimal(str(row.data["actual_usd"]))
                    for row in ledger
                    if row.data.get("actual_usd") is not None
                ),
                Decimal(0),
            )
        return KeyStatus(
            free_tier=False,
            usage_usd=paid,
            limit_usd=Decimal(6),
            remaining_usd=Decimal(6) - paid,
            resets=False,
            byok_usage_usd=Decimal(0),
        )

    def send(self, request, route, body, credential):
        from json import dumps

        assert credential == self.adapter.credential.return_value
        assert route.model == MODEL and body["max_tokens"] == 3072
        assert body["provider"]["only"] == [ENDPOINT]
        assert body["provider"]["zdr"] and not body["provider"]["allow_fallbacks"]
        assert body["reasoning"] == {"max_tokens": 2048, "exclude": True}
        with self.sessions() as db:
            (hold,) = financial_rows(db, "reservation", ON_DEMAND_EXPERIMENT)
            assert hold.data["state"] == "dispatched" and hold.data["task"] == request.task
        return Receipt(
            outcome="response",
            actual_usd=self.cost,
            input_tokens=900,
            output_tokens=600,
            provider_generation="gen-synthetic-1",
            content=dumps(self.saved),
        )

    def no_free_review(self):
        self.router.interpret.side_effect = ProviderError(ProviderErrorCode.INVALID_OUTPUT)

    def enable(self):
        with self.sessions.begin() as db:
            set_premium_mode(db, "FREE_FIRST")

    def run(self):
        return asyncio.run(
            self.review.run(self.owner, self.job, MODEL, ENDPOINT, Decimal(".15"), self.approve)
        )


@pytest.fixture
def world(service):
    with service.sessions.begin() as db:
        assert premium_mode(db) == "FREE_ONLY"
    yield World(service.sessions)
    with service.sessions.begin() as db:
        db.execute(
            delete(PlatformEventRow).where(
                (PlatformEventRow.data["experiment"].astext == ON_DEMAND_EXPERIMENT)
                | (PlatformEventRow.data["entry"].astext == "routing_policy")
                | PlatformEventRow.key.like("premium:conditional-review:%")
                | PlatformEventRow.key.like("premium:conditional-attempt:%")
            )
        )


def test_free_only_does_not_quote_or_dispatch_on_free_failure(world):
    world.no_free_review()
    result = world.run()
    assert result.state == "free_unavailable" and result.paid_usd == 0
    world.adapter.zdr_catalog.assert_not_called()
    world.approve.assert_not_called()
    world.adapter.send.assert_not_called()


def test_successful_free_review_is_reused_without_premium(world):
    world.enable()
    first = world.run()
    second = world.run()
    assert first.state == "free" and second.state == "reused"
    assert first.review == second.review
    world.router.interpret.assert_awaited_once()
    world.adapter.credential.assert_not_called()
    world.approve.assert_not_called()


def test_no_paid_dispatch_until_signed_scope_and_reserved_budget(world):
    world.enable()
    world.no_free_review()

    def denied(_):
        world.adapter.send.assert_not_called()
        raise BudgetRejected("owner_confirmation_required")

    world.approve.side_effect = denied
    with pytest.raises(BudgetRejected, match="owner_confirmation_required"):
        world.run()
    world.adapter.send.assert_not_called()

    def approve(proposal):
        assert proposal.task == world.job.request(MODEL).task
        assert Decimal(0) < proposal.maximum < Decimal(".15")
        assert proposal.expires_at > datetime.now(UTC)
        world.adapter.send.assert_not_called()

    world.approve.side_effect = approve
    result = world.run()
    assert result.state == "premium" and result.paid_usd == Decimal(".018")
    assert world.run().state == "reused"
    world.adapter.send.assert_awaited_once()


def test_switching_back_to_free_only_cancels_a_quoted_paid_request(world):
    world.enable()
    world.no_free_review()

    def disable(_):
        with world.sessions.begin() as db:
            set_premium_mode(db, "FREE_ONLY")

    world.approve.side_effect = disable
    with pytest.raises(BudgetRejected, match="conditional_premium_disabled"):
        world.run()
    world.adapter.send.assert_not_called()


def test_missing_cost_is_held_and_reconciled_without_inference(world):
    world.enable()
    world.no_free_review()
    world.cost = None
    result = world.run()
    assert result.state == "premium" and result.paid_usd is None
    with world.sessions() as db:
        (hold,) = financial_rows(db, "reservation", ON_DEMAND_EXPERIMENT)
        assert hold.data["state"] == "dispatched"
    assert asyncio.run(world.review.reconcile()) == 1
    assert asyncio.run(world.review.reconcile()) == 0
    world.adapter.send.assert_awaited_once()
    world.adapter.generation_cost.assert_awaited_once()
    with world.sessions() as db:
        (settled,) = financial_rows(db, "reservation", ON_DEMAND_EXPERIMENT)
        assert Decimal(str(settled.data["actual_usd"])) == Decimal(".018")
