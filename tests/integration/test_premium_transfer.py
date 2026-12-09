import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr, TypeAdapter
from sqlalchemy import delete

from agentcore.local.openrouter_profiles import PREMIUM, store_profile
from agentcore.platform.events import EventKind, record
from agentcore.platform.intelligence_transfer import (
    MODEL_ROUTES,
    Packet,
    Transfer,
    approve,
    paid_circuit,
    prepare,
)
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.openrouter_premium import OpenRouterPremium
from agentcore.providers.premium_budget import (
    STOP,
    TRANSFER_EXPERIMENT,
    BudgetRejected,
    cost_totals,
    financial_rows,
    kill,
    public_status,
)

pytestmark = pytest.mark.postgres


@pytest.fixture
def isolated_transfer(service):
    yield
    with service.sessions.begin() as db:
        db.execute(
            delete(PlatformEventRow).where(
                (PlatformEventRow.data["experiment"].astext == TRANSFER_EXPERIMENT)
                | (PlatformEventRow.source == "openrouter-premium")
                | (PlatformEventRow.key == STOP)
            )
        )


async def planned(adapter):
    packets = TypeAdapter(list[Packet]).validate_json(
        Path("config/premium/transfer-019.json").read_bytes()
    )
    return await prepare(adapter, {p.scope: p for p in packets})


class Gateway:
    def __init__(self, tmp_path):
        self.key = SecretStr("isolated-synthetic-test-credential")
        path = tmp_path / "model-keys"
        store_profile(path, PREMIUM, self.key)
        self.adapter = OpenRouterPremium(path / PREMIUM, httpx.MockTransport(self.handle))
        self.posts = []
        self.key_cap = "6"
        self.account_usage = Decimal("0")
        self.slow = None
        self.started = None
        self.broken = False
        self.finished_by = "stop"
        self.fail_timeout = False
        self.cost_missing = False
        self.overshoot = False
        self.price_changed = False
        self.cancel_after_sending_key_status = None

    def catalog(self):
        return {
            "data": [
                {
                    "model_id": model,
                    "tag": tag,
                    "provider_name": f"Provider {track}",
                    "name": f"Provider {track} | {model}-snapshot",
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
                    "pricing": {
                        "prompt": "0.000004" if self.price_changed else "0.000003",
                        "completion": "0.000015",
                        "request": "0",
                    },
                }
                for track, (model, tag) in MODEL_ROUTES.items()
            ]
        }

    async def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.host == "openrouter.ai"
        if request.method == "GET":
            if request.url.path == "/api/v1/endpoints/zdr":
                assert "Authorization" not in request.headers
                return httpx.Response(200, json=self.catalog())
            assert request.headers["Authorization"] == f"Bearer {self.key.get_secret_value()}"
            if request.url.path == "/api/v1/key":
                if self.cancel_after_sending_key_status:
                    self.cancel_after_sending_key_status()
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "is_free_tier": False,
                            "usage": str(self.account_usage),
                            "limit": self.key_cap,
                            "limit_remaining": str(Decimal(self.key_cap) - self.account_usage),
                            "limit_reset": None,
                            "byok_usage": "0",
                        }
                    },
                )
            if request.url.path == "/api/v1/generation":
                assert request.url.params["id"] == "gen-synthetic-1"
                return httpx.Response(
                    200, json={"data": {"total_cost": "0.0185", "is_byok": False}}
                )
            pytest.fail("Unexpected OpenRouter metadata path")
        assert request.method == "POST" and request.url.path == "/api/v1/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {self.key.get_secret_value()}"
        body = json.loads(request.content)
        self.posts.append(body)
        assert body["provider"]["allow_fallbacks"] is False
        assert body["provider"]["zdr"] and body["provider"]["require_parameters"]
        assert body["provider"]["data_collection"] == "deny"
        assert body["provider"]["max_price"] == {"prompt": 3, "completion": 15, "request": 0}
        assert body["reasoning"] == {"effort": "high", "exclude": True}
        assert body["response_format"]["json_schema"]["strict"] is True
        assert "tools" not in body and "models" not in body
        if self.started:
            self.started.set()
        if self.slow:
            await self.slow.wait()
        if self.fail_timeout:
            raise httpx.ReadTimeout("Synthetic timeout")
        if not self.cost_missing:
            self.account_usage += Decimal("0.0185")
        work = next(track for track, (model, _) in MODEL_ROUTES.items() if model == body["model"])
        evidence = json.loads(body["messages"][-1]["content"])["evidence"]
        output = {
            "summary": "A synthetic test of chronological controls",
            "findings": [
                {
                    "title": "Review threshold",
                    "status": "hypothesis",
                    "priority": "high",
                    "references": ["unavailable-evidence"]
                    if self.broken
                    else [next(iter(evidence))],
                    "recommendation": "Compare paired outcomes on the untouched horizon.",
                    "verification": "Replay with one temporal split and an independent comparison.",
                    "risk": "An earlier observation can be mislabeled as independent.",
                }
            ],
            "unresolved": ["Results still need independent evaluation."],
        }
        usage = {
            "prompt_tokens": 710,
            "completion_tokens": body["max_tokens"] + 1 if self.overshoot else 460,
        }
        if not self.cost_missing:
            usage["cost"] = 0.0185
        return httpx.Response(
            200,
            json={
                "id": "gen-synthetic-1",
                "model": body["model"],
                "provider": f"Provider {work}",
                "usage": usage,
                "choices": [
                    {"finish_reason": self.finished_by, "message": {"content": json.dumps(output)}}
                ],
            },
        )


def test_funded_route_requires_a_valid_one_time_grant(service, tmp_path, isolated_transfer):
    async def exercise():
        provider = Gateway(tmp_path)
        plan = await planned(provider.adapter)
        transfer = Transfer(service.sessions, provider.adapter)
        with pytest.raises(BudgetRejected, match="plan_not_authorized"):
            await transfer.run(plan, "architecture")
        provider.key_cap = "10"
        with pytest.raises(BudgetRejected, match="provider_limit_requires_no_reset_cap"):
            await approve(service.sessions, provider.adapter, plan, True)
        assert not provider.posts

    asyncio.run(exercise())


def test_actual_http_boundary_caches_and_reconciles_under_the_ledger(
    service,
    tmp_path,
    isolated_transfer,
):
    async def exercise():
        provider = Gateway(tmp_path)
        plan = await planned(provider.adapter)
        await approve(service.sessions, provider.adapter, plan, True)
        transfer = Transfer(service.sessions, provider.adapter)
        with pytest.raises(
            BudgetRejected, match="independent_review_requires_resolved_work_orders"
        ):
            await transfer.run(plan, "independent")
        first = await transfer.run(plan, "architecture")
        assert await Transfer(service.sessions, provider.adapter).run(plan, "architecture") == first
        assert len(provider.posts) == 1
        await transfer.run(plan, "statistics")
        await transfer.run(plan, "independent")
        assert len(provider.posts) == 3
        appendix = json.loads(provider.posts[-1]["messages"][-1]["content"])["evidence"]
        assert {"architecture-proposal-1", "statistics-proposal-1"} <= appendix.keys()
        assert "runtime-boundaries" not in appendix
        with service.sessions() as db:
            assert cost_totals(financial_rows(db, "reservation", TRANSFER_EXPERIMENT)) == (
                Decimal("0.0555"),
                Decimal(0),
            )
            assert len(financial_rows(db, "transfer_result", TRANSFER_EXPERIMENT)) == 3
            status = public_status(db, datetime.now(UTC))
            assert not status["premium_enabled"]
            assert status["transfer"]["settled"] is True

    asyncio.run(exercise())


def test_independent_review_can_challenge_one_saved_result_after_a_settled_truncation(
    service, tmp_path, isolated_transfer
):
    async def exercise():
        provider = Gateway(tmp_path)
        plan = await planned(provider.adapter)
        await approve(service.sessions, provider.adapter, plan, True)
        transfer = Transfer(service.sessions, provider.adapter)
        await transfer.run(plan, "architecture")
        provider.finished_by = "length"
        with pytest.raises(BudgetRejected, match="invalid_output"):
            await transfer.run(plan, "statistics")
        with service.sessions() as db:
            statistics = next(
                row
                for row in financial_rows(db, "reservation", TRANSFER_EXPERIMENT)
                if row.data["track"] == "statistics"
            )
            assert statistics.data["usage"]["finish_reason"] == "length"
        provider.finished_by = "stop"
        await transfer.run(plan, "independent")
        assert len(provider.posts) == 3
        appendix = json.loads(provider.posts[-1]["messages"][-1]["content"])["evidence"]
        assert "architecture-proposal-1" in appendix
        assert "statistics-review-status" in appendix
        assert "statistics-proposal-1" not in appendix

    asyncio.run(exercise())


def test_equivalent_http_dispatch_can_only_run_once_across_processes(
    service,
    tmp_path,
    isolated_transfer,
):
    async def exercise():
        provider = Gateway(tmp_path)
        plan = await planned(provider.adapter)
        await approve(service.sessions, provider.adapter, plan, True)
        provider.slow, provider.started = asyncio.Event(), asyncio.Event()
        first = asyncio.create_task(
            Transfer(service.sessions, provider.adapter).run(plan, "architecture")
        )
        await asyncio.wait_for(provider.started.wait(), 2)
        try:
            with pytest.raises(BudgetRejected, match="duplicate_in_flight"):
                await Transfer(service.sessions, provider.adapter).run(plan, "architecture")
        finally:
            provider.slow.set()
            await first
        assert len(provider.posts) == 1

    asyncio.run(exercise())


@pytest.mark.parametrize("missing_receipt", [True, False])
def test_uncertain_provider_cost_survives_restart_and_blocks_further_spend(
    service,
    tmp_path,
    isolated_transfer,
    missing_receipt,
):
    async def exercise():
        provider = Gateway(tmp_path)
        plan = await planned(provider.adapter)
        await approve(service.sessions, provider.adapter, plan, True)
        transfer = Transfer(service.sessions, provider.adapter)
        if missing_receipt:
            provider.cost_missing = True
            await transfer.run(plan, "architecture")
        else:
            provider.fail_timeout = True
            with pytest.raises(BudgetRejected, match="timeout"):
                await transfer.run(plan, "architecture")
        restarted = Transfer(service.sessions, provider.adapter)
        with pytest.raises(BudgetRejected, match="unreconciled_premium_request"):
            await restarted.run(plan, "statistics")
        with service.sessions() as db:
            assert cost_totals(financial_rows(db, "reservation", TRANSFER_EXPERIMENT))[1] > 0
        assert len(provider.posts) == 1
        assert await restarted.reconcile(plan) == int(missing_receipt)
        with service.sessions() as db:
            spent, held = cost_totals(financial_rows(db, "reservation", TRANSFER_EXPERIMENT))
            if missing_receipt:
                assert (spent, held) == (Decimal("0.0185"), Decimal(0))
            else:
                assert spent == 0 and held > 0

    asyncio.run(exercise())


def test_price_changes_circuit_and_emergency_stop_prevent_http_dispatch(
    service,
    tmp_path,
    isolated_transfer,
):
    async def exercise():
        provider = Gateway(tmp_path)
        plan = await planned(provider.adapter)
        await approve(service.sessions, provider.adapter, plan, True)
        transfer = Transfer(service.sessions, provider.adapter)
        provider.price_changed = True
        with pytest.raises(BudgetRejected, match="reviewed_endpoint_or_pricing_changed"):
            await transfer.run(plan, "architecture")
        assert not provider.posts
        provider.price_changed = False
        with service.sessions.begin() as db:
            for _ in range(3):
                record(
                    db,
                    f"simulated-attempt:{uuid4()}",
                    EventKind.INFERENCE_ATTEMPT,
                    "openrouter-premium",
                    datetime.now(UTC),
                    {
                        "circuit": paid_circuit(plan.orders[0].route, "architecture"),
                        "outcome": "invalid_output",
                    },
                )
        with pytest.raises(BudgetRejected, match="premium_circuit_open"):
            await transfer.run(plan, "architecture")
        provider.cancel_after_sending_key_status = lambda: kill(service.sessions, "test")
        with pytest.raises(BudgetRejected, match="emergency_stop"):
            await transfer.run(plan, "statistics")
        assert not provider.posts

    asyncio.run(exercise())


@pytest.mark.parametrize("overshoot", [True, False])
def test_output_and_token_cap_failures_record_actual_cost_without_retry(
    service,
    tmp_path,
    isolated_transfer,
    overshoot,
):
    async def exercise():
        provider = Gateway(tmp_path)
        plan = await planned(provider.adapter)
        await approve(service.sessions, provider.adapter, plan, True)
        transfer = Transfer(service.sessions, provider.adapter)
        provider.overshoot, provider.broken = overshoot, not overshoot
        with pytest.raises(
            BudgetRejected, match="token_limit_violation" if overshoot else "invalid_output"
        ):
            await transfer.run(plan, "architecture")
        with service.sessions() as db:
            assert cost_totals(financial_rows(db, "reservation", TRANSFER_EXPERIMENT)) == (
                Decimal("0.0185"),
                Decimal(0),
            )
            assert (db.get(PlatformEventRow, STOP) is not None) == overshoot
            assert not financial_rows(db, "transfer_result", TRANSFER_EXPERIMENT)
            if not overshoot:
                receipt = financial_rows(db, "reservation", TRANSFER_EXPERIMENT)[0]
                assert receipt.data["usage"]["validation_failure"] == "evidence_reference"
        with pytest.raises(
            BudgetRejected, match="emergency_stop" if overshoot else "work_order_already_attempted"
        ):
            await transfer.run(plan, "architecture")
        assert len(provider.posts) == 1

    asyncio.run(exercise())
