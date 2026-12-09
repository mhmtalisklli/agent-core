import asyncio
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr, TypeAdapter
from sqlalchemy import delete

from agentcore.local.openrouter_profiles import PREMIUM, store_profile
from agentcore.platform.events import EventKind, record
from agentcore.platform.models import PlatformEventRow
from agentcore.platform.transfer_continuation import STATISTICAL, Packet, prepare
from agentcore.platform.transfer_continuation_execution import Continuation, approve, result_key
from agentcore.providers.openrouter_premium import PROVIDER, OpenRouterPremium
from agentcore.providers.premium_budget import (
    CONTINUATION_EXPERIMENT,
    BudgetRejected,
    cost_totals,
    financial_rows,
    public_status,
)

pytestmark = pytest.mark.postgres


@pytest.fixture
def continuation_data(service):
    yield
    with service.sessions.begin() as db:
        db.execute(
            delete(PlatformEventRow).where(
                (PlatformEventRow.data["experiment"].astext == CONTINUATION_EXPERIMENT)
                | (PlatformEventRow.key == "premium:reservation:synthetic-parent")
                | PlatformEventRow.key.startswith("premium:transfer-019-2-attempt:")
            )
        )


class Gateway:
    def __init__(self, tmp_path, packets):
        self.packets = packets
        self.posts = []
        self.charged = Decimal("0.310810")
        self.cut_short = False
        self.overlong = False
        self.rate = "0.000003"
        directory = tmp_path / "keys"
        store_profile(directory, PREMIUM, SecretStr("synthetic-test-only-premium-profile"))
        self.adapter = OpenRouterPremium(directory / PREMIUM, httpx.MockTransport(self.handle))

    def handle(self, request):
        if request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": p.model,
                            "reasoning": {
                                "supports_max_tokens": p.effort is None,
                                "supported_efforts": ["low"],
                            },
                        }
                        for p in self.packets
                    ]
                },
            )
        if request.url.path == "/api/v1/endpoints/zdr":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "model_id": p.model,
                            "tag": p.endpoint,
                            "name": f"Mock | {p.model}-release",
                            "provider_name": "Mock",
                            "status": 0,
                            "safety_retention": False,
                            "context_length": 30000,
                            "max_completion_tokens": 12000,
                            "supported_parameters": [
                                "max_tokens",
                                "reasoning",
                                "response_format",
                                "structured_outputs",
                            ],
                            "pricing": {"prompt": self.rate, "completion": "0.000008"},
                        }
                        for p in {item.model: item for item in self.packets}.values()
                    ]
                },
            )
        if request.url.path == "/api/v1/key":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "is_free_tier": False,
                        "usage": str(self.charged),
                        "limit": "6",
                        "limit_remaining": str(Decimal(6) - self.charged),
                        "limit_reset": None,
                        "byok_usage": "0",
                    }
                },
            )
        assert request.method == "POST" and request.url.path == "/api/v1/chat/completions"
        body = json.loads(request.content)
        self.posts.append(body)
        assert body["provider"]["allow_fallbacks"] is False
        assert body["provider"]["zdr"] is True
        assert body["reasoning"].get("exclude") is True
        sources = json.loads(body["messages"][1]["content"])["evidence"]
        independent = "counts-proposal" in sources
        result = {
            "evidence": next(iter(sources)),
            "second_evidence": "none",
            "test": "Score the paired future outcomes against the fixed reference.",
        }
        if independent:
            assert "X" * 280 not in sources.values()
            assert body["reasoning"]["max_tokens"] == 1536
            result.update(
                contradiction="The dynamic and frozen arms use different cutoffs.",
                unsupported_assumption="The future labels are complete.",
                missing_capability="Dated coverage evidence by competition.",
                disposition="testable",
            )
        else:
            assert body["reasoning"]["effort"] == "low"
            result.update(
                method="Negative binomial sharing league mean effects.",
                hypothesis="Variance misspecification reduces interval coverage.",
                requirements="Reconciled regulation labels at fixed cutoff.",
                feasibility="local",
                risk="Leakage from grouping test data with historical data.",
            )
        if self.overlong:
            field = "contradiction" if independent else "method"
            result[field] = (result[field] + " " + "Compare compatible data. " * 12)[:264]
        self.charged += Decimal("0.02")
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "provider": "Mock",
                "id": "gen-synthetic-0192",
                "usage": {
                    "prompt_tokens": 350,
                    "completion_tokens": 200,
                    "cost": 0.02,
                    "completion_tokens_details": {"reasoning_tokens": 60},
                },
                "choices": [
                    {
                        "finish_reason": "length" if self.cut_short else "stop",
                        "message": {"content": json.dumps(result)},
                    }
                ],
            },
        )


@pytest.mark.usefixtures("continuation_data")
@pytest.mark.parametrize("response", ["complete", "truncated", "overlong"])
def test_continuation_uses_a_separate_grant_and_four_verified_proposals(
    service, tmp_path, response
):
    async def exercise():
        now = datetime.now(UTC)
        with service.sessions.begin() as db:
            record(
                db,
                "premium:reservation:synthetic-parent",
                EventKind.PREMIUM,
                PROVIDER,
                now,
                {
                    "entry": "reservation",
                    "experiment": "owner-directive-019",
                    "day": now.date().isoformat(),
                    "state": "validated",
                    "maximum_usd": "0.4",
                    "actual_usd": "0.310810",
                },
            )
        packets = TypeAdapter(list[Packet]).validate_json(
            Path("config/premium/transfer-019-2.json").read_bytes()
        )
        gateway = Gateway(tmp_path, packets)
        plan = await prepare(
            gateway.adapter,
            packets,
            parent_plan="closed-parent",
            parent_used_usd=gateway.charged,
            today_spent_usd=gateway.charged,
        )
        quarantine = {}
        transfer = Continuation(
            service.sessions,
            gateway.adapter,
            lambda scope, content: quarantine.update({scope: content.encode()}),
        )
        with pytest.raises(BudgetRejected, match="continuation_not_authorized"):
            await transfer.run(plan, packets, "counts")
        assert not gateway.posts
        await approve(service.sessions, gateway.adapter, plan, packets, "synthetic-test")
        with pytest.raises(BudgetRejected, match="four_validated_statistical_proposals_required"):
            await transfer.run(plan, packets, "independent")
        assert not gateway.posts
        gateway.rate = "0.000004"
        with pytest.raises(BudgetRejected, match="continuation_route_or_price_changed"):
            await transfer.run(plan, packets, "counts")
        gateway.rate = "0.000003"
        for scope in STATISTICAL:
            if response == "truncated" and scope == "counts":
                gateway.cut_short = True
                with pytest.raises(BudgetRejected, match="invalid_output"):
                    await transfer.run(plan, packets, scope)
                gateway.cut_short = False
                with pytest.raises(BudgetRejected, match="work_order_already_attempted"):
                    await transfer.run(plan, packets, scope)
                assert list(quarantine) == [scope]
            elif response == "overlong" and scope == "competition":
                gateway.overlong = True
                with pytest.raises(BudgetRejected, match="compact_review_contract"):
                    await transfer.run(plan, packets, scope)
                with pytest.raises(BudgetRejected, match="continuation_review_not_recoverable"):
                    transfer.recover(plan, packets, scope, quarantine[scope] + b" ")
                transfer.recover(plan, packets, scope, quarantine[scope])
                transfer.recover(plan, packets, scope, quarantine[scope])
                gateway.overlong = False
            else:
                await transfer.run(plan, packets, scope)
        if response == "truncated":
            with pytest.raises(
                BudgetRejected, match="four_validated_statistical_proposals_required"
            ):
                await transfer.run(plan, packets, "independent")
        else:
            summaries = {scope: "A local comparison of matching outcomes." for scope in STATISTICAL}
            too_long = summaries | {"counts": "x" * 281}
            with pytest.raises(BudgetRejected, match="independent_summary_out_of_bounds"):
                await transfer.run(plan, packets, "independent", summaries=too_long)
            if response == "overlong":
                gateway.overlong = True
                with pytest.raises(BudgetRejected, match="compact_review_contract"):
                    await transfer.run(plan, packets, "independent", summaries=summaries)
                transfer.recover(plan, packets, "independent", quarantine["independent"])
                with service.sessions() as db:
                    for scope in ("competition", "independent"):
                        recovery = db.get(PlatformEventRow, result_key(scope))
                        old = db.get(PlatformEventRow, recovery.data["recovered_from"])
                        assert old.data["state"] == "reconciled"
                        assert old.data["usage"]["validation"] == "compact_review_contract"
            else:
                outcome = await transfer.run(plan, packets, "independent", summaries=summaries)
                assert outcome["summaries"] == summaries
        assert len(gateway.posts) == (4 if response == "truncated" else 5)
        with service.sessions() as db:
            spend, reserved = cost_totals(
                financial_rows(db, "reservation", CONTINUATION_EXPERIMENT)
            )
            assert (spend, reserved) == (Decimal("0.02") * len(gateway.posts), Decimal(0))
            assert cost_totals(financial_rows(db, "reservation", "owner-directive-019")) == (
                Decimal("0.310810"),
                Decimal(0),
            )
        transfer.close(plan)
        with pytest.raises(BudgetRejected, match="continuation_closed"):
            await transfer.run(plan, packets, "counts")
        with service.sessions() as db:
            state = public_status(db, datetime.now(UTC))
            assert state["mode"] == "FREE_ONLY" and state["premium_enabled"] is False
            assert state["continuation"]["state"] == "closed"
            assert state["continuation"]["reserved_usd"] == "0"
            if response == "overlong":
                assert state["continuation"]["reviews"]["independent"] == "recovered"

    asyncio.run(exercise())
