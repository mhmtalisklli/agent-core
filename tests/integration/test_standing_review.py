import asyncio
import json
import os
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import httpx
import psycopg
import pytest
from pydantic import SecretStr
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker

from agentcore.domains.football.daily.research_queue import KIND, STATE, escalate
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.local.openrouter_profiles import PREMIUM, store_profile
from agentcore.persistence.permissions import grant_runtime_permissions
from agentcore.platform.models import PlatformEventRow
from agentcore.platform.standing_review import ENDPOINT, MODEL, RESULT, StandingReview, status
from agentcore.providers.openrouter_premium import OpenRouterPremium
from agentcore.providers.premium_budget import (
    STANDING_EXPERIMENT,
    BudgetRejected,
    cost_totals,
    financial_rows,
    set_premium_mode,
)

pytestmark = pytest.mark.postgres


def test_scheduled_premium_uses_one_local_grant_and_append_only_finance(
    settings, service, tmp_path
):
    runtime = os.environ.get("AGENTCORE_TEST_RUNTIME_DATABASE_URL")
    if not runtime:
        pytest.skip("Set AGENTCORE_TEST_RUNTIME_DATABASE_URL to exercise runtime-only accounting")
    with psycopg.connect(settings.database_url.get_secret_value()) as owner:
        grant_runtime_permissions(owner, "agentcore_test", "agentcore_test_runtime")
    engine = create_engine(runtime.replace("postgresql://", "postgresql+psycopg://", 1))
    sessions = sessionmaker(engine)
    now = datetime.now(UTC)
    with sessions() as db:
        previous, _ = cost_totals(financial_rows(db, "reservation"))
        assert status(db, now)["state"] == "awaiting_local_authorization"
    charged = Decimal("0.005")
    posts = []
    pricing_changed = False
    key_cap = "6"
    key_path = tmp_path / "model-keys"
    store_profile(key_path, PREMIUM, SecretStr("synthetic-test-standing-profile"))
    job = f"test-standing-queue:{uuid4()}"

    async def gateway(request):
        path = request.url.path
        spent = previous + charged * len(posts)
        if path == "/api/v1/key":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "is_free_tier": False,
                        "usage": str(spent),
                        "limit": key_cap,
                        "limit_reset": None,
                        "limit_remaining": str(Decimal(key_cap) - spent),
                        "byok_usage": "0",
                    }
                },
            )
        if path == "/api/v1/credits":
            return httpx.Response(
                200, json={"data": {"total_credits": "10", "total_usage": str(spent)}}
            )
        if path == "/api/v1/endpoints/zdr":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "model_id": MODEL,
                            "tag": ENDPOINT,
                            "provider_name": "OpenAI",
                            "name": f"OpenAI | {MODEL}-snapshot",
                            "status": 0,
                            "safety_retention": False,
                            "context_length": 65536,
                            "max_completion_tokens": 32768,
                            "supported_parameters": [
                                "structured_outputs",
                                "response_format",
                                "max_tokens",
                                "reasoning",
                            ],
                            "pricing": {
                                "prompt": "0.000003" if pricing_changed else "0.000002",
                                "completion": "0.00001",
                            },
                        }
                    ]
                },
            )
        assert path == "/api/v1/chat/completions"
        body = json.loads(request.content)
        assert body["provider"]["only"] == [ENDPOINT] and not body["provider"]["allow_fallbacks"]
        assert body["max_tokens"] == 3072 and body["provider"]["zdr"]
        assert "private payload must remain local" not in request.content.decode()
        with sessions() as db:
            rows = financial_rows(db, "reservation", STANDING_EXPERIMENT)
            assert len(rows) == 1 and rows[0].data["state"] == "dispatched"
            assert Decimal(rows[0].data["maximum_usd"]) <= Decimal("0.15")
        posts.append(body)
        content = {
            "summary": "Use a paired chronological test.",
            "unresolved": [],
            "findings": [
                {
                    "title": "Count calibration",
                    "status": "hypothesis",
                    "priority": "high",
                    "references": ["method"],
                    "recommendation": "Compare distributions on sealed fixtures.",
                    "verification": "Compare paired log loss on held-out dates.",
                    "risk": "Correlated fixtures can inflate nominal support.",
                }
            ],
        }
        return httpx.Response(
            200,
            json={
                "id": "gen-synthetic-standing",
                "model": f"{MODEL}-snapshot",
                "provider": "OpenAI",
                "usage": {
                    "prompt_tokens": 538,
                    "completion_tokens": 240,
                    "cost": str(charged),
                    "completion_tokens_details": {"reasoning_tokens": 100},
                    "is_byok": False,
                },
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
            },
        )

    review = StandingReview(
        sessions, OpenRouterPremium(key_path / PREMIUM, httpx.MockTransport(gateway))
    )
    research = SimpleNamespace(repository=SimpleNamespace(sessions=sessions))
    with sessions.begin() as db:
        set_premium_mode(db, "FREE_FIRST")
        ResearchStore.put(
            db,
            job,
            KIND,
            {
                "scope": "corners",
                "priority": 0,
                "fact": "private payload must remain local",
            },
            now,
        )
        ResearchStore.put(
            db,
            f"{job}:state",
            STATE,
            {
                "state": "stopped",
                "reason": "comparison_unverified",
                "job": job,
                "attempt": 1,
            },
            now,
        )

    async def exercise():
        nonlocal pricing_changed, key_cap
        assert (await escalate(research, review, now))["state"] == "standing_review_disabled"
        assert not posts
        key_cap = "3.9"
        with pytest.raises(BudgetRejected, match="provider_budget_exhausted"):
            await review.prepare()
        key_cap = "6"
        plan = await review.prepare()
        await review.authorize(plan)
        pricing_changed = True
        assert (await escalate(research, review, now))[
            "state"
        ] == "reviewed_endpoint_or_pricing_changed"
        assert not posts
        pricing_changed = False
        result = await escalate(research, review, now)
        assert result["state"] == "validated" and Decimal(result["actual_usd"]) == charged
        assert not await escalate(research, review, now)
        assert len(posts) == 1
        with sessions() as db:
            state = status(db, datetime.now(UTC))
            assert state["state"] == "authorized" and Decimal(state["spent_usd"]) == charged
            assert len(financial_rows(db, RESULT, STANDING_EXPERIMENT)) == 1

    try:
        asyncio.run(exercise())
    finally:
        with service.sessions.begin() as db:
            rows = financial_rows(db, "reservation", STANDING_EXPERIMENT)
            keys = [row.key for row in rows]
            db.execute(
                delete(PlatformEventRow).where(
                    (PlatformEventRow.data["experiment"].astext == STANDING_EXPERIMENT)
                    | (PlatformEventRow.kind == "premium_financial_event")
                    & (PlatformEventRow.data["entry"].astext == "routing_policy")
                    | PlatformEventRow.key.in_(
                        [
                            f"{key}:{suffix}"
                            for key in keys
                            for suffix in ("claim", "unconfirmed", "receipt", "attempt")
                        ]
                    )
                )
            )
            db.execute(delete(ResearchRow).where(ResearchRow.key.startswith(job)))
        engine.dispose()
