from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import delete

from agentcore.domains.football.research.calibration_study import PROTOCOL
from agentcore.domains.football.research.unified_lifecycle import DEEP_SETTLEMENT, settle_deep
from agentcore.domains.football.statpal_store import StatPalObservationRow, preserve
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.efficiency import digest
from agentcore.providers.premium_budget import (
    DEEP_TEACHER_EXPERIMENT,
    DEEP_TEACHER_TASKS,
    Authorization,
    BudgetRejected,
    Limits,
    PremiumLedger,
    PremiumResearch,
    Pricing,
)

pytestmark = pytest.mark.postgres


@pytest.fixture
def deep_ledger(service):
    yield
    with service.sessions.begin() as db:
        db.execute(
            delete(PlatformEventRow).where(
                PlatformEventRow.data["experiment"].astext == DEEP_TEACHER_EXPERIMENT
            )
        )


@pytest.mark.usefixtures("deep_ledger")
def test_paid_order_rejects_route_substitution_and_second_dispatch_after_failure(service):
    now = datetime.now(UTC)
    provider, model = "openrouter-premium", "synthetic/verified"
    limits = {task: Decimal("0.1") for task in DEEP_TEACHER_TASKS}
    grant = Authorization(
        experiment=DEEP_TEACHER_EXPERIMENT,
        expires_at=now + timedelta(hours=1),
        provider_models={(provider, model), (provider, "synthetic/unapproved-for-the-order")},
        limits=Limits(total=Decimal("0.9"), daily=Decimal("0.9"), task=Decimal("0.1")),
        task_caps=limits,
        task_models={task: (provider, model) for task in DEEP_TEACHER_TASKS},
    )
    request = PremiumResearch(
        task="task-022-1-goals-method",
        agent="test",
        kind="statistical_investigation",
        objective="Synthetic model test",
        evidence={"simulation": True},
        deliverable="Synthetic report",
        schema_={"type": "object"},
        justification="Synthetic research ledger test",
        provider=provider,
        model=model,
        output_cap=100,
        reasoning_cap=100,
        externally_permitted=True,
    )
    pricing = Pricing(
        provider=provider,
        model=model,
        verified_at=now,
        source="mock accounting",
        input_per_million=Decimal("1"),
        output_per_million=Decimal("1"),
        reasoning_per_million=Decimal("1"),
        request_fee=Decimal("0"),
        surcharge=Decimal("0"),
        hard_limits_verified=True,
    )
    ledger = PremiumLedger(service.sessions, grant)
    other = request.model_copy(update={"model": "synthetic/unapproved-for-the-order"})
    with pytest.raises(BudgetRejected, match="out_of_scope"):
        ledger.reserve(other, pricing, equivalent_result=False, now=now)
    key = ledger.reserve(request, pricing, equivalent_result=False, now=now)
    ledger.claim(key, now)
    ledger.reconcile(key, Decimal("0.001"), valid=False)
    revised = request.model_copy(update={"objective": "Different request after dispatch"})
    with pytest.raises(BudgetRejected, match="work_order_already_attempted"):
        ledger.reserve(revised, pricing, equivalent_result=False, now=now)


def test_shadow_settlement_requires_original_seal_and_pins_the_first_eligible_forecast(service):
    now = datetime.now(UTC)
    expiry = now + timedelta(days=1)
    fixture, artifact = uuid4().hex, uuid4().hex
    cutoff = (now - timedelta(hours=4)).isoformat()
    arms = {
        "joint_early_calibration": {"corners": [0.3, 0.7]},
        "deep_selected": {"corners": [0.2, 0.8]},
    }
    core = {
        "fixture": fixture,
        "artifact": artifact,
        "cutoff": cutoff,
        "probabilities": arms,
    }
    seal = {
        "protocol": PROTOCOL,
        "targets": ["corners"],
        "signature": digest([artifact, cutoff, ["corners"], arms]),
    }
    with service.sessions.begin() as db:
        for key, stamp in (
            ("first", seal),
            ("second", seal),
            ("altered", seal | {"signature": "bad"}),
        ):
            preserve(
                db,
                f"{fixture}:{key}",
                artifact,
                "unified_shadow_forecast",
                "eng_pl",
                now - timedelta(hours=3),
                expiry,
                core | {"deep_seal": stamp},
            )
        first = db.get(StatPalObservationRow, f"{fixture}:first")
        second = db.get(StatPalObservationRow, f"{fixture}:second")
        altered = db.get(StatPalObservationRow, f"{fixture}:altered")
        assert not settle_deep(db, altered, now.date(), {"corners": 1}, now)
        assert settle_deep(db, first, now.date(), {"corners": 1}, now)
        assert not settle_deep(db, first, now.date(), {"corners": 1}, now)
        assert not settle_deep(db, second, now.date(), {"corners": 0}, now)
        settled = db.get(StatPalObservationRow, digest([PROTOCOL, fixture, expiry.isoformat()]))
        if not settled:
            pytest.fail("Expected one settlement linked to the original shadow")
        assert settled.work == first.key and settled.scope == DEEP_SETTLEMENT
