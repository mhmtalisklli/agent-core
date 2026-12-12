"""Price and execute the separately authorized football intelligence teacher reviews."""

import argparse
import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from sqlalchemy.orm import Session, sessionmaker
from task021_review import (
    INSTRUCTION,
    SCOPES,
    Order,
    Plan,
    Review,
    ReviewProgram,
    Scope,
    dispatch,
    financial_guard,
    metadata,
    provider_guard,
)

from agentcore.contracts import Contract, Payload
from agentcore.local.cli import local_settings
from agentcore.local.control import replace_private
from agentcore.local.premium_program import confirm
from agentcore.local.service import database_for
from agentcore.platform.events import EventKind, record
from agentcore.platform.intelligence_transfer import key_binding
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.openrouter_premium import PROVIDER, OpenRouterPremium, parse_route, wire
from agentcore.providers.premium_budget import (
    RECONSTRUCTION_EXPERIMENT,
    STOP,
    BudgetRejected,
    PremiumResearch,
    cost_totals,
    financial_rows,
    lock,
    quote,
)
from agentcore.security.secret_files import read_private_bytes

ROOT = Path(".agentcore/task022/premium")
GRANT = "premium:task-022-grant"
CLOSED = "premium:task-022-closed"
MODEL_ROUTES = {
    "architecture": ("openai/gpt-6.2-astra", "openai"),
    "statistics": ("google/gemini-4-neon", "google-vertex/global"),
    "independent": ("anthropic/claude-opus-5.5", "google-vertex/global"),
}
OBJECTIVES = {
    "architecture": (
        "Identify the highest leverage learning-loop change after the observed execution fix. "
        "Specify one durable hypothesis-to-shadow workflow and a failure test that distinguishes "
        "a measured improvement from mere job completion."
    ),
    "statistics": (
        "Propose one compact, falsifiable statistical correction for biased or overconfident "
        "goal and shot forecasts. Compare structurally coherent shared-count alternatives, "
        "specify a likelihood, temporal fit, paired test and concrete rejection criterion. "
        "Explain how recent player absence can enter only when available pre-kickoff."
    ),
    "independent": (
        "Review the retained teacher findings and the actual local comparative experiment. "
        "Find one decisive flaw or confirm a narrowly scoped shadow recommendation. Require "
        "fresh prospective validation and distinguish sampling uncertainty from nominal gains."
    ),
}


def packet(scope: Scope) -> PremiumResearch:
    # Owner-supplied aggregate observations, local system states, methodology and synthetic cases.
    # No fixture rows, conversation content or licensed provider measurements leave the host.
    evidence: Payload = {
        "incident": (
            "A scheduled workflow was claimed 160 s after submission. Host sleep parked execution "
            "for 993 s. The wall deadline preempted independent verification after the successful "
            "research step reported 5.182 s of active duration. The archived prediction was intact."
        ),
        "recovery": (
            "The unaudited historical recovery admitted 17 immutable pre-match predictions, "
            "scored 16 and preserved one unresolved result. Diagnostic findings and production "
            "scorecards are kept separate."
        ),
        "owner_report": (
            "On five independently verified fixtures the adaptive model and reference had "
            "20% result accuracy. Reported MAE goal 1.53, corners 2.65, yellow cards 0.96, "
            "red cards 0.11, shots 5.04 and shots on target 3.10. Five is a diagnostic sample."
        ),
        "current_methods": (
            "An immutable forecast contains reference and adaptive score grids and chronological "
            "count heads. A local coherent experimental model conditions totals, sides and halves "
            "and bounds shots on target by total shots. Each experiment uses pre-match time gates, "
            "matched coverage and a separate researcher, and promotion needs owner approval."
        ),
        "license_and_cutoff": (
            "Raw source material and trial-derived model artifacts remain on the local host. "
            "Archived event knowledge and prospective retrieved information are distinct. "
            "A frozen result or performance table cannot be reused as a fresh test set."
        ),
        "synthetic_example": (
            "In a simulated cohort the frozen means for shots and shots on target are 25 and 11, "
            "and the observed counts are 24 and 6. Lowering the expected shots is a separate "
            "hypothesis from lower conversion and neither proves a tactical cause."
        ),
    }
    if scope == "independent":
        evidence.update(
            architecture_review="x" * 1000,
            statistical_review="x" * 1000,
            implemented_experiment="x" * 1600,
        )
    fields: Payload = {
        key: {"type": "string"} for key in Review.model_fields if key not in {"evidence", "verdict"}
    }
    fields["evidence"] = {"type": "array", "items": {"type": "string", "enum": sorted(evidence)}}
    fields["verdict"] = {"type": "string", "enum": ["testable", "blocked", "insufficient_evidence"]}
    return PremiumResearch(
        task=f"task-022-{scope}",
        agent="intelligence_transfer",
        kind={
            "architecture": "architecture_review",
            "statistics": "statistical_investigation",
            "independent": "independent_review",
        }[scope],
        objective=OBJECTIVES[scope],
        evidence=evidence,
        deliverable=(
            "One specific defect, design change, mathematical contract, a controlled experiment, "
            "and a decisive risk or rejection rule. Cite evidence labels. About 750 words at most."
        ),
        schema_={
            "type": "object",
            "properties": fields,
            "required": sorted(fields),
            "additionalProperties": False,
        },
        justification="Explicitly bounded local teacher review tied to measurable implementation.",
        provider=PROVIDER,
        model=MODEL_ROUTES[scope][0],
        output_cap=3200,
        reasoning_cap=4300,
        externally_permitted=True,
    )


class ImplementationSummary(Contract):
    candidate: Literal["competition_result_shrinkage_v1"]
    sample_kind: Literal["historical_diagnostic", "fresh_prospective"]
    calibration_n: int = Field(ge=1)
    test_n: int = Field(ge=1)
    baseline_log_loss: float = Field(ge=0, allow_inf_nan=False)
    candidate_log_loss: float = Field(ge=0, allow_inf_nan=False)
    baseline_brier: float = Field(ge=0, le=2, allow_inf_nan=False)
    candidate_brier: float = Field(ge=0, le=2, allow_inf_nan=False)
    shot_test_n: int = Field(ge=1)
    shot_baseline_log_loss: float = Field(ge=0, allow_inf_nan=False)
    shot_beta_binomial_log_loss: float = Field(ge=0, allow_inf_nan=False)
    shot_thinning_log_loss: float = Field(ge=0, allow_inf_nan=False)


def result_key(scope: str) -> str:
    return f"premium:task-022-result:{scope}"


def verify(db: Session, plan: Plan, key: SecretStr) -> None:
    if db.get(PlatformEventRow, STOP):
        raise BudgetRejected("emergency_stop")
    grant = db.get(PlatformEventRow, GRANT)
    if (
        not grant
        or grant.data.get("plan") != plan.fingerprint()
        or grant.data.get("key_binding") != key_binding(key.get_secret_value())
        or plan.expires <= datetime.now(UTC)
        or db.get(PlatformEventRow, CLOSED)
    ):
        raise BudgetRejected("task022_local_owner_authorization_required")
    if plan.maximum > plan.account_balance:
        raise BudgetRejected("task022_owner_limit_exceeded")


def request_for(db: Session, order: Order) -> PremiumResearch:
    if order.scope != "independent":
        return order.packet
    evidence = dict(order.packet.evidence)
    for scope, label in (
        ("architecture", "architecture_review"),
        ("statistics", "statistical_review"),
    ):
        if not (saved := db.get(PlatformEventRow, result_key(scope))):
            raise BudgetRejected("validated_prior_review_missing")
        review = Review.model_validate(saved.data["review"])
        evidence[label] = review.design.encode("ascii", "ignore").decode()[:850]
    summary = ImplementationSummary.model_validate_json(
        read_private_bytes(ROOT / "approved-experiment-summary.json", 1600)
    )
    evidence["implemented_experiment"] = summary.model_dump(mode="json")
    return order.packet.model_copy(update={"evidence": evidence})


PROGRAM = ReviewProgram(
    RECONSTRUCTION_EXPERIMENT,
    ROOT,
    INSTRUCTION,
    "reconstruction_result",
    verify,
    result_key,
    request_for,
)


async def prepare(
    adapter: OpenRouterPremium, sessions: sessionmaker[Session], key: SecretStr
) -> None:
    models, routes, (account, balance) = await asyncio.gather(
        adapter.model_catalog(), adapter.zdr_catalog(), metadata(adapter, key)
    )
    now = datetime.now(UTC)
    orders = []
    for scope in SCOPES:
        request = packet(scope)
        route = parse_route(routes, *MODEL_ROUTES[scope], now)
        model = next((item for item in models["data"] if item.get("id") == route.model), {})
        efforts = (model.get("reasoning") or {}).get("supported_efforts") or []
        effort: Literal["low", "medium"] = "low" if "low" in efforts else "medium"
        if effort not in efforts:
            raise BudgetRejected("reasoning_effort_unverified")
        wire(request, route, effort, instruction=INSTRUCTION)
        orders.append(
            Order(
                scope=scope,
                route=route,
                effort=effort,
                packet=request,
                maximum_usd=quote(request, route.pricing(), now).maximum_usd,
            )
        )
    if account.remaining_usd is None:
        raise BudgetRejected("provider_budget_unverified")
    plan = Plan(
        expires=now + timedelta(hours=24),
        account_balance=min(balance, account.remaining_usd),
        orders=tuple(orders),
    )
    provider_guard(account, balance, plan.maximum)
    if plan.maximum > plan.account_balance:
        raise BudgetRejected("task022_owner_limit_exceeded")
    with sessions.begin() as db:
        lock(db)
        if db.get(PlatformEventRow, GRANT):
            raise BudgetRejected("task022_grant_already_recorded")
        financial_guard(db, account, balance, plan.maximum)
        replace_private(ROOT / "plan.json", plan.model_dump_json(indent=2).encode())
    print(
        json.dumps(
            plan.outline()
            | {
                "account_balance_usd": str(balance),
                "key_remaining_usd": str(account.remaining_usd),
            },
            indent=2,
        )
    )


async def approve(
    plan: Plan, adapter: OpenRouterPremium, sessions: sessionmaker[Session], key: SecretStr
) -> None:
    account, balance = await metadata(adapter, key)
    provider_guard(account, balance, plan.maximum)
    now = datetime.now(UTC)
    if plan.expires <= now or plan.maximum > plan.account_balance:
        raise BudgetRejected("task022_review_plan_outside_limits")
    with sessions.begin() as db:
        lock(db)
        financial_guard(db, account, balance, plan.maximum)
        if db.get(PlatformEventRow, GRANT):
            verify(db, plan, key)
            return
        record(
            db,
            GRANT,
            EventKind.PREMIUM,
            "local-operator",
            now,
            {
                "entry": "reconstruction_grant",
                "experiment": RECONSTRUCTION_EXPERIMENT,
                "plan": plan.fingerprint(),
                "key_binding": key_binding(key.get_secret_value()),
                "maximum_usd": str(plan.maximum),
                "expires": plan.expires.isoformat(),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("plan")
    commands.add_parser("status")
    confirmation = commands.add_parser("approve")
    confirmation.add_argument("plan_id")
    confirmation.add_argument("--macos-owner", action="store_true")
    commands.add_parser("run").add_argument("scope", choices=SCOPES)
    args = parser.parse_args()
    settings = local_settings(owner=True)
    engine = database_for(settings)
    sessions = sessionmaker(engine)
    adapter = OpenRouterPremium(Path(".agentcore/model-keys/openrouter-premium"))
    try:
        key = adapter.credential()
        if args.action == "plan":
            asyncio.run(prepare(adapter, sessions, key))
            return
        plan = Plan.model_validate_json(read_private_bytes(ROOT / "plan.json", 220_000))
        if args.action == "approve":
            confirm(plan, args.plan_id, settings, macos_owner=args.macos_owner)
            asyncio.run(approve(plan, adapter, sessions, key))
            print("TASK-022 teacher plan authorized.")
        elif args.action == "run":
            asyncio.run(dispatch(adapter, sessions, plan, key, args.scope, program=PROGRAM))
        else:
            with sessions() as db:
                spent, held = cost_totals(
                    financial_rows(db, "reservation", RECONSTRUCTION_EXPERIMENT)
                )
                print(
                    json.dumps(
                        {
                            "authorized": bool(db.get(PlatformEventRow, GRANT)),
                            "spent_usd": str(spent),
                            "held_usd": str(held),
                            "maximum_usd": str(plan.maximum),
                            "validated": [
                                name
                                for name in SCOPES
                                if db.get(PlatformEventRow, result_key(name))
                            ],
                        },
                        indent=2,
                    )
                )
    except (OSError, ValueError, BudgetRejected) as error:
        raise SystemExit(
            error.reason if isinstance(error, BudgetRejected) else "task022_input_unavailable"
        ) from None
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
