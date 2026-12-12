"""Authorize and run the bounded TASK-022.1 teaching and experiment reviews."""

import argparse
import asyncio
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from sqlalchemy.orm import Session, sessionmaker
from task021_review import (
    INSTRUCTION,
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
from agentcore.domains.football.statpal_catalog import dictionary
from agentcore.domains.football.statpal_store import StatPalObservationRow
from agentcore.local.cli import local_settings
from agentcore.local.control import replace_private
from agentcore.local.premium_program import confirm
from agentcore.local.service import database_for
from agentcore.platform.events import EventKind, record
from agentcore.platform.intelligence_transfer import key_binding
from agentcore.platform.models import PlatformEventRow
from agentcore.providers.openrouter_premium import PROVIDER, OpenRouterPremium, parse_route, wire
from agentcore.providers.premium_budget import (
    DEEP_TEACHER_CAP,
    DEEP_TEACHER_EXPERIMENT,
    DEEP_TEACHER_ORDERS,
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

ROOT = Path(".agentcore/task0221/premium")
GRANT = "premium:task-022-1-grant"
REVIEW_ROOT = "premium:task-022-1-result"
ROUTES = {
    "openai": ("openai/gpt-6.2-astra", "openai"),
    "google": ("google/gemini-4-neon", "google-vertex/global"),
    "anthropic": ("anthropic/claude-opus-5.5", "google-vertex/global"),
}


@dataclass(frozen=True)
class Step:
    scope: Scope
    reviewer: str
    objective: str
    prerequisite: str = ""
    feedback: str = ""


STEPS = {
    "goals-method": Step(
        "statistics",
        "openai",
        "Derive an identifiable joint score correction for result, both teams scoring, and total "
        "and half-specific goals. Specify alternatives to a draw-only tilt, regularized fitting, "
        "chronological league pooling, and the smallest decisive falsification experiment.",
    ),
    "counts-method": Step(
        "statistics",
        "google",
        "Propose coherent corner, card, shot, and on-target count recalibration with emphasis on "
        "tail errors. Give the exact conditional distribution or joint reweighting objective, "
        "identifiability requirements, and a test that separates biased means from tail shape.",
    ),
    "context-method": Step(
        "architecture",
        "anthropic",
        "Find one useful contextual feature interaction and one reliable null control. Specify "
        "time availability, missingness, reproducible feature attribution, and evidence needed "
        "to assess availability, referees, or other football-specific context without leakage.",
    ),
    "goals-feedback": Step(
        "statistics",
        "google",
        "Review the local coherent goal experiment, diagnose its gains and regressions, and "
        "propose one executable revision. Give a mathematical change and a stopping criterion.",
        "goals-method",
        "goals",
    ),
    "counts-feedback": Step(
        "statistics",
        "openai",
        "Use the measured count errors and tail scores to refine the tested method. Separate "
        "changes in joint intensity and conditional conversion. Specify a bounded algorithm "
        "and a falsification threshold for both coverage and tails.",
        "counts-method",
        "counts",
    ),
    "context-feedback": Step(
        "statistics",
        "anthropic",
        "Review the measured context ablation and feasible next change. Decide how to distinguish "
        "real gain from missingness or provider proxies, and specify a variance-aware audit.",
        "context-method",
        "context",
    ),
    "calibration-review": Step(
        "independent",
        "google",
        "Audit measures used to select categories and preserve joint coherence. Diagnose any "
        "conditioning, calibration or target-selection error, and provide a decisive check.",
        "",
        "selection",
    ),
    "lifecycle-review": Step(
        "architecture",
        "openai",
        "Review the measured learning cycle. Specify how new labels can change a candidate without "
        "invalidating frozen tests or creating repeated fits, and give a concrete failure replay.",
        "",
        "selection",
    ),
    "independent-review": Step(
        "independent",
        "anthropic",
        "Independently challenge the implemented changes against the measured strongest "
        "comparators and selection procedure. Identify conflicts, evidence gaps and an "
        "operationally feasible prospective rejection criterion for each proposed advance.",
        "",
        "independent",
    ),
}


class Measurement(Contract):
    target: Literal[
        "result",
        "both_score",
        "total_goals",
        "first_half_goals",
        "second_half_goals",
        "corners",
        "yellow_cards",
        "red_cards",
        "shots",
        "shots_on_target",
        "fouls",
    ]
    fixtures: int = Field(ge=40, le=100_000)
    threshold: int | None = Field(default=None, ge=1, le=60, exclude_if=lambda value: value is None)
    recipe: Literal["joint_tail", "anchored_goals", "conditional_shots", "rest_context"]
    baseline_loss: float = Field(ge=0, le=100)
    candidate_loss: float = Field(ge=0, le=100)
    baseline_bias: float | None = Field(ge=-100, le=100)
    candidate_bias: float | None = Field(ge=-100, le=100)
    threshold_brier_delta: float = Field(ge=-1, le=1)


class Feedback(Contract):
    stage: Literal["development_archive", "synthetic_control", "sealed_prospective"]
    method: Literal["joint_exponential_tilt", "penalized_tail_tilt", "context_ablation"]
    measurements: list[Measurement] = Field(min_length=1, max_length=8)
    limitations: list[
        Literal[
            "exposed_archive",
            "confirmed_absence_unverified",
            "no_independent_outcomes",
            "insufficient_context_placebo",
        ]
    ] = Field(default_factory=list, max_length=4)


GOAL_EVENTS = (
    ("result", None),
    ("both_score", 1),
    ("total_goals", 3),
    ("total_goals", 4),
    ("first_half_goals", 2),
    ("second_half_goals", 2),
)
COUNT_EVENTS = (
    ("corners", 12),
    ("corners", 14),
    ("yellow_cards", 5),
    ("red_cards", 1),
    ("shots", 25),
    ("shots_on_target", 10),
    ("shots_on_target", 12),
    ("fouls", 24),
)


def save_feedback(db: Session, artifact: str, scope: str, now: datetime) -> int:
    observation = db.get(StatPalObservationRow, artifact)
    if (
        observation is None
        or observation.scope != "unified_model"
        or not observation.retain_until
        or not observation.retrieved_at <= now < observation.retain_until
    ):
        raise BudgetRejected("eligible_local_experiment_unavailable")
    report = dictionary(observation.payload.get("report"))
    findings = dictionary(report.get("deep_comparison")).get("metrics")
    if not isinstance(findings, list):
        raise BudgetRejected("eligible_local_experiment_unavailable")
    index = {
        (row.get("target"), row.get("threshold"), row.get("arm")): row
        for row in findings
        if isinstance(row, dict) and row.get("common_population")
    }
    stage_limits: list[
        Literal[
            "exposed_archive",
            "confirmed_absence_unverified",
            "no_independent_outcomes",
            "insufficient_context_placebo",
        ]
    ] = ["exposed_archive", "no_independent_outcomes"]
    method: Literal["joint_exponential_tilt", "penalized_tail_tilt", "context_ablation"]
    if scope == "counts":
        events, candidate = COUNT_EVENTS, "deep_tail"
        method = "penalized_tail_tilt"
    elif scope == "context":
        events, candidate = GOAL_EVENTS, "deep_goals_context"
        method = "context_ablation"
        stage_limits.append("confirmed_absence_unverified")
        if not any(
            (target, level, "deep_goals_context_placebo") in index for target, level in events
        ):
            stage_limits.append("insufficient_context_placebo")
    elif scope == "independent":
        events = GOAL_EVENTS[:3] + (
            ("corners", 12),
            ("yellow_cards", 5),
            ("shots", 25),
            ("shots_on_target", 10),
            ("shots_on_target", 12),
        )
        candidate = "deep_tail"
        method = "joint_exponential_tilt"
    else:
        events = GOAL_EVENTS if scope == "goals" else GOAL_EVENTS[:3] + COUNT_EVENTS[:5]
        candidate = "deep_tail"
        method = "joint_exponential_tilt"
    baseline = "deep_tail" if scope == "context" else "joint"
    measurements = []
    for target, level in events:
        old = index.get((target, level, baseline))
        recipe: Literal["joint_tail", "anchored_goals", "conditional_shots", "rest_context"]
        recipe = "rest_context" if scope == "context" else "joint_tail"
        arm = candidate
        if scope == "independent":
            if target in {"result", "both_score", "total_goals"}:
                arm, recipe = "deep_goals_anchored", "anchored_goals"
            elif target in {"shots", "shots_on_target"}:
                arm, recipe = "deep_shots_two_stage", "conditional_shots"
        new = index.get((target, level, arm))
        if not old or not new or old.get("n") != new.get("n") or int(old["n"]) < 40:
            continue
        measurements.append(
            Measurement.model_validate(
                {
                    "target": target,
                    "recipe": recipe,
                    "threshold": level,
                    "fixtures": old["n"],
                    "baseline_loss": old["log_loss"],
                    "candidate_loss": new["log_loss"],
                    "baseline_bias": old["bias"],
                    "candidate_bias": new["bias"],
                    "threshold_brier_delta": float(new["brier"]) - float(old["brier"]),
                }
            )
        )
    if not measurements:
        raise BudgetRejected("insufficient_paired_feedback")
    feedback = Feedback(
        stage="development_archive",
        method=method,
        measurements=measurements,
        limitations=stage_limits,
    )
    replace_private(ROOT / f"{scope}-feedback.json", feedback.model_dump_json().encode())
    return len(measurements)


def packet(slot: str) -> PremiumResearch:
    step = STEPS[slot]
    evidence: Payload = {
        "owner_diagnostics": (
            "Known diagnostic samples: result accuracy 7/16 and 1/5 on two days, shots on "
            "target signed bias -2.6096, corners signed bias -2.1431, weak shots-on-target "
            "events near 10 to 12 and high corner thresholds. These dates have been exposed."
        ),
        "existing_forecasts": (
            "Immutable forecasts include a score grid, rolling counts, adaptive v4, a calibrated "
            "result candidate, and a unified conditional simulation that keeps side totals, halves "
            "and shots on target within shots. A point-in-time local replay supports other targets."
        ),
        "experiment_boundary": (
            "Fit and selection use chronological splits. Assess comparable outcomes strictly "
            "on the same fixtures. Use date-block paired uncertainty, simple strong baselines "
            "and new sealed prospective records. A selection threshold is not a promotion."
        ),
        "context_boundary": (
            "Local pre-match feature availability is explicit. Missing confirmed lineups, "
            "limited provider definitions and low-support cohorts require explicit handling. "
            "Post-match observations can only be labels or historical evidence for later matches."
        ),
    }
    if step.feedback:
        evidence["local_measurement"] = "0" * 3500
    fields: Payload = {
        name: {"type": "string"}
        for name in Review.model_fields
        if name not in {"evidence", "verdict"}
    }
    fields["evidence"] = {"type": "array", "items": {"type": "string", "enum": sorted(evidence)}}
    fields["verdict"] = {"type": "string", "enum": ["testable", "blocked", "insufficient_evidence"]}
    return PremiumResearch(
        task=f"task-022-1-{slot}",
        agent="intelligence_transfer",
        kind={
            "statistics": "statistical_investigation",
            "architecture": "architecture_review",
            "independent": "independent_review",
        }[step.scope],
        objective=step.objective,
        evidence=evidence,
        deliverable=(
            "Give a concrete defect, an implementable algorithm or refinement, the mathematical "
            "contract, paired tests and a rejection rule. Focus on one to three changes. "
            "Use only the supplied evidence; separate synthetic and measured observations."
        ),
        schema_={
            "type": "object",
            "properties": fields,
            "required": sorted(fields),
            "additionalProperties": False,
        },
        justification="Authorized isolated teacher work tied to controlled local experiments.",
        provider=PROVIDER,
        model=ROUTES[step.reviewer][0],
        output_cap=4000,
        reasoning_cap=8000,
        externally_permitted=True,
    )


def result_key(slot: str) -> str:
    return f"{REVIEW_ROOT}:{slot}"


def request_for(db: Session, order: Order) -> PremiumResearch:
    assert order.slot is not None
    step = STEPS[order.slot]
    if step.prerequisite and not db.get(PlatformEventRow, result_key(step.prerequisite)):
        raise BudgetRejected("validated_prior_review_missing")
    if not step.feedback:
        return order.packet
    try:
        accepted = Feedback.model_validate_json(
            read_private_bytes(ROOT / f"{step.feedback}-feedback.json", 3500)
        )
    except (OSError, ValueError):
        raise BudgetRejected("approved_aggregate_feedback_missing") from None
    return order.packet.model_copy(
        update={
            "evidence": order.packet.evidence
            | {"local_measurement": accepted.model_dump(mode="json")}
        }
    )


def verify(db: Session, plan: Plan, key: SecretStr) -> None:
    if db.get(PlatformEventRow, STOP):
        raise BudgetRejected("emergency_stop")
    grant = db.get(PlatformEventRow, GRANT)
    if (
        not grant
        or grant.data.get("plan") != plan.fingerprint()
        or grant.data.get("key_binding") != key_binding(key.get_secret_value())
        or plan.expires <= datetime.now(UTC)
    ):
        raise BudgetRejected("task0221_local_owner_authorization_required")
    if plan.maximum > min(DEEP_TEACHER_CAP, plan.account_balance):
        raise BudgetRejected("task0221_owner_limit_exceeded")


PROGRAM = ReviewProgram(
    DEEP_TEACHER_EXPERIMENT,
    ROOT,
    INSTRUCTION,
    "deep_teacher_result",
    verify,
    result_key,
    request_for,
)


async def prepare(
    adapter: OpenRouterPremium, sessions: sessionmaker[Session], key: SecretStr
) -> None:
    catalog, endpoints, (account, balance) = await asyncio.gather(
        adapter.model_catalog(), adapter.zdr_catalog(), metadata(adapter, key)
    )
    now = datetime.now(UTC)
    models = {item["id"]: item for item in catalog["data"]}
    orders = []
    for slot in DEEP_TEACHER_ORDERS:
        step = STEPS[slot]
        route = parse_route(endpoints, *ROUTES[step.reviewer], now)
        allowed = (models.get(route.model, {}).get("reasoning") or {}).get("supported_efforts", [])
        effort: Literal["low", "medium"] = "medium" if "medium" in allowed else "low"
        if effort not in allowed:
            raise BudgetRejected("reasoning_effort_unverified")
        request = packet(slot)
        if request.output_cap + request.reasoning_cap > route.max_completion_tokens:
            request = packet(slot).model_copy(
                update={"reasoning_cap": max(0, route.max_completion_tokens - request.output_cap)}
            )
        wire(request, route, effort, instruction=INSTRUCTION)
        orders.append(
            Order(
                scope=step.scope,
                slot=slot,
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
        account_balance=min(DEEP_TEACHER_CAP, balance, account.remaining_usd),
        orders=tuple(orders),
    )
    provider_guard(account, balance, plan.maximum)
    if plan.maximum > plan.account_balance:
        raise BudgetRejected("task0221_owner_limit_exceeded")
    with sessions.begin() as db:
        lock(db)
        if db.get(PlatformEventRow, GRANT):
            raise BudgetRejected("task0221_grant_already_recorded")
        financial_guard(db, account, balance, plan.maximum)
        previous = db.get(PlatformEventRow, "premium:task-022-grant")
        spent, held = cost_totals(financial_rows(db, "reservation", RECONSTRUCTION_EXPERIMENT))
        prior_left = Decimal(str(previous.data["maximum_usd"])) - spent - held if previous else 0
        replace_private(ROOT / "plan.json", plan.model_dump_json(indent=2).encode())
    print(
        json.dumps(
            plan.outline()
            | {
                "account_usd": str(balance),
                "premium_key_remaining_usd": str(account.remaining_usd),
                "previous_plan_remaining_usd": str(max(prior_left, 0)),
            },
            indent=2,
        )
    )


async def approve(
    adapter: OpenRouterPremium, sessions: sessionmaker[Session], plan: Plan, key: SecretStr
) -> None:
    account, balance = await metadata(adapter, key)
    now = datetime.now(UTC)
    provider_guard(account, balance, plan.maximum)
    if now >= plan.expires or plan.maximum > min(DEEP_TEACHER_CAP, plan.account_balance):
        raise BudgetRejected("task0221_owner_limit_exceeded")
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
                "entry": "deep_teacher_grant",
                "experiment": DEEP_TEACHER_EXPERIMENT,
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
    aggregate = commands.add_parser("feedback")
    aggregate.add_argument(
        "scope", choices=("goals", "counts", "context", "selection", "independent")
    )
    aggregate.add_argument("artifact")
    owner = commands.add_parser("approve")
    owner.add_argument("plan_id")
    owner.add_argument("--macos-owner", action="store_true")
    commands.add_parser("run").add_argument("slot", choices=DEEP_TEACHER_ORDERS)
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
        if args.action == "feedback":
            with sessions() as db:
                count = save_feedback(db, args.artifact, args.scope, datetime.now(UTC))
                print(f"Recorded {count} paired aggregate measurements.")
            return
        plan = Plan.model_validate_json(read_private_bytes(ROOT / "plan.json", 360_000))
        if args.action == "approve":
            confirm(plan, args.plan_id, settings, macos_owner=args.macos_owner)
            asyncio.run(approve(adapter, sessions, plan, key))
            print("TASK-022.1 teacher program authorized.")
        elif args.action == "run":
            asyncio.run(dispatch(adapter, sessions, plan, key, args.slot, program=PROGRAM))
        else:
            with sessions() as db:
                spent, held = cost_totals(
                    financial_rows(db, "reservation", DEEP_TEACHER_EXPERIMENT)
                )
                print(
                    json.dumps(
                        {
                            "authorized": bool(db.get(PlatformEventRow, GRANT)),
                            "maximum_usd": str(plan.maximum),
                            "spent_usd": str(spent),
                            "held_usd": str(held),
                            "validated": [
                                name
                                for name in DEEP_TEACHER_ORDERS
                                if db.get(PlatformEventRow, result_key(name))
                            ],
                        },
                        indent=2,
                    )
                )
    except (OSError, ValueError, BudgetRejected) as error:
        raise SystemExit(
            error.reason if isinstance(error, BudgetRejected) else "task0221_input_unavailable"
        ) from None
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
