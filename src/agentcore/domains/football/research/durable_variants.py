"""Relearn prior research methods on durable evidence, then use the existing admission gate."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from statistics import mean, median

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.calendar_pressure import ARCHIVE_LAG, Calendar
from agentcore.domains.football.research.coherent_calibration import Case
from agentcore.domains.football.research.coherent_calibration import fit as fit_tilt
from agentcore.domains.football.research.context_decision import log_loss
from agentcore.domains.football.research.context_model import (
    GOALS,
    Artifact,
    Law,
    Shift,
    fingerprint,
)
from agentcore.domains.football.research.context_training import (
    ARTIFACT,
    STUDY,
    Example,
    examples,
    goal_offsets,
    points,
    predictors,
    splits,
    train,
)
from agentcore.domains.football.research.events import Registry, project_goals
from agentcore.domains.football.research.factor_discovery import (
    previous_proposals,
    validated_factors,
)
from agentcore.domains.football.research.factor_registry import DiscoveredFactor
from agentcore.domains.football.research.models import rates
from agentcore.domains.football.research.result_calibration import Vector, fit_offsets
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.unified_model import TrainingRow

MANIFEST = "durable_method_study"
PROTOCOL = "durable-methods-v1"


def result_shift(rows: list[tuple[Example, Law]], registry: Registry) -> dict[str, Shift]:
    batches = defaultdict(list)
    for row, law in rows:
        p = project_goals(law.goal_matrix(), registry.goals())["result"]
        batches[row.item.competition].append((p, row.outcome["result"]))

    def tune(entries: list[tuple[list[float], int]], center: Vector, ridge: int) -> Vector:
        probabilities, actual = zip(*entries, strict=True)
        return fit_offsets(list(probabilities), list(actual), center, ridge)

    pooled = tune([pair for league in batches.values() for pair in league], (0.0, 0.0, 0.0), 18)

    def transform(offset: tuple[float, float, float]) -> Shift:
        return offset[0] - offset[2], offset[1] - offset[2], 0.0, 0.0, 0.0

    return {"": transform(pooled)} | {
        league: transform(tune(batch, pooled, 24))
        for league, batch in batches.items()
        if len(batch) >= 40
    }


def coherent_shift(rows: list[tuple[Example, Law]]) -> dict[str, Shift]:
    reference = []
    # Deterministic score-grid quantiles remove variation from random retraining.
    quantiles = (np.arange(128) + 0.5) / 128
    for row, law in rows:
        matrix = np.array(law.goal_matrix())
        samples = np.searchsorted(np.cumsum(matrix.ravel()), quantiles)
        home, away = np.divmod(samples, matrix.shape[1])
        reference.append(
            Case(
                TrainingRow(
                    identity(row.item),
                    row.item.source_date,
                    row.item.competition,
                    predictors(row.feature, row.pressure),
                    row.outcome,
                    rates(row.feature),
                ),
                {
                    "result": np.where(home > away, 0, np.where(home == away, 1, 2)),
                    "total_goals": home + away,
                    "both_score": ((home > 0) & (away > 0)).astype(np.int64),
                },
            )
        )
    # Reweight the full joint support without a halftime term that could not be
    # verified for all rows. Both half distributions still derive from that grid.
    model = fit_tilt(reference, "goals", "no_halves")
    if not model:
        return {}
    win, draw, location, both, tail = model.coefficients
    return {"": (win, draw, location, both, tail)}


def law_for(artifact: Artifact, example: Example) -> Law:
    return artifact.predict(
        example.item.competition,
        predictors(example.feature, example.pressure),
        goal_offsets(example.feature),
    )


def measured(
    base: Artifact,
    model: Artifact,
    test: Sequence[Example],
    registry: Registry,
) -> Payload:
    gaps: dict[str, list[float]] = defaultdict(list)
    for row in test:
        observed = row.outcome
        old = law_for(base, row).project(registry)[1]
        new = law_for(model, row).project(registry)[1]
        for target in GOALS:
            if target in observed:
                gaps[target].append(
                    log_loss(new[target], observed[target])
                    - log_loss(old[target], observed[target])
                )
    return {
        target: {"paired": len(delta), "log_loss_delta": mean(delta)}
        for target, delta in gaps.items()
    }


def eligible_factors(
    db: Session,
    rows: list[Example],
    now: datetime,
) -> tuple[DiscoveredFactor, ...]:
    proposals = previous_proposals(db, now, frozenset())
    formulas = {
        factor.identifier: factor
        for factor in [
            *validated_factors(db, now),
            *(factor for options in proposals.values() for factor in options),
        ]
    }
    inputs = [predictors(row.feature, row.pressure) for row in rows]
    result = []
    for factor in formulas.values():
        applicable = [row for row in inputs if factor.left in row and factor.right in row]
        if len(applicable) < 100:
            continue
        bound = factor.right if factor.operation == "conditional" else factor.left
        # Relearn thresholds on eligible evidence. Do not import restricted fitted values.
        result.append(
            factor.model_copy(update={"threshold": median(row[bound] for row in applicable)})
        )
    return tuple(result)


def historical_pass(metrics: Payload) -> bool:
    comparisons = [
        (name, float(delta))
        for name, measure in metrics.items()
        if isinstance(measure, dict)
        and isinstance(delta := measure.get("log_loss_delta"), (int, float))
        and type(measure.get("paired")) is int
        and int(str(measure["paired"])) >= 40
    ]
    return (
        bool(comparisons)
        and max(delta for _, delta in comparisons) <= 0.025
        and mean(delta for _, delta in comparisons) < 0
        and len(comparisons) == len(metrics)
    )


def build_variants(
    template: Artifact,
    history: list[Example],
    tuning: list[Example],
    registry: Registry,
    factors: tuple[DiscoveredFactor, ...] = (),
) -> dict[str, Artifact]:
    def baseline(rows: list[Example]) -> Artifact:
        return template.model_copy(
            update={
                "heads": train(points(rows, context=True)),
                "shares": splits(rows),
                "training_through": rows[-1].cutoff,
            }
        )

    base = baseline(history)
    pairs = [(row, law_for(base, row)) for row in tuning]
    output: dict[str, Artifact] = {"reference": base}
    if factors:
        output["factor-discovery"] = base.model_copy(
            update={
                "recipe": "factor-discovery",
                "factors": factors,
                "heads": train(points(history, context=True, factors=factors)),
            }
        )
    correction: dict[str, Callable[[], dict[str, Shift]]] = {
        "result-shrinkage": lambda: result_shift(pairs, registry),
        "coherent-calibration": lambda: coherent_shift(pairs),
    }
    for method, fit in correction.items():
        if terms := fit():
            output[method] = base.model_copy(
                update={
                    "recipe": method,
                    "goal_calibration": terms,
                    "training_through": tuning[-1].cutoff,
                }
            )
    rolling = [row for row in history if row.cutoff > history[-1].cutoff - timedelta(days=365)]
    if len(rolling) >= 300:
        output["rolling-365"] = baseline(rolling).model_copy(update={"recipe": "rolling-365"})
    return output


def stage_goal_variants(
    db: Session,
    source: Artifact,
    fixtures: Mapping[str, list[Fixture]],
    versions: list[tuple[datetime, Fixture]],
    now: datetime,
    registry: Registry,
) -> list[Payload]:
    key = f"context-methods:{fingerprint((PROTOCOL, source.dataset))}"
    if previous := db.get(ResearchRow, key):
        reports = previous.data.get("methods")
        return (
            [row for row in reports if isinstance(row, dict)] if isinstance(reports, list) else []
        )
    if db.scalar(
        select(ResearchRow.key)
        .where(
            ResearchRow.kind == MANIFEST,
            ResearchRow.created_at >= now - timedelta(days=1),
        )
        .limit(1)
    ):
        return []
    calendar = Calendar(
        (item for group in fixtures.values() for item in group), versions, durable_only=True
    )
    rows = sorted(examples(fixtures, calendar, now), key=lambda row: row.cutoff)
    days = sorted({row.cutoff for row in rows})
    if len(days) < 30:
        return []
    train_end, test_start = days[len(days) * 3 // 5], days[len(days) * 4 // 5]
    historical = [row for row in rows if row.cutoff + ARCHIVE_LAG < train_end]
    reference = [row for row in rows if train_end <= row.cutoff < test_start - ARCHIVE_LAG]
    withheld = [row for row in rows if row.cutoff >= test_start]
    # Bound the diagnostic without examining outcomes or choosing favourable fixtures.
    checks = withheld[:: max(1, len(withheld) // 400)]
    if min(len(reference), len(checks)) < 100 or len(historical) < 300:
        return []
    factors = eligible_factors(db, historical, now)
    variants = build_variants(source, historical, reference, registry, factors)
    base = variants.pop("reference")
    summary = []
    for name, candidate in variants.items():
        dataset = fingerprint((key, name))
        model = candidate.model_copy(update={"dataset": dataset, "trained_at": now})
        if model.check(now, registry.fingerprint()):
            continue
        try:
            metrics = measured(base, model, checks, registry)
        except (ValueError, ArithmeticError):
            continue
        report: Payload = {
            "family": model.family,
            "recipe": model.recipe,
            "dataset": dataset,
            "artifact": model.key(),
            "weights": model.weight_hash(),
            "rights_sources": [right.source for right in model.rights],
            "state": "ready_for_shadow" if historical_pass(metrics) else "development_holdout",
            "verified_factors": len(model.factors),
            "fit": len(historical),
            "calibration": len(reference),
            "holdout": len(checks),
            "metrics": metrics,
            "holdout_comparator": "durable_chronological_context",
        }
        ResearchStore.put(db, model.key(), ARTIFACT, model.model_dump(mode="json"), now)
        ResearchStore.put(db, f"context-study:{dataset}", STUDY, report, now)
        summary.append(report)
    ResearchStore.put(
        db,
        key,
        MANIFEST,
        {"methods": list(summary), "factor_support": len(factors), "population": len(rows)},
        now,
    )
    return summary
