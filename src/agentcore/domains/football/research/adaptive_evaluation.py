"""Score frozen candidates and account for the inputs actually used by each target."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from statistics import mean
from typing import Any

import numpy as np

from agentcore.domains.football.daily.math import score
from agentcore.domains.football.research.adaptive_models import measurement_matrix, predict_many
from agentcore.domains.football.research.events import (
    Registry,
    actual_goal_event,
    project_goals,
)
from agentcore.domains.football.research.factor_engine import Example
from agentcore.domains.football.research.factor_models import Fitted, Point
from agentcore.domains.football.research.factor_registry import (
    RULES,
    DiscoveredFactor,
    factor_columns,
    factor_entries,
)
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.goal_audit import loss
from agentcore.domains.football.research.models import grid
from agentcore.domains.football.research.validation import (
    adjusted_week_sign_p,
    paired_week_interval,
)

HALF_MODELS = {
    "first_half": ("first_half_home_goals", "first_half_away_goals"),
    "second_half": ("second_half_home_goals", "second_half_away_goals"),
}


def distribution_scores(
    rows: Sequence[Point],
    estimates: Sequence[float],
    dispersion: float,
    levels: Sequence[int],
) -> dict[str, Any]:
    from agentcore.domains.football.daily.advanced import nll, tail_probability

    if not rows:
        return {"n": 0}
    errors = [mu - point.target for point, mu in zip(rows, estimates, strict=True)]
    result = {}
    for level in levels:
        flags = [
            ([1 - value, value], int(row.target >= level))
            for row, estimate in zip(rows, estimates, strict=True)
            for value in [tail_probability(estimate, dispersion, level)]
        ]
        result[str(level)] = score(flags).model_dump(mode="json")
    return {
        "n": len(rows),
        "mae": mean(map(abs, errors)),
        "bias": mean(errors),
        "log_loss": mean(
            nll(row.target, estimate, dispersion)
            for row, estimate in zip(rows, estimates, strict=True)
        ),
        "thresholds": result,
    }


def accountability(
    model: Fitted,
    training: Sequence[Point],
    held: Sequence[Point],
    days: Sequence[date],
    *,
    comparisons: int,
    relationships: Mapping[str, set[str]] | None = None,
    sample_kind: str = "historical_holdout",
    discovered: Sequence[DiscoveredFactor] = (),
) -> dict[str, Any]:
    from agentcore.domains.football.daily.advanced import nll

    mapping = factor_columns(model.complete_features, discovered)
    inventory = factor_entries(discovered)
    available = Counter(name for point in training for name in point.values)
    ordered: dict[str, list[str]] = defaultdict(list)
    for column in sorted(available):
        ordered[column.rsplit(".", 1)[-1]].append(column)
    model_columns = {name: index for index, name in enumerate(model.names)}
    raw = measurement_matrix(model, held)
    frozen = predict_many(model, held, raw)
    base_loss = [
        nll(row.target, float(mu), model.dispersion) for row, mu in zip(held, frozen, strict=True)
    ]

    def effect(columns: Sequence[str]) -> dict[str, Any]:
        if not columns or not held:
            return {}
        neutral = predict_many(model, held, raw, neutral=[model_columns[key] for key in columns])
        deltas = [
            nll(point.target, float(mu), model.dispersion) - before
            for point, mu, before in zip(held, neutral, base_loss, strict=True)
        ]
        pairs = list(zip(days, deltas, strict=True))
        interval = paired_week_interval(pairs)
        leagues: dict[str, list[float]] = defaultdict(list)
        for row, delta in zip(held, deltas, strict=True):
            leagues[row.league].append(delta)
        positive = adjusted_week_sign_p([(day, -delta) for day, delta in pairs], comparisons)
        negative = adjusted_week_sign_p(pairs, comparisons)
        decision = "inconclusive"
        if interval and interval[0] > 0 and positive is not None and positive < 0.05:
            decision = "supported_model_reliance"
        if interval and interval[1] < 0 and negative is not None and negative < 0.05:
            decision = "rejected_in_this_model"
        return {
            "sample_kind": sample_kind,
            "n": len(held),
            "columns": list(columns),
            "neutralization_loss_delta": mean(deltas),
            "paired_week_interval": interval,
            "adjusted_p_support": positive,
            "adjusted_p_rejection": negative,
            "decision": decision,
            "descriptively_small": abs(mean(deltas)) < 0.001,
            "by_competition": {
                code: {"n": len(values), "loss_delta": mean(values)}
                for code, values in leagues.items()
                if len(values) >= 15
            },
        }

    matrix: dict[str, dict[str, Any]] = {}
    for name, source, provider_field, _, description, applicability in inventory:
        complete = sorted({key for code in mapping.get(name, ()) for key in ordered.get(code, ())})
        active = [key for key in complete if key in model_columns]
        entries = {}
        for key in complete:
            ix = model_columns.get(key)
            entries[key] = {
                "historical_observations": available[key],
                "learned": ix is not None,
                "standardized_coefficient": model.weights[ix] if ix is not None else None,
                "missing_coefficient": model.missing[ix] if ix is not None else None,
                "missing_observations": len(training) - available[key],
                "competition_deviations": {
                    league: weights[ix] for league, weights in model.league_slopes.items()
                }
                if ix is not None
                else {},
                "boosted_splits": [
                    stump.model_dump(mode="json") for stump in model.stumps if stump.column == key
                ],
            }
        matrix[name] = {
            "registry_applicability": applicability,
            "source": source,
            "provider_field": provider_field,
            "definition": description,
            "available": bool(complete),
            "consumed": bool(active),
            "data_quality": "timestamped_archive_proxy" if complete else "unavailable_or_unmapped",
            "interactions": [column for column in active if ".interaction_" in column],
            "columns": entries,
            "missing_treatment": "training_center_plus_learned_missing_indicator",
            "uncertainty": effect(active),
            "limitation": None
            if active
            else (
                "Insufficient training support or no estimable variation."
                if complete
                else RULES.get(name, description)
            ),
        }
    return {
        "registered_groups": len(inventory),
        "numeric_columns": len(model.names),
        "available_groups": sum(row["available"] for row in matrix.values()),
        "consumed_groups": sum(row["consumed"] for row in matrix.values()),
        "unmapped_columns": sorted(
            set(model.names) - {column for row in matrix.values() for column in row["columns"]}
        ),
        "method": "feature neutralization with missingness preserved; not a causal effect",
        "factors": matrix,
        "relationships": {
            name: (
                {"status": "evaluated_exploratory", **measurement}
                if (
                    measurement := effect(
                        [key for key in model.names if key.rsplit(".", 1)[-1] in terms]
                    )
                )
                else {"status": "unsupported"}
            )
            for name, terms in (relationships or {}).items()
        },
    }


def goal_comparison(
    rows: Sequence[Example],
    registry: Registry,
    rates_by_model: Mapping[str, tuple[Sequence[float], Sequence[float], float]],
    *,
    half: str | None = None,
) -> dict[str, Any]:
    definitions = registry.goals()
    if half:
        # Reuse the existing half-goal thresholds, while the grid keeps each half coherent.
        definitions = {
            key: definition
            for key, definition in definitions.items()
            if definition.operation != "threshold"
        }
        for key, definition in registry.count(half + "_goals").items():
            if definition.minimum is not None:
                definitions[key] = definition.model_copy(update={"family": "total_goals"})
    observations: dict[str, dict[str, list[tuple[list[float], int, date]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for index, row in enumerate(rows):
        actual = (
            tuple(row.targets[key] for key in HALF_MODELS[half]) if half else label(row.fixture)
        )
        assert actual is not None
        for name, (home, away, rho) in rates_by_model.items():
            probabilities = project_goals(
                grid(min(4.5, home[index]), min(4.5, away[index]), rho), definitions
            )
            for key, definition in definitions.items():
                value = actual_goal_event(definition, *actual)
                record = probabilities[key], value, row.fixture.source_date
                observations[key][name].append(record)
                observations[f"{row.fixture.competition}:{key}"][name].append(record)
    output = {}
    for key, predictions in observations.items():
        measured: dict[str, Any] = {
            name: score([(dist, actual) for dist, actual, _ in values]).model_dump(mode="json")
            for name, values in predictions.items()
        }
        if "reference" in predictions and "multi_factor" in predictions:
            pairs = zip(predictions["reference"], predictions["multi_factor"], strict=True)
            measured["paired_interval"] = paired_week_interval(
                [
                    (day, loss(after, actual) - loss(before, actual))
                    for (before, actual, day), (after, _, _) in pairs
                ]
            )
        output[key] = measured
    return output


def as_floats(values: np.ndarray[Any, Any]) -> list[float]:
    return [float(value) for value in values]
