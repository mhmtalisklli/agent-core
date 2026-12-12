"""Read model values from an immutable fixture snapshot without rerunning a model."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import accumulate
from math import ceil, exp, fsum, isfinite, sqrt
from typing import TYPE_CHECKING

from agentcore.domains.football.daily.advanced import nll, tail_probability
from agentcore.domains.football.daily.math import GOAL_THRESHOLDS, goal_threshold, valid
from agentcore.domains.football.research.events import (
    REFERENCE,
    Definition,
    Registry,
    threshold_name,
)

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch


def count_distribution(mean: float, dispersion: float) -> list[float]:
    # Each known count keeps its original mass. The final bin holds the remaining upper tail.
    if not all(isfinite(item) and item >= 0 for item in (mean, dispersion)):
        return []
    if mean == 0:
        return [1.0]
    variance = mean + dispersion * mean * mean
    limit = ceil(min(256.0, max(24.0, mean + 7 * sqrt(variance))))
    exact = [exp(-nll(count, mean, dispersion)) for count in range(limit)]
    probabilities = [*exact, max(0.0, 1 - fsum(exact))]
    return probabilities if valid(probabilities) else []


def count_interval(values: list[float]) -> tuple[int, int]:
    cumulative = list(accumulate(values))

    def quantile(threshold: float) -> int:
        return next((i for i, p in enumerate(cumulative) if p >= threshold), len(values) - 1)

    return quantile(0.05), quantile(0.95)


@dataclass(frozen=True)
class ForecastValue:
    event: str
    definition: Definition
    lane: str
    version: str
    artifact: str
    probabilities: list[float] | None = None
    mean: float | None = None
    dispersion: float = 0.0


def distributions(
    probabilities: dict[str, list[float]],
    definitions: dict[str, Definition],
    lane: str,
    version: str,
    artifact: str,
    *,
    period: str = "",
) -> Iterator[ForecastValue]:
    for key, values in probabilities.items():
        definition = definitions.get(key, Definition(family=key, operation="class"))
        event = f"{period}:{key}" if period else key
        yield ForecastValue(event, definition, lane, version, artifact, values)


def saved_values(
    match: "DailyMatch",
    registry: Registry,
    candidate_thresholds: Mapping[str, int],
) -> Iterator[ForecastValue]:
    comparison = match.comparison
    for family, managed in match.context_models.items():
        definitions, probabilities = managed.law.project(registry)
        if family == "goals":
            # Full-time categories already enter through the active challenger below.
            keys = probabilities.keys() - registry.goals().keys()
            probabilities = {key: probabilities[key] for key in sorted(keys)}
        yield from distributions(
            probabilities,
            definitions,
            "context_active",
            "football-context-joint-v1",
            managed.ref.artifact,
        )
    definitions = registry.goals()
    if comparison and comparison.challenger:
        forecast = comparison.challenger
        yield from distributions(
            forecast.probabilities,
            forecast.definitions,
            "adaptive",
            forecast.identity.version,
            forecast.identity.artifact,
        )
    if comparison:
        forecast = comparison.reference
        yield from distributions(
            forecast.probabilities,
            forecast.definitions,
            "reference",
            forecast.identity.name,
            forecast.identity.artifact,
        )
    else:
        yield from distributions(
            match.probabilities, definitions, "reference", match.model, REFERENCE.artifact
        )
        if total_goals := match.probabilities.get("total_goals"):
            for minimum in GOAL_THRESHOLDS:
                key = threshold_name("total_goals", minimum)
                if key not in match.probabilities:
                    definition = Definition(
                        family="total_goals", operation="threshold", minimum=minimum
                    )
                    yield ForecastValue(
                        key,
                        definition,
                        "reference",
                        match.model,
                        REFERENCE.artifact,
                        list(goal_threshold(total_goals, minimum)),
                    )

    review = match.factor_review
    if review:
        experiment = review.categories.get("home_goals")
        version = experiment.model if experiment and experiment.model else "version_unlinked"
        artifact = review.dataset or version
        yield from distributions(review.joint_goals, definitions, "joint", version, artifact)
        for period, probabilities in review.period_probabilities.items():
            yield from distributions(
                probabilities, definitions, "joint", version, artifact, period=period
            )
        for event, count in review.categories.items():
            if count.research_mean is None:
                continue
            model = count.model or version
            definition = Definition(family=event, operation="count")
            yield ForecastValue(
                event,
                definition,
                "count",
                model,
                artifact,
                mean=count.research_mean,
                dispersion=count.dispersion,
            )
            if count.reference_mean is not None:
                yield ForecastValue(
                    event,
                    definition,
                    "count_reference",
                    "chronological-count-reference",
                    artifact,
                    mean=count.reference_mean,
                )
            for level, value in count.thresholds_at_least.items():
                if level.isdecimal() and 1 <= (minimum := int(level)) <= 100:
                    definition = Definition(family=event, operation="threshold", minimum=minimum)
                    key = threshold_name(event, minimum)
                    yield ForecastValue(
                        key, definition, "count", model, artifact, [1 - value, value]
                    )
                    if count.reference_mean is not None and count.reference_mean >= 0:
                        reference = tail_probability(count.reference_mean, 0, minimum)
                        yield ForecastValue(
                            key,
                            definition,
                            "count_reference",
                            "chronological-count-reference",
                            artifact,
                            [1 - reference, reference],
                        )

    if shadow := match.adaptive_shadow:
        forecast = shadow.goals
        version, artifact = forecast.identity.version, forecast.identity.artifact
        yield from distributions(
            forecast.probabilities, forecast.definitions, "adaptive_shadow", version, artifact
        )
        for period, probabilities in shadow.periods.items():
            yield from distributions(
                probabilities,
                forecast.definitions,
                "adaptive_shadow",
                version,
                artifact,
                period=period,
            )
        for event, estimate in shadow.counts.items():
            yield ForecastValue(
                event,
                Definition(family=event, operation="count"),
                "shadow_count",
                version,
                artifact,
                mean=estimate.mean,
                dispersion=estimate.dispersion,
            )
            for level, value in estimate.thresholds.items():
                if level.isdecimal() and 1 <= (minimum := int(level)) <= 100:
                    definition = Definition(family=event, operation="threshold", minimum=minimum)
                    yield ForecastValue(
                        threshold_name(event, minimum),
                        definition,
                        "shadow_count",
                        version,
                        artifact,
                        [1 - value, value],
                    )

    for item in match.count_forecasts:
        definition = Definition(family=item.category, operation="count")
        yield ForecastValue(
            item.category,
            definition,
            "candidate",
            item.candidate,
            item.candidate,
            mean=item.mean,
            dispersion=item.dispersion,
        )
        yield ForecastValue(
            item.category,
            definition,
            "candidate_reference",
            "chronological-count-reference",
            item.candidate,
            mean=item.baseline,
        )
        levels = set(registry.thresholds.get(item.category, ()))
        candidate_threshold = candidate_thresholds.get(item.candidate)
        if candidate_threshold is not None and 1 <= candidate_threshold <= 100:
            levels.add(candidate_threshold)
        for candidate_level in sorted(levels):
            event = threshold_name(item.category, candidate_level)
            definition = Definition(
                family=item.category, operation="threshold", minimum=candidate_level
            )
            for lane, version, mean, shape in (
                ("candidate", item.candidate, item.mean, item.dispersion),
                ("candidate_reference", "chronological-count-reference", item.baseline, 0.0),
            ):
                if isfinite(mean) and mean >= 0 and isfinite(shape) and shape >= 0:
                    p = tail_probability(mean, shape, candidate_level)
                    yield ForecastValue(
                        event, definition, lane, version, item.candidate, [1 - p, p]
                    )
