"""Joint, constraint-preserving forecasts fit from normalized fixture outcomes."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from math import isfinite, log
from statistics import mean
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from agentcore.contracts import Contract
from agentcore.domains.football.research.factor_models import Fitted, Point, fit

VERSION = "football-unified-joint-v2"
CONVERSION_PROTOCOL = "conditional-shot-conversion-v1"
CONVERSION_TARGETS = frozenset(("home_shots_on_target", "away_shots_on_target", "shots_on_target"))
type Conversion = Literal["beta_binomial", "thinning"]
SIDES = ("home", "away")
PRIMITIVES = (
    "home_goals",
    "away_goals",
    "home_corners",
    "away_corners",
    "home_shots",
    "away_shots",
    "yellow_cards",
    "red_cards",
    "fouls",
)
SPLITS = {
    **{f"first_half_{side}_goals": f"{side}_goals" for side in SIDES},
    **{f"{side}_shots_on_target": f"{side}_shots" for side in SIDES},
}
SUMS = {
    "total_goals": ("home_goals", "away_goals"),
    "first_half_goals": ("first_half_home_goals", "first_half_away_goals"),
    "second_half_goals": ("second_half_home_goals", "second_half_away_goals"),
    "corners": ("home_corners", "away_corners"),
    "shots": ("home_shots", "away_shots"),
    "shots_on_target": ("home_shots_on_target", "away_shots_on_target"),
}
type Draws = NDArray[np.int64]
type Family = Literal["poisson", "negative_binomial"]
MIN_SUPPORTED = 40


@dataclass(frozen=True)
class TrainingRow:
    fixture: str
    day: date
    competition: str
    inputs: Mapping[str, float]
    targets: Mapping[str, int]
    base_goals: tuple[float, float]


class CountHead(Contract):
    fit: Fitted
    pooled_reference: float
    references: dict[str, float]
    training_samples: int
    validation_samples: int
    family: Family

    def rate(self, row: TrainingRow, target: str) -> float:
        return self.fit.predict(row.inputs, row.competition, self.reference(row, target))

    def reference(self, row: TrainingRow, target: str) -> float:
        if target in ("home_goals", "away_goals"):
            return max(0.01, row.base_goals[target == "away_goals"])
        return self.references.get(row.competition, self.pooled_reference)


class Fraction(Contract):
    pooled: float = Field(gt=0, lt=1)
    competition: dict[str, float]
    observations: int
    strength: float

    def probability(self, competition: str) -> float:
        return self.competition.get(competition, self.pooled)


class JointModel(Contract):
    counts: dict[str, CountHead]
    fractions: dict[str, Fraction]
    version: str = VERSION
    conversion_shapes: dict[str, float] = Field(default_factory=dict, exclude_if=lambda v: not v)
    conversion_samples: dict[str, int] = Field(default_factory=dict, exclude_if=lambda v: not v)

    @model_validator(mode="after")
    def check_components(self) -> "JointModel":
        if not self.counts.keys() <= set(PRIMITIVES) or any(
            key != head.fit.category for key, head in self.counts.items()
        ):
            raise ValueError("Only named primitive count heads may be fitted")
        if any(key not in SPLITS or SPLITS[key] not in self.counts for key in self.fractions):
            raise ValueError("A conditional child requires its named fitted parent")
        if any(
            not 0 < value < 1
            for split in self.fractions.values()
            for value in split.competition.values()
        ):
            raise ValueError("Conditional probabilities must be bounded")
        if any(
            key not in CONVERSION_TARGETS
            or key not in self.fractions
            or not isfinite(value)
            or value <= 0
            for key, value in self.conversion_shapes.items()
        ):
            raise ValueError("Shot conversion requires a fitted bounded parent and finite shape")
        return self


def count_head(
    train: Sequence[TrainingRow], validation: Sequence[TrainingRow], target: str
) -> CountHead | None:
    from agentcore.domains.football.daily.advanced import nll

    local = [row for row in train if target in row.targets]
    selected = [row for row in validation if target in row.targets]
    if min(len(local), len(selected)) < MIN_SUPPORTED:
        return None
    pooled = max(0.01, mean(row.targets[target] for row in local))
    leagues: dict[str, list[int]] = defaultdict(list)
    for row in local:
        leagues[row.competition].append(row.targets[target])
    references = {
        key: (sum(values) + 20 * pooled) / (len(values) + 20) for key, values in leagues.items()
    }

    def point(row: TrainingRow) -> Point:
        reference = (
            max(0.01, row.base_goals[target == "away_goals"])
            if target in ("home_goals", "away_goals")
            else references.get(row.competition, pooled)
        )
        return Point(row.competition, row.inputs, row.targets[target], reference)

    samples = [point(row) for row in local]
    checks = [point(row) for row in selected]
    variants: list[tuple[float, Family, Fitted]] = []
    poisson = fit(samples, target, 0.3, complete_features=True)
    estimated = np.array(
        [poisson.predict(row.values, row.league, row.reference) for row in samples]
    )
    actual = np.array([row.target for row in samples])
    dispersion = max(0.0, float(np.sum((actual - estimated) ** 2 - actual) / np.sum(estimated**2)))
    for family in ("poisson", "negative_binomial"):
        if family == "negative_binomial" and dispersion < 1e-6:
            continue
        candidate = (
            poisson
            if family == "poisson"
            else fit(
                samples,
                target,
                0.3,
                complete_features=True,
                dispersion=dispersion,
            )
        )
        error = mean(
            nll(
                row.target,
                candidate.predict(row.values, row.league, row.reference),
                candidate.dispersion,
            )
            for row in checks
        )
        variants.append((error, family, candidate))
    _, winner, model = min(variants, key=lambda row: row[0])
    return CountHead(
        fit=model,
        pooled_reference=pooled,
        references=references,
        training_samples=len(local),
        validation_samples=len(selected),
        family=winner,
    )


def fraction(
    train: Sequence[TrainingRow], validation: Sequence[TrainingRow], child: str, parent: str
) -> Fraction | None:
    from math import log, log1p

    def observations(rows: Sequence[TrainingRow]) -> list[tuple[str, int, int]]:
        return [
            (row.competition, row.targets[child], row.targets[parent])
            for row in rows
            if child in row.targets
            and parent in row.targets
            and 0 <= row.targets[child] <= row.targets[parent]
            and row.targets[parent] > 0
        ]

    priors, checks = observations(train), observations(validation)
    if min(len(priors), len(checks)) < MIN_SUPPORTED:
        return None
    totals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for league, success, trials in priors:
        totals[league].append((success, trials))
    success = sum(value for _, value, _ in priors)
    trials = sum(value for _, _, value in priors)
    pooled = (1 + success) / (2 + trials)

    def calibrated(strength: float) -> Fraction:
        return Fraction(
            pooled=pooled,
            competition={
                league: (sum(a for a, _ in values) + strength * pooled)
                / (sum(b for _, b in values) + strength)
                for league, values in totals.items()
            },
            observations=len(priors),
            strength=strength,
        )

    def likelihood(model: Fraction) -> float:
        return -sum(
            success * log(model.probability(league))
            + (total - success) * log1p(-model.probability(league))
            for league, success, total in checks
        )

    return min(map(calibrated, (10.0, 50.0, 200.0)), key=likelihood)


def train_model(train: Sequence[TrainingRow], validation: Sequence[TrainingRow]) -> JointModel:
    counts = {key: rule for key in PRIMITIVES if (rule := count_head(train, validation, key))}
    return JointModel(
        counts=counts,
        fractions={
            child: split
            for child, parent in SPLITS.items()
            if parent in counts and (split := fraction(train, validation, child, parent))
        },
    )


def calibrate(model: JointModel, rows: Sequence[TrainingRow]) -> JointModel:
    counts = dict(model.counts)
    for target, head in model.counts.items():
        held = [row for row in rows if target in row.targets]
        if len(held) >= MIN_SUPPORTED and (total := sum(row.targets[target] for row in held)) > 0:
            expected = sum(head.rate(row, target) for row in held)
            updated = head.fit.model_copy(update={"calibration_offset": log(total / expected)})
            counts[target] = head.model_copy(update={"fit": updated})
    return model.model_copy(update={"counts": counts})


def conversion_log_probability(trials: int, hits: int, rate: float, shape: float | None) -> float:
    from math import lgamma, log, log1p

    combinations = lgamma(trials + 1) - lgamma(hits + 1) - lgamma(trials - hits + 1)
    if shape is None:
        return combinations + hits * log(rate) + (trials - hits) * log1p(-rate)
    alpha, beta = rate * shape, (1 - rate) * shape
    return (
        combinations
        + lgamma(hits + alpha)
        + lgamma(trials - hits + beta)
        - lgamma(trials + shape)
        - lgamma(alpha)
        - lgamma(beta)
        + lgamma(shape)
    )


def fit_conversion(model: JointModel, calibration: Sequence[TrainingRow]) -> JointModel:
    # Keep the shot and goal parents fixed. Only estimate dispersion of nonindependent attempts.
    shapes: dict[str, float] = {}
    samples: dict[str, int] = {}
    for target in ("home_shots_on_target", "away_shots_on_target"):
        parent = SPLITS[target]
        fraction = model.fractions.get(target)
        if fraction is None:
            continue
        values = [
            (row.targets[parent], row.targets[target], fraction.probability(row.competition))
            for row in calibration
            if target in row.targets
            and parent in row.targets
            and 0 <= row.targets[target] <= row.targets[parent]
            and row.targets[parent] > 0
        ]
        samples[target] = len(values)
        if len(values) < MIN_SUPPORTED:
            continue
        strength = max(
            (None, 128.0, 64.0, 32.0, 16.0, 8.0),
            key=lambda shape: sum(
                conversion_log_probability(trials, hits, rate, shape)
                for trials, hits, rate in values
            ),
        )
        if strength is not None:
            shapes[target] = strength
    return model.model_copy(update={"conversion_shapes": shapes, "conversion_samples": samples})


def simulate(
    model: JointModel,
    row: TrainingRow,
    sample_size: int,
    seed: int,
    *,
    conversion: Conversion | None = None,
) -> dict[str, Draws]:
    """Sample parents before children, then derive every aggregate from the same draws."""
    draws: dict[str, Draws] = {}
    for index, target in enumerate(PRIMITIVES):
        if (head := model.counts.get(target)) is None:
            continue
        generator = np.random.default_rng([seed, index])
        mu = head.rate(row, target)
        shape = head.fit.dispersion
        if not isfinite(mu) or mu < 0:
            continue
        if mu == 0:
            draws[target] = np.zeros(sample_size, dtype=np.int64)
            continue
        draws[target] = (
            generator.negative_binomial(1 / shape, 1 / (1 + shape * mu), size=sample_size)
            if shape > 1e-8
            else generator.poisson(mu, size=sample_size)
        )
    for index, (child, parent) in enumerate(SPLITS.items(), start=len(PRIMITIVES)):
        split = model.fractions.get(child)
        if parent not in draws or split is None:
            continue
        generator = np.random.default_rng([seed, index])
        p = split.probability(row.competition)
        if conversion == "beta_binomial" and (concentration := model.conversion_shapes.get(child)):
            rate = generator.beta(p * concentration, (1 - p) * concentration, size=sample_size)
            draws[child] = generator.binomial(draws[parent], rate)
        else:
            draws[child] = generator.binomial(draws[parent], p)
        if conversion == "thinning" and child in CONVERSION_TARGETS:
            draws[child] = generator.binomial(draws[child], 0.90)
        if child.startswith("first_half_"):
            draws[child.replace("first_half_", "second_half_", 1)] = draws[parent] - draws[child]
    for target, (left, right) in SUMS.items():
        if left in draws and right in draws:
            draws[target] = draws[left] + draws[right]
    if "home_goals" in draws and "away_goals" in draws:
        home, away = draws["home_goals"], draws["away_goals"]
        draws["result"] = np.where(home > away, 0, np.where(home == away, 1, 2))
        draws["both_score"] = np.asarray((home > 0) & (away > 0), dtype=np.int64)
    return draws


def coherence(draws: Mapping[str, Draws]) -> dict[str, int]:
    failures = {
        key: int(np.count_nonzero(draws[key] != draws[left] + draws[right]))
        for key, (left, right) in SUMS.items()
        if {key, left, right} <= draws.keys()
    }
    for side in SIDES:
        goals, first, second = (
            f"{side}_goals",
            f"first_half_{side}_goals",
            f"second_half_{side}_goals",
        )
        if {goals, first, second} <= draws.keys():
            failures[goals + "_periods"] = int(
                np.count_nonzero(draws[goals] != draws[first] + draws[second])
            )
        shots, on_goal = f"{side}_shots", f"{side}_shots_on_target"
        if {shots, on_goal} <= draws.keys():
            failures[on_goal + "_subset"] = int(np.count_nonzero(draws[on_goal] > draws[shots]))
    return failures
