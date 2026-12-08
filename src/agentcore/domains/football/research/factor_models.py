"""Deterministic regularized count models with shared coefficients and shrunk league offsets."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import exp, log
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from agentcore.contracts import Contract
from agentcore.domains.football.research.factor_engine import STAT_FAMILIES

MODEL_VERSION = "multi-factor-ridge-glm-v2"
ADAPTIVE_MODEL_VERSION = "multi-factor-adaptive-v4"
type Array = NDArray[np.float64]

GROUPS = {
    "goals": {"strength", "chance", "tactical", "player", "manager", "context", "events"},
    "corners": {"strength", "chance", "tactical", "discipline", "player", "events"},
    "cards": {"strength", "discipline", "tactical", "context", "player"},
    "shots": {"strength", "chance", "tactical", "player", "manager", "events"},
    "halves": {"strength", "chance", "player", "events", "context"},
}
for groups in GROUPS.values():
    groups.update(("workload", "schedule", "tournament"))
TARGET_GROUP = {
    "home_goals": "goals",
    "away_goals": "goals",
    "total_goals": "goals",
    "corners": "corners",
    "home_corners": "corners",
    "away_corners": "corners",
    "yellow_cards": "cards",
    "red_cards": "cards",
    "shots": "shots",
    "home_shots": "shots",
    "away_shots": "shots",
    "shots_on_target": "shots",
    "home_shots_on_target": "shots",
    "away_shots_on_target": "shots",
    "first_half_goals": "halves",
    "second_half_goals": "halves",
}
INTERACTION_GROUPS = {
    "strength_possession": {"goals", "shots", "corners"},
    "crosses_clearances": {"corners"},
    "crosses_blocks": {"corners", "shots"},
    "possession_defence": {"goals", "shots", "corners"},
    "width_box": {"goals", "shots", "corners"},
    "volume_quality": {"goals", "shots"},
    "set_pieces_aerial": {"goals", "shots"},
    "participation_attack": {"goals", "shots"},
    "rest_rotation": {"goals", "halves", "cards"},
    "manager_formation": {"goals", "shots"},
    "standing_attack": {"goals"},
    "workload_rotation": {"goals", "shots", "corners", "halves"},
    "upcoming_rotation": {"goals", "shots", "halves"},
    "incentive_shots": {"goals", "shots", "corners"},
    "incentive_fouls": {"cards"},
    "intensity_rest": {"goals", "shots", "cards", "halves"},
}


def family(feature: str) -> str:
    name = feature.rsplit(".", 1)[-1]
    if name in {"interaction_workload_rotation", "interaction_intensity_rest"}:
        return "workload"
    if name == "interaction_upcoming_rotation":
        return "schedule"
    if name in {"interaction_incentive_shots", "interaction_incentive_fouls"}:
        return "tournament"
    return (
        "interactions"
        if name.startswith("interaction_")
        else STAT_FAMILIES.get(name.removesuffix("_relative"), "context")
    )


def applicable(feature: str, category: str) -> bool:
    group = TARGET_GROUP[category]
    sub = feature.rsplit(".", 1)[-1]
    if sub.startswith("interaction_"):
        return group in INTERACTION_GROUPS.get(sub.removeprefix("interaction_"), set())
    return family(feature) in GROUPS[group] and sub != "remaining"


@dataclass(frozen=True)
class Point:
    league: str
    values: Mapping[str, float]
    target: int
    reference: float


class Stump(Contract):
    column: str
    threshold: float
    lower: float
    upper: float
    absent: float

    def effect(self, values: Mapping[str, float]) -> float:
        value = values.get(self.column)
        return (
            self.absent if value is None else self.lower if value <= self.threshold else self.upper
        )


class Fitted(Contract):
    category: str
    names: tuple[str, ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    missing: tuple[float, ...]
    intercept: float
    league_offsets: dict[str, float]
    penalty: float
    dispersion: float = Field(default=0, ge=0, allow_inf_nan=False)
    complete_features: bool = Field(default=False, exclude_if=lambda value: not value)
    time_policy: Literal["uniform", "decay_120", "window_365"] = Field(
        default="uniform",
        exclude_if=lambda value: value == "uniform",
    )
    league_slopes: dict[str, tuple[float, ...]] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
    )
    stumps: tuple[Stump, ...] = Field(default=(), exclude_if=lambda value: not value)
    boost_share: float = Field(default=0, ge=0, le=1, exclude_if=lambda value: not value)
    calibration_offset: float = Field(default=0, exclude_if=lambda value: not value)

    def predict(self, values: Mapping[str, float], league: str, reference: float) -> float:
        effect = self.intercept + self.league_offsets.get(league, 0) + self.calibration_offset
        deviations = self.league_slopes.get(league)
        for index, (name, center, scale, slope, missing) in enumerate(
            zip(
                self.names,
                self.centers,
                self.scales,
                self.weights,
                self.missing,
                strict=True,
            )
        ):
            value = values.get(name)
            if deviations:
                slope += deviations[index]
            effect += (
                missing if value is None else slope * max(-5, min(5, (value - center) / scale))
            )
        effect += self.boost_share * sum(stump.effect(values) for stump in self.stumps)
        return exp(min(5, max(-5, log(reference) + effect)))


def fit(
    points: Sequence[Point],
    category: str,
    penalty: float,
    *,
    excluded: frozenset[str] = frozenset(),
    excluded_columns: frozenset[str] = frozenset(),
    partial_pool: bool = True,
    dispersion: float = 0.0,
    complete_features: bool = False,
    importance: Array | None = None,
) -> Fitted:
    samples = len(points)
    # Eligibility is measured on training rows. A value may be absent on later fixtures.
    options = {
        key
        for row in points
        for key in row.values
        if (complete_features or applicable(key, category))
        and family(key) not in excluded
        and key not in excluded_columns
    }
    columns = []
    names = []
    centers = []
    scales = []
    indicators = []
    for key in sorted(options):
        raw = np.array([row.values.get(key, np.nan) for row in points], dtype=np.float64)
        absent = np.isnan(raw)
        valid = raw[~absent]
        minimum = 16 if complete_features else max(20, samples // 10)
        if valid.size < minimum:
            continue
        avg, scale = float(np.mean(valid)), float(np.std(valid))
        if scale < 1e-8 and (not complete_features or not absent.any()):
            continue
        scale = max(scale, 1e-8)
        names.append(key)
        centers.append(avg)
        scales.append(scale)
        columns.append(np.where(absent, 0, np.clip((raw - avg) / scale, -5, 5)))
        indicators.append(absent.astype(np.float64))
    leagues = sorted({point.league for point in points}) if partial_pool else []
    matrix: Array = np.column_stack(
        [
            np.ones(samples),
            *columns,
            *indicators,
            *[
                np.fromiter(
                    (float(row.league == league) for row in points), dtype=np.float64, count=samples
                )
                for league in leagues
            ],
        ]
    )
    weights: Array = np.zeros(matrix.shape[1], dtype=np.float64)
    target = np.array([row.target for row in points], dtype=np.float64)
    offset = np.log(np.array([row.reference for row in points], dtype=np.float64))
    regularization: Array = np.full(weights.size, penalty, dtype=np.float64)
    observation_weights = importance if importance is not None else np.ones(samples)
    normalizer = float(observation_weights.sum())
    regularization[0] = 1e-6
    if leagues:
        # Shared slopes and regularized per-league deviations from a pooled intercept.
        regularization[-len(leagues) :] = penalty * 2

    def objective(parameters: Array) -> float:
        signal = offset + matrix @ parameters
        if np.any(np.abs(signal) > 20):
            return float("inf")
        mu = np.exp(signal)
        trial = (
            (1 / dispersion + target) * np.log1p(dispersion * mu) - target * signal
            if dispersion > 1e-8
            else mu - target * signal
        )
        return float(
            np.dot(observation_weights, trial) / normalizer
            + np.dot(regularization, parameters**2) / 2
        )

    for _ in range(22):
        prediction = np.exp(offset + matrix @ weights)
        variance_factor = 1 + dispersion * prediction
        error = (prediction - target) / variance_factor
        curvature = prediction * (1 + dispersion * target) / variance_factor**2
        gradient = (
            matrix.T @ (observation_weights * error)
        ) / normalizer + regularization * weights
        hessian = (
            matrix.T @ ((observation_weights * curvature)[:, None] * matrix)
        ) / normalizer + np.diag(regularization)
        step = np.linalg.solve(hessian, gradient)
        if float(np.max(np.abs(step))) < 1e-7:
            break
        loss = objective(weights)
        for damping in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = weights - damping * step
            if objective(candidate) < loss:
                weights = candidate
                break
        else:
            break
    size = len(names)
    return Fitted(
        category=category,
        names=tuple(names),
        centers=tuple(centers),
        scales=tuple(scales),
        weights=tuple(float(v) for v in weights[1 : size + 1]),
        missing=tuple(float(v) for v in weights[size + 1 : 2 * size + 1]),
        intercept=float(weights[0]),
        league_offsets={
            key: float(value) for key, value in zip(leagues, weights[2 * size + 1 :], strict=True)
        },
        penalty=penalty,
        dispersion=dispersion,
        complete_features=complete_features,
    )
