"""Separate shot volume from on-target conversion on immutable simulated paths."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import log
from statistics import mean
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from agentcore.contracts import Contract
from agentcore.domains.football.research.coherent_calibration import MIN_DAYS, MIN_FIT, Case, Vector
from agentcore.domains.football.research.unified_model import Draws

TARGETS = (
    "shots",
    "home_shots",
    "away_shots",
    "shots_on_target",
    "home_shots_on_target",
    "away_shots_on_target",
)
type Arm = Literal["intensity", "conversion", "two_stage"]


class ShotFit(Contract):
    intensity: float = Field(ge=-0.5, le=0.5)
    conditional: tuple[float, float]
    with_intensity: tuple[float, float]
    training_fixtures: int = Field(ge=MIN_FIT)
    training_days: int = Field(ge=MIN_DAYS)
    version: Literal["shot-state-conditional-v1"] = "shot-state-conditional-v1"

    @model_validator(mode="after")
    def bound_effects(self) -> "ShotFit":
        if any(
            not all(np.isfinite(pair)) or sum(map(abs, pair)) > 0.5
            for pair in (self.conditional, self.with_intensity)
        ):
            raise ValueError("Conditional shot calibration exceeds its approved numerical bound")
        return self


@dataclass(frozen=True)
class Paths:
    shots: Draws
    on_target: Draws
    team_volume: Draws
    strata_size: Vector

    @classmethod
    def of(cls, case: Case) -> "Paths | None":
        if not all(key in case.draws for key in TARGETS):
            return None
        home, away = case.draws["home_shots"], case.draws["away_shots"]
        strata = home * (int(away.max()) + 1) + away
        return cls(
            case.draws["shots"],
            case.draws["shots_on_target"],
            strata,
            np.asarray(np.bincount(strata), dtype=np.float64),
        )

    def weights(self, intensity: float, conversion: tuple[float, float]) -> Vector:
        parent_mass = np.exp(intensity * np.minimum(self.shots / 25, 2.0))
        first, second = conversion
        local = np.exp(first * (self.on_target >= 10) + second * (self.on_target >= 12))
        means = np.bincount(self.team_volume, weights=local, minlength=len(self.strata_size))
        # Divide inside the original team-volume stratum. A cell with a single
        # conversion outcome consequently retains its original conditional law.
        normalized = local * self.strata_size[self.team_volume] / means[self.team_volume]
        weights = parent_mass * normalized
        return np.asarray(weights / weights.sum(), dtype=np.float64)

    def fixed_conversion_mass(self, intensity: float) -> float:
        summed = np.bincount(
            self.team_volume, weights=self.on_target, minlength=len(self.strata_size)
        )
        squares = np.bincount(
            self.team_volume, weights=self.on_target**2, minlength=len(self.strata_size)
        )
        counts = self.strata_size
        fixed = (counts * squares - summed**2) <= 0
        return float(self.weights(intensity, (0, 0))[fixed[self.team_volume]].sum())


def fit_shots(cases: Sequence[Case]) -> ShotFit | None:
    labels = []
    for item in cases:
        observed = item.row.targets
        if "shots" in observed and "shots_on_target" in observed and (paths := Paths.of(item)):
            labels.append((paths, observed["shots"], observed["shots_on_target"], item.row.day))
    days = {row[3] for row in labels}
    if len(labels) < MIN_FIT or len(days) < MIN_DAYS:
        return None

    def marginal_loss(a: float) -> float:
        return (
            mean(
                -log(max(1e-6, float(path.weights(a, (0, 0))[path.shots == volume].sum())))
                for path, volume, _, _ in labels
            )
            + 0.01 * a**2
        )

    def conditional_loss(a: float, pair: tuple[float, float]) -> float:
        errors = []
        for path, _, actual, _ in labels:
            weights = path.weights(a, pair)
            errors.append(
                mean(
                    (float(weights[path.on_target >= level].sum()) - (actual >= level)) ** 2
                    for level in (10, 12)
                )
            )
        return mean(errors) + 0.01 * sum(value**2 for value in pair)

    levels = (-0.5, -0.25, 0.0, 0.25, 0.5)
    grid = [(a, b) for a in levels for b in levels if abs(a) + abs(b) <= 0.5]
    intensity = min((i / 20 for i in range(-10, 11)), key=marginal_loss)
    return ShotFit(
        intensity=intensity,
        conditional=min(grid, key=lambda pair: conditional_loss(0, pair)),
        with_intensity=min(grid, key=lambda pair: conditional_loss(intensity, pair)),
        training_fixtures=len(labels),
        training_days=len(days),
    )


def shot_arms(case: Case, trained: ShotFit) -> tuple[dict[str, dict[str, list[float]]], float]:
    paths = Paths.of(case)
    if not paths:
        return {}, 0.0
    recipes: dict[Arm, tuple[float, tuple[float, float]]] = {
        "intensity": (trained.intensity, (0, 0)),
        "conversion": (0, trained.conditional),
        "two_stage": (trained.intensity, trained.with_intensity),
    }
    arms = {}
    for name, (a, pair) in recipes.items():
        weights = paths.weights(a, pair)
        arms[f"deep_shots_{name}"] = {
            target: np.bincount(case.draws[target], weights=weights).tolist() for target in TARGETS
        }
    return arms, paths.fixed_conversion_mass(trained.intensity)
