"""Versioned research events and probability provenance."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, Field, model_validator

from agentcore.contracts import Contract
from agentcore.domains.football.daily.math import MODEL, categories, goal_threshold
from agentcore.domains.football.research.models import grid

REGISTRY_PATH = Path("config/football/research_events.toml")
SCORE_GRID_SIZE = 13


class ModelIdentity(Contract):
    name: str
    version: str
    feature_schema: str
    artifact: str


REFERENCE = ModelIdentity(
    name=MODEL, version="1", feature_schema="venue-rate-v1", artifact="fixed-venue-rate-formula"
)


class Definition(Contract):
    family: str
    operation: Literal["class", "count", "threshold", "scoreline"]
    minimum: int | None = Field(default=None, ge=1, le=100)


class Relationship(Contract):
    first: str
    first_minimum: int = Field(ge=1, le=100)
    second: str
    second_minimum: int = Field(ge=1, le=100)


class Registry(Contract):
    thresholds: dict[str, tuple[int, ...]]
    relationships: tuple[Relationship, ...] = ()

    @model_validator(mode="after")
    def ordered(self) -> Registry:
        for family, levels in self.thresholds.items():
            if not levels or len(levels) > 12 or tuple(sorted(set(levels))) != levels:
                raise ValueError(f"Unordered or duplicate thresholds in {family}")
            if not all(1 <= threshold <= 100 for threshold in levels):
                raise ValueError(f"Threshold outside the supported count range for {family}")
        for pair in self.relationships:
            if pair.first not in self.thresholds or pair.second not in self.thresholds:
                raise ValueError("A relationship requires two registered count targets")
        return self

    @classmethod
    def load(cls, path: Path = REGISTRY_PATH) -> Registry:
        return cls.model_validate(tomllib.loads(path.read_text()))

    def fingerprint(self) -> str:
        return sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()

    def goals(self) -> dict[str, Definition]:
        definitions = {
            "result": Definition(family="result", operation="class"),
            "both_score": Definition(family="both_score", operation="class"),
            "scoreline": Definition(family="scoreline", operation="scoreline"),
        }
        for family in ("total_goals", "home_goals", "away_goals"):
            definitions.update(self.count(family))
        return definitions

    def count(self, family: str) -> dict[str, Definition]:
        return {
            family: Definition(family=family, operation="count"),
            **{
                threshold_name(family, minimum): Definition(
                    family=family, operation="threshold", minimum=minimum
                )
                for minimum in self.thresholds.get(family, ())
            },
        }


def threshold_name(family: str, minimum: int) -> str:
    if family == "total_goals":
        return f"at_least_{minimum}_goals"
    if family in {"home_goals", "away_goals"}:
        return f"{family.split('_')[0]}_at_least_{minimum}_goals"
    return f"{family}_at_least_{minimum}"


def project_goals(
    matrix: list[list[float]], definitions: Mapping[str, Definition]
) -> dict[str, list[float]]:
    base = categories(matrix)
    return {
        key: (
            [value for row in matrix for value in row]
            if event.operation == "scoreline"
            else list(goal_threshold(base[event.family], event.minimum))
            if event.minimum is not None
            else base[event.family]
        )
        for key, event in definitions.items()
    }


def actual_goal_event(event: Definition, home: int, away: int) -> int:
    if event.operation == "scoreline":
        return home * SCORE_GRID_SIZE + away if max(home, away) < SCORE_GRID_SIZE else 169
    values = {
        "result": 0 if home > away else 1 if home == away else 2,
        "both_score": int(home > 0 and away > 0),
        "home_goals": home,
        "away_goals": away,
        "total_goals": home + away,
    }
    value = values[event.family]
    return int(value >= event.minimum) if event.minimum is not None else value


class GoalForecast(Contract):
    identity: ModelIdentity
    training_cutoff: AwareDatetime
    status: Literal["reference", "research", "shadow", "approved"]
    calibration: Literal[
        "venue-poisson",
        "training-only-dixon-coles",
        "validation-count-and-dixon-coles",
        "context-joint-prospective",
    ]
    artifact_record: str | None
    registry: str
    definitions: dict[str, Definition]
    rates: tuple[float, float]
    rho: float = 0
    probabilities: dict[str, list[float]]
    observed_inputs: dict[str, tuple[str, ...]] = {}
    missing_inputs: dict[str, tuple[str, ...]] = {}


class FixtureComparison(Contract):
    reference: GoalForecast
    challenger: GoalForecast | None = None
    missing_challenger: str | None = None


def goal_forecast(
    identity: ModelIdentity,
    training_cutoff: AwareDatetime,
    goal_rates: tuple[float, float],
    registry: Registry,
    *,
    status: Literal["reference", "research", "shadow", "approved"] = "reference",
    artifact_record: str | None = None,
    rho: float = 0,
    inputs: dict[str, tuple[str, ...]] | None = None,
    missing: dict[str, tuple[str, ...]] | None = None,
    validated_count_calibration: bool = False,
    matrix: list[list[float]] | None = None,
) -> GoalForecast:
    definitions = registry.goals()
    return GoalForecast(
        identity=identity,
        training_cutoff=training_cutoff,
        status=status,
        calibration=(
            "venue-poisson"
            if status == "reference"
            else "validation-count-and-dixon-coles"
            if validated_count_calibration
            else "training-only-dixon-coles"
        ),
        artifact_record=artifact_record,
        registry=registry.fingerprint(),
        definitions=definitions,
        rates=goal_rates,
        rho=rho,
        probabilities=project_goals(matrix or grid(*goal_rates, rho), definitions),
        observed_inputs=inputs or {},
        missing_inputs=missing or {},
    )


def coherent_joint_frequencies(
    training: Sequence[Mapping[str, int]],
    holdout: Sequence[Mapping[str, int]],
    pair: Relationship,
) -> dict[str, int | float | list[int] | None]:
    from statistics import mean

    from agentcore.domains.football.daily.math import score

    def cells(rows: Sequence[Mapping[str, int]]) -> list[int]:
        return [
            2 * int(row[pair.first] >= pair.first_minimum)
            + int(row[pair.second] >= pair.second_minimum)
            for row in rows
            if pair.first in row and pair.second in row
        ]

    train, test = cells(training), cells(holdout)
    joint_counts = [train.count(cell) for cell in range(4)]
    if min(len(train), len(test)) < 20:
        return {"train": len(train), "test": len(test)}
    weights = [(count + 0.5) / (len(train) + 2) for count in joint_counts]
    conditionals = [truth % 2 for truth in test if truth >= 2]
    chance = weights[3] / (weights[2] + weights[3])
    marginal = weights[1] + weights[3]
    return {
        "train": len(train),
        "test": len(test),
        "training_joint_cells": joint_counts,
        "test_joint_log_loss": score([(weights, truth) for truth in test]).log_loss,
        "conditional_sample": len(conditionals),
        "conditional_estimate": chance,
        "conditional_brier": mean((truth - chance) ** 2 for truth in conditionals)
        if conditionals
        else None,
        "marginal_brier": mean((truth - marginal) ** 2 for truth in conditionals)
        if conditionals
        else None,
    }
