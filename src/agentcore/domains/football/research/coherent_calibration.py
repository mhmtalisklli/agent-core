"""Regularized calibration on the joint support of frozen football simulations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator

from agentcore.contracts import Contract
from agentcore.domains.football.research.unified_model import Draws, TrainingRow

VERSION: Literal["joint-support-calibration-v1"] = "joint-support-calibration-v1"
MIN_FIT = 40
MIN_DAYS = 5
CONTEXT_FIELDS = ("home.rest_calendar_days", "away.rest_calendar_days")
type Variant = Literal["draw", "location", "no_halves", "tail", "context"]
type Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Term:
    target: str
    operation: Literal["scale", "at_least", "equal", "hinge"]
    amount: int

    def measure(self, values: Draws) -> Vector:
        if self.operation == "at_least":
            return np.asarray(values >= self.amount, dtype=np.float64)
        if self.operation == "equal":
            return np.asarray(values == self.amount, dtype=np.float64)
        if self.operation == "hinge":
            scaled = (values - self.amount) / max(1, self.amount / 3)
            return np.asarray(np.clip(scaled, 0.0, 4.0), dtype=np.float64)
        return np.asarray(np.clip(values / self.amount, -4.0, 4.0), dtype=np.float64)


@dataclass(frozen=True)
class Group:
    targets: tuple[str, ...]
    location: tuple[Term, ...]
    tails: tuple[Term, ...]

    def terms(self, variant: Variant) -> tuple[Term, ...]:
        if variant == "draw":
            return (Term("result", "equal", 1),)
        terms = self.location if variant == "location" else self.location + self.tails
        return (
            tuple(t for t in terms if t.target != "half_balance")
            if variant == "no_halves"
            else terms
        )


GROUPS = {
    "goals": Group(
        (
            "result",
            "both_score",
            "total_goals",
            "home_goals",
            "away_goals",
            "first_half_goals",
            "second_half_goals",
            "first_half_home_goals",
            "first_half_away_goals",
            "second_half_home_goals",
            "second_half_away_goals",
        ),
        (
            Term("result", "equal", 0),
            Term("result", "equal", 1),
            Term("total_goals", "scale", 3),
            Term("half_balance", "scale", 2),
        ),
        (Term("both_score", "equal", 1), Term("total_goals", "at_least", 4)),
    ),
    "corners": Group(
        ("corners", "home_corners", "away_corners"),
        (Term("corners", "scale", 10), Term("home_corners", "scale", 5)),
        (Term("corners", "hinge", 12), Term("corners", "at_least", 14)),
    ),
    "yellow_cards": Group(
        ("yellow_cards",),
        (Term("yellow_cards", "scale", 4),),
        (Term("yellow_cards", "at_least", 5), Term("yellow_cards", "hinge", 6)),
    ),
    "red_cards": Group(
        ("red_cards",),
        (Term("red_cards", "scale", 1),),
        (Term("red_cards", "at_least", 1),),
    ),
    "shots": Group(
        (
            "shots",
            "home_shots",
            "away_shots",
            "shots_on_target",
            "home_shots_on_target",
            "away_shots_on_target",
        ),
        (Term("shots", "scale", 25), Term("shots_on_target", "scale", 8)),
        (Term("shots_on_target", "hinge", 10), Term("shots_on_target", "at_least", 12)),
    ),
    "fouls": Group(
        ("fouls",),
        (Term("fouls", "scale", 20),),
        (Term("fouls", "at_least", 24), Term("fouls", "at_least", 30)),
    ),
}


class Tilt(Contract):
    group: str
    variant: Variant
    coefficients: tuple[float, ...]
    training_fixtures: int = Field(ge=MIN_FIT)
    training_days: int = Field(ge=MIN_DAYS)
    context_fixtures: int = Field(default=0, ge=0)
    version: Literal["joint-support-calibration-v1"] = VERSION

    @model_validator(mode="after")
    def check_parameters(self) -> "Tilt":
        group = GROUPS.get(self.group)
        if (
            group is None
            or (self.variant in {"draw", "no_halves", "context"} and self.group != "goals")
            or len(self.coefficients)
            != len(group.terms(self.variant)) + (self.variant == "context")
            or not all(np.isfinite(self.coefficients))
            or self.context_fixtures > self.training_fixtures
        ):
            raise ValueError("Invalid joint calibration parameters")
        return self


@dataclass(frozen=True)
class Case:
    row: TrainingRow
    draws: Mapping[str, Draws]


def rest_difference(row: TrainingRow) -> float | None:
    home, away = (row.inputs.get(key) for key in CONTEXT_FIELDS)
    if home is None or away is None or not np.isfinite(home) or not np.isfinite(away):
        return None
    return min(1.0, max(-1.0, (home - away) / 6))


def design(
    values: Mapping[str, Draws], group: Group, variant: Variant, context: float | None
) -> Vector | None:
    terms = group.terms(variant)
    if "first_half_goals" in values and "total_goals" in values:
        values = dict(values) | {
            "half_balance": 2 * values["first_half_goals"] - values["total_goals"]
        }
    if any(term.target not in values for term in terms):
        return None
    columns = [term.measure(values[term.target]) for term in terms]
    if variant == "context":
        result = values["result"]
        contrast = (result == 0).astype(np.float64) - (result == 2).astype(np.float64)
        columns.append(contrast * (context or 0.0))
    return np.stack(columns, axis=-1)


def minimize(draws: Vector, observed: Vector, penalty: float | Vector) -> Vector:
    """Fit a ridge-penalized conditional exponential family by damped Newton steps."""
    size = draws.shape[-1]
    samples = len(draws)
    coefficients = np.zeros(size)
    regularizer = np.broadcast_to(penalty, (size,))
    prior = np.diag(regularizer)

    def objective(params: Vector) -> tuple[float, Vector]:
        logits = draws @ params
        maximum = np.max(logits, axis=1, keepdims=True)
        mass = np.exp(logits - maximum)
        normalizer = mass.sum(axis=1, keepdims=True)
        loss = np.mean(maximum + np.log(normalizer) - (observed @ params)[:, None])
        return float(loss + np.dot(regularizer, params**2) / 2), mass / normalizer

    for _ in range(18):
        loss, weights = objective(coefficients)
        means = np.einsum("ij,ijk->ik", weights, draws)
        gradient = (means - observed).mean(axis=0) + regularizer * coefficients
        if np.max(np.abs(gradient)) < 1e-6:
            break
        covariance = (
            np.einsum("ij,ijk,ijl->kl", weights, draws, draws, optimize=True) - means.T @ means
        ) / samples
        step = np.linalg.solve(covariance + prior, gradient)
        for power in range(8):
            candidate = coefficients - step * 0.5**power
            if objective(candidate)[0] < loss:
                coefficients = candidate
                break
        else:
            break
    return coefficients


def fit(cases: Sequence[Case], name: str, variant: Variant) -> Tilt | None:
    group = GROUPS[name]
    draws, actual, days = [], [], set()
    context_count = 0
    for case in cases:
        row = case.row
        context = rest_difference(row) if variant == "context" else None
        measured = {key: np.asarray([value], dtype=np.int64) for key, value in row.targets.items()}
        expected = design(case.draws, group, variant, context)
        observed = design(measured, group, variant, context)
        if expected is not None and observed is not None:
            draws.append(expected)
            actual.append(observed[0])
            days.add(row.day)
            context_count += context is not None
    if (
        len(draws) < MIN_FIT
        or len(days) < MIN_DAYS
        or (variant == "context" and context_count < MIN_FIT)
    ):
        return None
    penalty = 0.08 if variant in {"draw", "location"} else 0.16
    parameters = minimize(np.stack(draws), np.stack(actual), penalty)
    return Tilt(
        group=name,
        variant=variant,
        coefficients=tuple(map(float, parameters)),
        training_fixtures=len(draws),
        training_days=len(days),
        context_fixtures=context_count,
    )


def probabilities(case: Case, fits: Sequence[Tilt] = ()) -> tuple[dict[str, list[float]], float]:
    if not case.draws:
        return {}, 0.0
    size = len(next(iter(case.draws.values())))
    logits = np.zeros(size)
    for item in fits:
        terms = design(
            case.draws,
            GROUPS[item.group],
            item.variant,
            rest_difference(case.row),
        )
        if terms is not None:
            logits += terms @ item.coefficients
    # Temper the full tilt if a few simulated rows would otherwise dominate the forecast.
    logits -= np.max(logits)
    for scale in (1.0, 0.5, 0.25, 0.0):
        weights = np.exp(logits * scale)
        weights /= weights.sum()
        effective = 1 / float(np.sum(weights**2))
        if effective >= size * 0.35:
            break
    return {
        target: np.bincount(
            values,
            weights=weights,
            minlength={
                "result": 3,
                "both_score": 2,
            }.get(target, 1),
        ).tolist()
        for target, values in case.draws.items()
    }, effective


def anchor_goal_means(case: Case, result_prior: Sequence[float]) -> dict[str, list[float]]:
    """Align result probabilities on shared score paths while preserving both half-goal means."""
    values = case.draws
    if (
        not {"first_half_goals", "second_half_goals", "result"} <= values.keys()
        or len(result_prior) != 3
        or not all(np.isfinite(result_prior))
    ):
        return {}
    matrix = np.column_stack(
        (
            values["first_half_goals"] / 2,
            values["second_half_goals"] / 2,
            values["result"] == 0,
            values["result"] == 1,
        )
    ).astype(np.float64)
    original = matrix[:, :2].mean(axis=0)
    target = np.asarray([*original, result_prior[0], result_prior[1]])
    # A small ridge on the half coordinates stabilizes constant-support paths.
    penalty = np.asarray([1e-7, 1e-7, 0.12, 0.12])
    coefficients = minimize(matrix[None, :, :], target[None, :], penalty)
    logits = matrix @ coefficients
    mass = np.exp(logits - np.max(logits))
    weights = mass / mass.sum()
    if np.max(np.abs(weights @ matrix[:, :2] - original)) > 1e-4 or 1 / float(
        np.sum(weights**2)
    ) < 0.5 * len(weights):
        weights = np.full(len(weights), 1 / len(weights))
    return {
        name: np.bincount(
            values[name], weights=weights, minlength={"result": 3, "both_score": 2}.get(name, 1)
        ).tolist()
        for name in GROUPS["goals"].targets
        if name in values
    }
