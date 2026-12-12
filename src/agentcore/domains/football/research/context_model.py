"""Content-addressed learned parameters and coherent statistical families."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from json import dumps
from math import comb, exp, fsum, isfinite
from typing import Literal, get_args

from pydantic import AwareDatetime, Field, model_validator

from agentcore.contracts import Contract
from agentcore.domains.football.daily.math import valid
from agentcore.domains.football.research.calendar_pressure import SCHEMA
from agentcore.domains.football.research.data_rights import LICENSES
from agentcore.domains.football.research.data_rights import OPEN_RIGHTS as OPEN_RIGHTS
from agentcore.domains.football.research.events import Definition, Registry, project_goals
from agentcore.domains.football.research.factor_models import Fitted
from agentcore.domains.football.research.factor_registry import DiscoveredFactor
from agentcore.domains.football.research.models import grid
from agentcore.domains.football.research.unified_model import (
    Fraction,
    conversion_log_probability,
)

type Family = Literal["goals", "corners", "shots", "yellow_cards", "red_cards", "fouls"]
FAMILIES: tuple[Family, ...] = get_args(Family.__value__)
GOALS = (
    "result",
    "both_score",
    "home_goals",
    "away_goals",
    "total_goals",
    "first_half_goals",
    "second_half_goals",
)
TARGETS: dict[Family, tuple[str, ...]] = {
    "goals": GOALS,
    "corners": ("corners", "home_corners", "away_corners"),
    "shots": (
        "shots",
        "home_shots",
        "away_shots",
        "shots_on_target",
        "home_shots_on_target",
        "away_shots_on_target",
    ),
    "yellow_cards": ("yellow_cards",),
    "red_cards": ("red_cards",),
    "fouls": ("fouls",),
}
HEADS: dict[Family, tuple[str, ...]] = {
    "goals": ("home_goals", "away_goals"),
    "corners": ("home_corners", "away_corners"),
    "shots": ("home_shots", "away_shots"),
    "yellow_cards": ("yellow_cards",),
    "red_cards": ("red_cards",),
    "fouls": ("fouls",),
}
VERSION: Literal["football-context-joint-v1"] = "football-context-joint-v1"
type Shift = tuple[float, float, float, float, float]
ZERO_SHIFT: Shift = (0.0, 0.0, 0.0, 0.0, 0.0)


class CountPrior(Contract):
    pooled: float = Field(gt=0, le=100)
    by_competition: dict[str, float]

    def mean(self, league: str) -> float:
        return self.by_competition.get(league, self.pooled)


def valid_shift(shift: Shift) -> bool:
    return all(isfinite(value) and abs(value) <= 5 for value in shift)


def fingerprint(value: object) -> str:
    return sha256(
        dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


class Rights(Contract):
    source: str
    license: str
    expires_at: AwareDatetime | None = None
    ongoing_training_and_use: bool

    def valid_at(self, now: AwareDatetime) -> bool:
        return (
            self.ongoing_training_and_use
            and self.expires_at is None
            and LICENSES.get(self.source) == self.license
        )


def convolution(left: list[float], right: list[float]) -> list[float]:
    result = [0.0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i + j] += a * b
    return result


def subset(distribution: list[float], fraction: float) -> list[float]:
    result = [0.0] * len(distribution)
    for total, probability in enumerate(distribution):
        for first in range(total + 1):
            result[first] += (
                probability
                * comb(total, first)
                * fraction**first
                * (1 - fraction) ** (total - first)
            )
    return result


def count_mass(rate: float) -> list[float]:
    cells = [exp(-rate)]
    for count in range(1, 128):
        cells.append(cells[-1] * rate / count)
    return [*cells, max(0.0, 1 - fsum(cells))]


def conditional_counts(
    base: list[float],
    rate: float,
    share: float,
    dispersion: float,
    concentration: float,
) -> list[float]:
    from agentcore.domains.football.research.forecast_values import count_distribution

    if not concentration:
        # Binomial thinning preserves the Poisson or gamma-Poisson family.
        return count_distribution(rate * share, dispersion)
    output = [0.0] * len(base)
    for trials, mass in enumerate(base):
        if not mass:
            continue
        value = exp(conversion_log_probability(trials, 0, share, concentration))
        alpha, beta = share * concentration, (1 - share) * concentration
        for hits in range(trials + 1):
            output[hits] += mass * value
            if hits < trials:
                value *= (
                    (trials - hits) * (hits + alpha) / ((hits + 1) * (trials - hits - 1 + beta))
                )
    return output


class Law(Contract):
    family: Family
    rates: tuple[float, ...]
    shares: tuple[float, ...] = ()
    rho: float = 0.0
    shift: Shift = Field(default=ZERO_SHIFT, exclude_if=lambda x: x == ZERO_SHIFT)
    dispersion: tuple[float, ...] = Field(default=(), exclude_if=lambda x: not x)
    concentration: tuple[float, ...] = Field(default=(), exclude_if=lambda x: not x)

    @model_validator(mode="after")
    def physical(self) -> Law:
        if len(self.rates) != len(HEADS[self.family]) or any(
            not isfinite(value) or not 0.01 <= value <= (8 if self.family == "goals" else 60)
            for value in self.rates
        ):
            raise ValueError("Invalid count intensities")
        n = 2 if self.family in {"goals", "shots"} else 0
        if len(self.shares) != n or any(
            not isfinite(value) or not 0 < value < 1 for value in self.shares
        ):
            raise ValueError("Invalid conditional allocation")
        if not -0.2 <= self.rho <= 0.2 or (self.family != "goals" and self.rho):
            raise ValueError("Invalid joint score correction")
        if (
            not valid_shift(self.shift)
            or self.family != "goals"
            and self.shift != ZERO_SHIFT
            or self.dispersion
            and (
                self.family == "goals"
                or len(self.dispersion) != len(self.rates)
                or any(not isfinite(value) or not 0 <= value <= 5 for value in self.dispersion)
            )
            or self.concentration
            and (
                self.family != "shots"
                or not self.dispersion
                or len(self.concentration) != 2
                or any(not isfinite(value) or not 0 <= value <= 128 for value in self.concentration)
            )
        ):
            raise ValueError("Invalid coherent calibration parameters")
        return self

    def goal_matrix(self) -> list[list[float]]:
        if self.family != "goals":
            raise ValueError("Only a goals model defines a score grid")
        matrix = grid(self.rates[0], self.rates[1], self.rho)
        if self.shift == ZERO_SHIFT:
            return matrix
        win, draw, location, both, tail = self.shift
        weighted = [
            [
                p
                * exp(
                    (win if h > a else draw if h == a else 0.0)
                    + location * min(4.0, (h + a) / 3)
                    + both * (h > 0 and a > 0)
                    + tail * (h + a >= 4)
                )
                for a, p in enumerate(row)
            ]
            for h, row in enumerate(matrix)
        ]
        mass = fsum(map(fsum, weighted))
        return [[value / mass for value in row] for row in weighted]

    def project(self, registry: Registry) -> tuple[dict[str, Definition], dict[str, list[float]]]:
        if self.family == "goals":
            matrix = self.goal_matrix()
            definitions = registry.goals()
            probabilities = project_goals(matrix, definitions)
            # Allocate each team's regulation score to either half. The score grid is shared
            # with result, BTTS and full totals, including when it uses a Dixon-Coles correction.
            for name, hshare, ashare in (
                ("first_half_goals", self.shares[0], self.shares[1]),
                ("second_half_goals", 1 - self.shares[0], 1 - self.shares[1]),
            ):
                parts_h = [subset([0.0] * n + [1.0], hshare) for n in range(len(matrix))]
                parts_a = [subset([0.0] * n + [1.0], ashare) for n in range(len(matrix[0]))]
                marginal = [0.0] * len(probabilities["total_goals"])
                for h, row in enumerate(matrix):
                    for a, mass in enumerate(row):
                        for goals, part in enumerate(convolution(parts_h[h], parts_a[a])):
                            marginal[goals] += mass * part
                definitions.update(registry.count(name))
                probabilities.update(expand(name, marginal, registry))
        else:
            definitions = {}
            probabilities = {}
            if self.dispersion:
                from agentcore.domains.football.research.forecast_values import count_distribution

                parents = [
                    count_distribution(rate, spread)
                    for rate, spread in zip(self.rates, self.dispersion, strict=True)
                ]
            else:
                parents = list(map(count_mass, self.rates))
            heads = dict(zip(HEADS[self.family], parents, strict=True))
            if self.family in {"corners", "shots"}:
                children = list(heads.values())
                heads[self.family] = convolution(*children)
                if self.family == "shots":
                    if self.dispersion:
                        on_home, on_away = (
                            conditional_counts(*terms)
                            for terms in zip(
                                children,
                                self.rates,
                                self.shares,
                                self.dispersion,
                                self.concentration or (0.0, 0.0),
                                strict=True,
                            )
                        )
                    else:
                        on_home = subset(children[0], self.shares[0])
                        on_away = subset(children[1], self.shares[1])
                    heads.update(
                        home_shots_on_target=on_home,
                        away_shots_on_target=on_away,
                        shots_on_target=convolution(on_home, on_away),
                    )
            for name, probability in heads.items():
                definitions.update(registry.count(name))
                probabilities.update(expand(name, probability, registry))
        if not all(valid(p) for p in probabilities.values()):
            raise ValueError("Invalid marginal from joint parameterization")
        return definitions, probabilities


def expand(name: str, probability: list[float], registry: Registry) -> dict[str, list[float]]:
    return {
        key: probability
        if event.minimum is None
        else [fsum(probability[: event.minimum]), fsum(probability[event.minimum :])]
        for key, event in registry.count(name).items()
    }


class Artifact(Contract):
    version: Literal["football-context-joint-v1"] = VERSION
    feature_schema: Literal["calendar-pressure-v1"] = SCHEMA
    family: Family
    dataset: str = Field(pattern=r"^[a-f0-9]{64}$")
    trained_at: AwareDatetime
    training_through: AwareDatetime
    rights: tuple[Rights, ...]
    registry: str = Field(pattern=r"^[a-f0-9]{64}$")
    heads: dict[str, Fitted]
    shares: tuple[float, ...] = ()
    recipe: Literal[
        "context",
        "rolling-365",
        "result-shrinkage",
        "coherent-calibration",
        "unified-count",
        "shot-volume-conversion",
        "factor-discovery",
    ] = Field(default="context", exclude_if=lambda x: x == "context")
    factors: tuple[DiscoveredFactor, ...] = Field(default=(), exclude_if=lambda x: not x)
    goal_calibration: dict[str, Shift] = Field(default_factory=dict, exclude_if=lambda x: not x)
    count_priors: dict[str, CountPrior] = Field(default_factory=dict, exclude_if=lambda x: not x)
    allocations: tuple[Fraction, ...] = Field(default=(), exclude_if=lambda x: not x)
    conversion: tuple[float, ...] = Field(default=(), exclude_if=lambda x: not x)

    def weight_hash(self) -> str:
        return fingerprint(
            {
                "heads": {k: v.model_dump(mode="json") for k, v in self.heads.items()},
                "shares": self.shares,
            }
            | self.model_dump(
                mode="json",
                include={
                    "goal_calibration",
                    "count_priors",
                    "allocations",
                    "conversion",
                    "factors",
                },
            )
        )

    def key(self) -> str:
        return f"context-artifact:{fingerprint(self.model_dump(mode='json'))}"

    def check(self, now: AwareDatetime, registry: str) -> str | None:
        if self.training_through >= self.trained_at or self.trained_at > now:
            return "invalid_training_cutoff"
        if not self.rights or not all(permission.valid_at(now) for permission in self.rights):
            return "unverified_or_expired_rights"
        if self.registry != registry or self.feature_schema != SCHEMA:
            return "feature_or_event_schema_changed"
        if self.heads.keys() != set(HEADS[self.family]):
            return "missing_family_components"
        if (
            self.goal_calibration
            and (
                self.family != "goals"
                or "" not in self.goal_calibration
                or not all(map(valid_shift, self.goal_calibration.values()))
            )
            or self.count_priors
            and (
                self.family == "goals"
                or self.count_priors.keys() != self.heads.keys()
                or any(
                    not 0 < value <= 100
                    for prior in self.count_priors.values()
                    for value in prior.by_competition.values()
                )
            )
            or self.allocations
            and (
                self.family != "shots"
                or not self.count_priors
                or len(self.allocations) != 2
                or any(
                    not 0 < value < 1
                    for part in self.allocations
                    for value in part.competition.values()
                )
            )
        ):
            return "invalid_family_calibration"
        try:
            for name, fit in self.heads.items():
                width = len(fit.names)
                if (
                    fit.category != name
                    or len(set(fit.names)) != width
                    or any(
                        len(x) != width for x in (fit.scales, fit.centers, fit.weights, fit.missing)
                    )
                    or any(len(x) != width for x in fit.league_slopes.values())
                    or any(scale <= 0 for scale in fit.scales)
                ):
                    return "invalid_coefficients"
                fit.predict({}, "", 1.0)
            self.weight_hash()
            Law(
                family=self.family,
                rates=(1.0,) * len(self.heads),
                shares=tuple(part.pooled for part in self.allocations) or self.shares,
                dispersion=tuple(self.heads[k].dispersion for k in HEADS[self.family])
                if self.count_priors
                else (),
                concentration=self.conversion,
            )
        except (ArithmeticError, ValueError):
            return "corrupted_or_incoherent_artifact"
        return None

    def predict(
        self, league: str, values: Mapping[str, float], offsets: Mapping[str, float]
    ) -> Law:
        calculated = with_factors(values, self.factors, league)
        return Law(
            family=self.family,
            rates=tuple(
                self.heads[k].predict(
                    calculated,
                    league,
                    self.count_priors[k].mean(league) if self.count_priors else offsets[k],
                )
                for k in HEADS[self.family]
            ),
            shares=tuple(part.probability(league) for part in self.allocations) or self.shares,
            shift=self.goal_calibration.get(league, self.goal_calibration.get("", ZERO_SHIFT)),
            dispersion=tuple(self.heads[k].dispersion for k in HEADS[self.family])
            if self.count_priors
            else (),
            concentration=self.conversion,
        )

    def effects(self, values: Mapping[str, float], league: str) -> dict[str, dict[str, float]]:
        # Units are changes in log intensity before final model clipping.
        values = with_factors(values, self.factors, league)
        return {
            name: {
                feature: float(
                    round(
                        (weight + fit.league_slopes.get(league, (0.0,) * len(fit.names))[i])
                        * min(5, max(-5, (values[feature] - fit.centers[i]) / fit.scales[i])),
                        6,
                    )
                )
                for i, (feature, weight) in enumerate(zip(fit.names, fit.weights, strict=True))
                if feature in values
            }
            for name, fit in self.heads.items()
        }


def with_factors(
    values: Mapping[str, float], factors: tuple[DiscoveredFactor, ...], league: str
) -> Mapping[str, float]:
    if not factors:
        return values
    return dict(values) | {
        factor.column: factor.value(values[factor.left], values[factor.right])
        for factor in factors
        if (not factor.competitions or league in factor.competitions)
        and factor.left in values
        and factor.right in values
    }
