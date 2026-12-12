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
from agentcore.domains.football.research.events import Definition, Registry, project_goals
from agentcore.domains.football.research.factor_models import Fitted
from agentcore.domains.football.research.models import grid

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
OPEN_RIGHTS = "openfootball_cc0_v1"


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
            and (self.source, self.license) == (OPEN_RIGHTS, "CC0-1.0")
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


class Law(Contract):
    family: Family
    rates: tuple[float, ...]
    shares: tuple[float, ...] = ()
    rho: float = 0.0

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
        return self

    def project(self, registry: Registry) -> tuple[dict[str, Definition], dict[str, list[float]]]:
        if self.family == "goals":
            matrix = grid(self.rates[0], self.rates[1], self.rho)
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
            heads = dict(zip(HEADS[self.family], map(count_mass, self.rates), strict=True))
            if self.family in {"corners", "shots"}:
                children = list(heads.values())
                heads[self.family] = convolution(*children)
                if self.family == "shots":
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

    def weight_hash(self) -> str:
        return fingerprint(
            {
                "heads": {k: v.model_dump(mode="json") for k, v in self.heads.items()},
                "shares": self.shares,
            }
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
            Law(family=self.family, rates=(1.0,) * len(self.heads), shares=self.shares)
        except (ArithmeticError, ValueError):
            return "corrupted_or_incoherent_artifact"
        return None

    def predict(
        self, league: str, values: Mapping[str, float], offsets: Mapping[str, float]
    ) -> Law:
        return Law(
            family=self.family,
            rates=tuple(
                self.heads[k].predict(values, league, offsets[k]) for k in HEADS[self.family]
            ),
            shares=self.shares,
        )

    def effects(self, values: Mapping[str, float], league: str) -> dict[str, dict[str, float]]:
        # Units are changes in log intensity before final model clipping.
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
