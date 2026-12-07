"""Versioned, deterministic CPU baselines without learned external dependencies."""

from math import exp, factorial, log
from statistics import mean

from agentcore.domains.football.research.features import Feature, Sample

MODEL_VERSION = "football-baselines-v1"
NAMES = ("frequency", "elo", "poisson", "dixon_coles", "logistic", "equal", "validation")
type Probability = tuple[float, float, float]


def normalized(values: list[float]) -> Probability:
    smooth = [max(1e-12, item) for item in values]
    total = sum(smooth)
    return smooth[0] / total, smooth[1] / total, smooth[2] / total


def softmax(values: list[float]) -> Probability:
    peak = max(values)
    return normalized([exp(value - peak) for value in values])


def rates(feature: Feature) -> tuple[float, float]:
    def blend(attack: float | None, defense: float | None, locality: float) -> float:
        values = [value for value in (attack, defense) if value is not None]
        return min(4.5, max(0.12, (sum(values) + 2 * locality) / (len(values) + 2)))

    return (
        blend(feature.home_attack, feature.away_defense, feature.league_home),
        blend(feature.away_attack, feature.home_defense, feature.league_away),
    )


def tau(home: int, away: int, a: float, b: float, rho: float) -> float:
    return {(0, 0): 1 - a * b * rho, (0, 1): 1 + a * rho, (1, 0): 1 + b * rho, (1, 1): 1 - rho}.get(
        (home, away), 1.0
    )


def grid(a: float, b: float, rho: float = 0.0) -> list[list[float]]:
    if not -0.2 <= rho <= 0.2 or min(a, b) <= 0:
        raise ValueError("Invalid goal distribution parameters")
    x = [exp(-a) * a**k / factorial(k) for k in range(13)]
    y = [exp(-b) * b**k / factorial(k) for k in range(13)]
    raw = [[p * q for q in y] for p in x]
    if rho:
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            raw[i][j] *= tau(i, j, a, b, rho)
            if raw[i][j] <= 0:
                raise ValueError("Non-positive Dixon-Coles cell")
    total = sum(map(sum, raw))
    return [[value / total for value in row] for row in raw]


def outcome(matrix: list[list[float]]) -> Probability:
    values = [0.0, 0.0, 0.0]
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            values[0 if i > j else 1 if i == j else 2] += value
    return normalized(values)


def fit_rho(train: list[Sample]) -> float:
    pairs = [(item.goals, rates(item.feature)) for item in train]
    return max(
        (-0.18, -0.14, -0.1, -0.06, -0.02, 0.0, 0.02, 0.04),
        key=lambda rho: sum(log(tau(h, a, x, y, rho)) for (h, a), (x, y) in pairs),
    )


class Baselines:
    def __init__(self, train: list[Sample]) -> None:
        if len(train) < 20:
            raise ValueError("Insufficient training data")
        self.frequency = normalized(
            [1 + sum(item.outcome == k for item in train) for k in range(3)]
        )
        # Fixed finite grid keeps tau positive for the declared goal-rate bounds.
        self.rho = fit_rho(train)
        vectors = [(item.feature.vector(), item.outcome) for item in train]
        width = len(vectors[0][0])
        self.weights = [[0.0] * width for _ in range(3)]
        for _ in range(65):
            gradients = [[0.0] * width for _ in range(3)]
            for inputs, target in vectors:
                predicted = self.logistic(inputs)
                for k, row in enumerate(gradients):
                    error = predicted[k] - (target == k)
                    for j, value in enumerate(inputs):
                        row[j] += error * value
            for k, row in enumerate(self.weights):
                for j in range(width):
                    row[j] -= 0.25 * (gradients[k][j] / len(vectors) + (0.025 * row[j] if j else 0))

    def logistic(self, features: tuple[float, ...]) -> Probability:
        return softmax(
            [sum(a * b for a, b in zip(features, row, strict=True)) for row in self.weights]
        )

    def predict(self, feature: Feature) -> dict[str, Probability]:
        a, b = rates(feature)
        skill = 1 / (1 + 10 ** ((feature.away_elo - feature.home_elo - 55) / 400))
        draw = min(0.45, max(0.12, self.frequency[1] * (1 - 0.65 * abs(2 * skill - 1))))
        values = {
            "frequency": self.frequency,
            "elo": normalized([(1 - draw) * skill, draw, (1 - draw) * (1 - skill)]),
            "poisson": outcome(grid(a, b)),
            "dixon_coles": outcome(grid(a, b, self.rho)),
            "logistic": self.logistic(feature.vector()),
        }
        values["equal"] = normalized([mean(p[k] for p in values.values()) for k in range(3)])
        return values
