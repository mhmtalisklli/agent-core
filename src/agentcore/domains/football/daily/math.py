"""Deterministic probability, retrospective metrics and synthetic accounting."""

from collections import Counter, defaultdict
from math import isclose, isfinite, log, sqrt
from random import Random
from statistics import mean, pstdev
from typing import Literal

from pydantic import AwareDatetime, Field

from agentcore.contracts import Contract
from agentcore.domains.football.research.models import grid, outcome

MODEL = "daily-goal-grid-v1"
CATEGORIES = ("result", "home_goals", "away_goals", "total_goals", "both_score")
BLOCKED = (
    "first_half_goals",
    "second_half_goals",
    "corners",
    "cards",
    "shots",
    "shots_on_target",
    "player_performance",
)


def categories(matrix: list[list[float]]) -> dict[str, list[float]]:
    n = len(matrix)
    total = [0.0] * (2 * n - 1)
    both = [0.0, 0.0]
    for h, row in enumerate(matrix):
        for a, probability in enumerate(row):
            total[h + a] += probability
            both[int(h > 0 and a > 0)] += probability
    return dict(
        zip(
            CATEGORIES,
            (
                list(outcome(matrix)),
                list(map(sum, matrix)),
                list(map(sum, zip(*matrix, strict=True))),
                total,
                both,
            ),
            strict=True,
        )
    )


GOAL_THRESHOLDS = (2, 3, 4)


def goal_threshold(total: list[float], minimum: int) -> tuple[float, float]:
    """Probability below and at or above an integer total-goal threshold."""
    return sum(total[:minimum]), sum(total[minimum:])


def expected_goals(distribution: list[float]) -> float:
    return sum(index * value for index, value in enumerate(distribution))


def targets(home: int, away: int) -> dict[str, int]:
    return dict(
        zip(
            CATEGORIES,
            (
                0 if home > away else 1 if home == away else 2,
                home,
                away,
                home + away,
                int(home > 0 and away > 0),
            ),
            strict=True,
        )
    )


def valid(p: list[float]) -> bool:
    return (
        bool(p)
        and all(isfinite(item) and 0 <= item <= 1 for item in p)
        and isclose(sum(p), 1, abs_tol=1e-9)
    )


class Scores(Contract):
    count: int
    accuracy: float
    brier: float
    log_loss: float
    ece: float
    accuracy_interval: tuple[float, float]
    balanced_accuracy: float | None = None
    event_calibration: float | None = None
    count_mae: float | None = None
    mean_bias: float | None = None


def score(rows: list[tuple[list[float], int]], *, count: bool = False) -> Scores:
    bins: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    event_bins: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    class_counts: Counter[int] = Counter()
    class_hits: Counter[int] = Counter()
    for p, y in rows:
        guess = max(range(len(p)), key=p.__getitem__)
        bins[min(4, int(5 * p[guess]))].append((p[guess], guess == y))
        class_counts[y] += 1
        class_hits[y] += guess == y
        if len(p) == 2:
            event_bins[min(4, int(5 * p[1]))].append((p[1], y == 1))
    n = len(rows)
    accuracy = sum(hit for entries in bins.values() for _, hit in entries) / n
    z = 1.96
    den = 1 + z * z / n
    middle = (accuracy + z * z / (2 * n)) / den
    radius = z * sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / den
    residuals = [expected_goals(p) - y for p, y in rows] if count else []
    return Scores(
        count=n,
        accuracy=accuracy,
        brier=mean(
            sum((v - (i == y)) ** 2 for i, v in enumerate(p)) + (y >= len(p)) for p, y in rows
        ),
        log_loss=mean(-log(max(1e-12, p[y] if y < len(p) else 0)) for p, y in rows),
        ece=sum(
            len(cell) * abs(mean(p for p, _ in cell) - mean(h for _, h in cell))
            for cell in bins.values()
        )
        / n,
        accuracy_interval=(max(0, middle - radius), min(1, middle + radius)),
        balanced_accuracy=mean(class_hits[k] / n_k for k, n_k in class_counts.items())
        if len(class_counts) == len(rows[0][0])
        else None,
        event_calibration=sum(abs(sum(p - y for p, y in cell)) for cell in event_bins.values()) / n
        if event_bins
        else None,
        count_mae=mean(map(abs, residuals)) if residuals else None,
        mean_bias=mean(residuals) if residuals else None,
    )


class MarketObservation(Contract):
    source: str
    reference: str
    license: str
    historical_fixture: str
    category: str
    selection: str
    decimal_price: float = Field(gt=1, allow_inf_nan=False)
    timestamp_precision: Literal["second", "minute", "date", "unknown"]
    observed_at: AwareDatetime
    kickoff: AwareDatetime

    def implied(self) -> float:
        return 1 / self.decimal_price


def historical_comparison(
    observations: list[MarketObservation], as_of: AwareDatetime
) -> dict[tuple[str, str, str, str], tuple[float, ...]]:
    series: dict[tuple[str, str, str, str], list[float]] = defaultdict(list)
    for item in sorted(observations, key=lambda row: row.observed_at):
        if (
            not item.license.strip()
            or item.timestamp_precision in {"unknown", "date"}
            or not item.observed_at < item.kickoff <= as_of
        ):
            continue
        series[item.historical_fixture, item.category, item.selection, item.source].append(
            item.implied()
        )
    return {key: tuple(values) for key, values in series.items()}


class Simulation(Contract):
    seed: int
    samples: int
    assumptions: Literal["synthetic-joint-accounting-v1"] = "synthetic-joint-accounting-v1"
    net: float
    max_drawdown: float
    volatility: float
    negative_frequency: float
    joint_frequency: float


def simulate(seed: int = 1101, samples: int = 2000) -> Simulation:
    if not 1 <= samples <= 10000:
        raise ValueError("Invalid simulation size")
    distribution = grid(1.5, 1.2)
    cells = [(i, j) for i in range(13) for j in range(13)]
    weights = [v for row in distribution for v in row]
    draws = Random(seed).choices(cells, weights=weights, k=samples)
    # Fixed virtual accounting for two correlated labels from the same synthetic outcome.
    changes = [int(h > a) + int(h > 0 and a > 0) - 1 for h, a in draws]
    net = high = drawdown = 0
    for change in changes:
        net += change
        high = max(net, high)
        drawdown = max(drawdown, high - net)
    return Simulation(
        seed=seed,
        samples=samples,
        net=net,
        max_drawdown=drawdown,
        volatility=pstdev(changes),
        negative_frequency=mean(v < 0 for v in changes),
        joint_frequency=mean(v == 1 for v in changes),
    )
