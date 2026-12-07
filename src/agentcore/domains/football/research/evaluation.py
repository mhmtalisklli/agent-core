"""Fixed chronological development/validation/test partitions and metrics."""

from math import log, sqrt
from statistics import mean

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.research.features import Sample, replay
from agentcore.domains.football.research.models import (
    NAMES,
    Baselines,
    Probability,
    normalized,
)


class CalibrationBin(Contract):
    count: int
    probability: float
    empirical: float


class Metrics(Contract):
    count: int
    accuracy: float
    balanced_accuracy: float | None
    brier: float
    log_loss: float
    confusion: tuple[tuple[int, ...], ...]
    calibration: tuple[CalibrationBin, ...]
    ece: float
    accuracy_interval: tuple[float, float]
    seasonal_accuracy: dict[str, float]


class Evaluation(Contract):
    competition: str
    population: int
    observed_labels: int
    train: int = 0
    validation: int = 0
    test: int = 0
    excluded: int = 0
    windows: dict[str, tuple[str, str]]
    models: dict[str, Metrics]
    weights: dict[str, float]
    temperatures: dict[str, float]
    reason: str | None = None
    fitted: dict[str, float | list[float] | list[list[float]]] = {}


def likelihood(rows: list[tuple[Sample, Probability]]) -> float:
    return mean(-log(max(1e-12, p[sample.outcome])) for sample, p in rows)


def temperature(p: Probability, t: float) -> Probability:
    return normalized([value ** (1 / t) for value in p])


def metrics(rows: list[tuple[Sample, Probability]]) -> Metrics:
    matrix = [[0] * 3 for _ in range(3)]
    confidence: list[list[tuple[float, bool]]] = [[] for _ in range(5)]
    seasons: dict[str, list[bool]] = {}
    for sample, p in rows:
        guess = max(range(3), key=lambda k: p[k])
        matrix[sample.outcome][guess] += 1
        correct = sample.outcome == guess
        confidence[min(4, int(p[guess] * 5))].append((p[guess], correct))
        seasons.setdefault(sample.feature.season, []).append(correct)
    bins = tuple(
        CalibrationBin(
            count=len(cell),
            probability=mean(p for p, _ in cell),
            empirical=mean(v for _, v in cell),
        )
        for cell in confidence
        if cell
    )
    n = len(rows)
    accuracy = sum(matrix[i][i] for i in range(3)) / n
    recalls = [matrix[i][i] / sum(matrix[i]) for i in range(3) if sum(matrix[i])]
    z = 1.96
    denominator = 1 + z * z / n
    center = (accuracy + z * z / (2 * n)) / denominator
    radius = z * sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / denominator
    return Metrics(
        count=n,
        accuracy=accuracy,
        balanced_accuracy=mean(recalls) if len(recalls) == 3 else None,
        brier=mean(sum((p[k] - (s.outcome == k)) ** 2 for k in range(3)) for s, p in rows),
        log_loss=likelihood(rows),
        confusion=tuple(tuple(row) for row in matrix),
        calibration=bins,
        ece=sum(b.count * abs(b.probability - b.empirical) for b in bins) / n,
        accuracy_interval=(max(0, center - radius), min(1, center + radius)),
        seasonal_accuracy={key: mean(values) for key, values in seasons.items()},
    )


def combine(probabilities: dict[str, Probability], weights: dict[str, float]) -> Probability:
    return normalized(
        [sum(weight * probabilities[key][i] for key, weight in weights.items()) for i in range(3)]
    )


def partition(samples: list[Sample]) -> tuple[list[Sample], list[Sample], list[Sample]]:
    days = sorted({row.feature.cutoff for row in samples})
    if len(days) < 10:
        return [], [], []
    validation_start, test_start = days[len(days) * 6 // 10], days[len(days) * 8 // 10]
    return (
        [row for row in samples if row.feature.cutoff < validation_start],
        [row for row in samples if validation_start <= row.feature.cutoff < test_start],
        [row for row in samples if row.feature.cutoff >= test_start],
    )


def evaluate(competition: str, fixtures: list[Fixture]) -> Evaluation:
    samples = replay(fixtures)
    train, val, test = partition(
        [row for row in samples if min(row.feature.home_games, row.feature.away_games) >= 2]
    )
    common = dict(
        competition=competition,
        population=len(fixtures),
        observed_labels=len(samples),
        train=len(train),
        validation=len(val),
        test=len(test),
        excluded=len(fixtures) - len(train) - len(val) - len(test),
    )
    if len(train) < 20 or len(val) < 8 or len(test) < 8:
        return Evaluation.model_validate(
            {
                **common,
                "windows": {},
                "models": {},
                "weights": {},
                "temperatures": {},
                "reason": "insufficient_chronological_support",
            }
        )
    baselines = Baselines(train)
    evaluated = [(row, baselines.predict(row.feature)) for row in val]
    weights = {
        name: 1 / max(0.1, likelihood([(row, p[name]) for row, p in evaluated]))
        for name in NAMES[:5]
    }
    total = sum(weights.values())
    weights = {key: value / total for key, value in weights.items()}

    def ensemble(values: dict[str, Probability]) -> dict[str, Probability]:
        return {**values, "validation": combine(values, weights)}

    calibrated = [(row, ensemble(p)) for row, p in evaluated]
    temperatures = {
        name: min(
            (0.75, 0.9, 1, 1.15, 1.35, 1.65, 2.0),
            key=lambda t: likelihood([(row, temperature(p[name], t)) for row, p in calibrated]),
        )
        for name in NAMES
    }
    held = [(row, ensemble(baselines.predict(row.feature))) for row in test]
    windows = {
        name: (str(rows[0].feature.cutoff.date()), str(rows[-1].feature.cutoff.date()))
        for name, rows in (("train", train), ("validation", val), ("test", test))
    }
    return Evaluation.model_validate(
        {
            **common,
            "windows": windows,
            "weights": weights,
            "temperatures": temperatures,
            "fitted": {
                "rho": baselines.rho,
                "logistic": baselines.weights,
                "frequency": list(baselines.frequency),
            },
            "models": {
                name: metrics([(row, temperature(p[name], temperatures[name])) for row, p in held])
                for name in NAMES
            },
        }
    )
