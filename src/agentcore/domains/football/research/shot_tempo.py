"""Retrospective shot-count mixture and controls with the same regulation exposure."""

from collections import Counter
from math import exp, log, pi, sqrt

from numpy.polynomial.hermite import hermgauss

REVISION = "shot-tempo-mean-controls-v1"
REFERENCE = "validation_selected_poisson"
MEAN_SHIFT = "tempo_mean_poisson"
CENTERED = "mean_preserving_shot_tempo"
UNCENTERED = "shared_shot_tempo"
SIGMAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60)
NODES, WEIGHTS = hermgauss(32)
NORMAL_POINTS = tuple(
    (sqrt(2) * float(node), float(weight) / sqrt(pi))
    for node, weight in zip(NODES, WEIGHTS, strict=True)
)

type Mixture = tuple[tuple[float, float], ...]
type Metrics = tuple[list[float], list[float], list[float]]


def intensity_mixture(rate: float, sigma: float, *, centered: bool) -> Mixture:
    if sigma == 0:
        return ((rate, 1.0),)
    offset = sigma**2 / 2 if centered else 0
    return tuple((rate * exp(sigma * node - offset), weight) for node, weight in NORMAL_POINTS)


def mixture_loss(label: int, components: Mixture) -> float:
    from agentcore.domains.football.daily.advanced import nll

    mass = sum(weight * exp(-nll(label, rate)) for rate, weight in components)
    return -log(max(1e-12, mass))


def fit_sigma(rate: float, targets: list[int], *, centered: bool) -> float:
    histogram = Counter(targets)

    def fit_loss(sigma: float) -> float:
        mixture = intensity_mixture(rate, sigma, centered=centered)
        return sum(count * mixture_loss(label, mixture) for label, count in histogram.items())

    return min(SIGMAS, key=fit_loss)


def mixture_metrics(labels: list[int], mixture: Mixture, level: int) -> Metrics:
    from agentcore.domains.football.daily.advanced import tail_probability

    expected = sum(weight * rate for rate, weight in mixture)
    probability = sum(weight * tail_probability(rate, 0.0, level) for rate, weight in mixture)
    return (
        [expected - label for label in labels],
        [mixture_loss(label, mixture) for label in labels],
        [min(1.0, max(0.0, probability))] * len(labels),
    )


def compare_tempo(
    rate: float, train: list[int], test: list[int], threshold: int
) -> tuple[dict[str, Metrics], float, float]:
    # Regulation shot totals remain Poisson conditional on a shared fixture tempo.
    centered = fit_sigma(rate, train, centered=True)
    uncentered = fit_sigma(rate, train, centered=False)
    mean_shift = rate * exp(uncentered**2 / 2)
    return (
        {
            CENTERED: mixture_metrics(
                test, intensity_mixture(rate, centered, centered=True), threshold
            ),
            UNCENTERED: mixture_metrics(
                test, intensity_mixture(rate, uncentered, centered=False), threshold
            ),
            MEAN_SHIFT: mixture_metrics(test, ((mean_shift, 1.0),), threshold),
        },
        centered,
        uncentered,
    )
