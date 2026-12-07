"""Shared measures for held-out and prospective football validation."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from math import comb
from random import Random


def paired_week_interval(pairs: Sequence[tuple[date, float]]) -> tuple[float, float] | None:
    """Percentile interval for a paired loss difference, resampling calendar weeks."""
    blocks: dict[tuple[int, int], list[float]] = defaultdict(list)
    for day, difference in pairs:
        year, week, _ = day.isocalendar()
        blocks[year, week].append(difference)
    if len(blocks) < 8:
        return None
    totals = [(sum(blocks[key]), len(blocks[key])) for key in sorted(blocks)]
    rng = Random(1301)
    samples = []
    for _ in range(600):
        sampled = rng.choices(totals, k=len(totals))
        samples.append(sum(value for value, _ in sampled) / sum(size for _, size in sampled))
    samples.sort()
    return samples[15], samples[584]


def adjusted_week_sign_p(pairs: Sequence[tuple[date, float]], comparisons: int) -> float | None:
    """One-sided exact sign test over UTC calendar weeks, with Bonferroni correction."""
    weeks: dict[tuple[int, int], float] = defaultdict(float)
    for day, delta in pairs:
        year, week, _ = day.isocalendar()
        weeks[year, week] += delta
    usable = [value for value in weeks.values() if abs(value) > 1e-12]
    if len(usable) < 8:
        return None
    wins = sum(value < 0 for value in usable)
    probability = sum(comb(len(usable), j) for j in range(wins, len(usable) + 1)) / 2 ** len(usable)
    return min(1.0, float(comparisons * probability))
