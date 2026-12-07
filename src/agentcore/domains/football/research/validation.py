"""Shared measures for held-out and prospective football validation."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import date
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
