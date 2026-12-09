"""Chronological comparisons for football count rates and seasonal shifts."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from math import exp2, sqrt
from statistics import mean, pvariance

from agentcore.contracts import Payload
from agentcore.domains.football.daily.advanced import nll
from agentcore.domains.football.daily.count_lifecycle import threshold_probability
from agentcore.providers.efficiency import digest

VERSION = "football-temporal-counts-v2"
THRESHOLDS = {
    "total_goals": 2,
    "home_goals": 1,
    "away_goals": 1,
    "first_half_goals": 0,
    "second_half_goals": 0,
    "shots": 24,
    "shots_on_target": 7,
    "corners": 9,
    "yellow_cards": 4,
    "red_cards": 0,
    "fouls": 23,
}
POLICIES = (
    "expanding",
    "rolling_365",
    "rolling_730",
    "decay_120",
    "decay_365",
    "league_season",
    "change_detection",
    "hierarchical",
)
MIN_LEAGUE_SUPPORT = 25
MIN_SPLIT = 50


@dataclass(frozen=True)
class Count:
    fixture: str
    competition: str
    season: str
    day: date
    target: str
    value: int


def fitted_rates(
    local: list[Count], pool: list[Count], cutoff: date, season: str
) -> dict[str, float]:
    sample_size = len(local)
    overall = mean(item.value for item in local)
    pooled = mean(item.value for item in pool)
    ages = [(cutoff - item.day).days for item in local]
    rates: dict[str, float] = {"expanding": overall}
    for window in (365, 730):
        recent = [item.value for item, age in zip(local, ages, strict=True) if age <= window]
        rates[f"rolling_{window}"] = mean(recent) if len(recent) >= MIN_LEAGUE_SUPPORT else overall
    for half_life in (120, 365):
        weights = [exp2(-age / half_life) for age in ages]
        rates[f"decay_{half_life}"] = sum(
            item.value * weight for item, weight in zip(local, weights, strict=True)
        ) / sum(weights)
    # Partial pooling guards against assigning a whole season a rate from its first matches.
    observed_season = [item.value for item in local if item.season == season]
    rates["league_season"] = (sum(observed_season) + MIN_LEAGUE_SUPPORT * overall) / (
        len(observed_season) + MIN_LEAGUE_SUPPORT
    )
    rates["hierarchical"] = (sample_size * overall + MIN_LEAGUE_SUPPORT * pooled) / (
        sample_size + MIN_LEAGUE_SUPPORT
    )
    recent = [item.value for item, age in zip(local, ages, strict=True) if age <= 180]
    prior = [item.value for item, age in zip(local, ages, strict=True) if 180 < age <= 545]
    rates["change_detection"] = overall
    if min(len(recent), len(prior)) >= MIN_LEAGUE_SUPPORT:
        deviation = sqrt(pvariance(prior) / len(prior) + pvariance(recent) / len(recent))
        if abs(mean(recent) - mean(prior)) > 3 * deviation:
            rates["change_detection"] = mean(recent)
    return {policy: max(rate, 0.001) for policy, rate in rates.items()}


@dataclass
class Score:
    samples: int = 0
    log_loss: float = 0
    brier: float = 0
    signed_error: float = 0
    calibration_gap: float = 0

    def add(self, actual: int, rate: float, event: bool, probability: float) -> None:
        self.samples += 1
        self.log_loss += nll(actual, rate, 0.0)
        self.brier += (probability - event) ** 2
        self.signed_error += rate - actual
        self.calibration_gap += probability - event

    def metrics(self) -> Payload:
        return {
            "samples": self.samples,
            "log_loss": round(self.log_loss / self.samples, 6),
            "brier": round(self.brier / self.samples, 6),
            "signed_error": round(self.signed_error / self.samples, 6),
            "calibration_gap": round(self.calibration_gap / self.samples, 6),
        }


def compare(rows: list[Count]) -> Payload:
    months = sorted({row.day.replace(day=1) for row in rows})
    if len(months) < 12:
        return {"status": "insufficient_chronological_coverage", "months": len(months)}
    validation_start = months[len(months) * 4 // 10]
    heldout_start = months[len(months) * 7 // 10]
    period: Payload = {
        "months": len(months),
        "first_day": rows[0].day.isoformat(),
        "last_day": rows[-1].day.isoformat(),
        "validation_start": validation_start.isoformat(),
        "heldout_start": heldout_start.isoformat(),
    }
    validation = {policy: Score() for policy in POLICIES}
    heldout = {policy: Score() for policy in POLICIES}
    leagues: dict[str, list[Count]] = defaultdict(list)
    for row in rows:
        leagues[row.competition].append(row)
    threshold = THRESHOLDS[rows[0].target]
    for month, batch in groupby(rows, key=lambda row: row.day.replace(day=1)):
        if month < validation_start:
            continue
        prior = [row for row in rows if row.day < month]
        if len(prior) < MIN_SPLIT:
            continue
        output = validation if month < heldout_start else heldout
        monthly: dict[tuple[str, str], list[Count]] = defaultdict(list)
        for row in batch:
            monthly[row.competition, row.season].append(row)
        for (league, season), matches in monthly.items():
            local = [row for row in leagues[league] if row.day < month]
            if len(local) < MIN_LEAGUE_SUPPORT:
                continue
            for policy, rate in fitted_rates(local, prior, month, season).items():
                probability = threshold_probability(rate, threshold + 1)
                for row in matches:
                    output[policy].add(row.value, rate, row.value > threshold, probability)
    if min(validation["expanding"].samples, heldout["expanding"].samples) < MIN_SPLIT:
        return period | {
            "status": "insufficient_chronological_coverage",
            "validation_samples": validation["expanding"].samples,
            "heldout_samples": heldout["expanding"].samples,
        }
    selected = min(POLICIES, key=lambda policy: validation[policy].log_loss)
    return period | {
        "status": "historical_experiment",
        "threshold": threshold,
        "selected_on_validation": selected,
        "validation": {policy: score.metrics() for policy, score in validation.items()},
        "heldout": {policy: score.metrics() for policy, score in heldout.items()},
    }


def study(observations: Iterable[Count], *, mode: str) -> Payload:
    rows = sorted(observations, key=lambda row: (row.day, row.fixture, row.target))
    months = sorted({row.day.replace(day=1) for row in rows})
    result: Payload = {
        "version": VERSION,
        "mode": mode,
        "observations": len(rows),
        "fixtures": len({row.fixture for row in rows}),
        "dataset": digest(
            [
                [
                    row.fixture,
                    row.competition,
                    row.season,
                    row.day.isoformat(),
                    row.target,
                    row.value,
                ]
                for row in rows
            ]
        ),
        "status": "insufficient_chronological_coverage",
        "metrics": {},
    }
    if len(months) < 12:
        return result
    validation_start = months[len(months) * 4 // 10]
    heldout_start = months[len(months) * 7 // 10]
    by_target: dict[str, list[Count]] = defaultdict(list)
    season_counts: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for row in rows:
        if row.target not in THRESHOLDS:
            continue
        by_target[row.target].append(row)
        season_counts[row.competition, row.season, row.target].append(row.value)
    metrics: Payload = {target: compare(group) for target, group in by_target.items()}
    return result | {
        "status": "historical_experiment",
        "first_day": rows[0].day.isoformat(),
        "last_day": rows[-1].day.isoformat(),
        "validation_start": validation_start.isoformat(),
        "heldout_start": heldout_start.isoformat(),
        "metrics": metrics,
        "seasons": [
            {
                "competition": league,
                "season": season,
                "target": target,
                "samples": len(group),
                "mean": round(mean(group), 4),
                "variance": round(pvariance(group), 4),
            }
            for (league, season, target), group in sorted(season_counts.items())
        ],
    }
