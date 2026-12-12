"""Frozen-family paired evaluation with bounded repeated looks."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from math import pi
from statistics import mean
from typing import Literal

import numpy as np

from agentcore.contracts import Contract
from agentcore.domains.football.daily.math import Scores, score, valid
from agentcore.domains.football.research.context_model import FAMILIES, TARGETS, Family

MINIMUM: dict[Family, int] = {
    "goals": 60,
    "corners": 100,
    "shots": 100,
    "yellow_cards": 100,
    "red_cards": 180,
    "fouls": 100,
}
BIAS_LIMIT: dict[str, float] = {
    "home_goals": 0.25,
    "away_goals": 0.25,
    "total_goals": 0.40,
    "first_half_goals": 0.25,
    "second_half_goals": 0.25,
    "corners": 1.0,
    "home_corners": 0.60,
    "away_corners": 0.60,
    "shots": 2.0,
    "home_shots": 1.30,
    "away_shots": 1.30,
    "shots_on_target": 0.90,
    "home_shots_on_target": 0.55,
    "away_shots_on_target": 0.55,
    "yellow_cards": 0.60,
    "red_cards": 0.12,
    "fouls": 2.0,
}
BOOTSTRAPS = 8_192


@dataclass(frozen=True)
class Pair:
    fixture: str
    day: date
    competition: str
    actual: dict[str, int]
    candidate: dict[str, list[float]]
    champion: dict[str, list[float]]


class Metrics(Contract):
    candidate: Scores
    champion: Scores
    log_loss_delta: float
    interval: tuple[float, float]


class Decision(Contract):
    status: Literal["shadow", "rejected", "eligible", "keep", "rollback"]
    reasons: tuple[str, ...]
    paired: int
    eligible: int
    dates: int
    league_counts: dict[str, int]
    alpha: float
    family_delta: float | None = None
    interval: tuple[float, float] | None = None
    metrics: dict[str, Metrics] = {}


def paired_blocks(rows: list[tuple[date, float]], alpha: float) -> tuple[float, float]:
    # Use calendar-week blocks to retain repeated teams and matches on the same date.
    aggregates: dict[date, list[float]] = defaultdict(list)
    for day, value in rows:
        aggregates[date.fromordinal(day.toordinal() - day.weekday())].append(value)
    blocks = list(aggregates.values())
    values = np.array([sum(block) for block in blocks])
    sizes = np.array([len(block) for block in blocks])
    rng = np.random.default_rng(2_023)
    picked = rng.integers(len(blocks), size=(BOOTSTRAPS, len(blocks)))
    scores = values[picked].sum(axis=1) / sizes[picked].sum(axis=1)
    return (
        float(np.quantile(scores, alpha / 2, method="lower")),
        float(np.quantile(scores, 1 - alpha / 2, method="higher")),
    )


def log_loss(distribution: list[float], actual: int) -> float:
    from math import log

    return -log(max(1e-12, distribution[actual] if actual < len(distribution) else 0.0))


def delta(pair: Pair, target: str) -> float:
    actual = pair.actual[target]
    return log_loss(pair.candidate[target], actual) - log_loss(pair.champion[target], actual)


def measure(pair: list[Pair], target: str, alpha: float) -> Metrics:
    count = target in BIAS_LIMIT
    candidate = score([(row.candidate[target], row.actual[target]) for row in pair], count=count)
    champion = score([(row.champion[target], row.actual[target]) for row in pair], count=count)
    return Metrics(
        candidate=candidate,
        champion=champion,
        log_loss_delta=candidate.log_loss - champion.log_loss,
        interval=paired_blocks([(row.day, delta(row, target)) for row in pair], alpha),
    )


def assess(
    family: Family, rows: list[Pair], eligible: int, look: int, *, monitor: bool = False
) -> Decision:
    targets = TARGETS[family]
    # Across six families, promotion and monitoring, and arbitrarily many locked cohorts.
    # Within a look, split the remaining error probability across the family/target claims.
    alpha = 0.05 * 6 / (pi**2 * look**2 * 2 * len(FAMILIES) * (len(targets) + 1))
    dates = {row.day for row in rows}
    weeks = {day.isocalendar()[:2] for day in dates}
    leagues: dict[str, list[float]] = defaultdict(list)
    reasons = []
    malformed = any(
        not set(targets) <= (row.actual.keys() & row.candidate.keys() & row.champion.keys())
        or any(
            row.actual[key] < 0 or not valid(row.candidate[key]) or not valid(row.champion[key])
            for key in targets
        )
        for row in rows
    )
    if malformed:
        return Decision(
            status="keep" if monitor else "rejected",
            reasons=("invalid_comparison_input",),
            paired=len(rows),
            eligible=eligible,
            dates=len(dates),
            league_counts={},
            alpha=alpha,
        )
    for row in rows:
        leagues[row.competition].append(mean(delta(row, target) for target in targets))
    grouped = {k: len(v) for k, v in leagues.items()}
    if len({row.fixture for row in rows}) != len(rows):
        reasons.append("duplicate_fixture_population")
    if len(rows) < MINIMUM[family] or len(dates) < 10 or len(weeks) < 5:
        reasons.append("insufficient_independent_population")
    if len(rows) < 0.9 * eligible:
        reasons.append("insufficient_matched_coverage")
    if len([n for n in grouped.values() if n >= 10]) < 2:
        reasons.append("insufficient_competition_stability")
    if family == "red_cards" and sum(row.actual["red_cards"] > 0 for row in rows) < 15:
        reasons.append("insufficient_observed_red_cards")
    result = Decision(
        status="keep" if monitor else "shadow",
        reasons=tuple(reasons),
        paired=len(rows),
        eligible=eligible,
        dates=len(dates),
        league_counts=grouped,
        alpha=alpha,
    )
    if reasons:
        return result
    outcomes = {k: measure(rows, k, alpha) for k in targets}
    by_date = [(row.day, mean(delta(row, k) for k in targets)) for row in rows]
    interval = paired_blocks(by_date, alpha)
    average = mean(value for _, value in by_date)
    practical = max(0.005, 0.01 * mean(m.champion.log_loss for m in outcomes.values()))
    status: Literal["eligible", "rejected", "keep", "rollback"]
    reasons = []
    if monitor:
        deterioration = interval[0] > practical * 2
        # Calibration or bias alone is too unstable for immediate switching. Require
        # material, supported degradation on the same target, or overall loss.
        regressions = [
            target
            for target, m in outcomes.items()
            if m.interval[0] > 0.025
            and (
                m.candidate.ece - m.champion.ece > 0.06
                or abs(m.candidate.mean_bias or 0)
                > max(BIAS_LIMIT.get(target, 0.0), abs(m.champion.mean_bias or 0) + 0.16)
            )
        ]
        reasons = (["sustained_paired_loss"] if deterioration else []) + [
            f"{k}:sustained_calibration_or_bias" for k in regressions
        ]
        status = "rollback" if reasons else "keep"
    else:
        if interval[1] >= -practical:
            reasons.append("paired_practical_improvement_not_established")
        if any(mean(values) > 0.02 for values in leagues.values() if len(values) >= 10):
            reasons.append("competition_regression")
        days: dict[date, list[float]] = defaultdict(list)
        for day, value in by_date:
            days[day].append(value)
        if mean(mean(values) > 0.02 for values in days.values()) > 0.35:
            reasons.append("date_instability")
        for target, m in outcomes.items():
            c, b = m.candidate, m.champion
            if m.interval[1] > 0.025 or c.brier > b.brier + 0.02:
                reasons.append(f"{target}:material_regression_not_excluded")
            if c.ece > min(0.16, b.ece + 0.025) or (
                c.event_calibration is not None
                and c.event_calibration > min(0.16, (b.event_calibration or 0.0) + 0.025)
            ):
                reasons.append(f"{target}:calibration_deterioration")
            if target in BIAS_LIMIT and abs(c.mean_bias or 0.0) > BIAS_LIMIT[target]:
                reasons.append(f"{target}:category_bias")
        status = "rejected" if reasons else "eligible"
    return result.model_copy(
        update=dict(
            status=status,
            reasons=tuple(reasons),
            family_delta=average,
            metrics=outcomes,
            interval=interval,
        )
    )
