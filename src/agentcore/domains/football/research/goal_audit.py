"""Season-frozen comparison of coherent pre-match goal distributions."""

from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, date, datetime
from hashlib import sha256
from math import log
from statistics import mean, pvariance
from time import monotonic

from pydantic import JsonValue
from sqlalchemy import text

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.math import (
    CATEGORIES,
    GOAL_THRESHOLDS,
    categories,
    goal_threshold,
    score,
    targets,
)
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import label, replay
from agentcore.domains.football.research.models import fit_rho, grid, rates
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import paired_week_interval

VERSION = "goal-distributions-season-holdout-v1"
PRODUCTION = "poisson_venue_6"
COUNTS = {"home_goals", "away_goals", "total_goals"}
ASSESSMENTS = (*CATEGORIES, *(f"total_goals_at_least_{n}" for n in GOAL_THRESHOLDS))


def bounds(season: str) -> tuple[date, date]:
    year = int(season[:4])
    return date(year - 1, 7, 1), date(year, 7, 1)


def dataset_sha(groups: Mapping[str, list[Fixture]]) -> str:
    digest = sha256(VERSION.encode())
    for league, fixtures in sorted(groups.items()):
        digest.update(league.encode())
        for item in sorted(fixtures, key=identity):
            if (result := label(item)) is not None:
                digest.update(f"{identity(item)}:{item.source_date}:{result}".encode())
    return digest.hexdigest()


def study(store: ResearchStore, groups: Mapping[str, list[Fixture]], season: str) -> Payload:
    started = monotonic()
    dataset = dataset_sha(groups)
    key = f"daily-exp:{VERSION}:{season}:{dataset}"
    with store.sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(913790441)"))
        if saved := db.get(ResearchRow, key):
            return saved.data
        results = {league: evaluate_goals(fixtures, season) for league, fixtures in groups.items()}
        payload: Payload = {
            "version": VERSION,
            "dataset": dataset,
            "results": dict[str, JsonValue](results),
            "qualified_competitions": sum(
                item["status"] == "archive_only" for item in results.values()
            ),
            "elapsed_ms": int(1000 * (monotonic() - started)),
            "promotion": "requires_owner_and_prospective_review",
            "hypothesis": "venue_window_or_score_dependency_improves_joint_goal_forecast",
        }
        store.put(db, key, "daily_experiment", payload, datetime.now(UTC))
    return payload


def evaluate_goals(fixtures: list[Fixture], season: str) -> Payload:
    validation_at, test_at = bounds(season)
    samples = [
        row for row in replay(fixtures) if min(row.feature.home_games, row.feature.away_games) >= 2
    ]
    train = [row for row in samples if row.feature.cutoff.date() < validation_at]
    validation = [row for row in samples if validation_at <= row.feature.cutoff.date() < test_at]
    test = [row for row in samples if row.feature.cutoff.date() >= test_at]
    support: Payload = {
        "eligible": len(samples),
        "train": len(train),
        "validation": len(validation),
        "test": len(test),
        "validation_start": validation_at.isoformat(),
        "test_start": test_at.isoformat(),
    }
    if len(train) < 80 or len(validation) < 40 or len(test) < 40:
        return {**support, "status": "insufficient_chronological_labels"}
    home, away = ([row.goals[side] for row in train] for side in range(2))
    league = (max(0.12, mean(home)), max(0.12, mean(away)))
    rho = fit_rho(train)
    validation_rates = [rates(row.feature) for row in validation]
    correction = tuple(
        sum(row.goals[side] for row in validation) / sum(row[side] for row in validation_rates)
        for side in range(2)
    )
    windows = {
        name: {
            row.feature.fixture: rates(row.feature)
            for row in replay(
                fixtures,
                lookback=window,
                recent_weight=decay,
            )
            if row.feature.cutoff.date() >= test_at
        }
        for name, window, decay in (
            ("poisson_venue_3", 3, 1.0),
            ("poisson_venue_12", 12, 1.0),
            ("poisson_venue_12_weighted", 12, 0.85),
        )
    }
    results: dict[str, dict[str, list[tuple[list[float], int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in test:
        current = rates(row.feature)
        calibrated = [
            min(4.5, max(0.12, rate * scale))
            for rate, scale in zip(current, correction, strict=True)
        ]
        possible = {
            "league_mean": grid(*league),
            PRODUCTION: grid(*current),
            "dixon_coles": grid(*current, rho),
            "dixon_coles_rate_calibrated": grid(calibrated[0], calibrated[1], rho),
            **{name: grid(*values[row.feature.fixture]) for name, values in windows.items()},
        }
        truth = targets(*row.goals)
        for name, matrix in possible.items():
            distribution = categories(matrix)
            for key, actual in truth.items():
                results[key][name].append((distribution[key], actual))
            for minimum in GOAL_THRESHOLDS:
                p = goal_threshold(distribution["total_goals"], minimum)
                results[f"total_goals_at_least_{minimum}"][name].append(
                    (list(p), int(sum(row.goals) >= minimum))
                )
    summary: Payload = {}
    for category, models in results.items():
        scores: Payload = {}
        times = [row.feature.cutoff.date() for row in test]
        base = [loss(p, y) for p, y in models[PRODUCTION]]
        for name, predictions in models.items():
            stats = score(predictions, count=category in COUNTS)
            difference = [loss(p, y) - b for (p, y), b in zip(predictions, base, strict=True)]
            interval = paired_week_interval(list(zip(times, difference, strict=True)))
            scores[name] = {
                **stats.model_dump(mode="json"),
                "delta_log_loss": mean(difference),
                "paired_week_interval": list(interval) if interval is not None else None,
            }
        summary[category] = scores
    return {
        **support,
        "status": "archive_only",
        "test_through": test[-1].feature.cutoff.date().isoformat(),
        "rho_train": rho,
        "validation_rate_scales": list(correction),
        "variance_mean_train": [
            pvariance(values) / mu for values, mu in zip((home, away), league, strict=True)
        ],
        "categories": summary,
        "decision": "production_preserved",
    }


def loss(distribution: list[float], actual: int) -> float:
    return -log(max(1e-12, distribution[actual] if actual < len(distribution) else 0))
