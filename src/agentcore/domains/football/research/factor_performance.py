"""Score immutable multi-factor research forecasts separately from production."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime
from statistics import mean
from typing import TYPE_CHECKING, Any

from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.research.events import actual_goal_event
from agentcore.domains.football.research.factor_engine import half_totals
from agentcore.domains.football.research.features import label

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch
    from agentcore.domains.football.services import FootballService


def score_research(
    football: FootballService,
    snapshots: Sequence[DailyMatch],
    actual: Mapping[str, Fixture],
    now: datetime,
) -> dict[str, Any]:
    from agentcore.domains.football.daily.advanced import labels, nll
    from agentcore.domains.football.daily.math import GOAL_THRESHOLDS, score, targets
    from agentcore.domains.football.daily.service import settlement_state

    first: dict[tuple[str, str], DailyMatch] = {}
    for record in snapshots:
        review = record.factor_review
        if (
            review
            and review.dataset
            and any(entry.research_mean is not None for entry in review.categories.values())
        ):
            first.setdefault((review.dataset, record.fixture), record)
    settled = {
        row.fixture
        for row in first.values()
        if settlement_state(row, actual.get(row.fixture), now) == "settled"
    }
    details = match_evidence_many(football, settled, now, fields=("stats",))
    counts: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)
    goals: dict[str, list[tuple[list[float], int]]] = defaultdict(list)
    thresholds: dict[str, list[tuple[list[float], int]]] = defaultdict(list)
    paired: dict[str, list[tuple[list[float], list[float], int]]] = defaultdict(list)
    waiting: Counter[str] = Counter()
    for (dataset, key), row in first.items():
        if key not in settled:
            waiting[dataset] += 1
            continue
        fixture = actual[key]
        observed = label(fixture)
        review = row.factor_review
        assert observed is not None and review is not None
        truth = targets(*observed)
        for minimum in GOAL_THRESHOLDS:
            truth[f"at_least_{minimum}_goals"] = int(sum(observed) >= minimum)
        for category, distribution in review.joint_goals.items():
            goals[f"{dataset}:{row.competition}:{category}"].append((distribution, truth[category]))
        if row.comparison and row.comparison.challenger:
            pair = row.comparison
            candidate = pair.challenger
            assert candidate is not None
            for event, definition in candidate.definitions.items():
                entry = (
                    pair.reference.probabilities[event],
                    candidate.probabilities[event],
                    actual_goal_event(definition, *observed),
                )
                paired[f"{dataset}:all:{event}"].append(entry)
                paired[f"{dataset}:{row.competition}:{event}"].append(entry)
        detail = details.get(key, {}).get("stats", {})
        if detail.get("phase") == "post_match" and detail.get("status") == "observed":
            truth.update(labels(detail.get("data"), competition=row.competition))
        halves = half_totals(fixture, observed)
        if halves is not None:
            truth.update(first_half_goals=halves[0], second_half_goals=halves[1])
            assert fixture.result is not None and fixture.result.half_time is not None
            first_home, first_away = fixture.result.half_time
            periods = {
                "first_half": (first_home, first_away),
                "second_half": (observed[0] - first_home, observed[1] - first_away),
            }
            for period, (home, away) in periods.items():
                truth[f"{period}_home_goals"] = home
                truth[f"{period}_away_goals"] = away
                for name, distribution in review.period_probabilities.get(period, {}).items():
                    outcome = targets(home, away).get(name)
                    if outcome is not None:
                        goals[f"{dataset}:{row.competition}:{period}:{name}"].append(
                            (distribution, outcome)
                        )
        for category, decision in review.categories.items():
            if (
                decision.research_mean is not None
                and decision.reference_mean is not None
                and category in truth
            ):
                counts[f"{dataset}:{row.competition}:{category}"].append(
                    (
                        truth[category],
                        decision.research_mean,
                        decision.reference_mean,
                        decision.dispersion,
                    )
                )
                for level, probability in decision.thresholds_at_least.items():
                    thresholds[f"{dataset}:{row.competition}:{category}:{level}"].append(
                        ([1 - probability, probability], int(truth[category] >= int(level)))
                    )
    return {
        "eligible_fixture_models": len(first),
        "unsettled_by_dataset": dict(waiting),
        "goal_scores": {key: score(rows).model_dump(mode="json") for key, rows in goals.items()},
        "threshold_scores": {
            key: score(rows).model_dump(mode="json") for key, rows in thresholds.items()
        },
        "paired_goals": {
            key: {
                "reference": score([(ref, outcome) for ref, _, outcome in rows]).model_dump(
                    mode="json"
                ),
                "multi_factor": score([(fit, outcome) for _, fit, outcome in rows]).model_dump(
                    mode="json"
                ),
            }
            for key, rows in paired.items()
        },
        "count_scores": {
            key: {
                "count": len(rows),
                "mae": mean(abs(mu - y) for y, mu, _, _ in rows),
                "log_loss": mean(nll(y, mu, shape) for y, mu, _, shape in rows),
                "baseline_log_loss": mean(nll(y, base) for y, _, base, _ in rows),
            }
            for key, rows in counts.items()
        },
    }
