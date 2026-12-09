"""Complete forecast-error tasks with dated, reproducible historical comparisons."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from math import exp, log
from statistics import mean, pvariance
from typing import TYPE_CHECKING

from pydantic import JsonValue
from sqlalchemy import exists, select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.advanced import (
    count_labels,
    nll,
    regulation_statistics,
    tail_probability,
)
from agentcore.domains.football.daily.error_research import (
    COUNT_FOCUS,
    EXPERIMENT,
    FINDING,
    TASK,
    ErrorTask,
    Term,
    fingerprint,
)
from agentcore.domains.football.daily.math import score
from agentcore.domains.football.daily.scenarios import regulation_shots
from agentcore.domains.football.pitch_bulk import kickoff, match_evidence_many
from agentcore.domains.football.research.adaptive_evaluation import goal_comparison
from agentcore.domains.football.research.challenger import league_references, points
from agentcore.domains.football.research.events import Registry
from agentcore.domains.football.research.factor_engine import Example, archive_examples
from agentcore.domains.football.research.factor_models import Point, fit
from agentcore.domains.football.research.shot_tempo import (
    CENTERED,
    MEAN_SHIFT,
    REFERENCE,
    UNCENTERED,
    compare_tempo,
)
from agentcore.domains.football.research.shot_tempo import (
    REVISION as TEMPO_REVISION,
)
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import (
    adjusted_week_sign_p,
    paired_week_interval,
)

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

GOAL_EVENTS = frozenset({"result", "scoreline", "both_score"})
STUDY_REVISION = "chronological-error-v2"
REFERENCE_REVISION = "validation-selected-count-reference-v1"

INTENSITY = frozenset(
    {
        "shots",
        "shots_allowed",
        "on_target",
        "opponent_elo",
        "opponent_form",
        "prior_shot_activity",
        "late_level_shots",
        "late_trailing_shots",
        "late_leading_shots",
        "interaction_intensity_rest",
        "interaction_pressure_blocks",
        "formation_stability",
        "starter_minutes",
        "player_xg90",
        "crosses",
        "previous_elo_gap",
        "next_opponent_elo",
        "matches_calendar_7",
        "next_rest_hours",
        "interaction_upcoming_rotation",
        "rotation",
    }
)
DISCIPLINE = frozenset(
    {
        "yellows",
        "reds",
        "fouls",
        "ref_fouls",
        "ref_yellows",
        "ref_reds",
        "interaction_referee_discipline",
        "interaction_incentive_fouls",
        "previous_elo_gap",
        "rivalry",
        "qualification_margin",
        "played_minutes14",
        "starter_minutes",
        "matches_calendar_7",
    }
)
FORM = frozenset({"elo", "form6", "form12", "venue_goals", "venue_conceded", "opponent_form"})


def selected_inputs(category: str, example: Example) -> dict[str, float]:
    family = category.removeprefix("home_").removeprefix("away_")
    permitted = (
        DISCIPLINE
        if family.endswith("_cards")
        else INTENSITY
        if family in {"shots", "shots_on_target", "corners"}
        else FORM
    )
    return {
        key: measure.value
        for key, measure in example.feature.measures.items()
        if key.rsplit(".", 1)[-1] in permitted
    }


class Fold(Contract):
    selection_from: date
    test_from: date
    end_exclusive: date


def folds(dates: Sequence[date]) -> list[Fold]:
    days = sorted(set(dates))
    if len(days) < 12:
        return []
    first_selection, first_test, second_validation, second_test = (
        days[len(days) * part // 100] for part in (48, 60, 78, 88)
    )
    return [
        Fold(selection_from=first_selection, test_from=first_test, end_exclusive=second_validation),
        Fold(
            selection_from=second_validation,
            test_from=second_test,
            end_exclusive=date.fromordinal(days[-1].toordinal() + 1),
        ),
    ]


def metric_rows(
    labels: list[int], means: list[float], shape: float, zero_mass: float, level: int
) -> tuple[list[float], list[float], list[float]]:
    errors, losses, probabilities = [], [], []
    for y, mu in zip(labels, means, strict=True):
        errors.append((1 - zero_mass) * mu - y)
        probability = (1 - zero_mass) * exp(-nll(y, mu, shape))
        losses.append(-log(max(1e-12, probability + (zero_mass if y == 0 else 0.0))))
        probabilities.append((1 - zero_mass) * tail_probability(mu, shape, level))
    return errors, losses, probabilities


def trial(
    rows: list[Example], league: str, category: str, windows: list[Fold], level: int
) -> Payload:
    measurements: dict[str, list[tuple[date, float, float, float, int]]] = defaultdict(list)
    validation_reference: list[tuple[date, float, float, float, int]] = []
    reference_methods: set[str] = set()
    included = []
    availability = Counter(row.fixture.season for row in rows if row.fixture.competition == league)
    windows_saved: list[JsonValue] = []
    for window in windows:
        train = [row for row in rows if row.fixture.source_date < window.selection_from]
        own = [row for row in train if row.fixture.competition == league]
        validation = [
            row
            for row in rows
            if row.fixture.competition == league
            and window.selection_from <= row.fixture.source_date < window.test_from
        ]
        test = [
            row
            for row in rows
            if row.fixture.competition == league
            and window.test_from <= row.fixture.source_date < window.end_exclusive
        ]
        if len(own) < 20 or len(validation) < 5 or len(test) < 6:
            continue
        baselines = league_references(train, category)
        targets = [row.targets[category] for row in own]
        local = max(0.01, mean(targets))
        pooled = baselines["*"]
        shrink = baselines[league]
        shape = max(0.0, min(2.0, (pvariance(targets) - shrink) / (shrink * shrink)))
        features = [
            Point(
                row.fixture.competition,
                selected_inputs(category, row),
                row.targets[category],
                baselines[row.fixture.competition],
            )
            for row in train
        ]

        # Limit controls to pre-declared families, then select regularization on earlier rows.
        ranking = []
        for penalty in (0.2, 0.6):
            fitted = fit(features, category, penalty, dispersion=shape, complete_features=True)
            value = mean(
                nll(
                    row.targets[category],
                    fitted.predict(selected_inputs(category, row), league, shrink),
                    shape,
                )
                for row in validation
            )
            ranking.append((value, fitted))
        _, fitted = min(ranking, key=lambda value: value[0])
        alternatives: dict[str, tuple[list[float], float, float]] = {
            "pooled_poisson": ([pooled] * len(test), 0.0, 0.0),
            "competition_poisson": ([local] * len(test), 0.0, 0.0),
            "shrunk_competition_poisson": ([shrink] * len(test), 0.0, 0.0),
            "shrunk_competition_nb": ([shrink] * len(test), shape, 0.0),
            "historical_context": (
                [fitted.predict(selected_inputs(category, row), league, shrink) for row in test],
                shape,
                0.0,
            ),
        }
        reference_rates = {
            "pooled_poisson": pooled,
            "competition_poisson": local,
            "shrunk_competition_poisson": shrink,
        }
        comparison, validation_loss = min(
            (
                (name, mean(nll(row.targets[category], rate) for row in validation))
                for name, rate in reference_rates.items()
            ),
            key=lambda item: item[1],
        )
        reference_methods.add(comparison)
        if category == "red_cards":
            # Zero inflation fitted on the chronological training block alone.
            excess = max(
                0.0,
                (sum(y == 0 for y in targets) / len(targets) - exp(-shrink)) / (1 - exp(-shrink)),
            )
            zero_mass = min(0.9, excess)
            alternatives["red_card_zero_mixture"] = (
                [shrink / (1 - zero_mass)] * len(test),
                0.0,
                zero_mass,
            )
        dates = [row.fixture.source_date for row in test]
        labels = [row.targets[category] for row in test]
        for name, (means, size, zeros) in alternatives.items():
            errors, losses, probabilities = metric_rows(labels, means, size, zeros, level)
            batch = list(zip(dates, errors, losses, probabilities, labels, strict=True))
            measurements[name].extend(batch)
            if name == comparison:
                validation_reference.extend(batch)
        tempo_fit: Payload = {}
        if category == "shots":
            tempo, centered, uncentered = compare_tempo(
                reference_rates[comparison], targets, labels, level
            )
            for name, (errors, losses, probabilities) in tempo.items():
                measurements[name].extend(
                    zip(dates, errors, losses, probabilities, labels, strict=True)
                )
            measurements[REFERENCE].extend(measurements[comparison][-len(test) :])
            tempo_fit = {"centered_sigma": centered, "uncentered_sigma": uncentered}
        included.extend(test)
        windows_saved.append(
            {
                **window.model_dump(mode="json"),
                "own_train": len(own),
                "train": len(train),
                "selection": len(validation),
                "test": len(test),
                "context_columns": list[JsonValue](fitted.names),
                "dispersion": shape,
                "within_league_train_mean": local,
                "partially_pooled_mean": shrink,
                "validation_reference": comparison,
                "validation_reference_log_loss": validation_loss,
                **tempo_fit,
            }
        )
    if not measurements:
        return {
            "status": "insufficient_competition_history",
            "same_population": True,
            "windows": [],
            "available_by_season": dict(availability),
            "distinct_match_dates": len(
                {row.fixture.source_date for row in rows if row.fixture.competition == league}
            ),
        }
    reference = measurements["pooled_poisson"]
    comparison_brier = score(
        [([1 - p, p], int(y >= level)) for _, _, _, p, y in validation_reference]
    ).brier
    seasons = {row.fixture.season for row in included}
    results: Payload = {}
    for name, values in measurements.items():
        deltas = [
            (t, loss - base[2]) for (t, _, loss, _, _), base in zip(values, reference, strict=True)
        ]
        interval = paired_week_interval(deltas)
        adjusted = adjusted_week_sign_p(deltas, len(measurements))
        differences = [
            (day, loss - base[2])
            for (day, _, loss, _, _), base in zip(values, validation_reference, strict=True)
        ]
        comparison_interval = paired_week_interval(differences)
        comparison_p = adjusted_week_sign_p(differences, len(measurements))
        flags = [([1 - p, p], int(y >= level)) for _, _, _, p, y in values]
        outcome = score(flags)
        baseline_brier = score([([1 - p, p], int(y >= level)) for _, _, _, p, y in reference]).brier
        comparison_delta = mean(delta for _, delta in differences)
        wins = mean(val for _, val in deltas) < 0 and comparison_delta < 0
        decision = (
            "reference"
            if name in {"pooled_poisson", REFERENCE} or reference_methods == {name}
            else "supported"
            if len(windows_saved) == 2
            and len(seasons) >= 2
            and interval
            and interval[1] < 0
            and adjusted is not None
            and adjusted < 0.05
            and comparison_interval
            and comparison_interval[1] < 0
            and comparison_p is not None
            and comparison_p < 0.05
            and outcome.brier <= min(baseline_brier, comparison_brier)
            else "uncertain"
            if wins
            else "rejected"
        )
        results[name] = {
            "n": len(values),
            "mae": mean(abs(error) for _, error, _, _, _ in values),
            "bias": mean(error for _, error, _, _, _ in values),
            "log_loss": mean(loss for _, _, loss, _, _ in values),
            "threshold_brier": outcome.brier,
            "threshold_calibration": outcome.event_calibration,
            "paired_loss_interval": list[JsonValue](interval) if interval else None,
            "adjusted_p": adjusted,
            "validation_reference_loss_delta": comparison_delta,
            "validation_reference_interval": list[JsonValue](comparison_interval)
            if comparison_interval
            else None,
            "validation_reference_adjusted_p": comparison_p,
            "decision": decision,
        }
    if category == "shots":
        for name, control in (
            (CENTERED, REFERENCE),
            (UNCENTERED, MEAN_SHIFT),
            (MEAN_SHIFT, REFERENCE),
        ):
            candidate = results[name]
            assert isinstance(candidate, dict)
            differences = [
                (value[0], value[2] - reference_row[2])
                for value, reference_row in zip(
                    measurements[name], measurements[control], strict=True
                )
            ]
            interval = paired_week_interval(differences)
            candidate.update(
                decision="historical_experiment",
                mean_control=control,
                mean_control_log_loss_delta=mean(value for _, value in differences),
                mean_control_interval=list[JsonValue](interval) if interval else None,
            )
    return {
        "status": "measured",
        "same_population": True,
        "windows": windows_saved,
        "fixtures": list[JsonValue](row.feature.fixture for row in included),
        "seasons": list[JsonValue](sorted(seasons)),
        "available_by_season": dict(availability),
        "threshold": level,
        "reference_revision": TEMPO_REVISION if category == "shots" else REFERENCE_REVISION,
        "validation_reference_brier": comparison_brier,
        "results": results,
    }


def goal_trial(
    rows: list[Example], league: str, windows: list[Fold], registry: Registry
) -> Payload:
    test_examples: list[Example] = []
    reference_rates: tuple[list[float], list[float]] = ([], [])
    form_rates: tuple[list[float], list[float]] = ([], [])
    recorded: list[JsonValue] = []
    for window in windows:
        training = [row for row in rows if row.fixture.source_date < window.selection_from]
        test = [
            row
            for row in rows
            if row.fixture.competition == league
            and window.test_from <= row.fixture.source_date < window.end_exclusive
        ]
        if len(training) < 80 or len(test) < 8:
            continue
        test_examples.extend(test)
        for side, name in enumerate(("home_goals", "away_goals")):
            bases = league_references(training, name)
            training_points = [
                Point(
                    row.fixture.competition,
                    selected_inputs(name, row),
                    row.targets[name],
                    row.base_goals[side],
                )
                for row in training
            ]
            fitted = fit(training_points, name, 0.4, complete_features=True)
            reference_rates[side].extend(row.base_goals[side] for row in test)
            form_rates[side].extend(
                fitted.predict(selected_inputs(name, row), league, point.reference)
                for row, point in zip(test, points(test, name, bases), strict=True)
            )
        recorded.append(
            {**window.model_dump(mode="json"), "train": len(training), "test": len(test)}
        )
    if not test_examples:
        return {"status": "insufficient_competition_history", "windows": []}
    outcomes = goal_comparison(
        test_examples,
        registry,
        {
            "reference": (*reference_rates, 0.0),
            "competition_form": (*form_rates, 0.0),
        },
    )
    return {
        "status": "measured",
        "same_population": True,
        "windows": recorded,
        "fixtures": list[JsonValue](row.feature.fixture for row in test_examples),
        "seasons": list[JsonValue](sorted({row.fixture.season for row in test_examples})),
        "results": {name: value for name, value in outcomes.items() if name in GOAL_EVENTS},
    }


def shot_reconciliation(item: Fixture, evidence: dict[str, Payload]) -> Payload:
    details = evidence.get("detail", {})
    stats = evidence.get("stats", {})
    maps = evidence.get("shots", {})
    native = details.get("data")
    scope = {x.get("match") for x in (details, stats, maps) if x}
    matched = bool(
        len(scope) == 1
        and None not in scope
        and isinstance(native, dict)
        and native.get("id") in scope
        and details.get("competition") == item.competition
        and details.get("season") == item.season
        and native.get("status") == "finished"
        and item.kickoff is not None
        and kickoff(native.get("time_utc")) == item.kickoff
        and all(
            row.get("phase") == "post_match" and row.get("status") == "observed"
            for row in (details, stats, maps)
            if row
        )
    )
    counts, conflicts, _ = regulation_statistics(stats.get("data"), item)
    labels = count_labels(counts)
    attempts = regulation_shots(maps.get("data"))
    by_side: Counter[str] = Counter()
    shot_ids: set[str] = set()
    coherent = None
    if attempts is not None and matched and isinstance(native, dict):
        clubs = [native.get(side) for side in ("home_team", "away_team")]
        sides = [club.get("id") for club in clubs if isinstance(club, dict)]
        for shot in attempts:
            identifier, team = shot.get("id"), shot.get("team_id")
            if not isinstance(identifier, str) or identifier in shot_ids or team not in sides:
                break
            shot_ids.add(identifier)
            by_side[str(team)] += 1
        regulation = counts.get("total_shots")
        coherent = bool(
            regulation is not None
            and len(shot_ids) == len(attempts)
            and len(sides) == 2
            and tuple(by_side[str(side)] for side in sides) == regulation
        )
    independent = item.field_sources.get("statistics")
    check = item.statistics
    independent_available = bool(
        independent
        and independent.provider != "pitchapi"
        and check
        and check.shots is not None
        and item.result
        and item.result.extra_time is None
        and item.result.penalties is None
        and matched
    )
    return {
        "source_identity_verified": matched,
        "stats_conflicts": list[JsonValue](sorted(conflicts)),
        "shots": labels.get("shots"),
        "home_shots": labels.get("home_shots"),
        "away_shots": labels.get("away_shots"),
        "shots_on_target": labels.get("shots_on_target"),
        "shotmap_unique_attempts": len(shot_ids) if attempts is not None else None,
        "same_provider_team_totals_agree": coherent,
        "independent_available": independent_available,
        "independent_shots": check.shots if independent_available and check else None,
        "independent_provider": independent.provider
        if independent and independent_available
        else None,
        "on_target_definition": "team_statistics_not_shot_map_flag",
    }


def comparable(rows: list[Example], task: ErrorTask, terms: Sequence[Term]) -> list[JsonValue]:
    selected = [
        (term.feature, term.observed_value) for term in terms if term.observed_value is not None
    ]
    ranked = []
    for row in rows:
        if (
            row.fixture.competition != task.competition
            or row.fixture.source_date >= task.kickoff.date()
        ):
            continue
        overlap = [
            abs(value - active.value) / max(1.0, abs(value))
            for key, value in selected
            if (active := row.feature.measures.get(key)) is not None
        ]
        if selected and len(overlap) < min(2, len(selected)):
            continue
        ranked.append(
            (mean(overlap) if overlap else 0.0, -row.fixture.source_date.toordinal(), row)
        )
    ranked.sort(key=lambda entry: (entry[0], entry[1], entry[2].feature.fixture))
    return [
        {
            "fixture": row.feature.fixture,
            "date": row.fixture.source_date.isoformat(),
            "target": row.targets.get(task.category),
            "goals": [row.targets.get("home_goals"), row.targets.get("away_goals")],
            "feature_distance": dist if selected else None,
        }
        for dist, _, row in ranked[:5]
    ]


def open_tasks(db: Session, now: datetime) -> list[tuple[str, ErrorTask]]:
    receipt = ResearchRow.__table__.alias("finding")
    rows = db.scalars(
        select(ResearchRow).where(
            ResearchRow.kind == TASK,
            ResearchRow.created_at <= now,
            ~exists(
                select(receipt.c.key).where(
                    receipt.c.kind == FINDING,
                    receipt.c.data["task"].astext == ResearchRow.key,
                    receipt.c.data["study_revision"].astext == STUDY_REVISION,
                )
            ),
        )
    )
    return [(row.key, ErrorTask.model_validate(row.data)) for row in rows]


def process_errors(
    football: "FootballService",
    groups: Mapping[str, list[Fixture]],
    now: datetime,
    *,
    archive: Sequence[Example] | None = None,
) -> dict[str, int]:
    from agentcore.domains.football.repositories import identity

    sessions = football.repository.sessions
    with sessions.begin() as db:
        if not db.scalar(text("SELECT pg_try_advisory_xact_lock(913790479)")):
            return {"completed": 0, "experiments": 0}
        tasks = open_tasks(db, now)
        if not tasks:
            return {"completed": 0, "experiments": 0}
        grouped: dict[tuple[date, str, str], list[tuple[str, ErrorTask]]] = defaultdict(list)
        for row, task in tasks:
            target = "joint_goals" if task.category in GOAL_EVENTS else task.category
            grouped[task.kickoff.date(), task.competition, target].append((row, task))
        archive = (
            archive
            if archive is not None
            else list(archive_examples(football, groups, now, adaptive=True))
        )
        fixtures = {identity(row): row for group in groups.values() for row in group}
        scopes = sorted(
            grouped,
            key=lambda key: (
                not any(task.delivered_report for _, task in grouped[key]),
                not any(task.significant_events for _, task in grouped[key]),
                -key[0].toordinal(),
                key[2] not in COUNT_FOCUS,
                key,
            ),
        )[:32]
        needed = {task.fixture for scope in scopes for _, task in grouped[scope]}
        native = match_evidence_many(
            football, needed, now, fields=("detail", "stats", "shots"), observed_post_match=True
        )
        verified = {
            key: shot_reconciliation(fixtures[key], native.get(key, {}))
            for key in needed
            if key in fixtures
        }
        registry = Registry.load()
        wrote = finished = 0
        analyses: dict[str, ResearchRow | None] = {}
        for day, league, category in scopes:
            all_tasks = grouped[day, league, category]
            rows = [
                item
                for item in archive
                if item.fixture.source_date < day
                and (category == "joint_goals" or category in item.targets)
            ]
            windows = folds(
                [item.fixture.source_date for item in rows if item.fixture.competition == league]
            )
            level = registry.thresholds.get(category, (1,))[
                len(registry.thresholds.get(category, (1,))) // 2
            ]
            shape = [
                [
                    row.feature.fixture,
                    [row.targets["home_goals"], row.targets["away_goals"]]
                    if category == "joint_goals"
                    else row.targets[category],
                    selected_inputs(category, row),
                    row.base_goals
                    if category in {"joint_goals", "home_goals", "away_goals", "total_goals"}
                    else None,
                ]
                for row in rows
            ]
            method = (
                STUDY_REVISION
                if category == "joint_goals"
                else TEMPO_REVISION
                if category == "shots"
                else REFERENCE_REVISION
            )
            signature = fingerprint(
                [method, league, category, level, registry.fingerprint(), shape]
            )
            key = f"forecast-error-experiment:{signature}"
            experiment = db.get(ResearchRow, key)
            if experiment is None:
                result = (
                    goal_trial(rows, league, windows, registry)
                    if category == "joint_goals"
                    else trial(rows, league, category, windows, level)
                )
                ResearchStore.put(
                    db,
                    key,
                    EXPERIMENT,
                    result
                    | {
                        "scope": league,
                        "category": category,
                        "as_of_match_day": day.isoformat(),
                        "method": "retrospective_chronological_walk_forward",
                    },
                    now,
                )
                wrote += 1
            for task_key, task in all_tasks:
                if task.analysis not in analyses:
                    analyses[task.analysis] = db.get(ResearchRow, task.analysis)
                raw = analyses[task.analysis]
                by_target = raw.data.get("input_review", {}) if raw else {}
                review = by_target.get(task.category, {}) if isinstance(by_target, dict) else {}
                terms = review.get("strongest_terms", []) if isinstance(review, dict) else []
                ResearchStore.put(
                    db,
                    f"forecast-error-finding:{STUDY_REVISION}:{task_key.rsplit(':', 1)[-1]}",
                    FINDING,
                    {
                        "task": task_key,
                        "study_revision": STUDY_REVISION,
                        "analysis": task.analysis,
                        "fixture": task.fixture,
                        "category": task.category,
                        "forecast": task.forecast,
                        "experiment": key,
                        "comparable_history": comparable(
                            rows,
                            task,
                            [Term.model_validate(term) for term in terms]
                            if isinstance(terms, list)
                            else [],
                        ),
                        "reconciliation": verified.get(task.fixture),
                        "retrospective": True,
                    },
                    now,
                )
                finished += 1
        return {"completed": finished, "experiments": wrote}
