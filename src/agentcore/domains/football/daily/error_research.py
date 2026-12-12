"""Record deterministic investigations from the exact settled forecast snapshots."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING

from pydantic import JsonValue
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.domains.football.daily.evaluation import Evaluation, Settlement, current_evaluations
from agentcore.domains.football.daily.forecast_reports import available_reports
from agentcore.domains.football.research.challenger import ResearchModels
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch, DailyRun

ANALYSIS = "forecast_error_analysis"
TASK = "forecast_error_task"
EXPERIMENT = "forecast_error_experiment"
FINDING = "forecast_error_finding"
PRIMARY_LANES = ("adaptive", "count", "joint", "candidate", "reference")
COUNT_FOCUS = frozenset({"shots", "shots_on_target", "yellow_cards", "red_cards", "corners"})


def fingerprint(value: object) -> str:
    return sha256(dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Term(Contract):
    feature: str
    effect_log_rate: float
    observed_value: float | None = None
    observations: int | None = None
    available_at: datetime | None = None


class InputReview(Contract):
    fitted_columns: int
    observed_columns: int
    missing_columns: int
    strongest_terms: list[Term]
    missing_log_rate: float
    league_offset: float
    calibration_offset: float


class ErrorTask(Contract):
    analysis: str
    forecast: str
    fixture: str
    competition: str
    delivered_report: str | None = None
    kickoff: datetime
    cutoff: datetime
    evaluation: str
    category: str
    model: str
    artifact: str
    expected: float | None = None
    actual: int | None = None
    signed_error: float | None = None
    relative_error: float | None = None
    significant_events: list[str] = []
    hypotheses: tuple[str, ...]
    recovery_manifest: str | None = None


def hypotheses(family: str) -> tuple[str, ...]:
    base = family.removeprefix("home_").removeprefix("away_")
    if base in {"shots", "shots_on_target"}:
        return (
            "shot_definition_and_team_total",
            "competition_partial_pooling",
            "opponent_adjusted_intensity",
            "score_state_pressure_and_player_participation",
            "count_dispersion",
        )
    if base in {"yellow_cards", "red_cards"}:
        return (
            "regulation_disciplinary_counts",
            "competition_partial_pooling",
            "referee_team_and_player_discipline",
            "count_dispersion",
            "rare_event_excess_zero" if base == "red_cards" else "discipline_tail_calibration",
        )
    if family in {"result", "scoreline", "both_score", "home_goals", "away_goals", "total_goals"}:
        return ("goal_distribution_and_team_strength", "competition_partial_pooling", "recency")
    return ("competition_partial_pooling", "count_dispersion", "pregame_form")


def significant(value: Evaluation) -> bool:
    """Individual screening flags have no model-admission or significance interpretation."""
    if value.state != "settled":
        return False
    if value.interval_covered is False:
        return True
    if value.error is not None and value.expected is not None:
        return abs(value.error) >= max(1.0, 0.15 * value.expected)
    if value.operation in {"class", "threshold"}:
        return value.correct is False
    return False


def error_target(value: Evaluation) -> str:
    period, _, _ = value.event.partition(":")
    if period in {"first_half", "second_half"} and period != value.event:
        return (
            f"{period}_{value.family}"
            if value.family in {"home_goals", "away_goals"}
            else f"{period}_goals"
        )
    return value.family


def model_inputs(
    match: "DailyMatch", trained: ResearchModels, target: str, cutoff: datetime
) -> InputReview | None:
    """Explain saved fitted terms using only the observations available to the snapshot."""
    fit = trained.models.get(target)
    review = match.factor_review
    if fit is None or review is None or review.dataset != trained.dataset:
        return None
    category = review.categories.get(target)
    comparison = match.comparison.challenger if match.comparison else None
    declared = comparison.observed_inputs.get(target, ()) if comparison else ()
    if not declared and category:
        declared = category.experiment_features
    measures = {
        name: measure
        for name in declared
        if (measure := review.vector.measures.get(name)) and measure.available_at <= cutoff
    }
    adjustments = fit.league_slopes.get(match.competition, (0.0,) * len(fit.names))
    terms = []
    missing = 0.0
    inputs = {name: measure.value for name, measure in measures.items()}
    for index, name in enumerate(fit.names):
        if (measure := measures.get(name)) is None:
            missing += fit.missing[index]
            continue
        strength = max(-5, min(5, (measure.value - fit.centers[index]) / fit.scales[index]))
        terms.append(
            Term(
                feature=name,
                effect_log_rate=strength * (fit.weights[index] + adjustments[index]),
                observed_value=measure.value,
                observations=measure.support,
                available_at=measure.available_at,
            )
        )
    seen = sum(name in measures for name in fit.names)
    for stump in fit.stumps:
        effect = fit.boost_share * stump.effect(inputs)
        terms.append(Term(feature=f"split:{stump.column}", effect_log_rate=effect))
    return InputReview(
        fitted_columns=len(fit.names),
        observed_columns=seen,
        missing_columns=len(fit.names) - seen,
        strongest_terms=sorted(terms, key=lambda term: -abs(term.effect_log_rate))[:8],
        missing_log_rate=missing,
        league_offset=fit.league_offsets.get(match.competition, 0),
        calibration_offset=fit.calibration_offset,
    )


def primary_targets(values: Sequence[Evaluation]) -> dict[str, Evaluation]:
    choices: dict[str, Evaluation] = {}
    for lane in PRIMARY_LANES:
        for entry in values:
            if entry.lane == lane and entry.state == "settled":
                choices.setdefault(entry.event, entry)
    return choices


def record_errors(
    db: Session,
    audited: list[tuple["DailyRun", "DailyMatch"]],
    now: datetime,
    *,
    recovery: bool = False,
) -> tuple[int, int]:
    if not audited:
        return 0, 0
    matches = {(run.record_key, match.fixture): match for run, match in audited}
    reports: dict[tuple[str, str], str] = {}
    for report in available_reports(db):
        if not report.id:
            continue
        for linked_fixture in report.fixtures:
            reports.setdefault((report.forecast, linked_fixture), report.id)
    existing = set(db.scalars(select(ResearchRow.key).where(ResearchRow.kind == ANALYSIS)))
    fitted: dict[str, ResearchModels] = {}
    records = tasks = 0
    for row in current_evaluations(db, end=now, as_of=now, recovery=recovery):
        forecast, fixture = row.data.get("forecast"), row.data.get("fixture")
        outcome = row.data.get("outcome")
        if not isinstance(forecast, str) or not isinstance(fixture, str):
            continue
        match = matches.get((forecast, fixture))
        if (
            not match
            or not match.kickoff
            or not isinstance(outcome, dict)
            or outcome.get("state") != "settled"
        ):
            continue
        digest = row.key.rsplit(":", 1)[-1]
        analysis = f"{'forecast-recovery-error' if recovery else 'forecast-error'}:{digest}"
        if analysis in existing:
            continue
        saved = Settlement.model_validate(row.data)
        items = primary_targets(saved.evaluations)
        groups: dict[str, list[Evaluation]] = defaultdict(list)
        for value in items.values():
            groups[error_target(value)].append(value)
        pinned = match.factor_review.dataset if match.factor_review else None
        if pinned and pinned not in fitted:
            model = db.get(ResearchRow, f"factor-challenger:{pinned}")
            if model and model.created_at <= saved.cutoff:
                fitted[pinned] = ResearchModels.model_validate(model.data["models"])
        reviews: dict[str, JsonValue] = {}
        for category, group in groups.items():
            if pinned and pinned in fitted:
                targets = (
                    ("home_goals", "away_goals")
                    if category in {"result", "scoreline", "both_score", "total_goals"}
                    else (category,)
                )
                for target in targets:
                    if target not in reviews:
                        item = model_inputs(match, fitted[pinned], target, saved.cutoff)
                        if item:
                            reviews[target] = item.model_dump(mode="json")
            measurement = next((value for value in group if value.event == category), group[0])
            flagged = [value.event for value in group if significant(value)]
            payload = ErrorTask(
                analysis=analysis,
                forecast=saved.forecast,
                fixture=saved.fixture,
                competition=saved.competition,
                delivered_report=reports.get((saved.forecast, saved.fixture)),
                kickoff=match.kickoff,
                cutoff=saved.cutoff,
                evaluation=row.key,
                category=category,
                model=measurement.version,
                artifact=measurement.artifact,
                expected=measurement.expected,
                actual=measurement.observed,
                signed_error=measurement.error,
                significant_events=flagged,
                relative_error=(measurement.error / max(1, measurement.expected or 0))
                if measurement.error is not None
                else None,
                hypotheses=hypotheses(category),
                recovery_manifest=saved.recovery_manifest,
            )
            # Multiple thresholds of the same count share a historical investigation.
            identity = fingerprint([analysis, category])
            ResearchStore.put(
                db, f"forecast-error-task:{identity}", TASK, payload.model_dump(mode="json"), now
            )
            tasks += 1
        ResearchStore.put(
            db,
            analysis,
            ANALYSIS,
            {
                "evaluation": row.key,
                "forecast": saved.forecast,
                "fixture": saved.fixture,
                "teams": list[JsonValue](match.opposition),
                "competition": saved.competition,
                "cutoff": saved.cutoff.isoformat(),
                "kickoff": match.kickoff.isoformat(),
                "delivered_report": reports.get((saved.forecast, saved.fixture)),
                "events": {name: entry.model_dump(mode="json") for name, entry in items.items()},
                "pending_events": sorted_payload(
                    {v.event for v in saved.evaluations if v.state == "pending"} - items.keys()
                ),
                "significant_events": list[JsonValue](
                    name for name, value in items.items() if significant(value)
                ),
                "input_review": reviews,
                "outcome": saved.outcome.model_dump(mode="json"),
                "interpretation": "individual_errors",
                "recovery_manifest": saved.recovery_manifest,
            },
            now,
        )
        records += 1
    return records, tasks


def sorted_payload(values: set[str]) -> list[JsonValue]:
    return list[JsonValue](sorted(values))
