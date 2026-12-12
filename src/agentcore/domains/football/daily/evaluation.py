"""Append immutable evaluations for every eligible, independently audited forecast."""

from collections.abc import Iterable
from datetime import datetime
from hashlib import sha256
from json import dumps
from math import exp, log
from typing import TYPE_CHECKING, Literal

from pydantic import Field
from sqlalchemy import DateTime, Integer, cast, func, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.advanced import KEYS, count_labels, nll, regulation_statistics
from agentcore.domains.football.daily.count_lifecycle import Candidate
from agentcore.domains.football.daily.math import expected_goals, targets, valid
from agentcore.domains.football.pitch_bulk import kickoff, match_evidence_many
from agentcore.domains.football.research.events import Registry, actual_goal_event
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.forecast_values import (
    ForecastValue,
    count_distribution,
    count_interval,
    saved_values,
)
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch, DailyRun
    from agentcore.domains.football.services import FootballService

KIND = "forecast_evaluation"
RECOVERY_KIND = "forecast_recovery_evaluation"
type State = Literal["settled", "pending", "unavailable"]


class Outcome(Contract):
    score: tuple[int, int] | None = None
    first_half: tuple[int, int] | None = None
    counts: dict[str, int] = {}
    state: State = "pending"
    reason: str | None = None
    count_reason: str | None = None
    conflicts: tuple[str, ...] = ()
    score_provider: str | None = None
    statistics_provider: str | None = None
    statistics_at: datetime | None = None


class Evaluation(Contract):
    event: str
    family: str
    operation: str
    lane: str
    version: str
    artifact: str
    state: State
    reason: str | None = None
    expected: float | None = None
    observed: int | None = None
    predicted: int | None = None
    predicted_probability: float | None = None
    correct: bool | None = None
    actual_probability: float | None = None
    event_probability: float | None = None
    brier: float | None = None
    log_loss: float | None = None
    error: float | None = None
    absolute_error: float | None = None
    squared_error: float | None = None
    interval: tuple[int, int] | None = None
    interval_upper_open: bool = False
    interval_covered: bool | None = None
    interval_width: int | None = None
    interval_mass: float | None = None


class Settlement(Contract):
    fixture: str
    competition: str
    forecast: str
    forecast_at: datetime
    cutoff: datetime
    kickoff: datetime | None
    outcome: Outcome
    evaluations: list[Evaluation]
    recovery_manifest: str | None = Field(default=None, exclude_if=lambda value: value is None)
    fingerprint: str | None = None
    supersedes: str | None = None
    revision: int = 0


def collect_outcome(
    item: Fixture | None,
    start: datetime | None,
    now: datetime,
    stats: Payload,
    *,
    conflict: datetime | None = None,
) -> Outcome:
    from agentcore.domains.football.daily.service import observed

    if item is None:
        return Outcome(state="unavailable", reason="canonical_fixture_missing")
    if item.status in {"cancelled", "abandoned", "postponed"}:
        return Outcome(state="unavailable", reason=item.status)
    if not start or not item.kickoff:
        return Outcome(reason="kickoff_unverified")
    if start != item.kickoff:
        return Outcome(state="unavailable", reason="rescheduled")
    if now <= start:
        return Outcome(reason="fixture_not_started")
    if conflict and conflict >= observed(item):
        return Outcome(reason="score_conflict")
    result = item.result
    score = label(item)
    if not result or not score:
        return Outcome(
            reason="regulation_score_unverified"
            if item.status == "finished"
            else "final_score_pending"
        )
    result_source = item.field_sources.get("result")
    at = result_source.retrieved_at if result_source else observed(item)
    if not start < at <= now:
        return Outcome(reason="result_observation_time_unverified")
    half = result.half_time
    if half and any(value < 0 or value > total for value, total in zip(half, score, strict=True)):
        half = None
    result_outcome = Outcome(
        score=score,
        first_half=half,
        state="settled",
        score_provider=(result_source or item.source).provider,
    )
    statistics_at = kickoff(stats.get("retrieved_at"))
    if stats.get("status") != "observed" or stats.get("phase") != "post_match" or not statistics_at:
        return result_outcome.model_copy(update={"count_reason": "statistics_pending"})
    if not start < statistics_at <= now or (stats.get("competition"), stats.get("season")) != (
        item.competition,
        item.season,
    ):
        return result_outcome.model_copy(update={"count_reason": "statistics_scope_unverified"})
    counts, conflicting, reason = regulation_statistics(stats.get("data"), item)
    return result_outcome.model_copy(
        update={
            "counts": count_labels(counts),
            "count_reason": reason,
            "conflicts": tuple(
                sorted(family for family, key in KEYS.items() if key in conflicting)
            ),
            "statistics_provider": "pitchapi",
            "statistics_at": statistics_at,
        }
    )


def observed_event(value: ForecastValue, actual: Outcome) -> tuple[int | None, State, str | None]:
    if not actual.score:
        return None, actual.state, actual.reason
    definition = value.definition
    family = definition.family
    half, _, _ = value.event.partition(":")
    goal_categories = targets(*actual.score)
    if half in {"first_half", "second_half"} and ":" in value.event:
        if actual.first_half is None:
            return None, "pending", "halftime_score_pending"
        home, away = actual.first_half
        if half == "second_half":
            home, away = actual.score[0] - home, actual.score[1] - away
        if family in goal_categories or family == "scoreline":
            return actual_goal_event(definition, home, away), "settled", None
        return None, "unavailable", "event_definition_unmapped"
    if family in goal_categories or family == "scoreline":
        return actual_goal_event(definition, *actual.score), "settled", None
    if family.startswith(("first_half_", "second_half_")) and family.endswith("goals"):
        if actual.first_half is None:
            return None, "pending", "halftime_score_pending"
        home, away = actual.first_half
        if family.startswith("second_half_"):
            home, away = actual.score[0] - home, actual.score[1] - away
        observed = home if "_home_" in family else away if "_away_" in family else home + away
    else:
        statistical_family = family.removeprefix("home_").removeprefix("away_")
        if statistical_family in actual.conflicts:
            return None, "pending", "statistics_disagree"
        if family not in actual.counts:
            if statistical_family not in KEYS:
                return None, "unavailable", "event_definition_unmapped"
            return None, "pending", actual.count_reason or "statistic_missing"
        observed = actual.counts[family]
    return (
        (int(observed >= definition.minimum) if definition.minimum is not None else observed),
        "settled",
        None,
    )


def evaluate_value(value: ForecastValue, actual: Outcome) -> Evaluation:
    observed, state, reason = observed_event(value, actual)
    probabilities = value.probabilities or []
    mean = value.mean
    if mean is not None:
        probabilities = count_distribution(mean, value.dispersion)
    if not valid(probabilities):
        state, reason, observed = "unavailable", "invalid_forecast_distribution", None
    item = Evaluation(
        event=value.event,
        family=value.definition.family,
        operation=value.definition.operation,
        lane=value.lane,
        version=value.version,
        artifact=value.artifact,
        state=state,
        reason=reason,
        observed=observed,
    )
    if not probabilities or state == "unavailable" and reason == "invalid_forecast_distribution":
        return item
    if value.definition.operation == "count":
        expected = mean if mean is not None else expected_goals(probabilities)
        lower, upper = count_interval(probabilities)
        open_upper = mean is not None and len(probabilities) > 1 and upper == len(probabilities) - 1
        entry = item.model_copy(
            update={
                "expected": expected,
                "interval": (lower, upper),
                "interval_upper_open": open_upper,
                "interval_width": None if open_upper else upper - lower,
                "interval_mass": sum(probabilities[lower : upper + 1]),
            }
        )
        if observed is None:
            return entry
        loss = (
            nll(observed, mean, value.dispersion)
            if mean and mean > 0
            else -log(max(1e-12, probabilities[observed] if observed < len(probabilities) else 0.0))
        )
        error = expected - observed
        return entry.model_copy(
            update={
                "actual_probability": exp(-loss)
                if mean and mean > 0
                else probabilities[observed]
                if observed < len(probabilities)
                else 0.0,
                "log_loss": loss,
                "error": error,
                "absolute_error": abs(error),
                "squared_error": error**2,
                "interval_covered": lower <= observed and (open_upper or observed <= upper),
            }
        )
    predicted = max(range(len(probabilities)), key=probabilities.__getitem__)
    event_probability = (
        probabilities[1]
        if value.definition.operation == "threshold" and len(probabilities) == 2
        else None
    )
    if observed is None:
        return item.model_copy(
            update={
                "predicted": predicted,
                "predicted_probability": probabilities[predicted],
                "event_probability": event_probability,
            }
        )
    assigned = probabilities[observed] if observed < len(probabilities) else 0.0
    brier = (
        (event_probability - observed) ** 2
        if event_probability is not None
        else sum((p - (i == observed)) ** 2 for i, p in enumerate(probabilities))
        + (observed >= len(probabilities))
    )
    return item.model_copy(
        update={
            "predicted": predicted,
            "predicted_probability": probabilities[predicted],
            "correct": predicted == observed,
            "event_probability": event_probability,
            "actual_probability": assigned,
            "brier": brier,
            "log_loss": -log(max(1e-12, assigned)),
        }
    )


def current_evaluations(
    db: Session,
    *,
    fixture: str | None = None,
    forecast: str | None = None,
    competition: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    as_of: datetime | None = None,
    recovery: bool = False,
) -> Iterable[ResearchRow]:
    key = ResearchRow.data["forecast"].astext
    identity = ResearchRow.data["fixture"].astext
    query = select(ResearchRow).where(ResearchRow.kind == (RECOVERY_KIND if recovery else KIND))
    if fixture is not None:
        query = query.where(identity == fixture)
    if forecast is not None:
        query = query.where(key == forecast)
    if competition is not None:
        query = query.where(ResearchRow.data["competition"].astext == competition)
    if as_of is not None:
        query = query.where(ResearchRow.created_at <= as_of)
    started = cast(ResearchRow.data["kickoff"].astext, DateTime(timezone=True))
    if start is not None:
        query = query.where(started >= start)
    if end is not None:
        query = query.where(started < end)
    return db.scalars(
        query.ext(distinct_on(key, identity)).order_by(
            key,
            identity,
            ResearchRow.created_at.desc(),
            func.coalesce(cast(ResearchRow.data["revision"].astext, Integer), 0).desc(),
            ResearchRow.key.desc(),
        )
    )


def record_evaluations(
    db: Session,
    football: "FootballService",
    audited: list[tuple["DailyRun", "DailyMatch"]],
    fixtures: dict[str, Fixture],
    conflicts: dict[str, datetime],
    now: datetime,
    *,
    recovery_manifest: str | None = None,
) -> int:
    if not audited:
        return 0
    verified = {key for key, item in fixtures.items() if label(item) is not None}
    evidence = match_evidence_many(
        football, verified, now, fields=("stats",), observed_post_match=True
    )
    latest = {
        (str(row.data.get("forecast")), str(row.data.get("fixture"))): row
        for row in current_evaluations(db, recovery=recovery_manifest is not None)
    }
    fallback = Registry.load()
    prefix = "forecast-recovery-evaluation" if recovery_manifest else "forecast-evaluation"
    available_candidates = {
        item.candidate for _, match in audited for item in match.count_forecasts
    }
    thresholds = (
        {
            row.key: (row.created_at, Candidate.model_validate(row.data).threshold)
            for row in db.scalars(
                select(ResearchRow).where(
                    ResearchRow.kind == "count_candidate", ResearchRow.key.in_(available_candidates)
                )
            )
        }
        if available_candidates
        else {}
    )
    actuals: dict[tuple[str, datetime | None], Outcome] = {}
    added = 0
    for run, match in audited:
        if (
            not run.record_key
            or not match.kickoff
            or not run.start <= run.created_at < match.kickoff < run.end
            or match.snapshot.mode != "prospective"
            or match.snapshot.cutoff != run.start
            or max(match.observed_at, match.snapshot.available_at) > run.start
        ):
            continue
        pair = run.record_key, match.fixture
        source_match = match.fixture, match.kickoff
        if source_match not in actuals:
            actuals[source_match] = collect_outcome(
                fixtures.get(match.fixture),
                match.kickoff,
                now,
                evidence.get(match.fixture, {}).get("stats", {}),
                conflict=conflicts.get(match.fixture),
            )
        actual = actuals[source_match]
        candidate_levels = {
            item.candidate: saved[1]
            for item in match.count_forecasts
            if (saved := thresholds.get(item.candidate)) and saved[0] <= run.start
        }
        evaluations = [
            evaluate_value(value, actual)
            for value in saved_values(match, run.event_registry or fallback, candidate_levels)
        ]
        if not evaluations:
            continue
        payload: Payload = Settlement(
            fixture=match.fixture,
            competition=match.competition,
            forecast=run.record_key,
            forecast_at=run.created_at,
            cutoff=run.start,
            kickoff=match.kickoff,
            outcome=actual,
            evaluations=evaluations,
            recovery_manifest=recovery_manifest,
        ).model_dump(mode="json", exclude={"revision"})
        stable = payload | {"outcome": actual.model_dump(mode="json", exclude={"statistics_at"})}
        fingerprint = sha256(
            dumps(stable, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        previous = latest.get(pair)
        if previous is None or previous.data.get("fingerprint") != fingerprint:
            parent = previous.key if previous else ""
            revision = previous.data.get("revision") if previous else None
            version = revision + 1 if isinstance(revision, int) else 1
            key = sha256(f"{parent}:{fingerprint}".encode()).hexdigest()
            ResearchStore.put(
                db,
                f"{prefix}:{key}",
                RECOVERY_KIND if recovery_manifest else KIND,
                payload
                | {
                    "fingerprint": fingerprint,
                    "supersedes": parent or None,
                    "revision": version,
                },
                now,
            )
            added += 1
    return added
