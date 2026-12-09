"""Feed audited regulation outcomes into the temporal experiment lane."""

from collections import defaultdict
from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import JsonValue
from sqlalchemy import case, select

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.advanced import labels
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.service import Request
from agentcore.domains.football.research.store import ResearchStore
from agentcore.domains.football.research.temporal_counts import THRESHOLDS, VERSION, Count, study
from agentcore.domains.football.statpal_access import Trial
from agentcore.domains.football.statpal_catalog import items
from agentcore.domains.football.statpal_evidence import MatchEvidence, comparable_totals
from agentcore.domains.football.statpal_scope import season_year
from agentcore.domains.football.statpal_store import StatPalObservationRow, preserve, retained
from agentcore.providers.efficiency import digest, single_flight

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

ARCHIVE_REPORT = "football_temporal_archive"
STATPAL_REPORT = "temporal_experiment"
MIN_NEW_BATCHES = 30
MATCHED_MODE = "matched_statpal_regulation_only"
TRIAL_ARCHIVE_MODE = "verified_current_trial_statpal_archive"


def targets(
    score: tuple[int, int], half: tuple[int, int] | None, detail: dict[str, int]
) -> dict[str, int]:
    values = detail | {"home_goals": score[0], "away_goals": score[1], "total_goals": sum(score)}
    if half and all(0 <= before <= final for before, final in zip(half, score, strict=True)):
        values.update(first_half_goals=sum(half), second_half_goals=sum(score) - sum(half))
    return {key: value for key, value in values.items() if key in THRESHOLDS and value >= 0}


def archive_experiment(football: "FootballService", now: datetime) -> Payload:
    seasons = football.statpal_seasons
    fixtures = {
        identity(fixture): (fixture, score)
        for group in football.research.rows(Request(), now).values()
        for fixture in group
        if seasons.contains(fixture.season)
        and seasons.first_day <= fixture.source_date < now.date()
        and (score := label(fixture)) is not None
    }
    pitch = match_evidence_many(
        football, set(fixtures), now, fields=("stats",), observed_post_match=True
    )
    report = study(
        (
            Count(key, fixture.competition, fixture.season, fixture.source_date, target, value)
            for key, (fixture, score) in fixtures.items()
            if fixture.result
            for target, value in targets(
                score,
                fixture.result.half_time,
                labels(pitch.get(key, {}).get("stats", {}).get("data"), fixture=fixture),
            ).items()
        ),
        mode="canonical_results_pitch_regulation",
    )
    report["competitions"] = list[JsonValue](
        sorted({fixture.competition for fixture, _ in fixtures.values()})
    )
    with football.repository.sessions.begin() as db:
        ResearchStore.put(
            db, f"{ARCHIVE_REPORT}:{VERSION}:{report['dataset']}", ARCHIVE_REPORT, report, now
        )
    return report


def training_matches(
    batches: list[tuple[Payload, datetime | None]],
) -> tuple[dict[str, MatchEvidence], datetime | None]:
    seen: dict[str, set[str]] = defaultdict(set)
    unique: dict[str, MatchEvidence] = {}
    expirations: list[datetime] = []
    for payload, expires in batches:
        for item in items(payload.get("matches")):
            match = MatchEvidence.model_validate(item)
            key = match.mapping.canonical
            if (
                key
                and match.mapping.state == "matched"
                and match.regulation_score is not None
                and match.phase == "post_match"
            ):
                seen[key].add(match.provider_match)
                if key not in unique:
                    unique[key] = match
                    if expires:
                        expirations.append(expires)
    return (
        {key: value for key, value in unique.items() if len(seen[key]) == 1},
        min(expirations, default=None),
    )


def verified_targets(match: MatchEvidence, fixture: Fixture, cutoff: datetime) -> dict[str, int]:
    result = label(fixture)
    if (
        result is None
        or match.regulation_score != result
        or match.day != fixture.source_date
        or match.competition != fixture.competition
        or season_year(match.season) != season_year(fixture.season)
        or match.available_at > cutoff
    ):
        return {}
    half = match.half_time
    if fixture.result and fixture.result.half_time not in (None, half):
        half = None
    return targets(result, half, comparable_totals(match.details))


def licensed_experiment(football: "FootballService", trial: Trial, now: datetime) -> None:
    if not trial.training or trial.admission(now) != "ready":
        return
    sessions = football.repository.sessions
    storage = StatPalObservationRow
    mode = TRIAL_ARCHIVE_MODE if trial.training_existing_archive else MATCHED_MODE
    eligibility = (
        (storage.scope.in_(("stats", "fixtures")), storage.retain_until == trial.end_at())
        if trial.training_existing_archive
        else (storage.scope == "stats", storage.payload["training_allowed"].astext == "true")
    )
    conditions = (*eligibility, storage.retrieved_at <= now, retained(now))
    with single_flight(sessions, digest("statpal-temporal-experiment")) as held:
        if not held:
            return
        with sessions() as db:
            latest = db.scalar(
                select(storage)
                .where(
                    storage.scope == STATPAL_REPORT,
                    storage.payload["mode"].astext == mode,
                    retained(now),
                )
                .order_by(storage.retrieved_at.desc(), storage.key)
                .limit(1)
            )
            recent = select(storage.key).where(*conditions).limit(MIN_NEW_BATCHES)
            if latest:
                recent = recent.where(storage.retrieved_at > latest.retrieved_at)
            if len(db.scalars(recent).all()) < MIN_NEW_BATCHES:
                return
            batches = [
                (payload, expires)
                for payload, expires in db.execute(
                    select(storage.payload, storage.retain_until)
                    .where(*conditions)
                    .order_by(
                        case((storage.scope == "stats", 0), else_=1),
                        storage.retrieved_at.desc(),
                        storage.key,
                    )
                )
            ]
        matches, expires = training_matches(batches)
        seasons = football.statpal_seasons
        fixtures = {
            key: fixture
            for group in football.research.rows(Request(), now).values()
            for fixture in group
            if seasons.contains(fixture.season)
            and seasons.first_day <= fixture.source_date < now.date()
            and (key := identity(fixture)) in matches
        }
        report = study(
            (
                Count(key, fixture.competition, fixture.season, fixture.source_date, target, value)
                for key, fixture in fixtures.items()
                for target, value in verified_targets(matches[key], fixture, now).items()
            ),
            mode=mode,
        )
        report["source_batches"] = len(batches)
        report["batches_admitted_under_current_archive_grant"] = sum(
            payload.get("training_allowed") is not True for payload, _ in batches
        )
        if not trial.retain_derived_features:
            expires = min(expires or trial.end_at(), trial.end_at())
        key = digest([mode, VERSION, report["dataset"], expires.isoformat() if expires else None])
        with sessions.begin() as db:
            preserve(db, key, key, STATPAL_REPORT, None, now, expires, report)
