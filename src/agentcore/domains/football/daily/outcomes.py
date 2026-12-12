"""Corroborate outcomes and settle both the first forecast and subsequent snapshots."""

from datetime import datetime, timedelta
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation
from agentcore.domains.football.pitch_bulk import (
    cached_listings,
    kickoff,
    match_evidence_many,
    unique_links,
)
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


class SettledForecast(Contract):
    fixture: str
    competition: str
    forecast: str
    forecast_at: datetime
    kickoff: datetime
    score: tuple[int, int]
    half_time: tuple[int, int] | None
    model: str
    source: SourceObservation


def official_settlements(db: Session, cutoff: datetime) -> dict[str, SettledForecast]:
    results: dict[str, SettledForecast] = {}
    rows = db.scalars(
        select(ResearchRow).where(
            ResearchRow.kind.in_(("daily_outcome", "daily_outcome_correction")),
            ResearchRow.created_at <= cutoff,
        )
    )
    for row in rows:
        data = row.data if row.kind == "daily_outcome" else row.data["settlement"]
        current = SettledForecast.model_validate(data)
        previous = results.get(current.fixture)
        if previous is None or current.forecast_at < previous.forecast_at:
            results[current.fixture] = current
    return results


def score_pair(data: dict[str, Any]) -> tuple[int, int] | None:
    home, away = data.get("score_home"), data.get("score_away")
    if type(home) is int and type(away) is int and 0 <= home <= 99 and 0 <= away <= 99:
        return home, away
    return None


def event_halftime(data: Any, final: tuple[int, int]) -> tuple[int, int] | None:
    if not isinstance(data, dict):
        return None
    goals = [
        row
        for row in data.get("events", [])
        if isinstance(row, dict) and row.get("event_type") == "goal"
    ]
    if len(goals) != sum(final):
        return None
    if not goals:
        return final
    scores = [pair for row in goals if (pair := score_pair(row)) is not None]
    if len(scores) != len(goals) or scores[0] != (0, 0):
        return None
    half = None
    for event, before, after in zip(goals, scores, [*scores[1:], final], strict=True):
        if (after[0] - before[0], after[1] - before[1]) not in {(0, 1), (1, 0)}:
            return None
        if event.get("period") == "SecondHalf":
            if half is None:
                half = before
        elif event.get("period") != "FirstHalf" or half is not None:
            return None
    return half if half is not None else final


def proposed_result(
    item: Fixture,
    listing: dict[str, Any],
    evidence: dict[str, Payload],
    decision: dict[str, Any],
    now: datetime,
) -> tuple[Fixture | None, str | None]:
    record = evidence.get("detail", {})
    detail = record.get("data")
    if (
        not isinstance(detail, dict)
        or record.get("status") != "observed"
        or record.get("phase") != "post_match"
    ):
        return None, None
    started = item.kickoff
    fetched = kickoff(record.get("retrieved_at"))
    if not started or not fetched or not started < fetched <= now:
        return None, "unverified_outcome_time"
    cup = item.competition.startswith("uefa_")
    if cup and not (item.stage == "LEAGUE_STAGE" or (item.stage or "").startswith("League,")):
        return None, "regulation_unverified"
    if item.status in {"postponed", "abandoned", "cancelled"}:
        return None, "incompatible_canonical_status"
    if (record.get("competition"), record.get("season")) != (item.competition, item.season):
        return None, "scope_disagreement"
    if (
        decision.get("status") != "matched"
        or decision.get("canonical") != identity(item)
        or listing.get("id") != record.get("match")
        or detail.get("id") != record.get("match")
        or kickoff(listing.get("time_utc")) != started
        or kickoff(detail.get("time_utc")) != started
    ):
        return None, "identity_or_kickoff_disagreement"
    teams = decision.get("teams") or {}
    for side, club in (("home_team", item.home), ("away_team", item.away)):
        first, second = listing.get(side), detail.get(side)
        if (
            not isinstance(first, dict)
            or not isinstance(second, dict)
            or first.get("id") != second.get("id")
            or teams.get(first.get("id")) != club.id
        ):
            return None, "team_disagreement"
    pair = score_pair(detail)
    if listing.get("status") != "finished" or detail.get("status") != "finished":
        return None, "finished_state_disagreement"
    if pair is None or pair != score_pair(listing):
        return None, "score_disagreement"
    if label(item) not in {None, pair}:
        return None, "canonical_score_disagreement"
    existing = item.result
    events = evidence.get("events", {})
    half = (
        event_halftime(events.get("data"), pair)
        if events.get("status") == "observed" and events.get("phase") == "post_match"
        else None
    )
    if existing and existing.half_time and half and existing.half_time != half:
        return None, "halftime_disagreement"
    if existing and existing.regulation == pair and (existing.half_time or not half):
        return None, None
    source = SourceObservation(
        provider="pitchapi",
        source_id=str(record["match"]),
        url=f"https://api.pitchapi.dev/v1/matches/{record['match']}",
        retrieved_at=fetched,
    )
    return item.model_copy(
        update={
            "status": "finished",
            "result": MatchResult(
                home=pair[0],
                away=pair[1],
                regulation=pair,
                half_time=(existing.half_time if existing else None) or half,
            ),
            "source": item.source.model_copy(update={"retrieved_at": now}),
            "field_sources": {
                **item.field_sources,
                "kickoff": item.field_sources.get("kickoff") or item.corroboration or item.source,
                "result": source,
                **(
                    {
                        "half_time": source.model_copy(
                            update={
                                "url": source.url + "/events",
                                "retrieved_at": kickoff(events.get("retrieved_at")) or fetched,
                            }
                        )
                    }
                    if half
                    else {}
                ),
            },
        }
    ), None


def ingest_recent_outcomes(football: "FootballService", now: datetime) -> dict[str, int]:
    from agentcore.domains.football.daily.service import audited_matches

    repository = football.repository
    with repository.sessions() as db:
        eligible = {
            match.fixture
            for _, match in audited_matches(db, now)
            if match.probabilities and match.kickoff and match.kickoff < now
        }
        fixtures = {
            row.identity: Fixture.model_validate(row.payload)
            for row in db.scalars(repository.current(ObservationRow.identity.in_(eligible)))
        }
    listings = cached_listings(football, now)
    links = unique_links(listings.values())
    recent = now - timedelta(days=7)
    native: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for listing in listings.values():
        rows, mapping = listing.get("fixtures"), listing.get("mapping")
        if not isinstance(rows, list) or not isinstance(mapping, dict):
            continue
        for item in rows:
            if (
                not isinstance(item, dict)
                or not isinstance(mid := item.get("id"), str)
                or mid not in links
            ):
                continue
            decision = mapping.get(mid)
            at = kickoff(item.get("time_utc"))
            if (
                isinstance(decision, dict)
                and item.get("status") == "finished"
                and (links[mid] in eligible or (at and recent <= at < now))
            ):
                native[links[mid]] = item, decision
    missing = native.keys() - fixtures.keys()
    if missing:
        with repository.sessions() as db:
            fixtures.update(
                {
                    row.identity: Fixture.model_validate(row.payload)
                    for row in db.scalars(repository.current(ObservationRow.identity.in_(missing)))
                }
            )
    evidence = match_evidence_many(football, set(native), now, fields=("detail", "events"))
    updates = []
    conflicts = []
    for key, (listing, decision) in native.items():
        if (fixture := fixtures.get(key)) is None:
            continue
        proposed, conflict = proposed_result(fixture, listing, evidence.get(key, {}), decision, now)
        if proposed is not None:
            updates.append(proposed)
        elif conflict:
            conflicts.append((key, conflict, listing["id"]))
    changed = repository.ingest(updates)[1] if updates else 0
    if conflicts:
        with repository.sessions.begin() as db:
            for key, reason, source in conflicts:
                mark = sha256(repr((key, reason, source)).encode()).hexdigest()
                ResearchStore.put(
                    db,
                    f"outcome-conflict:{mark}",
                    "outcome_conflict",
                    {"fixture": key, "reason": reason, "source_match": source},
                    now,
                )
    return {"updated": changed, "conflicts": len(conflicts), "examined": len(evidence)}


def score_conflicts(db: Session, now: datetime) -> dict[str, datetime]:
    return {
        str(row.data["fixture"]): row.created_at
        for row in db.scalars(
            select(ResearchRow)
            .where(ResearchRow.kind == "outcome_conflict", ResearchRow.created_at <= now)
            .order_by(ResearchRow.created_at)
        )
        if row.data.get("reason")
        in ("canonical_score_disagreement", "halftime_disagreement", "score_disagreement")
    }


def record_settlements(football: "FootballService", now: datetime) -> dict[str, int]:
    from agentcore.domains.football.daily.error_research import record_errors
    from agentcore.domains.football.daily.evaluation import record_evaluations
    from agentcore.domains.football.daily.forecast_reports import link_reports
    from agentcore.domains.football.daily.historical_recovery import reconcile_recoveries
    from agentcore.domains.football.daily.learning_feedback import latest_feedback, record_feedback
    from agentcore.domains.football.daily.service import audited_matches, observed, settlement_state
    from agentcore.domains.football.research.events import actual_goal_event
    from agentcore.domains.football.research.goal_audit import loss
    from agentcore.domains.football.research.result_calibration import record_shadow_settlements

    repo = football.repository
    with repo.sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(913790444)"))
        audited = list(audited_matches(db, now))
        forecasts = [
            (run, match)
            for run, match in audited
            if match.probabilities and match.kickoff and match.kickoff < now
        ]
        fixtures = {
            row.identity: Fixture.model_validate(row.payload)
            for row in db.scalars(
                repo.current(
                    ObservationRow.identity.in_({m.fixture for _, m in audited}),
                    ObservationRow.observed_at <= now,
                )
            )
        }
        added = {"production": 0, "research": 0, "corrected_forecast_link": 0}
        official = official_settlements(db, now)
        conflicts = score_conflicts(db, now)
        seen: set[str] = set()
        for run, match in forecasts:
            item = fixtures.get(match.fixture)
            keys = [(f"settled-forecast:{match.fixture}", "daily_outcome", "production")]
            review = match.factor_review
            if review and review.dataset and review.joint_goals:
                keys.append(
                    (
                        f"settled-research:{review.dataset}:{match.fixture}",
                        "daily_research_outcome",
                        "research",
                    )
                )
            for key, kind, group in keys:
                if key in seen:
                    continue
                if (
                    item is None
                    or settlement_state(match, item, now) != "settled"
                    or (actual := label(item)) is None
                    or (match.fixture in conflicts and conflicts[match.fixture] >= observed(item))
                ):
                    continue
                seen.add(key)
                previous = official.get(match.fixture) if group == "production" else None
                if previous is not None and (
                    previous.forecast_at <= run.created_at
                    or previous.kickoff != match.kickoff
                    or previous.score != actual
                ):
                    continue
                if group == "research" and db.get(ResearchRow, key) is not None:
                    continue
                result = item.result
                assert (
                    result is not None and match.kickoff is not None and run.record_key is not None
                )
                snapshot = SettledForecast(
                    fixture=match.fixture,
                    competition=match.competition,
                    forecast=run.record_key,
                    forecast_at=run.created_at,
                    kickoff=match.kickoff,
                    score=actual,
                    half_time=result.half_time,
                    model=review.dataset
                    if group == "research" and review and review.dataset
                    else match.model,
                    source=item.field_sources.get("result") or item.corroboration or item.source,
                )
                data = snapshot.model_dump(mode="json")
                if group == "research" and match.comparison and match.comparison.challenger:
                    bundle = match.comparison
                    candidate = bundle.challenger
                    assert candidate is not None
                    data["paired_evaluation"] = {
                        "identity": candidate.identity.model_dump(mode="json"),
                        "registry": candidate.registry,
                        "events": {
                            name: {
                                "observed": (truth := actual_goal_event(event, *actual)),
                                "reference_loss": loss(bundle.reference.probabilities[name], truth),
                                "multi_factor_loss": loss(candidate.probabilities[name], truth),
                            }
                            for name, event in candidate.definitions.items()
                        },
                    }
                if previous is not None:
                    # Preserve the provider outcome and the original settlement receipt.
                    ResearchStore.put(
                        db,
                        f"settled-correction:{match.fixture}:{sha256(snapshot.forecast.encode()).hexdigest()}",
                        "daily_outcome_correction",
                        {"supersedes": previous.forecast, "settlement": data},
                        now,
                    )
                    added["corrected_forecast_link"] += 1
                    continue
                ResearchStore.put(
                    db,
                    key,
                    kind,
                    data,
                    now,
                )
                added[group] += 1
        added["snapshots"] = record_evaluations(db, football, audited, fixtures, conflicts, now)
        if added["snapshots"] or latest_feedback(db, now) is None:
            record_feedback(db, now)
        link_reports(db, audited, now)
        added["error_reviews"], added["error_tasks"] = record_errors(db, audited, now)
        added.update(reconcile_recoveries(db, football, now, conflicts))
        added["calibration_shadows"] = record_shadow_settlements(db, now)
    return added
