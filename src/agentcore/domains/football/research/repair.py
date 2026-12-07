"""Append corroborated Turkish archive results using already collected observations."""

from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from pydantic import JsonValue

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation
from agentcore.domains.football.pitch_bulk import (
    cached_listings,
    kickoff,
    match_evidence_many,
    unique_links,
)
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.store import ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


def reconcile_result(
    fixture: Fixture, listing: dict[str, Any], record: dict[str, Any], now: datetime
) -> Fixture | None:
    detail = record.get("data")
    if (
        record.get("phase") != "post_match"
        or record.get("status") != "observed"
        or not isinstance(detail, dict)
    ):
        return None
    at = kickoff(detail.get("time_utc"))
    home, away = detail.get("score_home"), detail.get("score_away")
    if (
        not isinstance(home, int)
        or isinstance(home, bool)
        or not 0 <= home <= 99
        or not isinstance(away, int)
        or isinstance(away, bool)
        or not 0 <= away <= 99
    ):
        return None
    score = home, away
    round_name = detail.get("round_name")
    if (
        fixture.competition != "tur_sl"
        or listing.get("status") != "finished"
        or detail.get("status") != "finished"
        or not at
        or at >= now
        or at.astimezone(ZoneInfo("Europe/Istanbul")).date() != fixture.source_date
        or (fixture.kickoff is not None and fixture.kickoff != at)
        or at != kickoff(listing.get("time_utc"))
        or not isinstance(round_name, str)
        or not round_name.strip()
        or detail.get("id") != listing.get("id")
        or detail.get("id") != record.get("match")
        or score != (listing.get("score_home"), listing.get("score_away"))
    ):
        return None
    for side in ("home_team", "away_team"):
        first, second = listing.get(side), detail.get(side)
        if (
            not isinstance(first, dict)
            or not isinstance(second, dict)
            or not first.get("id")
            or first["id"] != second.get("id")
        ):
            return None
    if fixture.result is not None and score != (fixture.result.home, fixture.result.away):
        return None
    if fixture.status == "finished" and fixture.kickoff is not None:
        return None
    return fixture.model_copy(
        update={
            "kickoff": at,
            "status": "finished",
            "result": fixture.result or MatchResult(home=home, away=away),
            "corroboration": SourceObservation(
                provider="pitchapi",
                source_id=str(detail["id"]),
                url=f"https://api.pitchapi.dev/v1/matches/{detail['id']}",
                retrieved_at=now,
                effective_at=at,
            ),
        }
    )


def recover_turkish_archive(football: "FootballService", now: datetime) -> dict[str, int]:
    scope = cached_listings(football, now).get(("tur_sl", football.history))
    if scope is None or not isinstance(rows := scope.get("fixtures"), list):
        return {"results": 0, "kickoffs": 0, "records_changed": 0}
    linked = unique_links((scope,))
    indexed = {
        linked[row["id"]]: row
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"] in linked
    }
    records = football.records(football.history, "tur_sl")
    detailed = match_evidence_many(football, set(indexed), now, fields=("detail",))
    updates, verified = [], []
    counts = {"results": 0, "kickoffs": 0, "records_changed": 0}
    for fixture in records:
        key = identity(fixture)
        if key in indexed and (
            recovered := reconcile_result(
                fixture, indexed[key], detailed.get(key, {}).get("detail", {}), now
            )
        ):
            counts["results"] += fixture.result is None
            counts["kickoffs"] += fixture.kickoff is None
            updates.append(recovered)
            verified.append(key)
    if updates:
        inserted, changed, _ = football.repository.ingest(updates)
        counts["records_changed"] = inserted + changed
        with football.repository.sessions.begin() as db:
            ResearchStore.put(
                db,
                f"turkish-history-recovery:{now.isoformat()}",
                "pitch_history_recovery",
                {**counts, "canonical": list[JsonValue](verified)},
                now,
            )
    return counts
