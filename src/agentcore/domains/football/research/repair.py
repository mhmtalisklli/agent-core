"""Append corroborated Turkish archive results using already collected observations."""

from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from pydantic import JsonValue

from agentcore.domains.football.canonical import VOID, authority, field_source
from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation
from agentcore.domains.football.pitch_bulk import (
    cached_listings,
    kickoff,
    match_evidence_many,
    unique_links,
)
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.store import ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


def recover_canonical(
    football: "FootballService",
    keys: set[str],
    baseline: datetime,
    reviewed: datetime,
    now: datetime,
) -> dict[str, int]:
    repo = football.repository
    with repo.sessions() as db:
        snapshots = [
            {
                row.identity: (row.revision, Fixture.model_validate(row.payload))
                for row in db.scalars(
                    repo.current(
                        ObservationRow.identity.in_(keys), ObservationRow.observed_at <= cutoff
                    )
                )
            }
            for cutoff in (baseline, reviewed, now)
        ]
    before, damaged, current = snapshots
    patched = []
    evidence: dict[str, JsonValue] = {}
    counts = {
        "reviewed": len(keys),
        "kickoffs": 0,
        "scores": 0,
        "halves": 0,
        "changed": 0,
        "deferred": 0,
    }
    expected = {}
    for key in sorted(before.keys() & damaged.keys() & current.keys()):
        old_revision, old = before[key]
        bad_revision, bad = damaged[key]
        revision, latest = current[key]
        if (
            not old.kickoff
            or authority(field_source(old, "kickoff")) < 2
            or bad.kickoff is not None
            or bad.source_date == old.source_date
            or bad.source.provider != "openfootball"
            or latest.status in VOID
            or (latest.kickoff is not None and latest.kickoff != old.kickoff)
            or (latest.kickoff is None and latest.source_date != bad.source_date)
            or (
                latest.result is not None
                and old.result is not None
                and (latest.result.home, latest.result.away) != (old.result.home, old.result.away)
            )
        ):
            counts["deferred"] += 1
            continue
        restored = latest.result or old.result
        if (
            latest.result
            and old.result
            and old.result.half_time
            and latest.result.half_time is None
        ):
            restored = latest.result.model_copy(update={"half_time": old.result.half_time})
        if latest.kickoff and restored == latest.result:
            continue
        provenance = {**latest.field_sources, "kickoff": field_source(old, "kickoff")}
        if restored is not None:
            provenance["result"] = field_source(latest if latest.result else old, "result")
            if restored.half_time:
                provenance["half_time"] = field_source(
                    old if old.result and old.result.half_time else latest, "half_time"
                )
        patched.append(
            latest.model_copy(
                update={
                    "kickoff": old.kickoff,
                    "source_date": old.source_date,
                    "corroboration": old.corroboration,
                    "source": latest.source.model_copy(update={"retrieved_at": now}),
                    "status": "finished" if restored is not None else old.status,
                    "result": restored,
                    "field_sources": provenance,
                }
            )
        )
        expected[key] = revision
        counts["kickoffs"] += latest.kickoff is None
        counts["scores"] += restored is not None and latest.result is None
        counts["halves"] += bool(
            restored and restored.half_time and not (latest.result and latest.result.half_time)
        )
        evidence[key] = {
            "evidence_revision": old_revision,
            "damaged_revision": bad_revision,
            "replaced_revision": revision,
        }
    if patched:
        counts["changed"] = repo.ingest(patched, expected=expected)[1]
        with repo.sessions.begin() as db:
            ResearchStore.put(
                db,
                f"canonical-recovery:{now.isoformat()}",
                "fixture_recovery",
                {
                    **counts,
                    "evidence": evidence,
                    "baseline": baseline.isoformat(),
                    "reviewed": reviewed.isoformat(),
                },
                now,
            )
    return counts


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
    retrieved_at = kickoff(record.get("retrieved_at"))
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
        or retrieved_at is None
        or not at < retrieved_at <= now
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
    updates = []
    verified: dict[str, JsonValue] = {}
    counts = {"results": 0, "kickoffs": 0, "records_changed": 0}
    for fixture in records:
        key = identity(fixture)
        source = detailed.get(key, {}).get("detail", {})
        if key in indexed and (recovered := reconcile_result(fixture, indexed[key], source, now)):
            counts["results"] += fixture.result is None
            counts["kickoffs"] += fixture.kickoff is None
            updates.append(recovered)
            verified[key] = {
                "source_match": source.get("match"),
                "source_retrieved_at": source.get("retrieved_at"),
            }
    if updates:
        inserted, changed, _ = football.repository.ingest(updates)
        counts["records_changed"] = inserted + changed
        with football.repository.sessions.begin() as db:
            ResearchStore.put(
                db,
                f"turkish-history-recovery:{now.isoformat()}",
                "pitch_history_recovery",
                {**counts, "canonical": list[JsonValue](verified), "sources": verified},
                now,
            )
    return counts
