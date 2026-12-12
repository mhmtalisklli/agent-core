"""Durable field-level fixture evidence from the existing reconciled Pitch archive."""

from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation
from agentcore.domains.football.pitch_bulk import kickoff, source_id, unique_links
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.data_rights import field_rights, permission
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.store import ResearchRow

CUP = ("uefa_", "cup_")


def durable_fixture(item: Fixture) -> Fixture | None:
    if not all(field_rights(item, field) for field in ("source_date", "status")):
        return None
    result = item.result
    if result is not None:
        if not field_rights(item, "result"):
            return None
        if result.half_time and not field_rights(item, "half_time"):
            result = result.model_copy(update={"half_time": None})
    return item.model_copy(
        update={
            "kickoff": item.kickoff if field_rights(item, "kickoff") else None,
            "result": result,
            "statistics": None,
        }
    )


def fixture_sources(item: Fixture) -> set[str]:
    return {
        granted.id
        for source in (item.source, *item.field_sources.values())
        if (granted := permission(source)) is not None
    }


def latest_listings(db: Session, cutoff: datetime) -> list[tuple[datetime, dict[str, Any]]]:
    row = ResearchRow
    ranked = (
        select(
            row.created_at,
            row.data,
            func.row_number()
            .over(
                partition_by=(row.data["competition"].astext, row.data["season"].astext),
                order_by=(row.created_at.desc(), row.key.desc()),
            )
            .label("rank"),
        )
        .where(row.kind == "pitch_listing", row.created_at <= cutoff)
        .subquery()
    )
    return [
        (seen, record)
        for seen, record in db.execute(
            select(ranked.c.created_at, ranked.c.data).where(ranked.c.rank == 1)
        )
    ]


def verified_listing(
    item: Fixture,
    raw: dict[str, Any],
    teams: Any,
    at: datetime,
) -> Fixture | None:
    if not isinstance(teams, dict) or not all(
        isinstance(team := raw.get(side), dict) and teams.get(team.get("id")) == club.id
        for side, club in (("home_team", item.home), ("away_team", item.away))
    ):
        return None
    start = kickoff(raw.get("time_utc"))
    mid = source_id(raw.get("id"), "m")
    raw_status = raw.get("status")
    if not isinstance(raw_status, str):
        return None
    status = {
        "not_started": "scheduled",
        "scheduled": "scheduled",
        "finished": "finished",
        "cancelled": "cancelled",
        "abandoned": "abandoned",
        "postponed": "postponed",
    }.get(raw_status)
    if not mid or not start or status is None:
        return None
    if status in {"cancelled", "abandoned", "postponed"}:
        return item.model_copy(
            update={
                "status": status,
                "result": None,
                "kickoff": None,
                "source": SourceObservation(
                    provider="pitchapi",
                    source_id=mid,
                    url=f"https://api.pitchapi.dev/v1/matches/{mid}",
                    retrieved_at=at,
                ),
                "corroboration": None,
                "field_sources": {},
                "statistics": None,
            }
        )
    if item.kickoff and item.kickoff != start:
        return None
    if not item.kickoff and item.source_date != start.date():
        return None
    if status == "scheduled" and (at >= start or item.result is not None):
        return None
    if status == "finished" and at <= start:
        return None
    source = SourceObservation(
        provider="pitchapi",
        source_id=mid,
        url=f"https://api.pitchapi.dev/v1/matches/{mid}",
        retrieved_at=at,
    )
    result = None
    sources: dict[str, SourceObservation] = {}
    if status == "finished":
        h, a = raw.get("score_home"), raw.get("score_away")
        if type(h) is not int or type(a) is not int or not (0 <= h <= 99 and 0 <= a <= 99):
            return None
        if item.result and (item.result.home, item.result.away) != (h, a):
            return None
        half = item.result.half_time if item.result and field_rights(item, "half_time") else None
        if half and any(x < 0 or x > y for x, y in zip(half, (h, a), strict=True)):
            half = None
        if half:
            sources["half_time"] = item.field_sources.get("half_time", item.source)
        # European and domestic cup scorelines are not presumed to represent 90 minutes.
        result = MatchResult(
            home=h,
            away=a,
            half_time=half,
            regulation=((h, a) if not item.competition.startswith(CUP) else None),
        )
    return item.model_copy(
        update={
            "kickoff": start,
            "source_date": start.date(),
            "status": status,
            "result": result,
            "source": source,
            "corroboration": None,
            "field_sources": sources,
            "statistics": None,
        }
    )


def durable_groups(
    db: Session,
    groups: Mapping[str, list[Fixture]],
    cutoff: datetime,
) -> tuple[dict[str, list[Fixture]], list[tuple[datetime, Fixture]], dict[str, int]]:
    listings = latest_listings(db, cutoff)
    mapping = unique_links(data for _, data in listings)
    canonical = {identity(item): item for group in groups.values() for item in group}
    overlay: dict[str, Fixture] = {}
    versions: list[tuple[datetime, Fixture]] = []
    excluded = 0
    for at, listing in listings:
        for raw in listing.get("fixtures", []):
            if not isinstance(raw, dict) or (mid := raw.get("id")) not in mapping:
                continue
            key = mapping[mid]
            fixture = canonical.get(key)
            recorded_id = listing.get("mapping", {}).get(mid, {})
            if (
                fixture is None
                or (fixture.competition, fixture.season)
                != (listing.get("competition"), listing.get("season"))
                or not isinstance(recorded_id, dict)
            ):
                continue
            evidence = verified_listing(fixture, raw, recorded_id.get("teams"), at)
            if evidence is None:
                excluded += 1
                continue
            overlay[key] = evidence
            versions.append((at, evidence))

    result: dict[str, list[Fixture]] = defaultdict(list)
    for key, item in canonical.items():
        ref = durable_fixture(item)
        source = overlay.get(key)
        if source and source.status == "finished" and not label(source) and ref and label(ref):
            # Keep an established regulation result and only add the verified schedule.
            ref = ref.model_copy(
                update={
                    "kickoff": source.kickoff,
                    "field_sources": ref.field_sources | {"kickoff": source.source},
                }
            )
        elif source:
            ref = source
        if ref:
            result[item.competition].append(ref)
    return (
        dict(result),
        versions,
        {
            "canonical_fixtures": len(canonical),
            "pitch_verified_fixtures": len(overlay),
            "skipped_conflicting_pitch_fixtures": excluded,
            "durable_fixtures": sum(map(len, result.values())),
        },
    )
