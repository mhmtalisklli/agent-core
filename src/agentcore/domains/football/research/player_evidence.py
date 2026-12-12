"""Availability evidence with a verified PitchAPI match, team and timestamp."""

from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

from pydantic import AwareDatetime, Field
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.pitch_bulk import (
    kickoff,
    match_evidence_many,
    source_id,
    unique_links,
)
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.durable_fixtures import latest_listings

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


class Sheet(Contract):
    fixture: str
    observed_at: AwareDatetime
    starters: tuple[str, ...]
    bench: tuple[str, ...] = ()


class Minutes(Contract):
    fixture: str
    observed_at: AwareDatetime
    played: dict[str, int]


class PlayerEvidence(Contract):
    provider_team: str
    lineup: Sheet | None = None
    previous_lineup: Sheet | None = None
    changes_from_previous: int | None = Field(default=None, ge=0, le=11)
    previous_minutes: Minutes | None = None
    squad_scope: Literal["confirmed_matchday_sheet_only", "not_verified"] = "not_verified"


def verified_at(data: Payload, item: Fixture, cutoff: datetime) -> datetime | None:
    seen = kickoff(data.get("retrieved_at"))
    if (
        not seen
        or seen > cutoff
        or data.get("status") != "observed"
        or (data.get("competition"), data.get("season")) != (item.competition, item.season)
    ):
        return None
    return seen


def sheets(data: Payload, item: Fixture, cutoff: datetime, *, current: bool) -> dict[str, Sheet]:
    at = verified_at(data, item, cutoff)
    raw = data.get("data")
    if (
        not at
        or not item.kickoff
        or not isinstance(raw, dict)
        or raw.get("match_id") != data.get("match")
        or current
        and not (at < item.kickoff and data.get("phase") == "pre_match")
    ):
        return {}
    confirmed = raw.get("confirmed")
    if not isinstance(confirmed, dict):
        return {}
    result = {}
    for side in ("home", "away"):
        team = confirmed.get(side)
        if not isinstance(team, dict) or team.get("confirmed") is not True:
            continue

        def players(team: dict[str, Any], key: str) -> tuple[str, ...]:
            entries = team.get(key, [])
            if not isinstance(entries, list):
                return ()
            ids = [
                source_id(player.get("player_id"), "p") if isinstance(player, dict) else None
                for player in entries
            ]
            return (
                tuple(sorted(id_ for id_ in ids if id_))
                if (None not in ids and len(ids) == len(set(ids)))
                else ()
            )

        starters, bench = players(team, "starters"), players(team, "subs")
        if len(starters) == 11 and not set(starters) & set(bench):
            result[side] = Sheet(
                fixture=identity(item), observed_at=at, starters=starters, bench=bench
            )
    return result


def minutes(data: Payload, item: Fixture, cutoff: datetime) -> dict[str, Minutes]:
    at = verified_at(data, item, cutoff)
    raw = data.get("data")
    if (
        not at
        or not item.kickoff
        or at <= item.kickoff
        or item.status != "finished"
        or data.get("phase") != "post_match"
        or not isinstance(raw, list)
    ):
        return {}
    by_team: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for row in raw:
        if not isinstance(row, dict):
            continue
        team, player, groups = row.get("team_id"), row.get("player"), row.get("stats")
        pid = source_id(player.get("id"), "p") if isinstance(player, dict) else None
        if not pid or not source_id(team, "t") or not isinstance(groups, list):
            continue
        for group in groups:
            values = group.get("stats") if isinstance(group, dict) else None
            if not isinstance(values, dict):
                continue
            for stat in values.values():
                if not isinstance(stat, dict) or stat.get("key") != "minutes_played":
                    continue
                value = stat.get("stat")
                if isinstance(value, dict) and value.get("type") == "integer":
                    number = value.get("value")
                    if type(number) is int and 0 <= number <= 140:
                        by_team[str(team)][pid].add(number)
    return {
        team: Minutes(
            fixture=identity(item),
            observed_at=at,
            played={pid: next(iter(values)) for pid, values in players.items() if len(values) == 1},
        )
        for team, players in by_team.items()
        if any(len(values) == 1 for values in players.values())
    }


def club_ids(
    raw: dict[str, Any], mapping: dict[str, Any], fixture: Fixture
) -> tuple[str, str] | None:
    ids = tuple(
        source_id(team.get("id"), "t") if isinstance(team := raw.get(side), dict) else None
        for side in ("home_team", "away_team")
    )
    home, away = ids
    if not home or not away or home == away:
        return None
    if (mapping.get(home), mapping.get(away)) != (fixture.home.id, fixture.away.id):
        return None
    return home, away


class PlayerHistory:
    def __init__(
        self,
        fixtures: Mapping[str, Fixture],
        clubs: Mapping[str, tuple[str, str]],
        observations: Mapping[str, dict[str, Payload]],
        cutoff: datetime,
    ) -> None:
        self.clubs = clubs
        self.lineups: dict[str, dict[str, Sheet]] = {}
        self.recent: dict[str, list[tuple[datetime, Sheet | None, Minutes | None]]] = defaultdict(
            list
        )
        for key, teams in clubs.items():
            fixture = fixtures[key]
            evidence = observations.get(key, {})
            current = fixture.kickoff is None or fixture.kickoff > cutoff
            verified = sheets(evidence.get("lineups", {}), fixture, cutoff, current=current)
            if current:
                self.lineups[key] = verified
                continue
            if fixture.status != "finished" or not fixture.kickoff:
                continue
            played = minutes(evidence.get("players", {}), fixture, cutoff)
            for side, team in zip(("home", "away"), teams, strict=True):
                self.recent[team].append((fixture.kickoff, verified.get(side), played.get(team)))
        for games in self.recent.values():
            games.sort(key=lambda entry: entry[0], reverse=True)

    def for_match(self, fixture: Fixture, side: Literal["home", "away"]) -> PlayerEvidence | None:
        key = identity(fixture)
        teams = self.clubs.get(key)
        if teams is None:
            return None
        current = self.lineups.get(key, {}).get(side)
        team = teams[side == "away"]
        prior = self.recent.get(team, [])
        _, previous, played = prior[0] if prior else (None, None, None)
        differences = (
            len(set(current.starters) - set(previous.starters)) if current and previous else None
        )
        if current or previous or played:
            return PlayerEvidence(
                provider_team=team,
                lineup=current,
                previous_lineup=previous,
                previous_minutes=played,
                changes_from_previous=differences,
                squad_scope="confirmed_matchday_sheet_only" if current else "not_verified",
            )
        return None


def prepare(
    football: "FootballService",
    db: Session,
    fixtures: Mapping[str, Fixture],
    cutoff: datetime,
) -> PlayerHistory:
    recent = cutoff - timedelta(days=21)
    horizon = cutoff + timedelta(days=2)
    cohort = {
        key: item
        for key, item in fixtures.items()
        if item.kickoff and recent <= item.kickoff <= horizon
    }
    snapshots = latest_listings(db, cutoff)
    ids = unique_links(data for _, data in snapshots)
    clubs = {}
    for _, listing in snapshots:
        for raw in listing.get("fixtures", []):
            if not isinstance(raw, dict) or not isinstance(mid := raw.get("id"), str):
                continue
            if (key := ids.get(mid, "")) not in cohort:
                continue
            item = cohort[key]
            meta = listing.get("mapping", {}).get(mid, {})
            teams = meta.get("teams") if isinstance(meta, dict) else None
            if (
                (item.competition, item.season)
                == (listing.get("competition"), listing.get("season"))
                and kickoff(raw.get("time_utc")) == item.kickoff
                and isinstance(teams, dict)
                and (pair := club_ids(raw, teams, item))
            ):
                clubs[key] = pair
    data = match_evidence_many(football, set(clubs), cutoff, fields=("lineups", "players"))
    return PlayerHistory(cohort, clubs, data, cutoff)
