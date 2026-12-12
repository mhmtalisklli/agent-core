"""Point-in-time football calendar evidence in its original precision."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from typing import Any, Literal

from pydantic import AwareDatetime, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.domains.football.canonical import field_source
from agentcore.domains.football.contracts import Fixture, SourceObservation, Team
from agentcore.domains.football.pitch_bulk import kickoff, source_id
from agentcore.domains.football.pitch_identity import normalized_club
from agentcore.domains.football.repositories import ObservationRow, identity
from agentcore.domains.football.research.cup_calendar import COMPETITION as GERMAN_CUP
from agentcore.domains.football.research.cup_calendar import SNAPSHOT as CUP_SNAPSHOT
from agentcore.domains.football.research.durable_fixtures import durable_fixture
from agentcore.domains.football.research.player_evidence import PlayerEvidence, PlayerHistory
from agentcore.domains.football.research.store import ResearchRow

SCHEMA: Literal["calendar-pressure-v1"] = "calendar-pressure-v1"
UEFA = frozenset({"uefa_cl", "uefa_el", "uefa_ecl"})
COUNTRIES = {
    "eng_pl": "ENG",
    "tur_sl": "TUR",
    "esp_ll": "ESP",
    "deu_bl": "GER",
    "ita_sa": "ITA",
    "fra_l1": "FRA",
    "nld_ed": "NED",
    "prt_pl": "POR",
}
CALENDAR_COMPETITIONS = UEFA | {GERMAN_CUP}
WINDOW = timedelta(days=4)
# The archive has calendar dates without time zones or final whistle timestamps.
ARCHIVE_LAG = timedelta(days=2)


class CalendarFact(Contract):
    fixture: str
    competition: str
    day: date
    kickoff: AwareDatetime | None
    observed_at: AwareDatetime


class SidePressure(Contract):
    matches_7: int
    matches_14: int
    previous: CalendarFact | None = None
    previous_europe: CalendarFact | None = None
    upcoming_europe: CalendarFact | None = None
    players: PlayerEvidence | None = Field(default=None, exclude_if=lambda x: x is None)
    upcoming_cup: CalendarFact | None = Field(default=None, exclude_if=lambda x: x is None)
    rest_hours: float | None = None
    rest_days: int | None = None
    previous_europe_hours: float | None = None
    upcoming_europe_hours: float | None = None
    post_europe: bool = False
    pre_europe: bool = False
    between_europe: bool = False
    rotation: Literal["unverified"] = "unverified"
    player_minutes: Literal["not_used"] = "not_used"
    references: tuple[str, ...] = ()


class Pressure(Contract):
    cutoff: AwareDatetime
    home: SidePressure
    away: SidePressure


def observation(item: Fixture, field: str) -> datetime:
    source = field_source(item, field)
    return max(source.retrieved_at, source.published_at or source.retrieved_at)


def calendar_digest(item: Fixture) -> str:
    return sha256(
        repr((identity(item), item.source_date, item.kickoff, item.status, item.result)).encode()
    ).hexdigest()


def pitch_calendar_fixture(
    raw: dict[str, Any], competition: str, season: str, seen: datetime
) -> Fixture | None:
    mid = source_id(raw.get("id"), "m")
    start = kickoff(raw.get("time_utc"))
    status = raw.get("status")
    if not mid or not start or not isinstance(status, str):
        return None
    teams = []
    for side in ("home_team", "away_team"):
        team = raw.get(side)
        if (
            not isinstance(team, dict)
            or not (tid := source_id(team.get("id"), "t"))
            or not isinstance(name := team.get("name"), str)
            or not name.strip()
        ):
            return None
        teams.append(Team(id=tid, name=name))
    if teams[0].id == teams[1].id:
        return None
    state: Literal["scheduled", "finished", "cancelled", "postponed", "abandoned"]
    if status in {"not_started", "scheduled"}:
        if start <= seen:
            return None
        state = "scheduled"
    elif status == "finished":
        state = "finished"
    elif status == "postponed":
        state = "postponed"
    elif status == "cancelled":
        state = "cancelled"
    elif status == "abandoned":
        state = "abandoned"
    else:
        return None
    return Fixture(
        competition=competition,
        season=season,
        source_date=start.date(),
        kickoff=start,
        stage=mid,
        home=teams[0],
        away=teams[1],
        status=state,
        source=SourceObservation(
            provider="pitchapi",
            source_id=mid,
            url=f"https://api.pitchapi.dev/v1/matches/{mid}",
            retrieved_at=seen,
        ),
    )


def pitch_schedule_revisions(db: Session, cutoff: datetime) -> list[tuple[datetime, Fixture]]:
    rows = db.scalars(
        select(ResearchRow)
        .where(
            ResearchRow.kind == "pitch_listing",
            ResearchRow.data["competition"].astext.in_(UEFA),
            ResearchRow.created_at <= cutoff,
        )
        .order_by(ResearchRow.created_at, ResearchRow.key)
    )
    result = []
    known: set[str] = set()
    for row in rows:
        competition, season, matches = (
            row.data["competition"],
            row.data["season"],
            row.data.get("fixtures"),
        )
        if (
            not isinstance(competition, str)
            or not isinstance(season, str)
            or not isinstance(matches, list)
        ):
            continue
        for raw in matches:
            if isinstance(raw, dict) and (
                item := pitch_calendar_fixture(raw, competition, season, row.created_at)
            ):
                if item.status == "scheduled" or item.source.source_id in known:
                    known.add(item.source.source_id)
                    result.append((row.created_at, item))
    return result


def europe_versions(
    db: Session, cutoff: datetime, *, full_calendar: bool = True
) -> list[tuple[datetime, Fixture]]:
    europe = [
        (row.observed_at, Fixture.model_validate(row.payload))
        for row in db.scalars(
            select(ObservationRow)
            .where(ObservationRow.competition.in_(UEFA), ObservationRow.observed_at <= cutoff)
            .order_by(ObservationRow.observed_at, ObservationRow.revision)
        )
    ]

    if not full_calendar:
        return europe
    europe.extend(pitch_schedule_revisions(db, cutoff))
    cups = db.scalars(
        select(ResearchRow)
        .where(
            ResearchRow.kind == CUP_SNAPSHOT,
            ResearchRow.created_at <= cutoff,
        )
        .order_by(ResearchRow.created_at)
    )
    for row in cups:
        if isinstance(fixtures := row.data.get("fixtures"), list):
            europe.extend((row.created_at, Fixture.model_validate(value)) for value in fixtures)
    return sorted(europe, key=lambda pair: pair[0])


class Calendar:
    def __init__(
        self,
        fixtures: Iterable[Fixture],
        versions: Iterable[tuple[datetime, Fixture]] = (),
        *,
        durable_only: bool = False,
        players: PlayerHistory | None = None,
    ) -> None:
        items = list(fixtures)
        revisions = list(versions)
        cup_current = {
            item.source.source_id: item for _, item in revisions if item.competition == GERMAN_CUP
        }
        items.extend(cup_current.values())
        self.domestic: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for item in items:
            if item.competition not in CALENDAR_COMPETITIONS:
                for club in (item.home, item.away):
                    self.domestic[normalized_club(club.name)].add((item.competition, club.id))
        self.finished: dict[tuple[str, str], list[Fixture]] = defaultdict(list)
        self.days: dict[tuple[str, str], list[date]] = {}
        self.scheduled: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.versions: dict[str, list[tuple[datetime, Fixture]]] = defaultdict(list)
        self.durable_only = durable_only
        self.players = players
        for item in sorted(items, key=lambda item: (item.source_date, identity(item))):
            if item.status == "finished" and item.result:
                for key in self.clubs(item):
                    self.finished[key].append(item)
        for key, games in self.finished.items():
            self.days[key] = [item.source_date for item in games]
        for seen, item in revisions:
            fixture_id = identity(item)
            self.versions[fixture_id].append((seen, item))
            for club_key in self.clubs(item):
                self.scheduled[club_key].add(fixture_id)

    def club(self, item: Fixture, team: Team) -> tuple[str, str] | None:
        if item.competition not in CALENDAR_COMPETITIONS:
            return item.competition, team.id
        country = team.name.rpartition(" (")[2].removesuffix(")")
        canonical = self.domestic.get(normalized_club(team.name), set())
        if item.competition == GERMAN_CUP:
            return (
                next(iter(german))
                if len(german := {key for key in canonical if key[0] == "deu_bl"}) == 1
                else None
            )
        if len(country) == 3 and country.isupper():
            canonical = {key for key in canonical if COUNTRIES.get(key[0]) == country}
        if len(canonical) == 1:
            return next(iter(canonical))
        if canonical:
            return None
        # A club outside the monitored leagues can have an observed UEFA-only calendar.
        return ("uefa", normalized_club(team.name))

    def clubs(self, item: Fixture) -> set[tuple[str, str]]:
        return {key for team in (item.home, item.away) if (key := self.club(item, team))}

    def upcoming(
        self,
        club: tuple[str, str],
        target: Fixture,
        cutoff: datetime,
        *,
        competitions: frozenset[str] = UEFA,
    ) -> Fixture | None:
        future = []
        for key in self.scheduled.get(club, ()):
            options = self.versions[key]
            position = bisect_left(options, cutoff, key=lambda version: version[0])
            if not position or key == identity(target):
                continue
            item = options[position - 1][1]
            if self.durable_only:
                permitted = durable_fixture(item)
                if permitted is None:
                    continue
                item = permitted
            if (
                item.competition not in competitions
                or item.status not in {"scheduled", "listed"}
                or item.result
            ):
                continue
            if observation(item, "status") > cutoff or observation(item, "source_date") > cutoff:
                continue
            if item.kickoff and observation(item, "kickoff") > cutoff:
                continue
            target_time = target.kickoff
            if target_time and item.kickoff:
                if not target_time < item.kickoff <= target_time + WINDOW:
                    continue
            elif not 0 < (item.source_date - target.source_date).days <= WINDOW.days:
                continue
            future.append(item)
        return min(future, key=lambda item: (item.source_date, identity(item)), default=None)

    def side(
        self,
        key: tuple[str, str] | None,
        target: Fixture,
        cutoff: datetime,
        *,
        archive: bool,
    ) -> SidePressure:
        if key is None:
            return SidePressure(matches_7=0, matches_14=0)
        day = target.source_date
        games = self.finished.get(key, [])
        days = self.days.get(key, [])
        eligible = []
        for item in games[bisect_left(days, day - timedelta(days=21)) : bisect_left(days, day)]:
            if identity(item) == identity(target):
                continue
            if item.competition == GERMAN_CUP and observation(item, "result") > cutoff:
                continue
            if archive:
                # A date-only result enters historical features after a full intervening day.
                if item.source_date + ARCHIVE_LAG > cutoff.date():
                    continue
            elif observation(item, "result") > cutoff or observation(item, "source_date") > cutoff:
                continue
            elif item.kickoff is not None and item.kickoff + timedelta(hours=3) > cutoff:
                continue
            elif item.kickoff is None and item.source_date + ARCHIVE_LAG > cutoff.date():
                continue
            eligible.append(item)
        previous = eligible[-1] if eligible else None
        europe = next((item for item in reversed(eligible) if item.competition in UEFA), None)
        upcoming = self.upcoming(key, target, cutoff)
        upcoming_cup = self.upcoming(key, target, cutoff, competitions=frozenset({GERMAN_CUP}))

        def fact(item: Fixture | None, upcoming: bool = False) -> CalendarFact | None:
            if item is None:
                return None
            seen = max(
                observation(item, "status" if upcoming else "result"),
                observation(item, "source_date"),
                observation(item, "kickoff") if item.kickoff else datetime.min.replace(tzinfo=UTC),
            )
            return CalendarFact(
                fixture=identity(item),
                competition=item.competition,
                day=item.source_date,
                kickoff=item.kickoff,
                observed_at=seen,
            )

        def hours(item: Fixture | None) -> float | None:
            if (
                target.kickoff
                and item
                and item.kickoff
                and (
                    not archive
                    or (
                        observation(target, "kickoff") <= cutoff
                        and observation(item, "kickoff") <= cutoff
                    )
                )
            ):
                return abs((target.kickoff - item.kickoff).total_seconds()) / 3600
            return None

        after = bool(europe and 0 < (day - europe.source_date).days <= WINDOW.days)
        return SidePressure(
            matches_7=sum((day - item.source_date).days <= 7 for item in eligible),
            matches_14=sum((day - item.source_date).days <= 14 for item in eligible),
            previous=fact(previous),
            previous_europe=fact(europe),
            upcoming_europe=fact(upcoming, upcoming=True),
            upcoming_cup=fact(upcoming_cup, upcoming=True),
            rest_hours=hours(previous),
            rest_days=(day - previous.source_date).days if previous else None,
            previous_europe_hours=hours(europe),
            upcoming_europe_hours=hours(upcoming),
            post_europe=after,
            pre_europe=upcoming is not None,
            between_europe=bool(after and upcoming and target.competition not in UEFA),
            references=tuple(identity(item) for item in eligible),
        )

    def pressure(self, target: Fixture, cutoff: datetime, *, archive: bool = False) -> Pressure:
        home = self.side(self.club(target, target.home), target, cutoff, archive=archive)
        away = self.side(self.club(target, target.away), target, cutoff, archive=archive)
        if self.players and not archive:
            home = home.model_copy(update={"players": self.players.for_match(target, "home")})
            away = away.model_copy(update={"players": self.players.for_match(target, "away")})
        return Pressure(cutoff=cutoff, home=home, away=away)


def values(pressure: Pressure) -> dict[str, float]:
    result: dict[str, float] = {}
    for side, data in (("home", pressure.home), ("away", pressure.away)):
        if data.rest_days is not None:
            result[f"{side}.rest_under_4_days"] = float(max(0, 4 - data.rest_days))
            result[f"{side}.rest_under_3_days"] = float(max(0, 3 - data.rest_days))
            result[f"{side}.matches_7"] = float(data.matches_7)
            result[f"{side}.matches_14"] = float(data.matches_14)
            result[f"{side}.recorded_recent_europe"] = float(data.post_europe)
        if data.pre_europe:
            result[f"{side}.known_upcoming_europe"] = 1.0
            result[f"{side}.between_europe"] = float(data.between_europe)
    return result


def archive_cutoff(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=UTC)


def coverage(rows: Iterable[Pressure]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        counts["fixtures"] += 1
        counts["both_previous"] += int(all(side.previous for side in (row.home, row.away)))
        counts["both_exact_rest"] += int(
            all(side.rest_hours is not None for side in (row.home, row.away))
        )
        counts["post_europe"] += int(row.home.post_europe or row.away.post_europe)
        counts["pre_europe"] += int(row.home.pre_europe or row.away.pre_europe)
        counts["between_europe"] += int(row.home.between_europe or row.away.between_europe)
        counts["home_shorter_recorded_rest"] += int(
            row.home.rest_days is not None
            and row.away.rest_days is not None
            and row.home.rest_days < row.away.rest_days
        )
        counts["away_shorter_recorded_rest"] += int(
            row.home.rest_days is not None
            and row.away.rest_days is not None
            and row.home.rest_days > row.away.rest_days
        )
        counts["verified_player_minutes_used"] += 0
    return dict(counts)
