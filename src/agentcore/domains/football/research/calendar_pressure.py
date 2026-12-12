"""Point-in-time football calendar evidence in its original precision."""

from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from typing import Literal

from pydantic import AwareDatetime
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.domains.football.canonical import field_source
from agentcore.domains.football.contracts import Fixture, Team
from agentcore.domains.football.pitch_identity import normalized_club
from agentcore.domains.football.repositories import ObservationRow, identity

SCHEMA: Literal["calendar-pressure-v1"] = "calendar-pressure-v1"
UEFA = frozenset({"uefa_cl", "uefa_el", "uefa_ecl"})
OPEN_PATHS = (
    "https://raw.githubusercontent.com/openfootball/football.json/",
    "https://raw.githubusercontent.com/openfootball/champions-league/",
    "https://raw.githubusercontent.com/openfootball/europe/",
)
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


def open_field(item: Fixture, name: str) -> bool:
    source = field_source(item, name)
    return source.provider == "openfootball" and source.url.startswith(OPEN_PATHS)


def open_fixture(item: Fixture) -> Fixture | None:
    if not all(open_field(item, name) for name in ("source_date", "status")):
        return None
    result = item.result
    if result:
        if not open_field(item, "result"):
            return None
        if result.half_time and not open_field(item, "half_time"):
            result = result.model_copy(update={"half_time": None})
    return item.model_copy(
        update={
            "kickoff": item.kickoff if open_field(item, "kickoff") else None,
            "result": result,
            "statistics": None,
        }
    )


def calendar_digest(item: Fixture) -> str:
    return sha256(
        repr((identity(item), item.source_date, item.kickoff, item.status, item.result)).encode()
    ).hexdigest()


def europe_versions(db: Session, cutoff: datetime) -> list[tuple[datetime, Fixture]]:
    return [
        (row.observed_at, Fixture.model_validate(row.payload))
        for row in db.scalars(
            select(ObservationRow)
            .where(ObservationRow.competition.in_(UEFA), ObservationRow.observed_at <= cutoff)
            .order_by(ObservationRow.observed_at, ObservationRow.revision)
        )
    ]


class Calendar:
    def __init__(
        self,
        fixtures: Iterable[Fixture],
        versions: Iterable[tuple[datetime, Fixture]] = (),
        *,
        durable_only: bool = False,
    ) -> None:
        items = list(fixtures)
        self.domestic: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for item in items:
            if item.competition not in UEFA:
                for club in (item.home, item.away):
                    self.domestic[normalized_club(club.name)].add((item.competition, club.id))
        self.finished: dict[tuple[str, str], list[Fixture]] = defaultdict(list)
        self.days: dict[tuple[str, str], list[date]] = {}
        self.scheduled: dict[tuple[str, str], set[str]] = defaultdict(set)
        self.versions: dict[str, list[tuple[datetime, Fixture]]] = defaultdict(list)
        self.durable_only = durable_only
        for item in sorted(items, key=lambda item: (item.source_date, identity(item))):
            if item.status == "finished" and item.result:
                for key in self.clubs(item):
                    self.finished[key].append(item)
        for key, games in self.finished.items():
            self.days[key] = [item.source_date for item in games]
        for seen, item in versions:
            fixture_id = identity(item)
            self.versions[fixture_id].append((seen, item))
            for club_key in self.clubs(item):
                self.scheduled[club_key].add(fixture_id)

    def club(self, item: Fixture, team: Team) -> tuple[str, str] | None:
        if item.competition not in UEFA:
            return item.competition, team.id
        country = team.name.rpartition(" (")[2].removesuffix(")")
        canonical = self.domestic.get(normalized_club(team.name), set())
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

    def upcoming(self, club: tuple[str, str], target: Fixture, cutoff: datetime) -> Fixture | None:
        future = []
        for key in self.scheduled.get(club, ()):
            options = self.versions[key]
            position = bisect_left(options, cutoff, key=lambda version: version[0])
            if not position or key == identity(target):
                continue
            item = options[position - 1][1]
            if self.durable_only:
                permitted = open_fixture(item)
                if permitted is None:
                    continue
                item = permitted
            if item.status not in {"scheduled", "listed"} or item.result:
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
            if target.kickoff and item and item.kickoff:
                return abs((target.kickoff - item.kickoff).total_seconds()) / 3600
            return None

        after = bool(europe and 0 < (day - europe.source_date).days <= WINDOW.days)
        return SidePressure(
            matches_7=sum((day - item.source_date).days <= 7 for item in eligible),
            matches_14=sum((day - item.source_date).days <= 14 for item in eligible),
            previous=fact(previous),
            previous_europe=fact(europe),
            upcoming_europe=fact(upcoming, upcoming=True),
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
        return Pressure(
            cutoff=cutoff,
            home=self.side(self.club(target, target.home), target, cutoff, archive=archive),
            away=self.side(self.club(target, target.away), target, cutoff, archive=archive),
        )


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
