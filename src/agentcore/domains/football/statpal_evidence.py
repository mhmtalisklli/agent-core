"""Match identity and point-in-time evidence separate from the canonical fixture ledger."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import AwareDatetime

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.pitch_identity import normalized_club
from agentcore.domains.football.reconciliation import regulation
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.statpal_catalog import dictionary, items, native_id, provider_season
from agentcore.domains.football.statpal_scope import SeasonScope, season_year

MATCH_IDENTITY = frozenset(
    {
        "main_id",
        "fallback_id_1",
        "fallback_id_2",
        "date",
        "time",
        "status",
        "season",
        "stage_id",
        "home",
        "away",
        "ht",
        "ft",
    }
)
FINISHED = frozenset({"ft", "full time", "full-time", "finished", "match finished"})
POST_MATCH = FINISHED | {"aet", "after extra time", "pen", "after penalties"}
NOT_STARTED = frozenset({"ns", "not started", "scheduled"})
CLUB_ALIASES = {
    "bayern munich": "bayern munchen",
    "paris s g": "paris saint germain",
}
PRIVATE_FIELD = re.compile(
    r"access.?key|api.?key|authorization|password|secret|token|email|birth.?date|birth.?place|url"
    r"|(?:^|[_-])(?:odds|prediction|predictions|betting|bookmakers?)(?:$|[_-])",
    re.I,
)


def source_day(raw: object) -> date | None:
    if not isinstance(raw, str):
        return None
    for format_ in ("%d.%m.%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, format_).date()
        except ValueError:
            continue
    return None


def source_timestamp(raw: object) -> datetime | None:
    if isinstance(raw, str) and re.fullmatch(r"[0-9]{10}(?:[0-9]{3})?", raw):
        raw = int(raw)
    if type(raw) is int and 946_684_800_000 <= raw <= 4_102_444_800_000:
        return datetime.fromtimestamp(raw / 1_000, UTC)
    if type(raw) is int and 946_684_800 <= raw <= 4_102_444_800:
        return datetime.fromtimestamp(raw, UTC)
    return None


def number(raw: object) -> int | None:
    if isinstance(raw, str) and re.fullmatch(r"[0-9]{1,4}", raw):
        return int(raw)
    return raw if type(raw) is int and 0 <= raw <= 9999 else None


def score(row: object) -> tuple[int, int] | None:
    fields = dictionary(row)
    home, away = number(fields.get("home_goals")), number(fields.get("away_goals"))
    return (home, away) if home is not None and away is not None else None


def safe_value(value: Any) -> Any:
    """Remove credential and unnecessary identity fields from licensed evidence."""
    if isinstance(value, dict):
        return {
            key: safe_value(item) for key, item in value.items() if not PRIVATE_FIELD.search(key)
        }
    if isinstance(value, list):
        return [safe_value(item) for item in value]
    return value


def scoped_content(value: Any, seasons: SeasonScope) -> Any:
    """Keep dated profile periods overlapping the allowed archive."""
    if isinstance(value, list):
        return [
            retained for item in value if (retained := scoped_content(item, seasons)) is not None
        ]
    if not isinstance(value, dict):
        return value
    season = value.get("season", value.get("season_name"))
    year = season_year(season)
    if year is not None and not seasons.contains(season):
        return None
    if isinstance(season, str) and re.fullmatch(r"(?:19|20)\d{2}", season):
        if not seasons.first <= int(season) <= seasons.current + 1:
            return None
    end = next(
        (
            day
            for key in ("date_end", "end_date", "to_date", "date")
            if (day := source_day(value.get(key)))
        ),
        None,
    )
    if end and end < seasons.first_day:
        return None
    return {
        key: retained
        for key, item in value.items()
        if not PRIVATE_FIELD.search(key) and (retained := scoped_content(item, seasons)) is not None
    }


@dataclass(frozen=True)
class NativeMatch:
    row: dict[str, Any]
    stage: str | None
    season: str | None
    updated_at: datetime | None


def match_rows(body: dict[str, Any], scope: str) -> list[NativeMatch]:
    root = dictionary(body.get("match-stats" if scope == "stats" else "matches"))
    observed = source_timestamp(root.get("updated_ts"))
    collected: list[NativeMatch] = []

    def visit(node: dict[str, Any], stage: str | None, season: str | None) -> None:
        stage = native_id(node.get("stage_id")) or stage
        season = provider_season(node.get("season")) or season
        if native_id(node.get("main_id")):
            collected.append(NativeMatch(node, stage, season, observed))
            return
        for group in ("tournament", "stage", "group", "round", "week", "match", "matches"):
            for item in items(node.get(group)):
                visit(item, stage, season)

    visit(root, None, None)
    return collected


class MatchedFixture(Contract):
    state: Literal["matched", "unresolved", "score_conflict"]
    canonical: str | None = None
    kickoff: AwareDatetime | None = None
    reason: str


class MatchEvidence(Contract):
    provider_match: str
    competition: str
    season: str | None
    provider_stage: str | None
    day: date
    provider_clock: str | None
    provider_status: str
    home: str
    away: str
    team_ids: tuple[str | None, str | None]
    regulation_score: tuple[int, int] | None
    half_time: tuple[int, int] | None
    source_updated_at: AwareDatetime | None
    published_at: AwareDatetime | None = None
    retrieved_at: AwareDatetime
    available_at: AwareDatetime
    phase: Literal["pre_match", "post_match", "unresolved"]
    mapping: MatchedFixture
    details: Payload


def canonical_match(
    fixtures: Iterable[Fixture],
    day: date,
    home: str,
    away: str,
    result: tuple[int, int] | None,
) -> MatchedFixture:
    native = (normalized_club(home), normalized_club(away))
    sides = tuple(CLUB_ALIASES.get(club, club) for club in native)
    matches = [
        fixture
        for fixture in fixtures
        if fixture.source_date == day
        and (normalized_club(fixture.home.name), normalized_club(fixture.away.name)) == sides
    ]
    if len(matches) != 1:
        return MatchedFixture(
            state="unresolved",
            reason="ambiguous_fixture" if matches else "fixture_identity_unverified",
        )
    observed = regulation(matches[0])
    if observed is not None and result is not None and observed != result:
        return MatchedFixture(
            state="score_conflict",
            canonical=identity(matches[0]),
            reason="regulation_score_differs",
        )
    return MatchedFixture(
        state="matched",
        canonical=identity(matches[0]),
        kickoff=matches[0].kickoff,
        reason="unique_competition_season_date_and_oriented_club_match",
    )


def normalize_match(
    native: NativeMatch,
    competition: str,
    season: str | None,
    fixtures: Iterable[Fixture],
    now: datetime,
) -> MatchEvidence | None:
    row = native.row
    identifier, day = native_id(row.get("main_id")), source_day(row.get("date"))
    home, away = dictionary(row.get("home")), dictionary(row.get("away"))
    home_name, away_name = home.get("name"), away.get("name")
    if (
        not identifier
        or not day
        or not isinstance(home_name, str)
        or not isinstance(away_name, str)
    ):
        return None
    if not all(1 <= len(name.strip()) <= 100 for name in (home_name, away_name)):
        return None
    status = str(row.get("status", ""))[:40]
    result = (
        score(row.get("ft"))
        if status.casefold() in FINISHED and not row.get("et") and not row.get("penalties")
        else None
    )
    if (
        result is None
        and status.casefold() in FINISHED
        and not row.get("et")
        and not row.get("penalties")
    ):
        hs, aas = (
            number(home.get("score", home.get("goals"))),
            number(away.get("score", away.get("goals"))),
        )
        if hs is not None and aas is not None:
            result = (hs, aas)
    match = canonical_match(fixtures, day, home_name, away_name, result)
    phase: Literal["pre_match", "post_match", "unresolved"] = (
        "post_match"
        if status.casefold() in POST_MATCH
        else "pre_match"
        if status.casefold() in NOT_STARTED and match.kickoff and now < match.kickoff
        else "unresolved"
    )
    when = row.get("time")
    return MatchEvidence(
        provider_match=identifier,
        competition=competition,
        season=native.season or season,
        provider_stage=native.stage,
        day=day,
        provider_clock=when
        if isinstance(when, str) and re.fullmatch(r"[0-9:]{4,8}", when)
        else None,
        provider_status=status,
        home=home_name,
        away=away_name,
        team_ids=(native_id(home.get("id")), native_id(away.get("id"))),
        regulation_score=result,
        half_time=score(row.get("ht")),
        source_updated_at=native.updated_at,
        retrieved_at=now,
        available_at=max(now, native.updated_at or now),
        phase=phase,
        mapping=match,
        details=safe_value({key: value for key, value in row.items() if key not in MATCH_IDENTITY}),
    )


def comparable_totals(details: Payload) -> dict[str, int]:
    sides = dictionary(details.get("team_stats"))
    result: dict[str, int] = {}
    for name, fields in {
        "shots": ("shots", "total"),
        "shots_on_target": ("shots", "ongoal"),
        "corners": ("corners", "total"),
        "fouls": ("fouls", "total"),
        "yellow_cards": ("yellowcards", "total"),
        "red_cards": ("redcards", "total"),
    }.items():
        metric, value = fields
        home = number(dictionary(dictionary(sides.get("home")).get(metric)).get(value))
        away = number(dictionary(dictionary(sides.get("away")).get(metric)).get(value))
        if home is not None and away is not None:
            result[name] = home + away
    return result
