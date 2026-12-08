from datetime import date, datetime
from typing import Literal

from pydantic import AwareDatetime, Field, StrictInt

from agentcore.contracts import Contract


class Competition(Contract):
    id: str
    name: str
    enabled: bool = False
    sources: dict[str, str] = Field(default_factory=dict)


class Season(Contract):
    competition: str
    id: str


class Team(Contract):
    id: str
    name: str


class Player(Contract):
    id: str
    name: str


class SourceObservation(Contract):
    provider: str
    source_id: str
    url: str
    retrieved_at: AwareDatetime
    published_at: AwareDatetime | None = None
    effective_at: AwareDatetime | None = None
    schema_version: Literal[1] = 1


class MatchResult(Contract):
    home: StrictInt = Field(ge=0, le=99)
    away: StrictInt = Field(ge=0, le=99)
    half_time: tuple[StrictInt, StrictInt] | None = None
    regulation: tuple[StrictInt, StrictInt] | None = None
    extra_time: tuple[StrictInt, StrictInt] | None = None
    penalties: tuple[StrictInt, StrictInt] | None = None


class MatchStatistics(Contract):
    shots: int | None = Field(default=None, ge=0)
    shots_on_target: int | None = Field(default=None, ge=0)
    corners: int | None = Field(default=None, ge=0)
    cards: int | None = Field(default=None, ge=0)
    possession: float | None = Field(default=None, ge=0, le=100)
    xg: float | None = Field(default=None, ge=0)
    xg_definition: str | None = None


class Fixture(Contract):
    competition: str
    season: str
    home: Team
    away: Team
    source_date: date
    stage: str | None = None
    kickoff: AwareDatetime | None = None
    status: Literal[
        "listed", "scheduled", "finished", "postponed", "cancelled", "abandoned", "unknown"
    ]
    result: MatchResult | None = None
    statistics: MatchStatistics | None = None
    source: SourceObservation
    corroboration: SourceObservation | None = None
    field_sources: dict[str, SourceObservation] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )


class TeamForm(Contract):
    team: Team
    played: int
    wins: int
    draws: int
    losses: int
    home_games: int
    away_games: int
    home_points: int
    away_points: int
    points: int


class Standings(Contract):
    competition: str
    season: str
    rows: list[TeamForm]
    calculated: bool = True


class Squad(Contract):
    team: Team
    players: list[Player] | None = None
    source: SourceObservation


class PlayerAvailability(Contract):
    player: Player
    status: Literal["unknown", "available", "injured", "suspended"] = "unknown"
    source: SourceObservation


class NewsEvent(Contract):
    headline: str = Field(max_length=280)
    team: str | None = None
    fixture: str | None = None
    official: bool = False
    source: SourceObservation


class DataQualityIssue(Contract):
    code: str
    severity: Literal["warning", "error"]
    evidence: str
    remediation: str


class FootballInput(Contract):
    competition: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{0,31}$")
    season: str | None = Field(default=None, pattern=r"^20[0-9]{2}-[0-9]{2}$")
    team: str | None = Field(default=None, max_length=80)


class IngestionReport(Contract):
    title: str
    status: str
    competition: str
    season: str
    observed: int = 0
    inserted: int = 0
    changed: int = 0
    unchanged: int = 0
    teams: int = 0
    results: int = 0
    dated_kickoffs: int = 0
    statistics: int = 0
    source: str | None = None
    retrieved_at: datetime | None = None
    issues: list[DataQualityIssue] = Field(default_factory=list)
    lines: list[str] = Field(default_factory=list)
    coverage: dict[str, int] = Field(default_factory=dict)
