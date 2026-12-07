"""Causal football features with separate archival and observed evidence."""

from collections import Counter, defaultdict
from datetime import UTC, datetime, time
from hashlib import sha256
from itertools import groupby
from typing import Literal

from pydantic import Field

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.reconciliation import regulation
from agentcore.domains.football.repositories import identity

VERSION: Literal["form-v1"] = "form-v1"
type Mode = Literal["archive", "prospective"]


class Feature(Contract):
    version: Literal["form-v1"] = VERSION
    fixture: str
    competition: str
    season: str
    cutoff: datetime
    available_at: datetime
    mode: Mode
    references: tuple[str, ...]
    state_sha256: str
    home_games: int
    away_games: int
    home_attack: float | None
    home_defense: float | None
    away_attack: float | None
    away_defense: float | None
    home_points: float | None
    away_points: float | None
    home_elo: float
    away_elo: float
    league_home: float
    league_away: float
    missing: tuple[str, ...]

    def digest(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()

    def vector(self) -> tuple[float, ...]:
        return (
            1.0,
            (self.home_elo - self.away_elo) / 400,
            (self.home_attack if self.home_attack is not None else self.league_home)
            - (self.away_attack if self.away_attack is not None else self.league_away),
            (self.away_defense if self.away_defense is not None else self.league_home)
            - (self.home_defense if self.home_defense is not None else self.league_away),
            ((self.home_points or 0) - (self.away_points or 0)) / 3,
            float("form" in self.missing),
        )


class Sample(Contract):
    feature: Feature
    outcome: int = Field(ge=0, le=2)
    goals: tuple[int, int]


def label(fixture: Fixture) -> tuple[int, int] | None:
    if fixture.status != "finished" or not fixture.result:
        return None
    return regulation(fixture)


def cutoff_for(fixture: Fixture) -> datetime:
    return datetime.combine(fixture.source_date, time.min, tzinfo=UTC)


class FeatureState:
    def __init__(
        self, home_advantage: float = 55, k_factor: float = 20, *, track_opponents: bool = False
    ) -> None:
        self.home_advantage, self.k_factor = home_advantage, k_factor
        self.elo: dict[str, float] = defaultdict(lambda: 1500.0)
        self.home: dict[str, list[Fixture]] = defaultdict(list)
        self.away: dict[str, list[Fixture]] = defaultdict(list)
        self.total = self.home_goals = self.away_goals = 0
        self.watermark: datetime | None = None
        self.history = sha256()
        self.elo_gaps: dict[str, float] | None = {} if track_opponents else None

    def update(self, fixture: Fixture) -> None:
        goals = label(fixture)
        if goals is None:
            return
        home, away = fixture.home.id, fixture.away.id
        if self.elo_gaps is not None:
            self.elo_gaps[identity(fixture)] = self.elo[home] - self.elo[away]
        expected = 1 / (1 + 10 ** ((self.elo[away] - self.elo[home] - self.home_advantage) / 400))
        actual = (1 + (goals[0] > goals[1]) - (goals[0] < goals[1])) / 2
        change = self.k_factor * (actual - expected)
        self.elo[home] += change
        self.elo[away] -= change
        self.home[home].append(fixture)
        self.away[away].append(fixture)
        self.total += 1
        self.history.update(fixture.model_dump_json().encode())
        observed = max(
            fixture.source.retrieved_at,
            fixture.corroboration.retrieved_at
            if fixture.corroboration
            else fixture.source.retrieved_at,
        )
        self.watermark = max(self.watermark or observed, observed)
        self.home_goals += goals[0]
        self.away_goals += goals[1]

    def feature(
        self,
        fixture: Fixture,
        cutoff: datetime,
        mode: Mode,
        *,
        lookback: int = 6,
        recent_weight: float = 1.0,
    ) -> Feature:
        home = self.home[fixture.home.id][-lookback:]
        away = self.away[fixture.away.id][-lookback:]
        hs, hd, hp = form(home, True, recent_weight)
        ats, ad, ap = form(away, False, recent_weight)
        evidence = home + away
        available = self.watermark or cutoff
        return Feature(
            fixture=identity(fixture),
            competition=fixture.competition,
            season=fixture.season,
            cutoff=cutoff,
            available_at=available,
            mode=mode,
            references=tuple(sorted({identity(row) for row in evidence})),
            state_sha256=self.history.hexdigest(),
            home_games=len(home),
            away_games=len(away),
            home_attack=hs,
            home_defense=hd,
            away_attack=ats,
            away_defense=ad,
            home_points=hp,
            away_points=ap,
            home_elo=self.elo[fixture.home.id],
            away_elo=self.elo[fixture.away.id],
            league_home=(self.home_goals + 15) / (self.total + 10),
            league_away=(self.away_goals + 12) / (self.total + 10),
            missing=tuple(
                key
                for key, absent in (
                    ("kickoff", fixture.kickoff is None),
                    ("form", not home or not away),
                )
                if absent
            ),
        )


def form(
    rows: list[Fixture], home: bool, recent_weight: float = 1.0
) -> tuple[float | None, float | None, float | None]:
    eligible = [score for row in rows if (score := label(row)) is not None]
    if not eligible:
        return None, None, None
    goals = eligible if home else [(away, home_goals) for home_goals, away in eligible]
    weights = [recent_weight**i for i in reversed(range(len(goals)))]
    total = sum(weights)
    return (
        sum(a * w for (a, _), w in zip(goals, weights, strict=True)) / total,
        sum(b * w for (_, b), w in zip(goals, weights, strict=True)) / total,
        sum(
            (3 if a > b else 1 if a == b else 0) * w
            for (a, b), w in zip(goals, weights, strict=True)
        )
        / total,
    )


def replay(
    fixtures: list[Fixture], *, lookback: int = 6, recent_weight: float = 1.0
) -> list[Sample]:
    # Refuse all members of an ambiguous identity. Current repository reads are already unique.
    counts = Counter(map(identity, fixtures))
    state = FeatureState()
    samples = []
    ordered = sorted(
        (row for row in fixtures if counts[identity(row)] == 1),
        key=lambda row: (row.source_date, identity(row)),
    )
    for day, items in groupby(ordered, key=lambda row: row.source_date):
        batch = list(items)
        cutoff = datetime.combine(day, time.min, tzinfo=UTC)
        for item in batch:
            goals = label(item)
            if goals is not None:
                outcome = 0 if goals[0] > goals[1] else 1 if goals[0] == goals[1] else 2
                samples.append(
                    Sample(
                        feature=state.feature(
                            item, cutoff, "archive", lookback=lookback, recent_weight=recent_weight
                        ),
                        outcome=outcome,
                        goals=goals,
                    )
                )
        for item in batch:
            state.update(item)
    return samples
