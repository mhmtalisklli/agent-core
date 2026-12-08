"""One causal feature computation for archived analyses and audited match research."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from itertools import groupby
from statistics import mean, pstdev
from typing import TYPE_CHECKING, Literal

from pydantic import AwareDatetime, Field

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import FeatureState, label
from agentcore.domains.football.research.models import rates
from agentcore.domains.football.research.native_features import (
    NativeMatch,
    NativeSide,
    PlayerLine,
    normalize,
)
from agentcore.domains.football.research.tournament import TournamentContext, competition_context

if TYPE_CHECKING:
    from agentcore.domains.football.research.factor_registry import DiscoveredFactor
    from agentcore.domains.football.services import FootballService

FEATURE_VERSION: Literal["football-factors-v3"] = "football-factors-v3"
ADAPTIVE_FEATURE_VERSION: Literal["football-factors-v4"] = "football-factors-v4"
FIELDS = ("stats", "players", "lineups", "events", "shots", "detail")
WARM = 12
STAT_FAMILIES: dict[str, str] = {
    **dict.fromkeys(
        ("goals", "conceded", "form3", "form12", "stability", "elo", "opponent_form"), "strength"
    ),
    **dict.fromkeys(
        (
            "xg",
            "xga",
            "shot_quality",
            "shots",
            "on_target",
            "shots_allowed",
            "big_chances",
            "saves",
        ),
        "chance",
    ),
    **dict.fromkeys(
        (
            "possession",
            "crosses",
            "clearances",
            "blocked_shots",
            "defensive_blocks",
            "box_touches",
            "long_balls",
            "aerials",
            "set_xg",
            "advanced_passes",
            "passes",
            "dribbles",
            "inside_shots",
            "tackles",
            "interceptions",
            "shot_box_share",
            "formation_stability",
        ),
        "tactical",
    ),
    **dict.fromkeys(
        ("corners", "corners_allowed", "fouls", "yellows", "reds", "ref_yellows", "ref_fouls"),
        "discipline",
    ),
    **dict.fromkeys(
        (
            "continuity",
            "player_xg90",
            "player_xa90",
            "starter_minutes",
            "rotation",
            "substitutions",
        ),
        "player",
    ),
    **dict.fromkeys(
        ("rest", "points_per_match", "behind_leader", "remaining", "distance"), "context"
    ),
    **dict.fromkeys(("coach_continuity", "coach_change", "coach_formations"), "manager"),
    **dict.fromkeys(
        (
            "previous_opponent_elo",
            "previous_elo_gap",
            "prior_shot_activity",
            "prior_aerial_duels",
            "extra_time_minutes",
            "played_minutes7",
            "played_minutes14",
            "played_minutes30",
            "matches7",
            "matches14",
            "matches30",
        ),
        "workload",
    ),
    **dict.fromkeys(
        (
            "next_rest_hours",
            "next_opponent_elo",
            "next_elo_gap",
            "upcoming_matches7",
            "upcoming_higher_rated",
            "cross_competition_next",
            "next_rank_margin",
            "past_cross_competition7",
        ),
        "schedule",
    ),
    **dict.fromkeys(
        (
            "points_max",
            "table_goal_difference",
            "qualification_margin",
            "championship_margin",
            "aggregate_deficit",
            "qualification_swing",
            "relegation_swing",
        ),
        "tournament",
    ),
    **dict.fromkeys(
        (
            "half_one",
            "half_two",
            "late_leading_shots",
            "late_trailing_shots",
            "late_level_shots",
            "post_goal_shots",
            "post_red_shots",
            "post_sub_shots",
        ),
        "events",
    ),
}


class Measure(Contract):
    value: float = Field(allow_inf_nan=False)
    support: int = Field(ge=1)
    available_at: AwareDatetime
    fixtures: tuple[str, ...]


class LineupScenario(Contract):
    formation: str
    historical_matches: int
    shared_starters: int | None = None
    starter_refs: tuple[str, ...] = ()


class PlayerHistory(Contract):
    reference: str
    observed_matches: int
    known_starts: int
    lineup_samples: int
    minutes: float
    recent_minutes: float | None
    xg_per_90: float | None
    xa_per_90: float | None
    slot: str | None = None
    availability: Literal["unknown"] = "unknown"


class FactorVector(Contract):
    version: Literal[
        "football-factors-v1", "football-factors-v2", "football-factors-v3", "football-factors-v4"
    ] = FEATURE_VERSION
    fixture: str
    cutoff: AwareDatetime
    mode: Literal["archive", "prospective"]
    measures: dict[str, Measure]
    scenarios: tuple[tuple[LineupScenario, ...], tuple[LineupScenario, ...]]
    players: tuple[tuple[PlayerHistory, ...], tuple[PlayerHistory, ...]] = ((), ())
    tournament: TournamentContext | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def inputs(self) -> dict[str, float]:
        return {key: value.value for key, value in self.measures.items()}


@dataclass(frozen=True)
class PriorMatch:
    fixture: str
    day: date
    at: datetime
    kickoff_verified: bool
    measures: dict[str, float]
    availability: datetime
    native: NativeSide | None
    points: int
    opponent_elo: float
    own_elo: float
    extra_time: bool
    home: bool | None = None


@dataclass(frozen=True)
class Example:
    fixture: Fixture
    feature: FactorVector
    targets: dict[str, int]
    base_goals: tuple[float, float]
    start_events: tuple[tuple[float, float, int], ...]


def observed(fixture: Fixture) -> datetime:
    retrieved = fixture.source.retrieved_at
    return (
        max(retrieved, fixture.corroboration.retrieved_at) if fixture.corroboration else retrieved
    )


def half_totals(fixture: Fixture, goals: tuple[int, int]) -> tuple[int, int] | None:
    half = fixture.result.half_time if fixture.result else None
    if half is None or any(not 0 <= h <= g for h, g in zip(half, goals, strict=True)):
        return None
    return sum(half), sum(goals) - sum(half)


def participation(history: Sequence[PriorMatch]) -> dict[str, tuple[float, float]]:
    known = [row.native.starters for row in history if row.native and row.native.starters]
    if len(known) < 3:
        return {}
    counts = Counter(item for starters in known for item in starters)
    return {
        player: (0.85 if player in known[-1] else 0.15, (appearances + 1) / (len(known) + 2))
        for player, appearances in counts.items()
    }


class RollingFactors:
    def __init__(self, fixtures: Sequence[Fixture], *, adaptive: bool = False) -> None:
        self.adaptive = adaptive
        self.rating = FeatureState()
        self.club: dict[str, deque[PriorMatch]] = defaultdict(lambda: deque(maxlen=WARM))
        self.league_sum: Counter[str] = Counter()
        self.league_n: Counter[str] = Counter()
        self.league_at: dict[str, datetime] = {}
        self.season_points: Counter[tuple[str, str]] = Counter()
        self.season_played: Counter[tuple[str, str]] = Counter()
        self.season_games = Counter(
            (item.season, club.id) for item in fixtures for club in (item.home, item.away)
        )
        self.season_at: dict[str, datetime] = {}
        self.referees: dict[str, deque[PriorMatch]] = defaultdict(lambda: deque(maxlen=30))
        self.calendar = fixtures

    def update(self, fixture: Fixture, native: NativeMatch | None) -> None:
        result = label(fixture)
        if result is None:
            return
        ends = max(observed(fixture), native.available_at) if native else observed(fixture)
        stamp = fixture.kickoff or datetime.combine(fixture.source_date, time.min, UTC)
        half = half_totals(fixture, result)
        for index, (team, opponent) in enumerate(
            ((fixture.home, fixture.away), (fixture.away, fixture.home))
        ):
            won, conceded = result[index], result[1 - index]
            points = 3 if won > conceded else int(won == conceded)
            measures: dict[str, float] = {"goals": won, "conceded": conceded}
            if half is not None:
                measures.update(half_one=half[0], half_two=half[1])
                if self.adaptive and fixture.result is not None and fixture.result.half_time:
                    half_home = fixture.result.half_time[index]
                    half_away = fixture.result.half_time[1 - index]
                    measures.update(
                        first_scored=half_home,
                        first_conceded=half_away,
                        second_scored=won - half_home,
                        second_conceded=conceded - half_away,
                    )
            side = native.sides[index] if native else None
            if side and native:
                measures.update(side.stats)
                for original, allowed in (
                    ("xg", "xga"),
                    ("shots", "shots_allowed"),
                    ("corners", "corners_allowed"),
                ):
                    if original in native.sides[1 - index].stats:
                        measures[allowed] = native.sides[1 - index].stats[original]
                if "xg" in measures and measures.get("shots", 0) > 0:
                    measures["shot_quality"] = measures["xg"] / measures["shots"]
                if side.players:
                    measures.update(player_impact(side.players, side.starters))
            previous = self.club[team.id]
            source = PriorMatch(
                identity(fixture),
                fixture.source_date,
                stamp,
                fixture.kickoff is not None,
                measures,
                ends,
                side,
                points,
                self.rating.elo[opponent.id],
                self.rating.elo[team.id],
                bool(fixture.result and fixture.result.extra_time is not None),
                index == 0,
            )
            previous.append(source)
            self.season_points[fixture.season, team.id] += points
            self.season_played[fixture.season, team.id] += 1
            self.season_at[fixture.season] = max(self.season_at.get(fixture.season, ends), ends)
            self.league_sum.update(measures)
            self.league_n.update(measures.keys())
            for key in measures:
                self.league_at[key] = max(self.league_at.get(key, ends), ends)
            if native and native.referee:
                self.referees[native.referee].append(source)
        self.rating.update(fixture)

    def snapshot(
        self,
        fixture: Fixture,
        cutoff: datetime,
        mode: Literal["archive", "prospective"],
        referee: tuple[str, datetime] | None = None,
        calendar: Sequence[Fixture] = (),
        ratings: Mapping[str, float] | None = None,
    ) -> FactorVector:
        measures: dict[str, Measure] = {}
        sides = []
        squads = []
        context = competition_context(fixture, self.calendar, cutoff)
        for prefix, own, other in (
            ("home", fixture.home, fixture.away),
            ("away", fixture.away, fixture.home),
        ):
            rows = list(self.club[own.id])
            recent = rows[-5:]
            for name in {name for row in rows for name in row.measures}:
                supported = [(row, row.measures[name]) for row in rows if name in row.measures]
                if len(supported) < 2:
                    continue
                weights = [
                    0.5 ** (max(0, (cutoff.date() - row.day).days) / 28) for row, _ in supported
                ]
                local = sum(
                    weight * value for weight, (_, value) in zip(weights, supported, strict=True)
                ) / sum(weights)
                prior = self.league_sum[name] / self.league_n[name]
                strength = len(supported) / (len(supported) + 4)
                # The league prior is pooled with the team sample and supplies the center.
                adjusted = strength * local + (1 - strength) * prior
                scope = [row for row, _ in supported]
                measures[f"{prefix}.{name}"] = measurement(adjusted, scope, self.league_at[name])
                if name in {"xg", "shots", "corners", "yellows", "possession"}:
                    measures[f"{prefix}.{name}_relative"] = measurement(
                        adjusted - prior, scope, self.league_at[name]
                    )
            if rows:
                self._canonical_features(measures, prefix, fixture, own.id, other.id, rows, mode)
                measures.update(
                    {f"{prefix}.{name}": value for name, value in workload(rows, cutoff).items()}
                )
            shapes = self._context_features(measures, prefix, recent)
            if self.adaptive:
                self._adaptive_history(measures, prefix, fixture.source_date, rows, recent)
            sides.append(shapes)
            squads.append(player_history(recent) if mode == "prospective" else ())
            available = agenda(
                fixture, own.id, calendar or self.calendar, cutoff, ratings or self.rating.elo
            )
            measures.update({f"{prefix}.{key}": value for key, value in available.items()})
            measures.update(
                {
                    f"{prefix}.{key}": value
                    for key, value in incentives(context, fixture, own.id).items()
                }
            )
        if referee is not None and (records := self.referees.get(referee[0])):
            for name in ("yellows", "fouls"):
                valid = [row for row in records if name in row.measures]
                if len(valid) >= 6:
                    value = measurement(mean(row.measures[name] for row in valid), valid)
                    measures[f"ref_{name}"] = value.model_copy(
                        update={"available_at": max(value.available_at, referee[1])}
                    )
        add_interactions(measures)
        if self.adaptive:
            add_interactions(measures, ADAPTIVE_INTERACTIONS)
        return FactorVector(
            version=ADAPTIVE_FEATURE_VERSION if self.adaptive else FEATURE_VERSION,
            fixture=identity(fixture),
            cutoff=cutoff,
            mode=mode,
            measures=dict(sorted(measures.items())),
            scenarios=(sides[0], sides[1]),
            players=(squads[0], squads[1]),
            tournament=context if mode == "prospective" else None,
        )

    @staticmethod
    def _adaptive_history(
        measures: dict[str, Measure],
        side: str,
        match_day: date,
        rows: list[PriorMatch],
        recent: list[PriorMatch],
    ) -> None:
        venue = [match for match in rows if match.home == (side == "home")]
        if len(venue) >= 2:
            for name in ("goals", "conceded"):
                measures[f"{side}.venue_{name}"] = measurement(
                    mean(match.measures[name] for match in venue), venue
                )
            measures[f"{side}.venue_form"] = measurement(
                mean(match.points for match in venue), venue
            )
        if len(rows) >= 6:
            previous, last = rows[-6:-3], rows[-3:]
            measures[f"{side}.form_change"] = measurement(
                mean(match.points for match in last) - mean(match.points for match in previous),
                rows[-6:],
            )
            measures[f"{side}.strength_change"] = measurement(
                (last[-1].own_elo - previous[0].own_elo) / 400,
                rows[-6:],
            )
        dated = [row for row in rows if row.day < match_day]
        if dated:
            days = (match_day - dated[-1].day).days
            if days <= 30:
                measures[f"{side}.rest_calendar_days"] = measurement(float(days), dated[-1:])
            earlier = (match_day - dated[0].day).days
            for window in (7, 14):
                if earlier < window:
                    continue
                recent_dates = [row for row in dated if (match_day - row.day).days <= window]
                measures[f"{side}.matches_calendar_{window}"] = measurement(
                    float(len(recent_dates)), dated
                )
                minutes = [
                    sum(player.minutes for player in row.native.players)
                    for row in recent_dates
                    if row.native and len(row.native.players) >= 11
                ]
                if minutes and len(minutes) == len(recent_dates):
                    measures[f"{side}.observed_minutes_{window}"] = measurement(
                        float(sum(minutes)), recent_dates
                    )
        lineups = [match for match in recent if match.native and match.native.starters]
        if len(lineups) >= 3:
            starters = [match.native.starters for match in lineups if match.native]
            most_used = Counter(player for lineup in starters for player in lineup).most_common(11)
            measures[f"{side}.starter_concentration"] = measurement(
                sum(count for _, count in most_used) / (11 * len(lineups)),
                lineups,
            )
            measures[f"{side}.observed_squad_breadth"] = measurement(
                float(len(set().union(*starters))),
                lineups,
            )

    def _canonical_features(
        self,
        measures: dict[str, Measure],
        side: str,
        item: Fixture,
        club: str,
        opponent: str,
        rows: list[PriorMatch],
        mode: str,
    ) -> None:
        measures[f"{side}.elo"] = measurement(
            (self.rating.elo[club] - self.rating.elo[opponent]) / 400, rows
        )
        for width in (3, 12):
            window = rows[-width:]
            if len(window) >= 2:
                measures[f"{side}.form{width}"] = measurement(
                    mean(row.points for row in window), window
                )
        if len(rows) >= 3:
            measures[f"{side}.stability"] = measurement(
                pstdev(row.measures["goals"] for row in rows), rows
            )
        comparable = [
            row for row in rows if abs(row.opponent_elo - self.rating.elo[opponent]) <= 100
        ]
        if len(comparable) >= 2:
            measures[f"{side}.opponent_form"] = measurement(
                mean(row.points for row in comparable), comparable
            )
        if item.kickoff is not None and rows[-1].kickoff_verified:
            days = (item.kickoff - rows[-1].at).total_seconds() / 86400
            if 0 < days <= 30:
                measures[f"{side}.rest"] = measurement(days, rows[-1:])
        played = self.season_played[item.season, club]
        if played >= 3 and not item.competition.startswith("uefa_"):
            points = self.season_points[item.season, club]
            other = [
                total for (season, _), total in self.season_points.items() if season == item.season
            ]
            until = self.season_at[item.season]
            for name, value in (
                ("points_per_match", points / played),
                ("behind_leader", max(other) - points),
                ("remaining", max(0, self.season_games[item.season, club] - played)),
            ):
                if name == "remaining" and mode == "archive":
                    continue  # Archive replay cannot see a fixture list as of that historical date.
                measures[f"{side}.{name}"] = Measure(
                    value=value,
                    support=played,
                    available_at=until,
                    fixtures=tuple(row.fixture for row in rows),
                )

    @staticmethod
    def _context_features(
        measures: dict[str, Measure], side: str, recent: list[PriorMatch]
    ) -> tuple[LineupScenario, ...]:
        lineups = [
            row for row in recent if row.native and row.native.starters and row.native.formation
        ]
        coaches = [row for row in recent if row.native and row.native.coach]
        if len(coaches) >= 2:
            names = [row.native.coach for row in coaches if row.native]
            measures[f"{side}.coach_continuity"] = measurement(
                names.count(names[-1]) / len(names), coaches
            )
            measures[f"{side}.coach_change"] = measurement(
                float(names[-1] != names[-2]), coaches[-2:]
            )
            formations = {
                row.native.formation
                for row in coaches
                if row.native and row.native.coach == names[-1] and row.native.formation
            }
            if formations:
                measures[f"{side}.coach_formations"] = measurement(float(len(formations)), coaches)
        if len(lineups) < 2:
            return ()
        known = [row.native for row in lineups if row.native]
        modal = Counter(value.formation for value in known if value.formation)
        measures[f"{side}.formation_stability"] = measurement(
            max(modal.values()) / len(known), lineups
        )
        pairs = [
            len(set(a.starters) & set(b.starters))
            for a, b in zip(known[:-1], known[1:], strict=True)
        ]
        measures[f"{side}.continuity"] = measurement(mean(pairs) / 11, lineups)
        measures[f"{side}.rotation"] = measurement(11 - mean(pairs), lineups)
        scenarios = []
        for shape, count in modal.most_common(2):
            reference = next(value for value in reversed(known) if value.formation == shape)
            scenarios.append(
                LineupScenario(
                    formation=shape,
                    historical_matches=count,
                    shared_starters=len(set(reference.starters) & set(known[-1].starters)),
                    starter_refs=reference.starters,
                )
            )
        if len(scenarios) == 1 and len({side.starters for side in known}) > 1:
            alternate = next(
                side for side in reversed(known) if side.starters != known[-1].starters
            )
            if alternate.formation:
                scenarios.append(
                    LineupScenario(
                        formation=alternate.formation,
                        historical_matches=sum(
                            side.starters == alternate.starters for side in known
                        ),
                        shared_starters=len(set(alternate.starters) & set(known[-1].starters)),
                        starter_refs=alternate.starters,
                    )
                )
        return tuple(scenarios)


def workload(rows: Sequence[PriorMatch], cutoff: datetime) -> dict[str, Measure]:
    recent = rows[-1]
    result = {
        "previous_opponent_elo": measurement(recent.opponent_elo, [recent]),
        "previous_elo_gap": measurement(recent.opponent_elo - recent.own_elo, [recent]),
    }
    if "shots" in recent.measures and "shots_allowed" in recent.measures:
        result["prior_shot_activity"] = measurement(
            recent.measures["shots"] + recent.measures["shots_allowed"], [recent]
        )
    if "aerials" in recent.measures:
        result["prior_aerial_duels"] = measurement(recent.measures["aerials"], [recent])
    for days in (7, 14, 30):
        window = [
            row
            for row in rows
            if row.kickoff_verified and cutoff - timedelta(days=days) <= row.at < cutoff
        ]
        if not window:
            continue
        result[f"matches{days}"] = measurement(len(window), window)
        supported = [
            row
            for row in window
            if row.native and any(player.minutes is not None for player in row.native.players)
        ]
        if supported:
            minutes = sum(
                player.minutes or 0
                for row in supported
                if row.native
                for player in row.native.players
            )
            result[f"played_minutes{days}"] = measurement(minutes, supported)
        if days == 30 and (extended := [row for row in window if row.extra_time]):
            result["extra_time_minutes"] = measurement(30 * len(extended), extended)
    return result


def schedule_measure(value: float, rows: Sequence[Fixture], at: datetime | None = None) -> Measure:
    return Measure(
        value=value,
        support=len(rows),
        available_at=max(observed(row) for row in rows) if at is None else at,
        fixtures=tuple(identity(row) for row in rows),
    )


def agenda(
    target: Fixture,
    club: str,
    calendar: Sequence[Fixture],
    cutoff: datetime,
    ratings: Mapping[str, float],
) -> dict[str, Measure]:
    rows = [
        row
        for row in calendar
        if club in (row.home.id, row.away.id) and row.kickoff and observed(row) <= cutoff
    ]
    past_cross = [
        row
        for row in rows
        if row.competition != target.competition
        and label(row) is not None
        and row.kickoff
        and cutoff - timedelta(days=7) <= row.kickoff < cutoff
    ]
    output = (
        {"past_cross_competition7": schedule_measure(len(past_cross), past_cross)}
        if past_cross
        else {}
    )
    start = target.kickoff
    if start is None or observed(target) > cutoff:
        return output
    future = sorted(
        (
            row
            for row in rows
            if row.result is None
            and row.status == "scheduled"
            and row.kickoff
            and start < row.kickoff <= start + timedelta(days=14)
        ),
        key=lambda row: row.kickoff or start,
    )
    if not future:
        return output
    upcoming = future[0]
    assert upcoming.kickoff is not None
    output["next_rest_hours"] = schedule_measure(
        (upcoming.kickoff - start).total_seconds() / 3600, [upcoming, target]
    )
    output["cross_competition_next"] = schedule_measure(
        float(upcoming.competition != target.competition), [upcoming, target]
    )
    if within := [
        row for row in future if row.kickoff and row.kickoff <= start + timedelta(days=7)
    ]:
        output["upcoming_matches7"] = schedule_measure(len(within), within)
    rated = [
        (row, ratings.get(row.away.id if row.home.id == club else row.home.id)) for row in future
    ]
    if (rating := rated[0][1]) is not None and (own := ratings.get(club)) is not None:
        output["next_opponent_elo"] = schedule_measure(rating, [upcoming], cutoff)
        output["next_elo_gap"] = schedule_measure(rating - own, [upcoming], cutoff)
        output["upcoming_higher_rated"] = schedule_measure(
            sum(v > own for _, v in rated if v is not None),
            [row for row, v in rated if v is not None],
            cutoff,
        )
    rules = competition_context(upcoming, calendar, cutoff)
    if not rules.partial and (position := rules.table.get(club)):
        boundary = 24 if upcoming.competition.startswith("uefa_") else 1
        output["next_rank_margin"] = schedule_measure(
            boundary - position.current.worst_rank_bound, [upcoming], rules.available_at
        )
    return output


def incentives(context: TournamentContext, item: Fixture, club: str) -> dict[str, Measure]:
    raw: dict[str, float] = {}
    if context.aggregate_before:
        home, away = context.aggregate_before
        raw["aggregate_deficit"] = away - home if club == item.home.id else home - away
    if not context.partial and (position := context.table.get(club)):
        raw.update(points_max=position.max_points, table_goal_difference=position.goal_difference)
        scenarios = position.verified_outcomes
        win, loss = scenarios["win"], scenarios["loss"]
        if context.competition.startswith("uefa_"):
            raw["qualification_margin"] = 24 - position.current.worst_rank_bound
            raw["qualification_swing"] = float(win.qualification != loss.qualification)
        else:
            raw["championship_margin"] = 1 - position.current.best_rank_bound
            raw["relegation_swing"] = float(win.relegation != loss.relegation)
    return {
        key: Measure(
            value=value,
            support=max(1, context.known_matches),
            available_at=context.available_at,
            fixtures=context.references or (identity(item),),
        )
        for key, value in raw.items()
    }


def player_impact(players: Sequence[PlayerLine], starters: tuple[str, ...]) -> dict[str, float]:
    values: dict[str, float] = {}
    for field in ("xg", "xa"):
        eligible = [player for player in players if getattr(player, field) is not None]
        if len(eligible) >= 3:
            values[f"player_{field}90"] = (
                90
                * sum(getattr(player, field) for player in eligible)
                / sum(player.minutes for player in eligible)
            )
    if (
        starters
        and len(selected := [player for player in players if player.identifier in starters]) == 11
    ):
        values["starter_minutes"] = mean(player.minutes for player in selected)
    return values


def player_history(past: Sequence[PriorMatch]) -> tuple[PlayerHistory, ...]:
    appearances: dict[str, list[PlayerLine]] = defaultdict(list)
    starts: Counter[str] = Counter()
    lineups = 0
    latest: dict[str, float] = {}
    native = [match.native for match in past if match.native]
    for team in native:
        for line in team.players:
            appearances[line.identifier].append(line)
        if team.starters:
            lineups += 1
            starts.update(team.starters)
    if native:
        latest = {line.identifier: line.minutes for line in native[-1].players}
    result = []
    for player, rows in sorted(appearances.items()):
        if len(rows) < 2:
            continue
        rates = player_impact(rows, ())
        position = Counter(line.role for line in rows if line.role)
        result.append(
            PlayerHistory(
                reference=player,
                observed_matches=len(rows),
                known_starts=starts[player],
                lineup_samples=lineups,
                minutes=sum(row.minutes for row in rows),
                recent_minutes=latest.get(player),
                xg_per_90=rates.get("player_xg90"),
                xa_per_90=rates.get("player_xa90"),
                slot=position.most_common(1)[0][0] if position else None,
            )
        )
    return tuple(result)


def measurement(
    value: float, support: Sequence[PriorMatch], league_at: datetime | None = None
) -> Measure:
    available = max(row.availability for row in support)
    return Measure(
        value=round(value, 8),
        support=len(support),
        available_at=max(available, league_at or available),
        fixtures=tuple(row.fixture for row in support),
    )


INTERACTIONS = {
    "strength_possession": ("elo", "possession", False),
    "crosses_clearances": ("crosses", "clearances", True),
    "crosses_blocks": ("crosses", "defensive_blocks", True),
    "possession_defence": ("possession", "interceptions", True),
    "width_box": ("crosses", "box_touches", False),
    "volume_quality": ("shots", "shot_quality", False),
    "set_pieces_aerial": ("set_xg", "aerials", False),
    "participation_attack": ("continuity", "player_xg90", False),
    "rest_rotation": ("rest", "rotation", False),
    "manager_formation": ("coach_change", "formation_stability", False),
    "standing_attack": ("behind_leader", "xg", False),
    "workload_rotation": ("played_minutes14", "rotation", False),
    "upcoming_rotation": ("next_elo_gap", "rotation", False),
    "incentive_shots": ("qualification_swing", "shots", False),
    "incentive_fouls": ("qualification_swing", "fouls", False),
    "intensity_rest": ("prior_shot_activity", "rest", False),
}

ADAPTIVE_INTERACTIONS = {
    "breadth_workload": ("observed_squad_breadth", "played_minutes14", False),
    "pressure_blocks": ("box_touches", "defensive_blocks", True),
    "participation_contribution": ("starter_concentration", "player_xg90", False),
    "style_width_strength": ("crosses", "elo", False),
    "manager_rotation": ("coach_change", "rotation", False),
    "referee_discipline": ("yellows", "ref_yellows", False),
    "lineup_strength": ("formation_stability", "elo", False),
    "venue_form_opponent": ("venue_form", "defensive_blocks", True),
}


def add_interactions(
    measures: dict[str, Measure],
    relationships: Mapping[str, tuple[str, str, bool]] = INTERACTIONS,
) -> None:
    for term, (left, right, against) in relationships.items():
        for side, other in (("home", "away"), ("away", "home")):
            one = measures.get(f"{side}.{left}")
            two = measures.get(
                right if right.startswith("ref_") else f"{other if against else side}.{right}"
            )
            if one and two:
                measures[f"{side}.interaction_{term}"] = Measure(
                    value=round(one.value * two.value, 8),
                    support=min(one.support, two.support),
                    available_at=max(one.available_at, two.available_at),
                    fixtures=tuple(sorted(set(one.fixtures + two.fixtures))),
                )


def past_fixtures(fixtures: Sequence[Fixture], cutoff: datetime) -> list[Fixture]:
    return sorted(
        (
            row
            for row in fixtures
            if label(row) is not None
            and observed(row) <= cutoff
            and (row.kickoff < cutoff if row.kickoff else row.source_date < cutoff.date())
        ),
        key=lambda row: (
            row.kickoff or datetime.combine(row.source_date, time.min, UTC),
            identity(row),
        ),
    )


def live_vectors(
    football: FootballService,
    grouped: Mapping[str, list[Fixture]],
    targets: Sequence[Fixture],
    cutoff: datetime,
    *,
    adaptive: bool = False,
    discovered: Sequence[DiscoveredFactor] = (),
) -> dict[str, FactorVector]:
    from agentcore.domains.football.research.factor_registry import add_discovered

    output = {}
    calendar = [row for rows in grouped.values() for row in rows]
    pool = FeatureState(track_opponents=True)
    for played in past_fixtures(calendar, cutoff):
        pool.update(played)
    for league in sorted({target.competition for target in targets}):
        group = grouped[league]
        matches = [item for item in targets if item.competition == league]
        past = past_fixtures(group, cutoff)
        relevant = {identity(row) for row in past}
        native = match_evidence_many(
            football, relevant | {identity(item) for item in matches}, cutoff, fields=FIELDS
        )
        rolling = RollingFactors(group, adaptive=adaptive)
        for item in past:
            rolling.update(item, normalize(item, native.get(identity(item), {})))
        for item in matches:
            detail = native.get(identity(item), {}).get("detail", {})
            value = detail.get("data")
            referee = (
                value.get("referee")
                if isinstance(value, dict) and detail.get("phase") == "pre_match"
                else None
            )
            assignment = (
                (referee.strip().casefold(), datetime.fromisoformat(str(detail["available_at"])))
                if isinstance(referee, str) and referee.strip()
                else None
            )
            vector = rolling.snapshot(item, cutoff, "prospective", assignment, calendar, pool.elo)
            output[identity(item)] = add_discovered(vector, discovered, league)
    return output


def archive_examples(
    football: FootballService,
    grouped: Mapping[str, list[Fixture]],
    cutoff: datetime,
    *,
    adaptive: bool = False,
) -> Iterator[Example]:
    for fixtures in grouped.values():
        past = past_fixtures(fixtures, cutoff)
        evidence = match_evidence_many(football, {identity(f) for f in past}, cutoff, fields=FIELDS)
        rolling = RollingFactors(fixtures, adaptive=adaptive)
        ordered = sorted(past, key=lambda row: (row.source_date, identity(row)))
        for day, batch in groupby(ordered, key=lambda row: row.source_date):
            updates = []
            at = datetime.combine(day, time.min, UTC)
            for fixture in batch:
                native = normalize(fixture, evidence.get(identity(fixture), {}))
                updates.append((fixture, native))
                if not adaptive and (
                    native is None or not any(side.stats for side in native.sides)
                ):
                    continue
                base = rolling.rating.feature(fixture, at, "archive")
                if min(base.home_games, base.away_games) < 2:
                    continue
                goals = label(fixture)
                assert goals is not None
                target = {
                    **(native.labels if native else {}),
                    "home_goals": goals[0],
                    "away_goals": goals[1],
                    "total_goals": sum(goals),
                }
                if (half := half_totals(fixture, goals)) is not None:
                    target["first_half_goals"], target["second_half_goals"] = half
                    if adaptive and fixture.result is not None and fixture.result.half_time:
                        home, away = fixture.result.half_time
                        target.update(
                            first_half_home_goals=home,
                            first_half_away_goals=away,
                            second_half_home_goals=goals[0] - home,
                            second_half_away_goals=goals[1] - away,
                        )
                start_events: list[tuple[float, float, int]] = []
                for club, side in (
                    zip((fixture.home, fixture.away), native.sides, strict=True) if native else ()
                ):
                    if side.starters:
                        start_events.extend(
                            (last, learned, int(key in side.starters))
                            for key, (last, learned) in participation(rolling.club[club.id]).items()
                        )
                yield Example(
                    fixture,
                    rolling.snapshot(fixture, at, "archive"),
                    target,
                    rates(base),
                    tuple(start_events),
                )
            for fixture, native in updates:
                rolling.update(fixture, native)
