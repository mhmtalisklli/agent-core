"""Versioned tournament constraints and conservative points scenarios."""

from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime

from agentcore.contracts import Contract
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import label

RULE_VERSION: Literal["competition-rules-2026-27-v1"] = "competition-rules-2026-27-v1"
LEAGUE_SIZES = {
    "eng_pl": 20,
    "tur_sl": 18,
    "esp_ll": 20,
    "deu_bl": 18,
    "ita_sa": 20,
    "fra_l1": 18,
    "nld_ed": 18,
    "prt_pl": 18,
}
RELEGATION = {
    "eng_pl": 18,
    "tur_sl": 16,
    "esp_ll": 18,
    "deu_bl": 17,
    "ita_sa": 18,
    "fra_l1": 17,
    "nld_ed": 17,
    "prt_pl": 17,
}
RELEGATION_PLAYOFF = {"deu_bl": 16, "fra_l1": 16, "nld_ed": 16, "prt_pl": 16}
GOAL_DIFF_FIRST = {"eng_pl", "deu_bl", "fra_l1", "nld_ed", "uefa_cl", "uefa_el"}
UEFA = {"uefa_cl", "uefa_el"}
KNOCKOUT = {
    "PLAYOFFS",
    "ROUND_OF_16",
    "LAST_16",
    "QUARTER_FINALS",
    "SEMI_FINALS",
    "Knockout phase play-offs",
    "Round of 16",
    "Quarter-finals",
    "Semi-finals",
}


def source_time(item: Fixture) -> datetime:
    return (
        max(item.source.retrieved_at, item.corroboration.retrieved_at)
        if item.corroboration
        else item.source.retrieved_at
    )


def league_phase(item: Fixture) -> bool:
    return item.stage == "LEAGUE_STAGE" or (item.stage or "").startswith("League,")


class PointsScenario(Contract):
    points: int
    max_points: int
    best_rank_bound: int
    worst_rank_bound: int
    direct: str | None = None
    qualification: str | None = None
    playoff: str | None = None
    title: str | None = None
    relegation: str | None = None
    relegation_playoff_or_worse: str | None = None
    dependencies: tuple[str, ...] = ()


class ClubPosition(Contract):
    points: int
    goal_difference: int
    played: int
    known_remaining: int
    min_points: int
    max_points: int
    current: PointsScenario
    verified_outcomes: dict[str, PointsScenario]
    gd_margin_if_tied_on_points: int | None = None


class TournamentContext(Contract):
    version: Literal["competition-rules-2026-27-v1"] = RULE_VERSION
    competition: str
    season: str
    phase: Literal["league", "knockout", "unverified"]
    partial: bool
    available_at: AwareDatetime
    known_matches: int
    expected_matches: int | None = None
    table: dict[str, ClubPosition] = {}
    standings: tuple[tuple[str, int, int, int], ...] = ()
    aggregate_before: tuple[int, int] | None = None
    aggregate_leg: str | None = None
    goal_margin_to_advance: tuple[int, int] | None = None
    references: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


def reach(best: int, worst: int, boundary: int) -> str:
    if worst <= boundary:
        return "guaranteed"
    if best > boundary:
        return "impossible"
    return "possible"


def points_scenario(
    club: str,
    points: Counter[str],
    remaining: Counter[str],
    comp: str,
    complete: bool,
) -> PointsScenario:
    low = points[club]
    high = low + 3 * remaining[club]
    rivals = [name for name in remaining if name != club]
    best = 1 + sum(points[r] > high for r in rivals)
    worst = 1 + sum(points[r] + 3 * remaining[r] >= low for r in rivals)
    deps = tuple(
        sorted(r for r in rivals if points[r] <= high and points[r] + 3 * remaining[r] >= low)
    )
    inverse = {"guaranteed": "impossible", "impossible": "guaranteed", "possible": "possible"}
    return PointsScenario(
        points=low,
        max_points=high,
        best_rank_bound=best,
        worst_rank_bound=worst,
        dependencies=deps,
        direct=reach(best, worst, 8) if complete and comp in UEFA else None,
        qualification=reach(best, worst, 24) if complete and comp in UEFA else None,
        playoff=(
            "guaranteed"
            if best > 8 and worst <= 24
            else "impossible"
            if worst <= 8 or best > 24
            else "possible"
        )
        if complete and comp in UEFA
        else None,
        title=reach(best, worst, 1) if complete and comp not in UEFA else None,
        relegation=inverse[reach(best, worst, RELEGATION[comp] - 1)]
        if complete and comp in RELEGATION
        else None,
        relegation_playoff_or_worse=inverse[reach(best, worst, RELEGATION_PLAYOFF[comp] - 1)]
        if complete and comp in RELEGATION_PLAYOFF
        else None,
    )


def competition_context(
    item: Fixture, fixtures: Sequence[Fixture], cutoff: datetime
) -> TournamentContext:
    comp = item.competition
    same = [
        row
        for row in fixtures
        if row.season == item.season
        and row.competition == comp
        and source_time(row) <= cutoff
        and row.status not in {"cancelled", "abandoned"}
    ]
    if comp in UEFA and not league_phase(item):
        legs = [
            row
            for row in same
            if row.stage == item.stage
            and row.kickoff
            and row.kickoff < cutoff
            and row.home.id == item.away.id
            and row.away.id == item.home.id
            and label(row) is not None
        ]
        if item.stage in KNOCKOUT and len(legs) == 1:
            first = legs[0]
            score = label(first)
            assert score is not None and first.result is not None
            home, away = first.result.away, first.result.home
            return TournamentContext(
                competition=comp,
                season=item.season,
                phase="knockout",
                partial=False,
                available_at=max(source_time(first), source_time(item)),
                known_matches=1,
                aggregate_before=(home, away),
                aggregate_leg="second",
                goal_margin_to_advance=(away - home + 1, home - away + 1),
                references=(identity(first),),
                reasons=("level_aggregate_extra_time_then_penalties",),
            )
        return TournamentContext(
            competition=comp,
            season=item.season,
            phase="unverified",
            partial=True,
            available_at=min(source_time(item), cutoff),
            known_matches=0,
            reasons=("edition_or_leg_not_verified",),
        )
    if comp in UEFA:
        same = [row for row in same if league_phase(row)]
    size = 36 if comp in UEFA else LEAGUE_SIZES.get(comp, 0)
    matches_per_club = 8 if comp in UEFA else max(0, (size - 1) * 2)
    schedule = Counter(club.id for row in same for club in (row.home, row.away))
    points: Counter[str] = Counter()
    played: Counter[str] = Counter()
    difference: Counter[str] = Counter()
    remaining: Counter[str] = Counter()
    references = []
    unresolved_started = False
    for row in same:
        verified = label(row)
        earlier = row.kickoff < cutoff if row.kickoff else row.source_date < cutoff.date()
        if verified is not None and earlier:
            a, b = verified
            points[row.home.id] += 3 if a > b else int(a == b)
            points[row.away.id] += 3 if b > a else int(a == b)
            played.update((row.home.id, row.away.id))
            difference[row.home.id] += a - b
            difference[row.away.id] += b - a
            references.append(identity(row))
        elif earlier and row.status != "postponed":
            unresolved_started = True
    for club in schedule:
        remaining[club] = max(0, matches_per_club - played[club])
    complete = bool(
        item.season == "2026-27"
        and len(schedule) == size
        and not unresolved_started
        and all(value == matches_per_club for value in schedule.values())
    )
    result = {}
    for own, other in ((item.home.id, item.away.id), (item.away.id, item.home.id)):
        if own not in schedule:
            continue
        base = points_scenario(own, points, remaining, comp, complete)
        scenarios = {}
        for option, delta, other_delta in (("win", 3, 0), ("draw", 1, 1), ("loss", 0, 3)):
            p, r = points.copy(), remaining.copy()
            p[own] += delta
            p[other] += other_delta
            r[own] = max(0, r[own] - 1)
            r[other] = max(0, r[other] - 1)
            scenarios[option] = points_scenario(own, p, r, comp, complete)
        ahead = [
            difference[c]
            for c in points
            if c != own and points[c] == points[own] and difference[c] >= difference[own]
        ]
        result[own] = ClubPosition(
            points=base.points,
            goal_difference=difference[own],
            played=played[own],
            known_remaining=max(0, schedule[own] - played[own]),
            min_points=base.points,
            max_points=base.max_points,
            current=base,
            verified_outcomes=scenarios,
            gd_margin_if_tied_on_points=min(ahead) - difference[own] + 1
            if comp in GOAL_DIFF_FIRST and ahead
            else None,
        )
    return TournamentContext(
        competition=comp,
        season=item.season,
        phase="league",
        partial=not complete,
        available_at=max(
            (source_time(row) for row in same), default=min(source_time(item), cutoff)
        ),
        known_matches=len(same),
        expected_matches=size * matches_per_club // 2 if size else None,
        table=result,
        references=tuple(references),
        standings=tuple(
            (club, points[club], difference[club], played[club])
            for club in sorted(schedule, key=lambda club: (-points[club], club))
        ),
        reasons=("ties_kept_as_rank_bounds",)
        if complete
        else ("incomplete_points_or_schedule", "ties_kept_as_rank_bounds"),
    )
