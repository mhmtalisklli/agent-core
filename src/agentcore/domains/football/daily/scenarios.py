"""Timestamp-bounded historical evidence and qualitative pre-match scenarios."""

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from statistics import mean
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

from pydantic import Field

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


class TeamHistory(Contract):
    club: str
    fixtures: tuple[str, ...]
    followed_shapes: tuple[str, ...]
    shape: str | None = None
    formations_by_match: dict[str, str] = Field(default_factory=dict)
    half_goals: tuple[int, ...] = ()
    half_goal_matches: int
    corners: tuple[int, ...] = ()
    cards: tuple[int, ...] = ()
    shots: tuple[int, ...] = ()


class ExposureGroup(Contract):
    season: str
    short_rest_count: int
    long_rest_count: int
    short_rest_first_half_goals: float
    long_rest_first_half_goals: float


class ScenarioReview(Contract):
    teams: tuple[TeamHistory, TeamHistory]
    association: list[ExposureGroup]


def observed_before(row: Fixture, cutoff: datetime) -> bool:
    return row.source.retrieved_at <= cutoff and (
        row.corroboration is None or row.corroboration.retrieved_at <= cutoff
    )


def previous_matches(fixtures: Sequence[Fixture], club: str, cutoff: datetime) -> list[Fixture]:
    return sorted(
        (
            row
            for row in fixtures
            if row.kickoff is not None
            and row.kickoff < cutoff
            and row.status == "finished"
            and row.result is not None
            and observed_before(row, cutoff)
            and club in {row.home.id, row.away.id}
        ),
        key=lambda row: row.kickoff or cutoff,
        reverse=True,
    )[:5]


def team_history(
    club_id: str,
    club_name: str,
    past: Sequence[Fixture],
    evidence: Mapping[str, dict[str, Payload]],
) -> TeamHistory:
    # Reuse the count experiment's field definitions without a second mapping.
    from agentcore.domains.football.daily.advanced import labels

    by_fixture = {}
    counts: dict[str, list[int]] = {"corners": [], "yellow_cards": [], "shots": []}
    for row in past:
        match = evidence.get(identity(row), {})
        lineup = match.get("lineups", {})
        data = lineup.get("data")
        confirmed = data.get("confirmed") if isinstance(data, dict) else None
        side = "home" if row.home.id == club_id else "away"
        context = confirmed.get(side) if isinstance(confirmed, dict) else None
        formation = context.get("formation") if isinstance(context, dict) else None
        if (
            lineup.get("status") == "observed"
            and isinstance(formation, str)
            and len(formation) <= 10
            and formation.replace("-", "").isdigit()
        ):
            by_fixture[identity(row)] = formation
        stats = match.get("stats", {})
        if stats.get("status") == "observed" and not row.competition.startswith("uefa_"):
            for category, value in labels(stats.get("data")).items():
                if category in counts:
                    counts[category].append(value)
    shapes = tuple(by_fixture.values())
    ranked = Counter(shapes).most_common()
    shape = (
        ranked[0][0]
        if ranked and ranked[0][1] >= 2 and (len(ranked) == 1 or ranked[0][1] > ranked[1][1])
        else None
    )
    return TeamHistory(
        club=club_name,
        fixtures=tuple(map(identity, past)),
        followed_shapes=shapes,
        formations_by_match=by_fixture,
        half_goals=tuple(
            sum(row.result.half_time)
            for row in past
            if row.result and row.result.half_time is not None
        ),
        shape=shape,
        half_goal_matches=sum(
            row.result is not None and row.result.half_time is not None for row in past
        ),
        corners=tuple(counts["corners"]),
        cards=tuple(counts["yellow_cards"]),
        shots=tuple(counts["shots"]),
    )


def rest_association(fixtures: Sequence[Fixture], cutoff: datetime) -> list[ExposureGroup]:
    """Retrospective calendar-gap comparison, never a probability adjustment."""
    day = cutoff.astimezone(ZoneInfo("Europe/Istanbul")).date()
    finished = sorted(
        (
            row
            for row in fixtures
            if row.source_date < day
            and row.status == "finished"
            and row.result is not None
            and observed_before(row, cutoff)
        ),
        key=lambda row: row.source_date,
    )
    last: dict[tuple[str, str], date] = {}
    groups: dict[str, tuple[list[int], list[int]]] = {}
    for row in finished:
        if row.result is None:
            continue
        keys = [(row.season, row.home.id), (row.season, row.away.id)]
        previous = [last.get(key) for key in keys]
        for key in keys:
            last[key] = row.source_date
        if row.result.half_time is None or any(item is None for item in previous):
            continue
        gaps = [(row.source_date - item).days for item in previous if item is not None]
        if len(gaps) != 2 or min(gaps) <= 0:
            continue
        short, long = groups.setdefault(row.season, ([], []))
        if min(gaps) <= 3:
            short.append(sum(row.result.half_time))
        elif min(gaps) >= 5:
            long.append(sum(row.result.half_time))
    return [
        ExposureGroup(
            season=season,
            short_rest_count=len(short),
            long_rest_count=len(long),
            short_rest_first_half_goals=round(mean(short), 2),
            long_rest_first_half_goals=round(mean(long), 2),
        )
        for season, (short, long) in sorted(groups.items())
        if len(short) >= 20 and len(long) >= 20
    ]


def build_reviews(
    football: "FootballService",
    grouped: Mapping[str, list[Fixture]],
    identified: set[str],
    cutoff: datetime,
) -> dict[str, ScenarioReview]:
    candidates = [
        item for fixtures in grouped.values() for item in fixtures if identity(item) in identified
    ]
    histories = {
        identity(item): (
            previous_matches(grouped[item.competition], item.home.id, cutoff),
            previous_matches(grouped[item.competition], item.away.id, cutoff),
        )
        for item in candidates
    }
    details = match_evidence_many(
        football,
        {identity(record) for sides in histories.values() for side in sides for record in side},
        cutoff,
    )
    associations = {
        league: rest_association(grouped[league], cutoff)
        for league in {item.competition for item in candidates}
    }
    result = {}
    for item in candidates:
        key = identity(item)
        home, away = histories[key]
        result[key] = ScenarioReview(
            teams=(
                team_history(item.home.id, item.home.name, home, details),
                team_history(item.away.id, item.away.name, away, details),
            ),
            association=associations[item.competition],
        )
    return result


def render_scenarios(review: ScenarioReview) -> list[str]:
    lines = []
    for team in review.teams:
        if team.shape:
            occurrences = team.followed_shapes.count(team.shape)
            lines.append(
                f"{team.club}, incelenen kadro kayıtlarının {occurrences} tanesinde "
                f"{team.shape} ile başladı. Aynı diziliş olası, ilk 11 henüz doğrulanmadı."
            )
        pieces = []
        for label, values in (
            ("korner", team.corners),
            ("sarı kart", team.cards),
            ("şut", team.shots),
        ):
            if values:
                pieces.append(f"{len(values)} maçta ortalama {mean(values):.1f} {label}")
        if pieces:
            line = f"{team.club} geçmiş maçları · iki takımın maç toplamı: " + ", ".join(pieces)
            lines.append(line.replace(".", ",") + ".")
    if any(team.shape for team in review.teams):
        lines.append(
            "Diziliş ya da kritik oyuncular değişirse önceki maçların karşılaştırma "
            "değeri azalabilir. "
            "Bu ihtimal için olasılıklara bir düzeltme uygulanmadı."
        )
    return lines
