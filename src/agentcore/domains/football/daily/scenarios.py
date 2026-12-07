"""Timestamp-bounded historical evidence and qualitative pre-match scenarios."""

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from statistics import mean
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from pydantic import Field

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import label

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService


class ComparableMatch(Contract):
    fixture: str
    opponent: str
    goal_difference: int
    elo_gap: float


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
    shots_on_target: tuple[int, ...] = ()
    xg_for: tuple[float, ...] = ()
    xg_against: tuple[float, ...] = ()
    starting_frequency: dict[str, int] = Field(default_factory=dict)
    analogues: tuple[ComparableMatch, ...] = ()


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
    analogues: tuple[ComparableMatch, ...] = (),
) -> TeamHistory:
    # Reuse the count experiment's field definitions without a second mapping.
    from agentcore.domains.football.daily.advanced import labels

    by_fixture = {}
    starts: Counter[str] = Counter()
    xg_for, xg_against = [], []
    counts: dict[str, list[int]] = {
        "corners": [],
        "yellow_cards": [],
        "shots": [],
        "shots_on_target": [],
    }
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
        if isinstance(context, dict) and lineup.get("status") == "observed":
            names = context.get("starters")
            if isinstance(names, list) and len(names) == 11:
                roster = set()
                for entry in names:
                    if isinstance(entry, dict) and isinstance(key := entry.get("player_id"), str):
                        roster.add(key)
                if len(roster) == 11:
                    starts.update(roster)
        stats = match.get("stats", {})
        if stats.get("status") == "observed" and not row.competition.startswith("uefa_"):
            for category, value in labels(stats.get("data")).items():
                if category in counts:
                    counts[category].append(value)
            stat_data = stats.get("data")
            source_team = stat_data.get(f"{side}_team") if isinstance(stat_data, dict) else None
            team_id = source_team.get("id") if isinstance(source_team, dict) else None
            shot_record = match.get("shots", {})
            if isinstance(team_id, str) and shot_record.get("status") == "observed":
                xg = shot_map_xg(shot_record.get("data"), team_id)
                if xg is not None:
                    xg_for.append(xg[0])
                    xg_against.append(xg[1])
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
        shots_on_target=tuple(counts["shots_on_target"]),
        xg_for=tuple(xg_for),
        xg_against=tuple(xg_against),
        starting_frequency=dict(starts),
        analogues=analogues,
    )


def regulation_shots(payload: Any) -> list[dict[str, Any]] | None:
    """PitchAPI shot maps segment regulation into two native periods."""
    if not isinstance(payload, dict) or not isinstance(payload.get("periods"), list):
        return None
    halves: dict[str, list[dict[str, Any]]] = {}
    for period in payload["periods"]:
        name = period.get("period") if isinstance(period, dict) else None
        if name not in {"FirstHalf", "SecondHalf"}:
            continue
        rows = period.get("shots")
        if (
            name in halves
            or not isinstance(rows, list)
            or not all(isinstance(row, dict) for row in rows)
        ):
            return None
        halves[name] = rows
    return halves["FirstHalf"] + halves["SecondHalf"] if len(halves) == 2 else None


def shot_map_xg(payload: Any, team: str) -> tuple[float, float] | None:
    """Sum distinct regulation shots with a numeric xG and verified team side."""
    shots = regulation_shots(payload)
    if not shots:
        return None
    groups: dict[str, list[float]] = {}
    seen = set()
    for shot in shots:
        expected, shooter, key = (shot.get(name) for name in ("expected_goals", "team_id", "id"))
        if (
            not isinstance(expected, (int, float))
            or isinstance(expected, bool)
            or not 0 <= expected <= 1
            or not isinstance(shooter, str)
            or not isinstance(key, str)
            or key in seen
        ):
            return None
        seen.add(key)
        groups.setdefault(shooter, []).append(expected)
    if len(groups) != 2 or team not in groups:
        return None
    return round(sum(groups.pop(team)), 3), round(sum(next(iter(groups.values()))), 3)


def similar_matches(
    history: Sequence[Fixture],
    target: Fixture,
    home: bool,
    cutoff: datetime,
    strength: Mapping[str, float],
    target_gap: float,
) -> tuple[ComparableMatch, ...]:
    club = target.home.id if home else target.away.id
    results = []
    for match in history:
        key = identity(match)
        if (
            key not in strength
            or match.kickoff is None
            or not cutoff - timedelta(days=540) <= match.kickoff < cutoff
            or not observed_before(match, cutoff)
            or (match.home.id if home else match.away.id) != club
            or abs(strength[key] - target_gap) > 100
            or (goals := label(match)) is None
        ):
            continue
        results.append(
            ComparableMatch(
                fixture=key,
                opponent=match.away.name if home else match.home.name,
                goal_difference=(goals[0] - goals[1]) * (1 if home else -1),
                elo_gap=round(strength[key] * (1 if home else -1), 1),
            )
        )
    signed_gap = target_gap * (1 if home else -1)
    return tuple(sorted(results, key=lambda row: (abs(row.elo_gap - signed_gap), row.fixture))[:3])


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
    strength: Mapping[str, Mapping[str, float]] | None = None,
    upcoming_gaps: Mapping[str, float] | None = None,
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
        fields=("stats", "lineups", "shots"),
    )
    associations = {
        league: rest_association(grouped[league], cutoff)
        for league in {item.competition for item in candidates}
    }
    result = {}
    for item in candidates:
        key = identity(item)
        home, away = histories[key]
        home_comparison, away_comparison = (
            tuple(
                similar_matches(
                    grouped[item.competition],
                    item,
                    home_side,
                    cutoff,
                    strength.get(item.competition, {}),
                    upcoming_gaps[key],
                )
                for home_side in (True, False)
            )
            if strength and upcoming_gaps and key in upcoming_gaps
            else ((), ())
        )
        result[key] = ScenarioReview(
            teams=(
                team_history(item.home.id, item.home.name, home, details, home_comparison),
                team_history(item.away.id, item.away.name, away, details, away_comparison),
            ),
            association=associations[item.competition],
        )
    return result


def render_scenarios(review: ScenarioReview) -> list[str]:
    lines = []
    for team in review.teams:
        if team.analogues:
            wins = sum(row.goal_difference > 0 for row in team.analogues)
            lines.append(
                f"{team.club}, benzer rakip gücündeki {len(team.analogues)} maçın "
                f"{wins} tanesini kazandı. Örneklem küçük."
            )
        if team.xg_for:
            own = f"{mean(team.xg_for):.2f}".replace(".", ",")
            opposing = f"{mean(team.xg_against):.2f}".replace(".", ",")
            lines.append(
                f"{team.club} · şut haritası olan {len(team.xg_for)} geçmiş maçta "
                f"gol beklentisi ortalaması {own}, rakiplerinin ortalaması {opposing}."
            )
        if team.shape:
            occurrences = team.followed_shapes.count(team.shape)
            lines.append(
                f"{team.club}, incelenen kadro kayıtlarının {occurrences} tanesinde "
                f"{team.shape} ile başladı. Aynı diziliş olası, ilk 11 henüz doğrulanmadı."
            )
        pieces = []
        for name, values in (
            ("korner", team.corners),
            ("sarı kart", team.cards),
            ("şut", team.shots),
        ):
            if values:
                pieces.append(f"{len(values)} maçta ortalama {mean(values):.1f} {name}")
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
