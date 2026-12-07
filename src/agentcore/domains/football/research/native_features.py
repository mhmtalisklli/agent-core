"""Normalize the reviewed PitchAPI fields without inferring unavailable facts."""

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from math import isfinite
from typing import Any

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.inventory import whole_stat_rows

NATIVE_STAT = {
    "expected_goals": "xg",
    "expected_goals_set_play": "set_xg",
    "total_shots": "shots",
    "ShotsOnTarget": "on_target",
    "shots_inside_box": "inside_shots",
    "big_chance": "big_chances",
    "BallPossesion": "possession",
    "accurate_crosses": "crosses",
    "clearances": "clearances",
    "blocked_shots": "blocked_shots",
    "shot_blocks": "defensive_blocks",
    "touches_opp_box": "box_touches",
    "long_balls_accurate": "long_balls",
    "aerials_won": "aerials",
    "fouls": "fouls",
    "yellow_cards": "yellows",
    "red_cards": "reds",
    "corners": "corners",
    "opposition_half_passes": "advanced_passes",
    "passes": "passes",
    "keeper_saves": "saves",
    "interceptions": "interceptions",
    "dribbles_succeeded": "dribbles",
    "matchstats.headers.tackles": "tackles",
    "physical_metrics_distance_covered": "distance",
}


@dataclass(frozen=True)
class PlayerLine:
    identifier: str
    minutes: float
    xg: float | None
    xa: float | None
    role: str | None


@dataclass(frozen=True)
class NativeSide:
    stats: dict[str, float] = field(default_factory=dict)
    starters: tuple[str, ...] = ()
    formation: str | None = None
    coach: str | None = None
    players: tuple[PlayerLine, ...] = ()


@dataclass(frozen=True)
class NativeMatch:
    sides: tuple[NativeSide, NativeSide]
    labels: dict[str, int]
    available_at: datetime
    field_times: dict[str, datetime]
    referee: str | None


def numeric(value: Any) -> float | None:
    if isinstance(value, dict):
        if value.get("type") not in {"integer", "double", "fractionWithPercentage"}:
            return None
        value = value.get("value")
    if isinstance(value, str):
        match = re.fullmatch(
            r"\s*(\d+(?:\.\d+)?)\s*(?:%|/\s*\d+\s*)?(?:\(\d+(?:\.\d+)?%\))?\s*", value
        )
        if match is None:
            return None
        value = float(match[1])
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        return None
    return float(value) if value >= 0 else None


def stat_pairs(value: Any) -> dict[str, tuple[float, float]]:
    pairs: dict[str, set[tuple[float, float]]] = defaultdict(set)
    for row in whole_stat_rows(value):
        name = NATIVE_STAT.get(row["key"])
        if (
            name
            and (home := numeric(row.get("home"))) is not None
            and (away := numeric(row.get("away"))) is not None
        ):
            pairs[name].add((home, away))
    return {name: next(iter(values)) for name, values in pairs.items() if len(values) == 1}


def player_lines(value: Any, team: str, starters: Mapping[str, str]) -> tuple[PlayerLine, ...]:
    if not isinstance(value, list):
        return ()
    found: dict[str, list[PlayerLine]] = defaultdict(list)
    for row in value:
        if (
            not isinstance(row, dict)
            or row.get("team_id") != team
            or not isinstance(row.get("player"), dict)
        ):
            continue
        key = row["player"].get("id")
        if not isinstance(key, str) or not re.fullmatch(r"p_[A-Za-z0-9]{6}", key):
            continue
        stat: dict[str, set[float]] = defaultdict(set)
        for group in row.get("stats", []):
            fields = group.get("stats") if isinstance(group, dict) else None
            if not isinstance(fields, dict):
                continue
            for title, cell in fields.items():
                if isinstance(cell, dict) and (count := numeric(cell.get("stat"))) is not None:
                    stat[title].add(count)
        entries = {name: next(iter(values)) for name, values in stat.items() if len(values) == 1}
        minutes = entries.get("Minutes played")
        if minutes is None or not 0 < minutes <= 130:
            continue
        found[key].append(
            PlayerLine(
                key,
                minutes,
                entries.get("Expected goals (xG)"),
                entries.get("Expected assists (xA)"),
                starters.get(key),
            )
        )
    return tuple(rows[0] for key, rows in sorted(found.items()) if len(rows) == 1)


def lineup(value: Any, name: str) -> tuple[dict[str, str], str | None, str | None]:
    if not isinstance(value, dict) or not isinstance(value.get("confirmed"), dict):
        return {}, None, None
    side = value["confirmed"].get(name)
    if not isinstance(side, dict) or side.get("confirmed") is not True:
        return {}, None, None
    starters = {
        item["player_id"]: str(item.get("position_id", ""))
        for item in side.get("starters") or []
        if isinstance(item, dict)
        and isinstance(item.get("player_id"), str)
        and re.fullmatch(r"p_[A-Za-z0-9]{6}", item["player_id"])
    }
    shape = side.get("formation")
    coach = side.get("coach")
    return (
        starters if len(starters) == 11 else {},
        shape if isinstance(shape, str) and re.fullmatch(r"[1-6](?:-[1-6]){2,4}", shape) else None,
        (
            " ".join(coach["name"].casefold().split())
            if isinstance(coach, dict)
            and isinstance(coach.get("name"), str)
            and coach["name"].strip()
            else None
        ),
    )


def event_style(
    events: Any, shots: Any, teams: tuple[str, str], goals: tuple[int, int]
) -> tuple[dict[str, float], dict[str, float]]:
    from agentcore.domains.football.daily.scenarios import regulation_shots
    from agentcore.domains.football.research.hypotheses import minute_states

    if not isinstance(events, dict) or not isinstance(events.get("events"), list):
        return {}, {}
    rows = [
        row
        for row in events["events"]
        if isinstance(row, dict) and row.get("period") in {"FirstHalf", "SecondHalf"}
    ]
    scores = [row for row in rows if row.get("event_type") == "goal"]
    attempts = regulation_shots(shots)
    result = []
    for index, team in enumerate(teams):
        changes = sum(
            row.get("team_id") == team and row.get("event_type") == "substitution" for row in rows
        )
        values = {"substitutions": float(changes)}
        if attempts:
            periods = minute_states(scores, attempts, teams, goals, side=index)
            for state, (minutes, shots_taken) in periods.items():
                if minutes >= 10:
                    values[f"late_{state}_shots"] = 25 * shots_taken / minutes
            own = [shot for shot in attempts if shot.get("team_id") == team]
            for event, name in (
                ("goal", "post_goal_shots"),
                ("redcard", "post_red_shots"),
                ("substitution", "post_sub_shots"),
            ):
                # Count a minute once, even when event windows overlap.
                window_minutes = {
                    at
                    for row in rows
                    if row.get("event_type") == event
                    and row.get("team_id") == team
                    and type(row.get("minute")) is int
                    and 1 <= row["minute"] <= 85
                    for at in range(row["minute"] + 1, row["minute"] + 6)
                }
                if window_minutes:
                    values[name] = (
                        5
                        * sum(shot.get("minute") in window_minutes for shot in own)
                        / len(window_minutes)
                    )
            if own and all(isinstance(shot.get("is_inside_box"), bool) for shot in own):
                values["shot_box_share"] = sum(bool(shot["is_inside_box"]) for shot in own) / len(
                    own
                )
        result.append(values)
    return result[0], result[1]


def normalize(fixture: Fixture, data: Mapping[str, Payload]) -> NativeMatch | None:
    from agentcore.domains.football.daily.advanced import labels

    good = {
        name: evidence
        for name, evidence in data.items()
        if evidence.get("status") == "observed" and evidence.get("phase") == "post_match"
    }
    stats: Any = good.get("stats", {}).get("data")
    details: Any = good.get("detail", {}).get("data")
    source = stats if isinstance(stats, dict) else details
    if not isinstance(source, dict):
        return None
    try:
        teams = str(source["home_team"]["id"]), str(source["away_team"]["id"])
        field_times = {
            name: datetime.fromisoformat(str(evidence["available_at"]))
            for name, evidence in good.items()
        }
    except (TypeError, KeyError, ValueError):
        return None
    if teams[0] == teams[1] or (score := label(fixture)) is None:
        return None
    pairs = stat_pairs(stats)
    lineup_data = good.get("lineups", {}).get("data")
    event_stats = event_style(
        good.get("events", {}).get("data"), good.get("shots", {}).get("data"), teams, score
    )
    sides = []
    for index, name in enumerate(("home", "away")):
        lineup_ids, formation, coach = lineup(lineup_data, name)
        measures = {metric: values[index] for metric, values in pairs.items()}
        measures.update(event_stats[index])
        sides.append(
            NativeSide(
                measures,
                tuple(sorted(lineup_ids)),
                formation,
                coach,
                player_lines(good.get("players", {}).get("data"), teams[index], lineup_ids),
            )
        )
    native_targets = {} if fixture.competition.startswith("uefa_") else labels(stats)
    referee_name = details.get("referee") if isinstance(details, dict) else None
    return NativeMatch(
        (sides[0], sides[1]),
        native_targets,
        max(field_times.values()),
        field_times,
        referee_name.strip().casefold()
        if isinstance(referee_name, str) and referee_name.strip()
        else None,
    )
