"""Reproducible observational research on matched event and pregame feature data."""

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from hashlib import sha256
from itertools import groupby
from statistics import mean
from typing import Any

from sqlalchemy import func, select

from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.advanced import (
    Example,
    estimate,
    fit,
    integer_stats,
    nll,
    partition,
)
from agentcore.domains.football.daily.scenarios import regulation_shots
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.goal_audit import dataset_sha
from agentcore.domains.football.research.inventory import whole_stat_rows
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import paired_week_interval
from agentcore.domains.football.services import FootballService

VERSION = "football-hypotheses-v1"


def study_hypotheses(
    football: FootballService, groups: Mapping[str, list[Fixture]], now: datetime
) -> dict[str, Any]:
    with football.repository.sessions() as db:
        detail = db.execute(
            select(func.count(), func.max(ResearchRow.created_at)).where(
                ResearchRow.kind == "pitch_detail",
                ResearchRow.created_at <= now,
                ResearchRow.data["field"].astext.in_(("stats", "events", "shots")),
            )
        ).one()
        listing_version = db.scalar(
            select(func.max(ResearchRow.created_at)).where(
                ResearchRow.kind == "pitch_listing",
                ResearchRow.created_at <= now,
            )
        )
        signature = sha256(
            f"{VERSION}:{dataset_sha(groups)}:{detail}:{listing_version}".encode()
        ).hexdigest()
        key = f"football-hypotheses:{signature}"
        if saved := db.get(ResearchRow, key):
            return saved.data
    result = evaluate_hypotheses(football, groups, now)
    result["dataset_sha256"] = signature
    with football.repository.sessions.begin() as db:
        ResearchStore.put(db, key, "historical_hypotheses", result, now)
    return result


def minute_states(
    goal_events: list[Any],
    shots: list[Any],
    teams: tuple[str, str],
    final: tuple[int, int],
    *,
    side: int | None = None,
) -> dict[str, tuple[int, int]]:
    """Count attempts by the shooter's preceding regulation score state, excluding goal minutes."""
    goals: dict[int, int] = {}
    for event in goal_events:
        minute = event.get("minute")
        if (
            type(minute) is not int
            or not 1 <= minute <= 90
            or minute in goals
            or event.get("team_id") not in teams
            or event.get("is_own_goal") is not False
            or (event.get("minute_added") not in {0, None} and minute not in (45, 90))
        ):
            return {}
        goals[minute] = teams.index(event["team_id"])
    if tuple(sum(side == i for side in goals.values()) for i in range(2)) != final:
        return {}
    attempts: dict[int, list[int]] = defaultdict(list)
    seen = set()
    for shot in shots:
        mark, team, minute = (shot.get(name) for name in ("id", "team_id", "minute"))
        if (
            not isinstance(mark, str)
            or mark in seen
            or team not in teams
            or type(minute) is not int
        ):
            return {}
        seen.add(mark)
        if 1 <= minute <= 90:
            attempts[minute].append(teams.index(team))
    score = [0, 0]
    result: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for minute in range(1, 91):
        if minute in goals:
            score[goals[minute]] += 1
            continue
        # Compare the same game interval. Substitutions and red cards remain confounders.
        if 61 <= minute <= 85:
            for team, goals_for in enumerate(score):
                if side is not None and team != side:
                    continue
                lead = goals_for - score[1 - team]
                state = "leading" if lead > 0 else "trailing" if lead < 0 else "level"
                result[state][0] += 1
                result[state][1] += attempts[minute].count(team)
    return {key: (values[0], values[1]) for key, values in result.items()}


def measure(rows: list[Example]) -> dict[str, Any]:
    train, validation, test = partition(rows)
    counts = {"train": len(train), "validation": len(validation), "test": len(test)}
    if len(train) < 60 or min(len(validation), len(test)) < 30:
        return {**counts, "decision": "insufficient_temporal_support"}
    baseline = max(0.01, mean(row.target for row in train))
    ref = fit(
        [Example(row.day, row.league, row.features[:-1], row.target) for row in train],
        baseline,
        0.2,
    )
    model = fit(train, baseline, 0.2)

    def difference(rows: Sequence[Example]) -> list[tuple[date, float]]:
        return [
            (
                row.day,
                nll(row.target, estimate(row.features, model))
                - nll(row.target, estimate(row.features[:-1], ref)),
            )
            for row in rows
        ]

    val = mean(value for _, value in difference(validation))
    final = difference(test)
    interval = paired_week_interval(final)
    return {
        **counts,
        "test_start": test[0].day.isoformat(),
        "test_end": test[-1].day.isoformat(),
        "validation_delta_log_loss": val,
        "test_delta_log_loss": mean(value for _, value in final),
        "test_paired_week_interval": interval,
        "interaction_coefficient": model[-1],
        "test_leagues": {
            league: sum(row.league == league for row in test)
            for league in sorted({row.league for row in test})
        },
        "decision": "supported_for_replication"
        if val < 0 and interval and interval[1] < 0
        else "not_replicated",
    }


def evaluate_hypotheses(
    football: FootballService,
    groups: Mapping[str, list[Fixture]],
    now: datetime,
) -> dict[str, Any]:
    fixtures = sorted(
        (
            item
            for league, group in groups.items()
            if not league.startswith("uefa_")
            for item in group
            if label(item) is not None
        ),
        key=lambda item: (item.source_date, identity(item)),
    )
    evidence = match_evidence_many(
        football, {identity(item) for item in fixtures}, now, fields=("stats", "events", "shots")
    )
    interactions: dict[str, list[Example]] = defaultdict(list)
    saved: dict[tuple[str, str], deque[tuple[float, float, float, float]]] = defaultdict(
        lambda: deque(maxlen=5)
    )
    chronology: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    event_matches: dict[str, int] = defaultdict(int)
    for _, day in groupby(fixtures, key=lambda row: row.source_date):
        updates = []
        for item in day:
            native = evidence.get(identity(item), {})
            stats = native.get("stats", {})
            if stats.get("phase") != "post_match" or stats.get("status") != "observed":
                continue
            raw: Any = stats.get("data")
            integers = integer_stats(raw)
            pairs = {}
            for key in ("accurate_crosses", "expected_goals"):
                selected = [
                    tuple(
                        str(entry.get(side, "")).split(" ")[0].rstrip("%")
                        for side in ("home", "away")
                    )
                    for entry in whole_stat_rows(raw)
                    if entry["key"] == key
                ]
                try:
                    values = {tuple(float(value) for value in pair) for pair in selected}
                except ValueError:
                    continue
                if len(values) == 1:
                    pairs[key] = next(iter(values))
            if {"clearances", "total_shots"} - integers.keys() or {
                "accurate_crosses",
                "expected_goals",
            } - pairs.keys():
                continue
            outcome = label(item)
            assert outcome is not None
            clubs = [(item.competition, item.home.id), (item.competition, item.away.id)]
            context = [saved[key] for key in clubs]
            if min(map(len, context)) >= 3:
                home, away = [tuple(mean(v) for v in zip(*side, strict=True)) for side in context]
                hx, hc, hs, hq = home
                ax, ac, aws, aq = away
                # Compare an interaction against the same two main effects, within league.
                leagues = tuple(sorted(groups))
                league = tuple(float(key == item.competition) for key in leagues[1:])
                if "corners" in integers:
                    interactions["prior_crosses_by_opponent_clearances"].append(
                        Example(
                            item.source_date,
                            item.competition,
                            (
                                1.0,
                                (hx + ax) / 20,
                                (hc + ac) / 70,
                                *league,
                                (hx * ac + ax * hc) / 700,
                            ),
                            sum(integers["corners"]),
                        )
                    )
                interactions["prior_shot_volume_by_chance_quality"].append(
                    Example(
                        item.source_date,
                        item.competition,
                        (1.0, (hs + aws) / 30, (hq + aq) / 0.25, *league, (hs * hq + aws * aq) / 4),
                        sum(outcome),
                    )
                )
            for i, club in enumerate(clubs):
                volume = integers["total_shots"][i]
                xg = pairs["expected_goals"][i]
                crosses = pairs["accurate_crosses"][i]
                if 0 <= crosses <= 100 and 0 < volume and 0 <= xg <= volume:
                    updates.append(
                        (
                            club,
                            (crosses, float(integers["clearances"][i]), float(volume), xg / volume),
                        )
                    )
            events: Any = native.get("events", {}).get("data")
            shots_data: Any = native.get("shots", {}).get("data")
            if isinstance(events, dict) and (shots := regulation_shots(shots_data)) is not None:
                goals = [
                    event
                    for event in events.get("events", [])
                    if event.get("event_type") == "goal"
                    and event.get("period") in {"FirstHalf", "SecondHalf"}
                ]
                teams = (raw["home_team"]["id"], raw["away_team"]["id"])
                if any(
                    sum(shot.get("team_id") == team for shot in shots) != count
                    for team, count in zip(teams, integers["total_shots"], strict=True)
                ):
                    continue
                states = minute_states(goals, shots, teams, outcome)
                if states:
                    for key in ("overall", f"{item.competition}:{item.season}"):
                        event_matches[key] += 1
                        for state, (minutes, count) in states.items():
                            chronology[key][state][0] += minutes
                            chronology[key][state][1] += count
        for club, item_values in updates:
            saved[club].append(item_values)
    return {
        "version": VERSION,
        "mode": "retrospective_observational_only",
        "interactions": {key: measure(rows) for key, rows in interactions.items()},
        "score_state_61_to_85": {
            key: {
                "consistent_matches": event_matches[key],
                "states": {
                    state: {
                        "team_minutes": mins,
                        "shots": shots,
                        "shots_per_25_team_minutes": 25 * shots / mins,
                    }
                    for state, (mins, shots) in states.items()
                    if mins
                },
            }
            for key, states in chronology.items()
        },
    }
