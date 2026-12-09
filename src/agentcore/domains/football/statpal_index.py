"""Index useful fields and distinct source records without exposing raw payloads."""

import re
from collections import defaultdict
from math import isfinite
from typing import Any

from pydantic import JsonValue

from agentcore.contracts import Payload
from agentcore.domains.football.statpal_catalog import dictionary, items, native_id
from agentcore.domains.football.statpal_evidence import comparable_totals

FIELD_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}")


def fields_present(value: Any, found: set[str], prefix: str = "", depth: int = 0) -> None:
    if len(found) >= 256 or depth > 10:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if FIELD_NAME.fullmatch(key):
                fields_present(item, found, f"{prefix}.{key}" if prefix else key, depth + 1)
    elif isinstance(value, list):
        for item in value:
            fields_present(item, found, f"{prefix}[]", depth + 1)
    elif value is not None and value != "" and prefix:
        found.add(prefix)


def present_label(value: object) -> bool:
    if isinstance(value, dict):
        value = value.get("name")
    return isinstance(value, str) and value.strip().casefold() not in {"", "-", "0", "n/a"}


def match_fields(match: dict[str, Any]) -> set[str]:
    details = dictionary(match.get("details"))
    result = set(comparable_totals(details))
    for name, value in {
        "regulation": match.get("regulation_score"),
        "half_time": match.get("half_time"),
        "team_stats": details.get("team_stats"),
        "player_stats": details.get("player_stats"),
        "events": details.get("event_summary"),
        "attendance": details.get("attendance"),
    }.items():
        if value:
            result.add(name)
    referee = dictionary(details.get("match_info")).get("referee")
    if present_label(referee) or present_label(details.get("referee")):
        result.add("referees")
    for side in ("home", "away"):
        coach = dictionary(dictionary(details.get("coaches")).get(side)).get("coach")
        lineup = dictionary(dictionary(details.get("lineups")).get(side))
        if present_label(coach):
            result.add("coaches")
        if present_label(lineup.get("formation")):
            result.add("formations")
    teams = dictionary(details.get("team_stats"))
    expected_goals = [
        dictionary(dictionary(teams.get(side)).get("expected_goals")).get("total")
        for side in ("home", "away")
    ]
    try:
        xg = [float(str(value)) for value in expected_goals]
    except ValueError:
        pass
    else:
        if all(isfinite(value) and value >= 0 for value in xg):
            result.add("match_xg")
    mapping = dictionary(match.get("mapping"))
    result.add("matched" if mapping.get("state") == "matched" else "unresolved")
    return result


def index_observation(scope: str, payload: Payload) -> Payload:
    counts: dict[str, set[str]] = defaultdict(set)
    fields: set[str] = set()
    for match in items(payload.get("matches")):
        identifier = native_id(match.get("provider_match"))
        if identifier is None:
            continue
        for metric in match_fields(match) | {scope}:
            counts[metric].add(identifier)
        details = dictionary(match.get("details"))
        fields_present(details, fields)
    content = payload.get("content")
    if content and scope not in {"fixtures", "stats", "availability"}:
        entity = payload.get("entity") or payload.get("match_id") or payload.get("season")
        if isinstance(entity, str):
            metric = scope
            if scope == "lineups":
                teams = [dictionary(dictionary(content).get(side)) for side in ("home", "away")]
                if all(len(items(team.get("starting_xi"))) == 11 for team in teams):
                    metric = (
                        "confirmed_lineups"
                        if payload.get("kind") == "observed"
                        else "projected_lineups"
                    )
            if scope == "weather":
                forecast = dictionary(dictionary(content).get("forecast"))
                if any(
                    type(forecast.get(key)) in (int, float)
                    for key in (
                        "temp_celsius",
                        "humidity_percent",
                        "wind_kilometers_per_hour",
                    )
                ):
                    metric = "weather_values"
            counts[metric].add(entity)
            if scope == "player" and dictionary(content).get("sidelined_history"):
                counts["sidelined_history"].add(entity)
            if scope in {"team", "player"} and dictionary(content).get("transfers"):
                counts["transfers"].add(entity)
        fields_present(content, fields)
    availability: Payload = {}
    if scope == "availability":
        for group in items(content):
            league = native_id(group.get("id"))
            if league is None:
                continue
            availability[league] = list[JsonValue](
                sorted(
                    {
                        identifier
                        for match in items(group.get("match"))
                        if (identifier := native_id(match.get("main_id")))
                        and any(
                            items(
                                dictionary(dictionary(match.get(side)).get("sidelined")).get(state)
                            )
                            for side in ("home", "away")
                            for state in ("to_miss", "questionable")
                        )
                    }
                )
            )
    return {
        "season": payload.get("season"),
        "records": {metric: list[JsonValue](sorted(ids)) for metric, ids in sorted(counts.items())},
        "fields": list[JsonValue](sorted(fields)),
        "availability": availability,
    }
