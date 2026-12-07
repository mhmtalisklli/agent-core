"""Versioned context contracts. Descriptive evidence cannot change model weights."""

from collections import defaultdict
from datetime import datetime
from typing import Literal

from pydantic import AwareDatetime, JsonValue

from agentcore.contracts import Contract

FACTOR_VERSION = "football-context-v2"
FACTOR_GROUPS = {
    "statistical": (
        "recent_form",
        "home_away",
        "opponent_strength",
        "scoring",
        "xg",
        "corners",
        "cards",
        "half_performance",
    ),
    "squad": (
        "injuries",
        "suspensions",
        "availability",
        "player_contributions",
        "starting_lineups",
        "rotation",
        "replacement",
        "fatigue",
    ),
    "motivation": (
        "rivalry",
        "championship",
        "relegation",
        "qualification",
        "elimination",
        "manager_pressure",
        "internal_conflict",
    ),
    "fixture": ("competition_context", "registered_squads"),
    "tactical": ("formation", "style", "tactical_change", "manager_change", "style_interaction"),
    "environment": ("referee", "weather", "venue", "rest_days", "travel", "congestion"),
}


class Finding(Contract):
    factor: str
    specialist: str
    source: str | None = None
    observed_at: AwareDatetime | None = None
    status: Literal["verified", "missing"] = "missing"
    value: JsonValue = None


def synthesize(items: list[Finding], cutoff: datetime) -> tuple[list[Finding], list[str]]:
    allowed = {item for values in FACTOR_GROUPS.values() for item in values}
    unique: dict[tuple[str, str | None, datetime | None, str], Finding] = {}
    values: dict[str, set[str]] = defaultdict(set)
    flags = set()
    for item in items:
        supported = item.factor in allowed and (
            item.status == "missing"
            and item.value is None
            or item.status == "verified"
            and item.source
            and item.observed_at
            and item.observed_at <= cutoff
            and item.value is not None
        )
        if not supported:
            flags.add(f"unsupported:{item.factor}")
            continue
        key = (item.factor, item.source, item.observed_at, repr(item.value))
        unique.setdefault(key, item)
        if item.status == "verified":
            values[item.factor].add(repr(item.value))
    flags.update(f"conflict:{factor}" for factor, claims in values.items() if len(claims) > 1)
    return list(unique.values()), sorted(flags)
