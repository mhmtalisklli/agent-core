"""Group physical model inputs under the existing football factor inventory."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from agentcore.contracts import Contract

if TYPE_CHECKING:
    from agentcore.domains.football.research.factor_engine import FactorVector

FEATURE_KEYS = {
    "venue_attack_defence": ("goals", "conceded"),
    "competition_strength": ("points_per_match",),
    "relative_team_strength": ("elo", "opponent_form"),
    "form_window_and_decay": ("form3", "form12"),
    "longitudinal_consistency": ("stability",),
    "first_and_second_half": ("half_one", "half_two"),
    "rest_and_congestion": ("rest",),
    "competition_stakes": ("behind_leader", "remaining"),
    "standings_and_rivalry": ("points_per_match", "behind_leader"),
    "starting_lineup_and_rotation": ("rotation", "continuity"),
    "probable_lineups": ("continuity",),
    "formation_matchups": ("formation_stability",),
    "manager": ("coach_continuity", "coach_change", "coach_formations"),
    "width_and_crossing": (
        "crosses",
        "interaction_crosses_clearances",
        "interaction_crosses_blocks",
    ),
    "defensive_clearances": ("clearances", "interaction_crosses_clearances"),
    "possession": (
        "possession",
        "interaction_strength_possession",
        "interaction_possession_defence",
    ),
    "shots": ("shots", "shots_allowed", "interaction_volume_quality"),
    "shots_on_target": ("on_target",),
    "xg_and_xga": ("xg", "xga", "shot_quality"),
    "goalkeeping": ("saves",),
    "blocked_shots": ("blocked_shots", "defensive_blocks"),
    "box_activity": ("box_touches", "shot_box_share"),
    "key_passes_and_passing_direction": ("advanced_passes", "passes"),
    "dribbles_and_aerial_duels": ("dribbles", "aerials"),
    "set_piece_chance_quality": ("set_xg", "interaction_set_pieces_aerial"),
    "defensive_actions": ("interceptions", "tackles"),
    "fouls_and_discipline": ("fouls", "ref_fouls"),
    "yellow_cards": ("yellows",),
    "red_cards": ("reds", "post_red_shots"),
    "total_and_team_corners": ("corners", "corners_allowed"),
    "score_state_and_penalties": (
        "late_leading_shots",
        "late_trailing_shots",
        "late_level_shots",
        "post_goal_shots",
    ),
    "substitutions": ("substitutions", "post_sub_shots"),
    "player_minutes_and_contributions": ("player_xg90", "player_xa90", "starter_minutes"),
    "squad_depth": ("continuity", "rotation"),
    "referee": ("ref_yellows", "ref_fouls"),
    "physical_workload": ("distance",),
    "replacement_and_lineup_effects": ("player_xg90", "continuity"),
    "previous_fixture_difficulty": ("previous_opponent_elo", "previous_elo_gap"),
    "historical_match_intensity": (
        "prior_shot_activity",
        "prior_aerial_duels",
        "interaction_intensity_rest",
    ),
    "cumulative_player_workload": (
        "played_minutes7",
        "played_minutes14",
        "played_minutes30",
        "matches7",
        "matches14",
        "matches30",
        "interaction_workload_rotation",
    ),
    "extra_time_workload": ("extra_time_minutes",),
    "next_fixture_difficulty": (
        "next_opponent_elo",
        "next_elo_gap",
        "interaction_upcoming_rotation",
    ),
    "next_fixture_importance": ("next_rank_margin", "next_rest_hours"),
    "future_fixture_congestion": ("upcoming_matches7", "upcoming_higher_rated"),
    "cross_competition_schedule": ("past_cross_competition7", "cross_competition_next"),
    "qualification_and_relegation": (
        "points_max",
        "qualification_margin",
        "championship_margin",
        "qualification_swing",
        "relegation_swing",
        "interaction_incentive_shots",
        "interaction_incentive_fouls",
    ),
    "aggregate_and_goal_difference": ("aggregate_deficit", "table_goal_difference"),
}

ADAPTIVE_KEYS = {
    "venue_attack_defence": ("venue_goals", "venue_conceded", "venue_form"),
    "relative_team_strength": ("strength_change", "interaction_style_width_strength"),
    "form_window_and_decay": ("form_change", "venue_form", "interaction_venue_form_opponent"),
    "first_and_second_half": ("first_scored", "first_conceded", "second_scored", "second_conceded"),
    "rest_and_congestion": ("rest_calendar_days", "matches_calendar_7", "matches_calendar_14"),
    "starting_lineup_and_rotation": ("starter_concentration", "interaction_manager_rotation"),
    "formation_matchups": ("interaction_lineup_strength", "interaction_manager_formation"),
    "manager": ("interaction_manager_rotation", "interaction_manager_formation"),
    "width_and_crossing": ("interaction_style_width_strength", "interaction_width_box"),
    "blocked_shots": ("interaction_pressure_blocks",),
    "box_activity": ("interaction_pressure_blocks", "interaction_width_box", "inside_shots"),
    "squad_depth": ("observed_squad_breadth", "interaction_breadth_workload"),
    "cumulative_player_workload": (
        "interaction_breadth_workload",
        "observed_minutes_7",
        "observed_minutes_14",
    ),
    "player_minutes_and_contributions": (
        "interaction_participation_contribution",
        "interaction_participation_attack",
    ),
    "referee": ("interaction_referee_discipline",),
    "yellow_cards": ("interaction_referee_discipline", "yellows_relative"),
    "venue": ("venue_goals", "venue_conceded", "venue_form"),
    "possession": ("possession_relative",),
    "shots": ("big_chances", "inside_shots", "shots_relative"),
    "xg_and_xga": ("xg_relative",),
    "total_and_team_corners": ("corners_relative",),
    "key_passes_and_passing_direction": ("long_balls",),
    "competition_stakes": ("interaction_standing_attack",),
    "standings_and_rivalry": ("interaction_standing_attack",),
}


class DiscoveredFactor(Contract):
    operation: Literal["relative", "interaction", "conditional", "nonlinear"]
    left: str = Field(pattern=r"^(?:(?:home|away|match)\.[a-z][a-z0-9_]*|ref_(?:fouls|yellows))$")
    right: str = Field(pattern=r"^(?:(?:home|away|match)\.[a-z][a-z0-9_]*|ref_(?:fouls|yellows))$")
    threshold: float = Field(default=0, allow_inf_nan=False)
    competitions: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()

    @property
    def identifier(self) -> str:
        spec = f"{self.operation}:{self.left}:{self.right}"
        return sha256(spec.encode()).hexdigest()[:20]

    @property
    def version(self) -> str:
        return sha256(self.model_dump_json().encode()).hexdigest()[:12]

    @property
    def column(self) -> str:
        return f"discovered.{self.identifier}_{self.version}"

    @property
    def definition(self) -> str:
        return {
            "relative": f"{self.left} minus {self.right}",
            "interaction": f"{self.left} multiplied by {self.right}",
            "conditional": f"{self.left} when {self.right} exceeds {self.threshold:g}",
            "nonlinear": f"Squared deviation of {self.left} from {self.threshold:g}",
        }[self.operation]

    def value(self, left: float, right: float) -> float:
        if self.operation == "relative":
            return left - right
        if self.operation == "interaction":
            return left * right
        if self.operation == "conditional":
            return left if right > self.threshold else 0.0
        delta = left - self.threshold
        return delta * delta


def add_discovered(
    vector: FactorVector,
    definitions: Sequence[DiscoveredFactor],
    competition: str,
) -> FactorVector:
    from agentcore.domains.football.research.factor_engine import Measure

    if not definitions:
        return vector
    calculated = {}
    for definition in definitions:
        if definition.competitions and competition not in definition.competitions:
            continue
        left, right = vector.measures.get(definition.left), vector.measures.get(definition.right)
        if left is None or right is None:
            continue
        available = max(left.available_at, right.available_at)
        if vector.mode == "prospective" and available > vector.cutoff:
            continue
        value = definition.value(left.value, right.value)
        if not isfinite(value):
            continue
        calculated[definition.column] = Measure(
            value=value,
            support=min(left.support, right.support),
            available_at=available,
            fixtures=tuple(sorted(set(left.fixtures + right.fixtures))),
        )
    return vector.model_copy(update={"measures": vector.measures | calculated})


def factor_columns(
    adaptive: bool = False,
    discovered: Sequence[DiscoveredFactor] = (),
) -> dict[str, tuple[str, ...]]:
    if not adaptive:
        return FEATURE_KEYS
    columns = {
        name: FEATURE_KEYS.get(name, ()) + ADAPTIVE_KEYS.get(name, ())
        for name in FEATURE_KEYS.keys() | ADAPTIVE_KEYS.keys()
    }
    columns.update(
        {
            f"discovered_{factor.identifier}": (factor.column.split(".", 1)[-1],)
            for factor in discovered
        }
    )
    return columns


def factor_entries(
    discovered: Sequence[DiscoveredFactor] = (),
) -> tuple[tuple[str, str, str, str, str, str], ...]:
    from agentcore.domains.football.research.inventory import FACTORS

    return FACTORS + tuple(
        (
            f"discovered_{factor.identifier}",
            "derived",
            factor.column,
            "experimental",
            factor.definition,
            "/".join(factor.targets),
        )
        for factor in discovered
    )


RULES = {
    "injuries_suspensions_and_intl_duty": "Dated eligibility and full disciplinary data required.",
    "internal_news_manager_changes": "No approved machine-readable source with issue times.",
    "pressing_style_and_line_height": "Pressure or tracking coverage is insufficient.",
    "weather_travel_surface_altitude": "Venue coordinates and issue-time forecasts are missing.",
    "historical_market_comparison": "No approved and free timestamped archive.",
    "possession_and_pressure_over_time": "The momentum series needs a validated pressure mapping.",
    "referee": "Dated referee assignment required before applying referee history.",
    "replacement_and_lineup_effects": "A player absence effect requires a controlled comparison.",
    "travel_workload": "No verified venue coordinates and itinerary observations.",
    "qualification_and_relegation": "Certainty requires verified rules and complete fixtures.",
    "aggregate_and_goal_difference": "Requires a linked prior leg or a complete points table.",
    "next_fixture_difficulty": "Requires a confirmed kickoff and pre-cutoff opponent rating.",
    "next_fixture_importance": "Requires a known next kickoff and complete standings.",
}
