"""Persist evaluated factors, their role and the actual fixture-scoped model inputs."""

from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from pydantic import Field

from agentcore.contracts import Contract
from agentcore.domains.football.daily.evidence import Finding
from agentcore.domains.football.daily.math import GOAL_THRESHOLDS, expected_goals, goal_threshold
from agentcore.domains.football.daily.math import categories as goal_categories
from agentcore.domains.football.research.challenger import ResearchModels
from agentcore.domains.football.research.events import (
    REFERENCE,
    FixtureComparison,
    Registry,
    goal_forecast,
)
from agentcore.domains.football.research.factor_engine import FactorVector
from agentcore.domains.football.research.factor_models import MODEL_VERSION, TARGET_GROUP
from agentcore.domains.football.research.features import Feature
from agentcore.domains.football.research.inventory import FACTORS
from agentcore.domains.football.research.models import grid, rates

type State = Literal[
    "verified_available",
    "reliably_derived",
    "historically_estimated",
    "scenario_based",
    "missing_under_investigation",
    "statistically_validated",
    "experimental",
    "evaluated_rejected",
    "not_applicable",
]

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
OBSERVED = {
    "venue": "venue",
    "referee": "referee",
    "squad_depth": "registered_squads",
    "starting_lineup_and_rotation": "starting_lineups",
    "competition_stakes": "competition_context",
}
GOAL_CATEGORIES = (
    "result",
    "home_goals",
    "away_goals",
    "total_goals",
    "both_score",
    "at_least_2_goals",
    "at_least_3_goals",
    "at_least_4_goals",
)
PRODUCTION_INPUTS = ("venue_attack_defence", "competition_strength")
SQUAD_GAPS = {"injuries_suspensions_and_intl_duty", "replacement_and_lineup_effects"}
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


class FactorReview(Contract):
    state: State
    source: str
    feature_keys: tuple[str, ...] = ()
    reason: str | None = None
    context_evidence: str | None = None
    alternative_source: str | None = None
    proxy: str | None = None
    scenario: str | None = None


class CategoryReview(Contract):
    states: dict[str, State]
    production_factor_inputs: tuple[str, ...] = ()
    experiment_features: tuple[str, ...] = ()
    experiment_missing_indicators: tuple[str, ...] = ()
    model: str | None = None
    research_mean: float | None = None
    reference_mean: float | None = None
    dispersion: float = 0.0
    validation: Literal["research_preview", "production_baseline", "abstention"] = "abstention"


class FixtureReview(Contract):
    vector: FactorVector
    factors: dict[str, FactorReview]
    categories: dict[str, CategoryReview]
    dataset: str | None = None
    joint_goals: dict[str, list[float]] = {}
    reconciled_means: dict[str, float] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )


def applicable_category(name: str, tags: str, category: str) -> bool:
    if tags == "all":
        return True
    kinds = set(tags.split("/"))
    group = TARGET_GROUP.get(category)
    if category in GOAL_CATEGORIES:
        kinds_match = {"goals", "result"}
    elif category == "player_performance":
        kinds_match = {"player"}
    else:
        kinds_match = {group or category, "counts"}
    return bool(kinds & (kinds_match | {"all"})) or (
        name == "first_and_second_half" and group == "halves"
    )


def assess(
    feature: Feature,
    vector: FactorVector,
    findings: Sequence[Finding],
    probabilities: bool,
    research: ResearchModels | None,
    kickoff: datetime | None,
) -> FixtureReview:
    facts = {
        finding.factor: finding
        for finding in findings
        if finding.status == "verified" and finding.source
    }
    measured = vector.inputs()
    keys = {
        name: tuple(key for key in measured if key.rsplit(".", 1)[-1] in metrics)
        for name, metrics in FEATURE_KEYS.items()
    }
    scenarios = any(vector.scenarios)
    factors = {}
    category_types = {}
    for name, source, _, _, description, categories in FACTORS:
        reference = facts.get(OBSERVED.get(name, ""))
        available = keys.get(name, ())
        state: State = "missing_under_investigation"
        reason = RULES.get(
            name, "Two comparable earlier observations are required for a rolling feature."
        )
        if reference:
            state = "verified_available"
        elif probabilities and name in PRODUCTION_INPUTS:
            state = "statistically_validated"
        elif name in {"probable_lineups", "replacement_and_lineup_effects"} and scenarios:
            state = "scenario_based"
        elif available:
            state = "reliably_derived" if source == "canonical" else "historically_estimated"
        factors[name] = FactorReview(
            state=state,
            source=source,
            feature_keys=available,
            reason=reason if state in {"missing_under_investigation", "scenario_based"} else None,
            context_evidence=reference.source if reference else None,
            alternative_source=(
                "Football-Data.org squads and native lineup history; no verified eligibility feed"
                if name in SQUAD_GAPS
                or name in {"probable_lineups", "starting_lineup_and_rotation"}
                else "Reviewed canonical and matched provider observations"
            ),
            proxy=description if available or name in SQUAD_GAPS else None,
            scenario="Previously observed formations or rotation as conditional alternatives"
            if scenarios
            and (name in SQUAD_GAPS or name in {"probable_lineups", "formation_matchups"})
            else None,
        )
        category_types[name] = categories
    categories_out = {}
    home, away = rates(feature)
    count_targets = (
        TARGET_GROUP
        if research and research.registry is not None
        else {
            name: group
            for name, group in TARGET_GROUP.items()
            if name
            not in {"home_shots", "away_shots", "home_shots_on_target", "away_shots_on_target"}
        }
    )
    for category in dict.fromkeys((*GOAL_CATEGORIES, *count_targets, "player_performance")):
        fit = (
            research.models.get(category)
            if research and probabilities and kickoff and kickoff > vector.cutoff
            else None
        )
        states = {
            name: fact.state
            if applicable_category(name, category_types[name], category)
            else "not_applicable"
            for name, fact in factors.items()
        }
        model = None
        ref = None
        if fit and research:
            ref = {"home_goals": home, "away_goals": away, "total_goals": home + away}.get(category)
            if ref is None:
                bases = research.references[category]
                ref = bases.get(feature.competition, bases["*"])
            model = fit.predict(measured, feature.competition, ref)
            for name, fact in factors.items():
                if states[name] != "not_applicable" and set(fit.names) & set(fact.feature_keys):
                    states[name] = "experimental"
        production = probabilities and category in GOAL_CATEGORIES
        categories_out[category] = CategoryReview(
            states=states,
            production_factor_inputs=PRODUCTION_INPUTS if production else (),
            experiment_features=tuple(
                name
                for name, weight in zip(fit.names, fit.weights, strict=True)
                if name in measured and (research is None or research.registry is None or weight)
            )
            if fit
            else (),
            experiment_missing_indicators=tuple(
                name
                for name, weight in zip(fit.names, fit.missing, strict=True)
                if name not in measured and weight
            )
            if fit
            else (),
            research_mean=model,
            reference_mean=ref,
            dispersion=fit.dispersion if fit else 0.0,
            model=research.version
            if fit and research
            else "daily-goal-grid-v1"
            if production
            else None,
            validation="research_preview"
            if fit
            else "production_baseline"
            if production
            else "abstention",
        )
    joint = {}
    home_mean = categories_out["home_goals"].research_mean
    away_mean = categories_out["away_goals"].research_mean
    if home_mean is not None and away_mean is not None:
        joint = goal_categories(
            grid(min(4.5, home_mean), min(4.5, away_mean), research.rho if research else 0.0)
        )
        for minimum in GOAL_THRESHOLDS:
            joint[f"at_least_{minimum}_goals"] = list(goal_threshold(joint["total_goals"], minimum))
        linked = [categories_out[name] for name in ("home_goals", "away_goals")]
        input_names = tuple(sorted({key for row in linked for key in row.experiment_features}))
        missing_names = tuple(
            sorted({key for row in linked for key in row.experiment_missing_indicators})
        )
        for name in joint.keys() - {"home_goals", "away_goals", "total_goals"}:
            categories_out[name] = categories_out[name].model_copy(
                update={
                    "experiment_features": input_names,
                    "experiment_missing_indicators": missing_names,
                    "model": research.version if research else MODEL_VERSION,
                    "validation": "research_preview",
                }
            )
    coherent: dict[str, float] = {}
    if joint:
        home_goals, away_goals = (
            expected_goals(joint[name]) for name in ("home_goals", "away_goals")
        )
        coherent.update(
            home_goals=home_goals, away_goals=away_goals, total_goals=home_goals + away_goals
        )
        first = categories_out["first_half_goals"].research_mean
        second = categories_out["second_half_goals"].research_mean
        if first is not None and second is not None and first + second > 0:
            coherent["first_half_goals"] = coherent["total_goals"] * first / (first + second)
            coherent["second_half_goals"] = coherent["total_goals"] - coherent["first_half_goals"]
    total = categories_out["corners"].research_mean
    home_corners = categories_out["home_corners"].research_mean
    away_corners = categories_out["away_corners"].research_mean
    if (
        total is not None
        and home_corners is not None
        and away_corners is not None
        and home_corners + away_corners > 0
    ):
        coherent["corners"] = total
        coherent["home_corners"] = total * home_corners / (home_corners + away_corners)
        coherent["away_corners"] = total - coherent["home_corners"]
    return FixtureReview(
        vector=vector,
        factors=factors,
        categories=categories_out,
        dataset=research.dataset if research else None,
        joint_goals=joint,
        reconciled_means=coherent,
    )


def compare_fixture(
    feature: Feature,
    review: FixtureReview,
    registry: Registry,
    research: ResearchModels | None,
    *,
    shadow: bool,
    approved: bool,
) -> FixtureComparison:
    reference = goal_forecast(REFERENCE, review.vector.cutoff, rates(feature), registry)
    candidate = None
    if (
        research
        and research.registry == registry
        and research.data_cutoff
        and research.data_cutoff <= research.trained_at <= review.vector.cutoff
        and (
            estimated := research.goal_rates(
                review.vector.inputs(), feature.competition, reference.rates
            )
        )
        is not None
    ):
        categories = {
            key: item
            for key, item in review.categories.items()
            if key in {"home_goals", "away_goals"}
        }
        candidate = goal_forecast(
            research.identity(),
            research.data_cutoff,
            estimated,
            registry,
            status="approved" if approved else "shadow" if shadow else "research",
            artifact_record=f"factor-challenger:{research.dataset}",
            rho=research.rho,
            inputs={name: item.experiment_features for name, item in categories.items()},
            missing={name: item.experiment_missing_indicators for name, item in categories.items()},
        )
    return FixtureComparison(
        reference=reference,
        challenger=candidate,
        missing_challenger=None if candidate else "no_versioned_pre_match_goal_artifact",
    )
