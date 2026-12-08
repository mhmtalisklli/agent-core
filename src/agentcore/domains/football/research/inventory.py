"""Local aggregate evidence inventory. Individual source observations stay in PostgreSQL."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import select

from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.pitch_bulk import cached_listings, finished_detail, unique_links
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.store import ResearchRow

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

VERSION = "football-data-utilization-v1"

# Factor, source, measured field, use, interpretation and applicable categories.
FACTORS: tuple[tuple[str, str, str, str, str, str], ...] = (
    (
        "venue_attack_defence",
        "canonical",
        "regulation",
        "production",
        "prior venue goals for and against",
        "goals/result",
    ),
    (
        "competition_strength",
        "canonical",
        "regulation",
        "production",
        "within-competition scoring prior",
        "goals/result",
    ),
    (
        "relative_team_strength",
        "canonical",
        "regulation",
        "experimental/context",
        "prior Elo difference and venue analogue",
        "result/counts",
    ),
    (
        "form_window_and_decay",
        "canonical",
        "regulation",
        "experimental",
        "venue windows 3/6/12 and recency weight",
        "goals/result",
    ),
    (
        "longitudinal_consistency",
        "canonical",
        "regulation",
        "experimental",
        "dispersion and stability by competition",
        "goals/result",
    ),
    (
        "first_and_second_half",
        "canonical",
        "consistent_halftime",
        "experimental",
        "half-time pair and regulation minus half-time",
        "halves",
    ),
    (
        "rest_and_congestion",
        "canonical",
        "finished_with_kickoff",
        "context/experimental",
        "days since a verified earlier kickoff, not fatigue",
        "halves/goals",
    ),
    (
        "competition_stakes",
        "canonical",
        "stage",
        "context_only",
        "recorded stage, no title or relegation inference",
        "result",
    ),
    (
        "standings_and_rivalry",
        "canonical",
        "regulation",
        "derivable_unused",
        "requires rule-aware season and rivalry definitions",
        "result/cards",
    ),
    (
        "starting_lineup_and_rotation",
        "pitchapi",
        "full_lineups",
        "context_only",
        "confirmed XI or historical starters, no inferred availability",
        "all",
    ),
    (
        "probable_lineups",
        "pitchapi",
        "predicted_lineups",
        "context_only",
        "provider estimate separate from confirmed team selection",
        "all",
    ),
    (
        "formation_matchups",
        "pitchapi",
        "formations",
        "context_only",
        "recorded historical formations, not team style",
        "shots/corners/goals",
    ),
    (
        "manager",
        "pitchapi",
        "coaches",
        "collected_unused",
        "lineup coach fields require independent identity and change dates",
        "all",
    ),
    (
        "width_and_crossing",
        "pitchapi",
        "stat:accurate_crosses",
        "experimental",
        "completed crosses are a narrower measure than width",
        "corners/shots",
    ),
    (
        "defensive_clearances",
        "pitchapi",
        "stat:clearances",
        "experimental",
        "native clearance counts",
        "corners",
    ),
    (
        "possession",
        "pitchapi",
        "stat:BallPossesion",
        "collected_unused",
        "match percentage, not ball-in-play or score-state possession",
        "goals/shots",
    ),
    (
        "shots",
        "pitchapi",
        "stat:total_shots",
        "experimental/context",
        "native regulation-league count and lagged shot volume",
        "shots/goals",
    ),
    (
        "shots_on_target",
        "pitchapi",
        "stat:ShotsOnTarget",
        "experimental/context",
        "native on-target definition",
        "shots",
    ),
    (
        "xg_and_xga",
        "pitchapi",
        "shot_xg",
        "context_only",
        "sum native xG over distinct historical shots; opponent sum is xGA",
        "goals/shots",
    ),
    (
        "goalkeeping",
        "pitchapi",
        "stat:keeper_saves",
        "collected_unused",
        "native saves, xGOT separate definition",
        "goals/shots",
    ),
    (
        "blocked_shots",
        "pitchapi",
        "stat:blocked_shots",
        "collected_unused",
        "native coded shots, not blocked crosses",
        "corners/shots",
    ),
    (
        "box_activity",
        "pitchapi",
        "stat:touches_opp_box",
        "collected_unused",
        "opponent box touches, no count of entering the box",
        "shots/goals",
    ),
    (
        "key_passes_and_passing_direction",
        "pitchapi",
        "stat:opposition_half_passes",
        "collected_unused",
        "half-specific passes are a partial proxy; event-level network coverage separate",
        "shots/goals",
    ),
    (
        "dribbles_and_aerial_duels",
        "pitchapi",
        "stat:dribbles_succeeded",
        "collected_unused",
        "dribbles succeeded and separate aerial-win native states",
        "shots/corners",
    ),
    (
        "set_piece_chance_quality",
        "pitchapi",
        "stat:expected_goals_set_play",
        "collected_unused",
        "provider goal expectancy from set play",
        "goals",
    ),
    (
        "defensive_actions",
        "pitchapi",
        "stat:interceptions",
        "collected_unused",
        "interceptions, tackles, blocks and aerials are distinct",
        "shots/corners",
    ),
    (
        "fouls_and_discipline",
        "pitchapi",
        "stat:fouls",
        "collected_unused",
        "referee and team context needed",
        "cards",
    ),
    (
        "yellow_cards",
        "pitchapi",
        "stat:yellow_cards",
        "experimental/context",
        "native regulation league count",
        "cards",
    ),
    (
        "red_cards",
        "pitchapi",
        "stat:red_cards",
        "experimental",
        "rare event, including observed zeros only",
        "cards",
    ),
    (
        "total_and_team_corners",
        "pitchapi",
        "stat:corners",
        "experimental/context",
        "native side pair; sum for total",
        "corners",
    ),
    (
        "score_state_and_penalties",
        "pitchapi",
        "events",
        "experimental",
        "goals and score timeline; no same-match pregame feature",
        "goals/cards",
    ),
    (
        "substitutions",
        "pitchapi",
        "event:substitution",
        "collected_unused",
        "native event and timing; formation changes require more evidence",
        "player/goals",
    ),
    (
        "possession_and_pressure_over_time",
        "pitchapi",
        "momentum",
        "collected_unused",
        "native series requires known definition and observation coverage",
        "shots/corners",
    ),
    (
        "player_minutes_and_contributions",
        "pitchapi",
        "players",
        "collected_unused",
        "provider-native lines; no intervention effect inferred",
        "player/goals",
    ),
    (
        "squad_depth",
        "local",
        "squad_snapshots",
        "context_only",
        "registered players and historical selection; depth quality unresolved",
        "player/goals",
    ),
    (
        "referee",
        "pitchapi",
        "referee",
        "context_only",
        "assignment name, no verified causal referee effect",
        "cards",
    ),
    (
        "venue",
        "pitchapi",
        "stadium",
        "context_only",
        "venue name only; surface and altitude unavailable",
        "all",
    ),
    (
        "physical_workload",
        "pitchapi",
        "stat:physical_metrics_distance_covered",
        "collected_unused",
        "match-level distance; incomplete and no fatigue inference",
        "all",
    ),
    (
        "injuries_suspensions_and_intl_duty",
        "unavailable",
        "",
        "blocked",
        "no approved timestamped availability source",
        "all",
    ),
    (
        "replacement_and_lineup_effects",
        "unavailable",
        "",
        "blocked",
        "no availability history and confounder-adjusted effect",
        "player/all",
    ),
    (
        "pressing_style_and_line_height",
        "unavailable",
        "",
        "blocked",
        "no licensed and calibrated tracking representation",
        "shots/corners",
    ),
    (
        "internal_news_manager_changes",
        "unavailable",
        "",
        "blocked",
        "no verified machine-readable publication feed",
        "all",
    ),
    (
        "weather_travel_surface_altitude",
        "unavailable",
        "",
        "blocked",
        "no timestamped and verified enrichment",
        "all",
    ),
    (
        "historical_market_comparison",
        "unavailable",
        "",
        "blocked",
        "no permitted timestamped historical archive",
        "result/goals",
    ),
)


FACTORS += (
    (
        "previous_fixture_difficulty",
        "canonical",
        "regulation",
        "experimental",
        "pre-match opponent Elo and relative difficulty",
        "all",
    ),
    (
        "historical_match_intensity",
        "pitchapi",
        "stats",
        "experimental",
        "observed shots on both sides and aerial duels as separate intensity proxies",
        "goals/shots/cards/corners/halves",
    ),
    (
        "cumulative_player_workload",
        "pitchapi",
        "players",
        "experimental",
        "observed player-minutes and dated matches over 7, 14 and 30 days",
        "all",
    ),
    (
        "extra_time_workload",
        "canonical",
        "regulation",
        "experimental",
        "extra time only when separately recorded",
        "all",
    ),
    (
        "travel_workload",
        "local",
        "venue_coordinates",
        "blocked",
        "measured geography and itinerary evidence required",
        "all",
    ),
    (
        "next_fixture_difficulty",
        "canonical",
        "dated_kickoff",
        "experimental",
        "verified future fixtures and opponent Elo at analysis cutoff",
        "all",
    ),
    (
        "next_fixture_importance",
        "canonical",
        "stage",
        "experimental/context",
        "current rules bounds and rest until next fixture",
        "all",
    ),
    (
        "future_fixture_congestion",
        "canonical",
        "dated_kickoff",
        "experimental",
        "known seven day calendar and higher-rated opponents",
        "all",
    ),
    (
        "cross_competition_schedule",
        "canonical",
        "dated_kickoff",
        "experimental",
        "identified fixtures across competitions",
        "all",
    ),
    (
        "qualification_and_relegation",
        "canonical",
        "regulation",
        "experimental/context",
        "versioned conservative W/D/L reachable rank scenarios",
        "all",
    ),
    (
        "aggregate_and_goal_difference",
        "canonical",
        "stage",
        "experimental/context",
        "verified first-leg aggregate and conditional goal difference",
        "all",
    ),
)


def whole_stat_rows(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, dict) or not isinstance(data.get("periods"), list):
        return []
    return [
        item
        for period in data["periods"]
        if period.get("period") == "All"
        for group in period.get("groups", [])
        for item in group.get("items", [])
        if isinstance(item, dict) and isinstance(item.get("key"), str)
    ]


def usable_stats(data: Any) -> set[str]:
    """Measure nonempty native side pairs. Statistical extraction has stricter semantics."""
    return {
        f"stat:{item['key']}"
        for item in whole_stat_rows(data)
        if all(
            str(item.get(side, "")).strip().lower() not in {"", "-", "none", "null", "n/a"}
            for side in ("home", "away")
        )
    }


def coverage_fields(field: str, data: Any) -> set[str]:
    found = {field}
    if field == "stats":
        found |= usable_stats(data)
    elif field == "events" and isinstance(data, dict):
        found |= {
            f"event:{item['event_type']}"
            for item in data.get("events", [])
            if item.get("event_type")
        }
    elif field == "detail" and isinstance(data, dict):
        found |= {
            key
            for key in ("referee", "stadium")
            if isinstance(data.get(key), str) and data[key].strip()
        }
    elif field == "lineups" and isinstance(data, dict):
        confirmed = data.get("confirmed", {})
        sides = [confirmed.get(side, {}) for side in ("home", "away")]
        if all(len(side.get("starters", [])) == 11 for side in sides):
            found.add("full_lineups")
        if all(side.get("formation") for side in sides):
            found.add("formations")
        if all(isinstance(side.get("coach"), dict) and side["coach"].get("name") for side in sides):
            found.add("coaches")
        if data.get("predicted"):
            found.add("predicted_lineups")
    elif field == "shots" and isinstance(data, dict):
        if any(
            type(shot.get("expected_goals")) in (int, float) and 0 <= shot["expected_goals"] <= 1
            for period in data.get("periods", [])
            for shot in period.get("shots", [])
        ):
            found.add("shot_xg")
    return found


def inventory(
    football: "FootballService", groups: Mapping[str, list[Fixture]], now: datetime
) -> dict[str, Any]:
    canonical = {identity(item): item for fixtures in groups.values() for item in fixtures}
    scopes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    pairs: Counter[tuple[str, str, str, str, str]] = Counter()
    for item in canonical.values():
        scope = scopes[item.competition, item.season]
        pairs[
            item.competition, item.season, item.source_date.isoformat(), item.home.id, item.away.id
        ] += 1
        scope["fixtures"] += 1
        scope[f"source:{item.source.provider}"] += 1
        scope["dated_kickoff"] += item.kickoff is not None
        scope["finished"] += item.status == "finished"
        scope["finished_with_kickoff"] += item.kickoff is not None and item.status == "finished"
        scope["source_publication_time"] += item.source.published_at is not None
        scope["stage"] += bool(item.stage)
        if (regulation := label(item)) is not None:
            scope["regulation"] += 1
            if item.result and (half := item.result.half_time) is not None:
                scope["consistent_halftime"] += all(
                    0 <= h <= g for h, g in zip(half, regulation, strict=True)
                )
    listings = cached_listings(football, now)
    links = unique_links(listings.values())
    coverage: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    history_counts: Counter[str] = Counter()
    player_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    with football.repository.sessions() as db:
        query = (
            select(ResearchRow)
            .where(
                ResearchRow.kind.in_(("pitch_detail", "squad_snapshot", "pitch_player_map")),
                ResearchRow.created_at <= now,
            )
            .order_by(ResearchRow.created_at.desc())
            .execution_options(yield_per=100)
        )
        seen = set()
        for row in db.scalars(query):
            history_counts[row.kind] += 1
            if row.kind != "pitch_detail":
                continue
            data = row.data
            league, season, field, match = (
                str(data.get(name)) for name in ("competition", "season", "field", "match")
            )
            checkpoint = match, field, str(data.get("fixture_state"))
            if checkpoint in seen:
                continue
            seen.add(checkpoint)
            if data.get("status") != "observed":
                continue
            fields = coverage_fields(field, data.get("data"))
            canonical_match = canonical.get(links.get(match, ""))
            completed = finished_detail(data.get("fixture_state"), row.created_at)
            for reported in fields:
                coverage[league, season, "source", reported].add(match)
                if canonical_match is None or (league, season) != (
                    canonical_match.competition,
                    canonical_match.season,
                ):
                    continue
                if completed and canonical_match.status == "finished":
                    coverage[league, season, "canonical_finished", reported].add(match)
                if (
                    canonical_match.kickoff
                    and row.created_at < canonical_match.kickoff
                    and not completed
                ):
                    coverage[league, season, "before_kickoff", reported].add(match)
            players = data.get("data")
            if field == "players" and isinstance(players, list):
                for entry in players:
                    player = entry.get("player") if isinstance(entry, dict) else None
                    if isinstance(player, dict) and isinstance(pid := player.get("id"), str):
                        player_ids[league, season].add(pid)
    result: dict[str, dict[str, Any]] = {}
    for league, season in sorted(scopes.keys() | listings.keys()):
        listing = listings.get((league, season), {})
        mapping = listing.get("mapping")
        mapping = mapping if isinstance(mapping, dict) else {}
        source_results: dict[str, dict[str, int]] = defaultdict(dict)
        for (comp, year, mode, field), matches in coverage.items():
            if (comp, year) == (league, season):
                source_results[mode][field] = len(matches)
        result[f"{league}:{season}"] = {
            **scopes[league, season],
            "possible_canonical_duplicates_different_stage": sum(
                count for key, count in pairs.items() if key[:2] == (league, season) and count > 1
            ),
            "pitch_mapping": dict(
                Counter(str(v.get("status")) for v in mapping.values() if isinstance(v, dict))
            ),
            "pitch_unique_mappings": sum(mid in links for mid in mapping),
            "pitch_players_distinct_provider_ids": len(player_ids[league, season]),
            "pitch": dict(source_results),
        }
    factor_rows = []
    for factor, source, field, use, definition, categories in FACTORS:
        if source == "pitchapi":
            n = sum(
                row["pitch"].get("canonical_finished", {}).get(field, 0) for row in result.values()
            )
        elif source == "canonical":
            n = sum(row.get(field, 0) for row in result.values())
        else:
            n = history_counts[field.removesuffix("s")] if source == "local" else 0
        factor_rows.append(
            {
                "factor": factor,
                "source": source,
                "field": field,
                "historical_support": n,
                "use": use,
                "definition": definition,
                "categories": categories,
                "missing": "leave missing; abstain if the model requires the field",
                "available_at": "local retrieval; keep any separate verified publication timestamp",
            }
        )
    return {
        "version": VERSION,
        "as_of": now.isoformat(),
        "competitions": list(groups),
        "canonical_fixtures": len(canonical),
        "data_records": dict(history_counts),
        "competition_seasons": result,
        "factors": factor_rows,
        "quota_requests_utc_day": football.repository.usage(),
        "quota_pitchapi_local_limit": football.repository.pitch_limit,
    }
