"""Actual acquisition coverage derived from retention-scoped index records."""

from collections import Counter, defaultdict
from datetime import datetime

from pydantic import JsonValue
from sqlalchemy import Select, func, select, text
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.statpal_acquisition import (
    CHECKPOINT,
    SEASON_SOURCES,
    acquisition_plan,
    ready,
)
from agentcore.domains.football.statpal_catalog import Catalog, dictionary
from agentcore.domains.football.statpal_scope import SeasonScope, canonical_season
from agentcore.domains.football.statpal_store import StatPalObservationRow, retained

RESEARCH_INPUTS: dict[str, tuple[str, ...]] = {
    "absence_replacement": (
        "availability",
        "sidelined_history",
        "confirmed_lineups",
        "player_stats",
    ),
    "squad_depth": ("team", "confirmed_lineups", "player_stats"),
    "referee_discipline": ("referees", "yellow_cards"),
    "tactical_matchup": ("formations", "shots"),
    "manager_change": ("coach", "coaches"),
    "workload": ("fixtures", "player_stats"),
    "competition_incentives": ("standings", "fixtures"),
    "home_advantage": ("regulation", "attendance"),
    "moves_and_contributions": ("transfers", "player_stats"),
}


def identifiers(value: object) -> set[str]:
    return {item for item in value if isinstance(item, str)} if isinstance(value, list) else set()


def progress(
    db: Session,
    now: datetime,
    seasons: SeasonScope,
    competitions: tuple[str, ...],
    catalog: Catalog | None,
) -> Payload:
    storage = StatPalObservationRow
    observations = db.execute(
        select(storage.competition, storage.scope, storage.summary)
        .where(retained(now))
        .execution_options(yield_per=250)
    )
    records: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    fields: Counter[str] = Counter()
    league_ids = {row.statpal_id: row.competition for row in catalog.leagues} if catalog else {}
    temporal: Payload | None = None
    batches = 0
    for competition, scope, summary in observations:
        if scope == "temporal_experiment":
            continue
        season = summary.get("season")
        if season is not None and not seasons.contains(season):
            continue
        batches += 1
        for metric, ids in dictionary(summary.get("records")).items():
            records[competition or "", str(season or ""), metric].update(identifiers(ids))
        for league, ids in dictionary(summary.get("availability")).items():
            if (linked := league_ids.get(league)) and linked in competitions:
                records[linked, "", "availability"].update(identifiers(ids))
        fields.update(f"{scope}.{path}" for path in identifiers(summary.get("fields")))
    dataset = db.scalar(
        select(storage)
        .where(storage.scope == "temporal_experiment", retained(now))
        .order_by(storage.retrieved_at.desc(), storage.key)
        .limit(1)
    )
    if dataset:
        temporal = {
            key: dataset.payload[key]
            for key in ("version", "observations", "metrics", "mode")
            if key in dataset.payload
        }
    totals: Counter[str] = Counter()
    per_season: dict[tuple[str, str], Payload] = defaultdict(dict)
    for (competition, season, category), ids in records.items():
        totals[category] += len(ids)
        per_season[competition, season][category] = len(ids)
    advertised = {
        league.competition: (
            set(map(canonical_season, league.matches)) | {canonical_season(league.active_season)},
            set(map(canonical_season, league.standings)) | {canonical_season(league.active_season)},
        )
        for league in (catalog.leagues if catalog else ())
    }
    seed_pending = None
    if catalog:
        seeds = [
            work
            for work in acquisition_plan(catalog, [], [], now, seasons)
            if work.scope in SEASON_SOURCES
        ]
        states = {
            str(data["work"]): data
            for data in db.scalars(select_checkpoints([work.key for work in seeds]))
        }
        seed_pending = sum(ready(states.get(work.key, {}), now) for work in seeds)
    return {
        "batches": batches,
        "storage_bytes": db.scalar(
            select(func.pg_total_relation_size(text("'football.statpal_observations'::regclass")))
        ),
        "seasons": list(seasons.seasons),
        "seed_pending": seed_pending,
        "coverage": [
            {
                "competition": competition,
                "season": season,
                "catalog_fixtures": season in advertised[competition][0]
                if competition in advertised
                else None,
                "catalog_standings": season in advertised[competition][1]
                if competition in advertised
                else None,
                "counts": per_season[competition, season],
            }
            for competition in competitions
            for native in reversed(seasons.seasons)
            if (season := canonical_season(native))
        ],
        "current_availability": {
            competition: per_season[competition, ""].get("availability", 0)
            for competition in competitions
        },
        "totals": dict(totals),
        "field_samples": [
            {"path": field, "batches": count}
            for field, count in sorted(fields.items(), key=lambda item: (-item[1], item[0]))[:30]
        ],
        "candidates": list[JsonValue](
            [
                {
                    "id": name,
                    "available": [field for field in required if totals[field]],
                    "required": list(required),
                }
                for name, required in RESEARCH_INPUTS.items()
                if any(totals[field] for field in required)
            ]
        ),
        "experiment": temporal,
    }


def select_checkpoints(keys: list[str]) -> Select[Payload]:
    from agentcore.domains.football.research.store import ResearchRow

    work = ResearchRow.data["work"].astext
    return (
        select(ResearchRow.data)
        .ext(distinct_on(work))
        .where(ResearchRow.kind == CHECKPOINT, work.in_(keys))
        .order_by(work, ResearchRow.created_at.desc(), ResearchRow.key.desc())
    )
