"""Maintain a chronological, append-only full-factor research cohort."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from hashlib import sha256
from time import monotonic
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.research.adaptive_evaluation import (
    HALF_MODELS,
    accountability,
    as_floats,
    distribution_scores,
    goal_comparison,
)
from agentcore.domains.football.research.adaptive_models import choose, predict_many
from agentcore.domains.football.research.challenger import (
    EVENT_MODEL_VERSION,
    ResearchModels,
    league_references,
    partition,
    points,
    train_rho,
)
from agentcore.domains.football.research.events import REFERENCE, Registry
from agentcore.domains.football.research.factor_discovery import validated_factors
from agentcore.domains.football.research.factor_engine import (
    ADAPTIVE_FEATURE_VERSION,
    FIELDS,
    Example,
    archive_examples,
)
from agentcore.domains.football.research.factor_models import (
    ADAPTIVE_MODEL_VERSION,
    TARGET_GROUP,
    Point,
)
from agentcore.domains.football.research.factor_registry import (
    DiscoveredFactor,
    add_discovered,
    factor_entries,
)
from agentcore.domains.football.research.goal_audit import dataset_sha
from agentcore.domains.football.research.inventory import FACTORS
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import paired_week_interval

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

TARGETS = (*TARGET_GROUP, *(key for pair in HALF_MODELS.values() for key in pair))
PROTOCOL_REVISION = 2
RELATIONSHIPS = {
    "crossing_and_defence": {"interaction_crosses_clearances", "interaction_crosses_blocks"},
    "attacking_pressure_and_blocks": {"interaction_pressure_blocks"},
    "refereeing_and_discipline": {"interaction_referee_discipline", "ref_fouls", "ref_yellows"},
    "earlier_intensity_and_performance": {
        "prior_shot_activity",
        "prior_aerial_duels",
        "interaction_intensity_rest",
    },
    "upcoming_difficulty_and_rotation": {"interaction_upcoming_rotation"},
    "upcoming_decisive_match_and_attack": {"next_rank_margin"},
    "qualified_or_eliminated_and_lineup": {"qualification_margin", "qualification_swing"},
    "draw_suffices_and_tactics": {"qualification_swing", "formation_stability"},
    "aggregate_deficit_and_pressure": {"aggregate_deficit"},
    "goal_difference_and_attack": {"table_goal_difference"},
    "must_win_and_shots": {"interaction_incentive_shots"},
    "stakes_and_discipline": {"interaction_incentive_fouls"},
    "squad_depth_and_workload": {"interaction_breadth_workload", "interaction_workload_rotation"},
    "previous_minutes_and_participation": {
        "played_minutes7",
        "played_minutes14",
        "interaction_participation_contribution",
    },
    "relative_strength_and_effort": {"interaction_style_width_strength", "previous_elo_gap"},
    "manager_and_rotation": {"interaction_manager_rotation", "coach_continuity"},
    "seasonal_and_form_drift": {"form_change", "strength_change"},
}


def artifact(db: Session, cutoff: datetime, version: str) -> ResearchRow | None:
    return db.scalar(
        select(ResearchRow)
        .where(
            ResearchRow.kind == "factor_challenger",
            ResearchRow.created_at <= cutoff,
            ResearchRow.data["metrics"]["model_version"].astext == version,
        )
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .limit(1)
    )


def current_adaptive(db: Session, cutoff: datetime) -> ResearchModels | None:
    row = artifact(db, cutoff, ADAPTIVE_MODEL_VERSION)
    return ResearchModels.model_validate(row.data["models"]) if row else None


def population(rows: Sequence[Example]) -> dict[str, Any]:
    days = sorted({row.fixture.source_date.isoformat() for row in rows})
    return {"n": len(rows), "first": days[0] if days else None, "last": days[-1] if days else None}


def metrics_of(data: Payload) -> dict[str, Any]:
    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("The archived model has no measurement metadata")
    return metrics


def split(
    rows: list[Example],
    legacy: dict[str, Any],
    previous: dict[str, Any] | None,
) -> tuple[
    list[Example], list[Example], list[Example], list[Example], list[Example], list[Example]
]:
    """Freeze the legacy audit set and reserve matches unknown to earlier versions."""
    provenance = legacy.get("event_provenance", {})
    stored = provenance.get("population", {})
    if not stored.get("validation", {}).get("first") or not stored.get("held_out", {}).get("first"):
        train, validation, held = partition(rows)
        days = sorted({row.fixture.source_date for row in validation})
        if len(days) < 2:
            return train, [], [], [], [], []
        boundary = days[len(days) * 2 // 3]
        return (
            train,
            [row for row in validation if row.fixture.source_date < boundary],
            [row for row in validation if row.fixture.source_date >= boundary],
            [],
            held if not previous else [],
            held if previous else [],
        )
    validation_start = date.fromisoformat(stored["validation"]["first"])
    lock_start = date.fromisoformat(stored["held_out"]["first"])
    lock_end = date.fromisoformat(stored["held_out"]["last"])
    exposed = set(legacy.get("training_fixture_ids", ()))
    if previous:
        exposed.update(previous.get("exposed_fixture_ids", ()))
    new = [
        row
        for row in rows
        if row.fixture.source_date > lock_end and row.feature.fixture not in exposed
    ]
    train = [row for row in rows if row.fixture.source_date < validation_start]
    validation = [row for row in rows if validation_start <= row.fixture.source_date < lock_start]
    common = [
        row
        for row in rows
        if not previous
        and lock_start <= row.fixture.source_date <= lock_end
        and row.feature.fixture in exposed
    ]
    wide = [
        row for row in rows if not previous and lock_start <= row.fixture.source_date <= lock_end
    ]
    if previous and len(new) >= 60 and len({r.fixture.source_date for r in new}) >= 8:
        dated = sorted({r.fixture.source_date for r in new})
        val_start = dated[len(dated) * 3 // 5]
        test_start = dated[len(dated) * 4 // 5]
        train = [
            row
            for row in rows
            if row.fixture.source_date < val_start
            and not lock_start <= row.fixture.source_date <= lock_end
        ]
        validation = [row for row in rows if val_start <= row.fixture.source_date < test_start]
        # Small validation blocks are not a basis for replacing an existing model.
        if len(validation) < 60:
            train = [row for row in rows if row.fixture.source_date < validation_start]
            validation = [
                row for row in rows if validation_start <= row.fixture.source_date < lock_start
            ]
        else:
            new = [row for row in new if row.fixture.source_date >= test_start]
    days = sorted({row.fixture.source_date for row in validation})
    if len(days) < 2:
        return train, validation, [], common, wide, new
    calibration_start = days[len(days) * 2 // 3]
    selection = [row for row in validation if row.fixture.source_date < calibration_start]
    calibration = [row for row in validation if row.fixture.source_date >= calibration_start]
    return train, selection, calibration, common, wide, new


def lanes(
    rows: Sequence[Example],
    goal_names: tuple[str, str],
    models: Mapping[str, ResearchModels],
) -> dict[str, tuple[Sequence[float], Sequence[float], float]]:
    result: dict[str, tuple[Sequence[float], Sequence[float], float]] = {}
    for name, bundle in models.items():
        if not set(goal_names) <= bundle.models.keys():
            continue
        home, away = (
            as_floats(predict_many(bundle.models[key], points_for_bundle(rows, key, bundle)))
            for key in goal_names
        )
        result[name] = home, away, bundle.rho if goal_names == ("home_goals", "away_goals") else 0.0
    return result


def with_definitions(
    rows: Sequence[Example], definitions: Sequence[DiscoveredFactor]
) -> Sequence[Example]:
    if not definitions:
        return rows
    return [
        Example(
            row.fixture,
            add_discovered(row.feature, definitions, row.fixture.competition),
            row.targets,
            row.base_goals,
            row.start_events,
        )
        for row in rows
    ]


def points_for_bundle(rows: Sequence[Example], name: str, model: ResearchModels) -> list[Point]:
    return points(with_definitions(rows, model.discovered_factors), name, model.references[name])


def evaluate_target(
    name: str,
    train: list[Example],
    selection: list[Example],
    calibration: list[Example],
    held: list[Example],
    registry: Registry,
    previous: ResearchModels,
    legacy: ResearchModels,
    discovered: Sequence[DiscoveredFactor],
) -> tuple[Any, dict[str, float], dict[str, Any], dict[str, Any]]:
    from agentcore.domains.football.daily.advanced import nll

    rows = [
        [item for item in sample if name in item.targets]
        for sample in (train, selection, calibration, held)
    ]
    tr, val, cal, test = rows
    counts = dict(zip(("train", "selection", "calibration", "test"), map(len, rows), strict=True))
    if len(tr) < 80 or min(len(val), len(cal)) < 20:
        return None, {}, {**counts, "status": "insufficient_archive"}, {}
    references = league_references(tr, name)
    eligible = tuple(factor for factor in discovered if name in factor.targets)
    train_points, choose_points, cal_points, test_points = [
        points(with_definitions(pop, eligible), name, references) for pop in rows
    ]
    winner, ranking, policy = choose(
        train_points,
        [item.fixture.source_date for item in tr],
        choose_points,
        cal_points,
        name,
    )
    levels = registry.thresholds.get(name, ())
    legacy_model = legacy.models.get(name)
    parent_model = previous.models.get(name)
    matrix = {}
    test_dates = [item.fixture.source_date for item in test]
    runs = {
        "reference": ([row.reference for row in test_points], 0.0),
        "multi_factor": (as_floats(predict_many(winner, test_points)), winner.dispersion),
    }
    if legacy_model is not None:
        passed = points(test, name, legacy.references[name])
        runs["previous_20_factor"] = (
            as_floats(predict_many(legacy_model, passed)),
            legacy_model.dispersion,
        )
        if parent_model and previous.version != legacy.version:
            parent_pop = points_for_bundle(test, name, previous)
            runs["parent_adaptive"] = (
                as_floats(predict_many(parent_model, parent_pop)),
                parent_model.dispersion,
            )
    scores = {
        key: distribution_scores(test_points, means, shape, levels)
        for key, (means, shape) in runs.items()
    }
    competitions = {}
    for code in sorted({row.league for row in test_points}):
        indices = [i for i, row in enumerate(test_points) if row.league == code]
        competitions[code] = {
            key: distribution_scores(
                [test_points[i] for i in indices], [values[i] for i in indices], shape, levels
            )
            for key, (values, shape) in runs.items()
        }
    delta = [
        nll(row.target, mu, winner.dispersion) - nll(row.target, row.reference)
        for row, mu in zip(test_points, runs["multi_factor"][0], strict=True)
    ]
    matrix["adaptive"] = accountability(
        winner,
        train_points,
        test_points or cal_points,
        test_dates or [row.fixture.source_date for row in cal],
        comparisons=2 * (len(FACTORS) + len(discovered) + len(RELATIONSHIPS)) * len(TARGETS),
        relationships=RELATIONSHIPS,
        sample_kind="historical_holdout" if test_points else "calibration_diagnostic",
        discovered=discovered,
    )
    if legacy_model:
        matrix["previous_20_factor"] = accountability(
            legacy_model,
            points(tr, name, legacy.references[name]),
            [],
            [],
            comparisons=len(FACTORS) * len(TARGETS),
        )
    return (
        winner,
        references,
        {
            **counts,
            "status": "research_only",
            "selected_on_validation": policy,
            "validation_candidates": ranking,
            "model_inputs": list(winner.names),
            "by_league": competitions,
            "scores": scores,
            "paired_interval": paired_week_interval(list(zip(test_dates, delta, strict=True))),
            "relationships": matrix["adaptive"]["relationships"],
        },
        matrix,
    )


def analyze_adaptive(
    rows: list[Example],
    legacy_data: Payload,
    previous_data: Payload | None,
    digest: str,
    cutoff: datetime,
    registry: Registry,
    discovered: tuple[DiscoveredFactor, ...] = (),
) -> tuple[ResearchModels, dict[str, Any], dict[str, Any]]:
    legacy = ResearchModels.model_validate(legacy_data["models"])
    previous = ResearchModels.model_validate(previous_data["models"]) if previous_data else legacy
    train, selection, calibration, common, wide, independent = split(
        rows,
        metrics_of(legacy_data),
        metrics_of(previous_data) if previous_data else None,
    )
    # Only the initial protocol scores the reused archive. Later releases score new fixtures.
    evaluation = (common or wide) if not previous_data else independent
    models = {}
    references = {}
    counts = {}
    matrix = {}
    for name in TARGETS:
        model, bases, metrics, factor_matrix = evaluate_target(
            name,
            train,
            selection,
            calibration,
            evaluation,
            registry,
            previous,
            legacy,
            discovered,
        )
        counts[name] = metrics
        if model is not None:
            models[name] = model
            references[name] = bases
            matrix[name] = factor_matrix
    research = ResearchModels(
        dataset=digest,
        trained_at=datetime.now(UTC),
        models=models,
        references=references,
        version=ADAPTIVE_MODEL_VERSION,
        registry=registry,
        data_cutoff=cutoff,
        feature_schema=ADAPTIVE_FEATURE_VERSION,
        discovered_factors=discovered,
    )
    research = research.model_copy(
        update={"rho": train_rho(with_definitions(calibration, discovered), research)}
    )
    full_goal_names = ("home_goals", "away_goals")
    contenders = {"previous_20_factor": legacy, "multi_factor": research}
    if previous.version == ADAPTIVE_MODEL_VERSION:
        contenders["parent_adaptive"] = previous

    def goals(sample: list[Example]) -> dict[str, Any]:
        models_for_test = lanes(sample, full_goal_names, contenders)
        models_for_test["reference"] = (
            [row.base_goals[0] for row in sample],
            [row.base_goals[1] for row in sample],
            0.0,
        )
        return goal_comparison(sample, registry, models_for_test)

    half_scores = {}
    for half, names in HALF_MODELS.items():
        items = [row for row in evaluation if set(names) <= row.targets.keys()]
        by_model = lanes(items, names, contenders)
        if "multi_factor" in by_model:
            by_model["reference"] = (
                [row.reference for row in points(items, names[0], references[names[0]])],
                [row.reference for row in points(items, names[1], references[names[1]])],
                0.0,
            )
            half_scores[half] = goal_comparison(items, registry, by_model, half=half)
    previous_metrics = metrics_of(previous_data) if previous_data else {}
    exposed = set(previous_metrics.get("exposed_fixture_ids", ()))
    exposed.update(
        row.feature.fixture
        for sample in (train, selection, calibration, evaluation, independent, wide)
        for row in sample
    )
    metrics = {
        "dataset": digest,
        "feature_version": ADAPTIVE_FEATURE_VERSION,
        "model_version": ADAPTIVE_MODEL_VERSION,
        "fit_parent": previous.dataset,
        "mode": "chronological_archive_after_retrieval",
        "protocol_revision": PROTOCOL_REVISION,
        "fixtures": len(rows),
        "competitions": dict(Counter(row.fixture.competition for row in rows)),
        "coverage": dict(Counter(name for row in rows for name in row.feature.measures)),
        "training_fixture_ids": sorted(row.feature.fixture for row in rows),
        "exposed_fixture_ids": sorted(exposed),
        "event_provenance": {
            "reference": REFERENCE.model_dump(mode="json"),
            "multi_factor": research.identity().model_dump(mode="json"),
            "registry": registry.fingerprint(),
            "training_data_cutoff": cutoff.isoformat(),
            "calibration": {
                "reference": "venue-poisson",
                "multi_factor": "validation-count-and-dixon-coles",
            },
            "definitions": {
                name: definition.model_dump(mode="json")
                for name, definition in registry.goals().items()
            },
            "population": {
                "train": population(train),
                "selection": population(selection),
                "calibration": population(calibration),
                "held_out": population(evaluation),
                "unseen_after_legacy": population(independent),
                "wide_archive": population(wide),
            },
        },
        "joint_goals": goals(evaluation),
        "wide_archive_goals": goals(wide) if wide else {},
        "independent_goals": goals(independent) if independent else {},
        "half_outcomes": half_scores,
        "counts": counts,
        "accountability_record": f"factor-accountability:{digest}",
    }
    return research, metrics, matrix


def adaptive_study(
    football: FootballService,
    fixtures: Mapping[str, list[Fixture]],
    cutoff: datetime,
) -> Payload:
    from agentcore.domains.football.daily.learning_feedback import latest_feedback

    started = monotonic()
    registry = Registry.load()
    with football.repository.sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(913790445)"))
        feedback = latest_feedback(db, cutoff)
        feedback_record = feedback.key if feedback else None
        legacy = artifact(db, cutoff, EVENT_MODEL_VERSION)
        legacy_data: Payload = (
            legacy.data
            if legacy
            else {
                "models": ResearchModels(
                    dataset="no-frozen-challenger",
                    trained_at=cutoff,
                    models={},
                    references={},
                    version=EVENT_MODEL_VERSION,
                ).model_dump(mode="json"),
                "metrics": {},
            }
        )
        previous = artifact(db, cutoff, ADAPTIVE_MODEL_VERSION)
        discovered = validated_factors(db, cutoff)
        discoveries = sorted(factor.column for factor in discovered)
        scope = db.execute(
            select(func.count(), func.max(ResearchRow.created_at)).where(
                (ResearchRow.kind == "pitch_listing")
                | (
                    (ResearchRow.kind == "pitch_detail")
                    & ResearchRow.data["field"].astext.in_(FIELDS)
                ),
                ResearchRow.created_at <= cutoff,
            )
        ).one()
        observations = sha256(dataset_sha(fixtures).encode())
        for items in fixtures.values():
            for item in items:
                if item.result:
                    observations.update(f"{item.kickoff}:{item.result.half_time}".encode())
        canonical = observations.hexdigest()
        signature = registry.fingerprint()
        manifest = f"{ADAPTIVE_MODEL_VERSION}:{PROTOCOL_REVISION}:{signature}:{canonical}"
        if discoveries:
            manifest += ":" + ":".join(discoveries)
        digest = sha256(f"{manifest}:{scope}".encode()).hexdigest()
        key = f"factor-challenger:{digest}"
        if (saved := db.get(ResearchRow, key)) is not None:
            return saved.data
        readiness_key = f"adaptive-readiness:{digest}"
        if previous and db.get(ResearchRow, readiness_key) is not None:
            return previous.data
        if previous:
            meta = metrics_of(previous.data)
            earlier_scope = meta.get("source_scope_count", 0)
            if (
                meta.get("protocol_revision") == PROTOCOL_REVISION
                and meta.get("canonical_digest") == canonical
                and meta.get("discovery_signature", []) == discoveries
                and scope[0] - earlier_scope < 30
            ):
                ResearchStore.put(
                    db,
                    readiness_key,
                    "factor_readiness",
                    {
                        "version": ADAPTIVE_MODEL_VERSION,
                        "ready": False,
                        "source_rows_added": scope[0] - earlier_scope,
                        "reason": "no_material_source_delta",
                        "forecast_feedback": feedback_record,
                    },
                    datetime.now(UTC),
                )
                return previous.data
        examples = list(archive_examples(football, fixtures, cutoff, adaptive=True))
        if previous:
            metadata = metrics_of(previous.data)
            prior = set(metadata["training_fixture_ids"])
            added = [item for item in examples if item.feature.fixture not in prior]
            removed = len(prior - {item.feature.fixture for item in examples})
            current = Counter(key for row in examples for key in row.feature.measures)
            earlier = metadata.get("coverage", {})
            enriched = sum(value - earlier.get(name, 0) >= 30 for name, value in current.items())
            days = len({item.fixture.source_date for item in added})
            leagues = len({item.fixture.competition for item in added})
            ready = (
                (len(added) >= 24 and days >= 3 and leagues >= 2)
                or removed >= 12
                or enriched >= 4
                or metadata.get("protocol_revision") != PROTOCOL_REVISION
                or metadata.get("discovery_signature", []) != discoveries
            )
            ResearchStore.put(
                db,
                readiness_key,
                "factor_readiness",
                {
                    "version": ADAPTIVE_MODEL_VERSION,
                    "new_labelled": len(added),
                    "removed": removed,
                    "new_days": days,
                    "new_competitions": leagues,
                    "enriched_columns": enriched,
                    "ready": ready,
                    "forecast_feedback": feedback_record,
                },
                datetime.now(UTC),
            )
            if not ready:
                return previous.data
        research, metrics, matrix = analyze_adaptive(
            examples,
            legacy_data,
            previous.data if previous else None,
            digest,
            cutoff,
            registry,
            discovered,
        )
        if not {"home_goals", "away_goals"} <= research.models.keys():
            if previous:
                return previous.data
            return {}
        now = datetime.now(UTC)
        metrics.update(
            canonical_digest=canonical,
            source_scope_count=scope[0],
            discovery_signature=discoveries,
            forecast_feedback=feedback_record,
        )
        payload: Payload = {
            "models": research.model_dump(mode="json"),
            "metrics": metrics,
            "elapsed_seconds": round(monotonic() - started, 3),
        }
        ResearchStore.put(db, key, "factor_challenger", payload, now)
        ResearchStore.put(
            db,
            f"factor-accountability:{digest}",
            "factor_accountability",
            {
                "dataset": digest,
                "factors": [
                    {
                        "id": name,
                        "source": source,
                        "field": field,
                        "use": use,
                        "definition": definition,
                        "applicability": applicability,
                    }
                    for name, source, field, use, definition, applicability in factor_entries(
                        discovered
                    )
                ],
                "targets": matrix,
                "reference": {
                    "goal_event_groups": ["venue_attack_defence", "competition_strength"],
                    "count_event_groups": ["competition_strength"],
                },
            },
            now,
        )
        return payload
