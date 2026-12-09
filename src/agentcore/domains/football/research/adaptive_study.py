"""Maintain a chronological, append-only full-factor research cohort."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from hashlib import sha256
from time import monotonic
from typing import TYPE_CHECKING, Any

from sqlalchemy import select, text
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
    points,
    train_rho,
)
from agentcore.domains.football.research.events import REFERENCE, Registry
from agentcore.domains.football.research.factor_discovery import validated_factors
from agentcore.domains.football.research.factor_engine import (
    ADAPTIVE_FEATURE_VERSION,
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
from agentcore.domains.football.research.inventory import FACTORS
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import paired_week_interval

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

TARGETS = (*TARGET_GROUP, *(key for pair in HALF_MODELS.values() for key in pair))
PROTOCOL_REVISION = 3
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


def preferred_artifact(db: Session, cutoff: datetime) -> ResearchRow | None:
    from agentcore.domains.football.daily.service import audited_matches

    decision = db.scalar(
        select(ResearchRow)
        .where(ResearchRow.kind == "factor_preferred", ResearchRow.created_at <= cutoff)
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .limit(1)
    )
    if decision and isinstance(key := decision.data.get("artifact"), str):
        return db.get(ResearchRow, key)
    # Bootstrap from the last audited morning forecast that owners actually relied on.
    for run, match in reversed(list(audited_matches(db, cutoff))):
        model = match.factor_review
        if run.mode != "daily" or not model or not model.dataset:
            continue
        row = db.get(ResearchRow, f"factor-challenger:{model.dataset}")
        if row and metrics_of(row.data).get("model_version") == ADAPTIVE_MODEL_VERSION:
            return row
    row = artifact(db, cutoff, ADAPTIVE_MODEL_VERSION)
    return (
        row
        if row and metrics_of(row.data).get("protocol_revision", 0) < PROTOCOL_REVISION
        else None
    )


def current_adaptive(db: Session, cutoff: datetime) -> ResearchModels | None:
    row = preferred_artifact(db, cutoff)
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
) -> tuple[list[Example], list[Example], list[Example], list[Example]]:
    """Date groups progress from holdout into earlier roles as newer outcomes settle."""
    days = sorted({row.fixture.source_date for row in rows})
    if len(days) < 8:
        return [], [], [], []
    test_size = min(21, max(1, len(days) // 8))
    calibration_size = min(18, max(1, len(days) // 8))
    selection_size = min(22, max(1, len(days) // 6))
    test = days[-test_size]
    calibration = days[-test_size - calibration_size]
    selection = days[-test_size - calibration_size - selection_size]
    return (
        [row for row in rows if row.fixture.source_date < selection],
        [row for row in rows if selection <= row.fixture.source_date < calibration],
        [row for row in rows if calibration <= row.fixture.source_date < test],
        [row for row in rows if test <= row.fixture.source_date],
    )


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
    train, selection, calibration, evaluation = split(rows)
    previous_metrics = metrics_of(previous_data) if previous_data else {}
    exposed = set(previous_metrics.get("exposed_fixture_ids", ()))
    exposed.update(previous_metrics.get("training_fixture_ids", ()))
    independent = [row for row in evaluation if row.feature.fixture not in exposed]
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
    splits = {
        "train": train,
        "selection": selection,
        "calibration": calibration,
        "held_out": evaluation,
        "unseen_to_parent": independent,
    }
    exposed.update(row.feature.fixture for row in rows)
    parent_ids = set(previous_metrics.get("training_fixture_ids", ()))
    previous_coverage = previous_metrics.get("coverage", {})
    coverage = Counter(name for row in rows for name in row.feature.measures)
    stability = {}
    for name, model in models.items():
        earlier = previous.models.get(name)
        if not earlier:
            continue
        old_weights = dict(zip(earlier.names, earlier.weights, strict=False))
        new_weights = dict(zip(model.names, model.weights, strict=False))
        shared = old_weights.keys() & new_weights.keys()
        stability[name] = {
            "added_columns": sorted(new_weights.keys() - old_weights.keys()),
            "removed_columns": sorted(old_weights.keys() - new_weights.keys()),
            "maximum_common_coefficient_change": max(
                (abs(new_weights[key] - old_weights[key]) for key in shared),
                default=None,
            ),
            "old_dispersion": earlier.dispersion,
            "new_dispersion": model.dispersion,
            "old_reference": previous.references.get(name, {}),
            "new_reference": references[name],
        }
    metrics = {
        "dataset": digest,
        "feature_version": ADAPTIVE_FEATURE_VERSION,
        "model_version": ADAPTIVE_MODEL_VERSION,
        "fit_parent": previous.dataset,
        "mode": "chronological_archive_after_retrieval",
        "protocol_revision": PROTOCOL_REVISION,
        "fixtures": len(rows),
        "competitions": dict(Counter(row.fixture.competition for row in rows)),
        "coverage": dict(coverage),
        "coverage_share_delta": {
            key: round(
                coverage[key] / max(len(rows), 1)
                - previous_coverage.get(key, 0) / max(previous_metrics.get("fixtures", 1), 1),
                5,
            )
            for key in sorted(coverage.keys() | previous_coverage.keys())
        },
        "training_fixture_ids": sorted(row.feature.fixture for row in train),
        "archive_fixture_ids": sorted(row.feature.fixture for row in rows),
        "split_fixture_ids": {
            name: sorted(row.feature.fixture for row in items) for name, items in splits.items()
        },
        "new_training_matches": len({row.feature.fixture for row in train} - parent_ids),
        "latest_training_match": max(
            (row.fixture.kickoff.isoformat() for row in train if row.fixture.kickoff),
            default=None,
        ),
        "exposed_fixture_ids": sorted(exposed),
        "parameter_stability": stability,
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
            "population": {name: population(items) for name, items in splits.items()},
        },
        "joint_goals": goals(evaluation),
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
    *,
    archive: Sequence[Example] | None = None,
) -> Payload:
    from agentcore.domains.football.daily.learning_feedback import latest_feedback
    from agentcore.domains.football.daily.outcomes import official_settlements
    from agentcore.domains.football.daily.service import audited_matches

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
        preferred = preferred_artifact(db, cutoff)
        if preferred and not db.scalar(
            select(ResearchRow.key)
            .where(
                ResearchRow.kind == "factor_preferred",
                ResearchRow.created_at <= cutoff,
            )
            .limit(1)
        ):
            ResearchStore.put(
                db,
                f"factor-preferred:{preferred.key.removeprefix('factor-challenger:')}",
                "factor_preferred",
                {
                    "artifact": preferred.key,
                    "reason": "last_audited_research_model",
                },
                cutoff,
            )
        previous = artifact(db, cutoff, ADAPTIVE_MODEL_VERSION)
        discovered = validated_factors(db, cutoff)
        discoveries = sorted(factor.column for factor in discovered)
        prospective = {match.fixture for _, match in audited_matches(db, cutoff)}
        settled = official_settlements(db, cutoff)
        source = (
            archive
            if archive is not None
            else archive_examples(
                football,
                fixtures,
                cutoff,
                adaptive=True,
            )
        )
        examples = [
            row
            for row in source
            if (row.feature.fixture not in prospective or row.feature.fixture in settled)
        ]
        labels = {
            row.feature.fixture: sha256(repr(sorted(row.targets.items())).encode()).hexdigest()
            for row in examples
        }
        signature = registry.fingerprint()
        manifest = (
            ADAPTIVE_MODEL_VERSION,
            PROTOCOL_REVISION,
            signature,
            tuple(discoveries),
            tuple(sorted(labels.items())),
        )
        digest = sha256(repr(manifest).encode()).hexdigest()
        key = f"factor-challenger:{digest}"
        if (saved := db.get(ResearchRow, key)) is not None:
            return saved.data
        if previous:
            metadata = metrics_of(previous.data)
            prior = set(
                metadata.get("archive_fixture_ids", metadata.get("training_fixture_ids", []))
            )
            previous_labels = metadata.get("label_fingerprints", {})
            added = [row for row in examples if row.feature.fixture not in prior]
            removed = len(prior - labels.keys())
            changed_ids = {
                fixture
                for fixture, value in labels.items()
                if fixture in previous_labels and previous_labels[fixture] != value
            }
            days = len({item.fixture.source_date for item in added})
            ready = (
                (len(added) >= 12 and days >= 2)
                or removed >= 12
                or len(changed_ids) >= 12
                or metadata.get("protocol_revision") != PROTOCOL_REVISION
                or metadata.get("discovery_signature", []) != discoveries
            )
            ResearchStore.put(
                db,
                f"adaptive-readiness:{digest}",
                "factor_readiness",
                {
                    "version": ADAPTIVE_MODEL_VERSION,
                    "new_labelled": len(added),
                    "corrected_labels": len(changed_ids),
                    "removed": removed,
                    "new_days": days,
                    "ready": ready,
                    "reason": "material_new_evidence" if ready else "no_material_label_delta",
                    "forecast_feedback": feedback_record,
                },
                cutoff,
            )
            if not ready:
                return previous.data
        research, metrics, matrix = analyze_adaptive(
            examples,
            legacy_data,
            preferred.data if preferred else None,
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
            label_fingerprints=labels,
            discovery_signature=discoveries,
            forecast_feedback=feedback_record,
            preferred_artifact=preferred.key if preferred else None,
            choice="candidate_only",
            choice_reason="independent_prospective_evidence_and_review_required",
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
