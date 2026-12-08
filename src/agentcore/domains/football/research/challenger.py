"""Frozen chronological comparison and reusable research models for the daily workflow."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from hashlib import sha256
from statistics import mean, pvariance
from time import monotonic
from typing import TYPE_CHECKING, Any

from pydantic import AwareDatetime
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.research.factor_engine import (
    FEATURE_VERSION,
    FIELDS,
    Example,
    archive_examples,
)
from agentcore.domains.football.research.factor_models import (
    MODEL_VERSION,
    TARGET_GROUP,
    Fitted,
    Point,
    family,
    fit,
)
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.goal_audit import dataset_sha
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import (
    adjusted_week_sign_p,
    paired_week_interval,
)

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

RELATIONSHIPS = {
    "earlier_intensity_and_performance": {
        "prior_shot_activity",
        "prior_aerial_duels",
        "interaction_intensity_rest",
    },
    "upcoming_difficulty_and_rotation": {"interaction_upcoming_rotation"},
    "upcoming_decisive_match_and_attack": {"next_rank_margin"},
    "qualified_or_eliminated_and_lineup": {"qualification_margin", "qualification_swing"},
    "must_win_and_shots": {"interaction_incentive_shots"},
    "draw_suffices_and_tactics": {"qualification_swing", "qualification_margin"},
    "aggregate_deficit_and_pressure": {"aggregate_deficit"},
    "goal_difference_and_attack": {"table_goal_difference"},
    "stakes_and_discipline": {"interaction_incentive_fouls"},
    "squad_depth_and_workload": {"interaction_workload_rotation"},
    "previous_minutes_and_participation": {
        "played_minutes7",
        "played_minutes14",
        "played_minutes30",
    },
    "relative_strength_and_effort": {"previous_elo_gap", "interaction_intensity_rest"},
}


class ResearchModels(Contract):
    dataset: str
    trained_at: AwareDatetime
    models: dict[str, Fitted]
    references: dict[str, dict[str, float]]


def partition(rows: Sequence[Example]) -> tuple[list[Example], list[Example], list[Example]]:
    days = sorted({row.fixture.source_date for row in rows})
    if len(days) < 12:
        return [], [], []
    val, held = days[len(days) * 6 // 10], days[len(days) * 8 // 10]
    return (
        [r for r in rows if r.fixture.source_date < val],
        [r for r in rows if val <= r.fixture.source_date < held],
        [r for r in rows if r.fixture.source_date >= held],
    )


def league_references(rows: Sequence[Example], target: str) -> dict[str, float]:
    league: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        league[row.fixture.competition].append(row.targets[target])
    grand = max(0.01, mean(row.targets[target] for row in rows))
    return {
        "*": grand,
        **{
            key: max(0.01, (sum(values) + 30 * grand) / (len(values) + 30))
            for key, values in league.items()
        },
    }


def reference(row: Example, category: str, baselines: Mapping[str, float]) -> float:
    if category == "home_goals":
        return row.base_goals[0]
    if category == "away_goals":
        return row.base_goals[1]
    if category == "total_goals":
        return sum(row.base_goals)
    return baselines.get(row.fixture.competition, baselines["*"])


def points(rows: Sequence[Example], category: str, baselines: Mapping[str, float]) -> list[Point]:
    return [
        Point(
            row.fixture.competition,
            row.feature.inputs(),
            row.targets[category],
            reference(row, category, baselines),
        )
        for row in rows
    ]


def measure(
    rows: Sequence[Point], dates: Sequence[date], model: Fitted | None, threshold: int
) -> dict[str, Any]:
    from agentcore.domains.football.daily.advanced import nll, tail_probability
    from agentcore.domains.football.daily.math import score

    if not rows:
        return {"n": 0}
    shape = model.dispersion if model else 0.0
    predicted = [
        model.predict(row.values, row.league, row.reference) if model else row.reference
        for row in rows
    ]
    losses = [nll(row.target, mu, shape) for row, mu in zip(rows, predicted, strict=True)]
    delta = [loss - nll(row.target, row.reference) for loss, row in zip(losses, rows, strict=True)]
    probabilities = [tail_probability(mu, shape, threshold) for mu in predicted]
    flags = [
        ([1 - p, p], int(row.target >= threshold))
        for row, p in zip(rows, probabilities, strict=True)
    ]
    residuals = [mu - row.target for mu, row in zip(predicted, rows, strict=True)]
    return {
        "n": len(rows),
        "log_loss": mean(losses),
        "delta": mean(delta),
        "interval": paired_week_interval(list(zip(dates, delta, strict=True))),
        "adjusted_week_p": adjusted_week_sign_p(
            list(zip(dates, delta, strict=True)),
            len(TARGET_GROUP) * 10,
        ),
        "mae": mean(map(abs, residuals)),
        "bias": mean(residuals),
        "threshold": threshold,
        "threshold_scores": score(flags).model_dump(mode="json"),
    }


def compare(
    rows: Sequence[Example], category: str
) -> tuple[dict[str, Any], Fitted | None, dict[str, float]]:
    from agentcore.domains.football.daily.count_lifecycle import gate, threshold_support

    population = [row for row in rows if category in row.targets]
    training, validation, held = partition(population)
    counts = {
        "population": len(population),
        "train": len(training),
        "validation": len(validation),
        "test": len(held),
    }
    if len(training) < 80 or min(len(validation), len(held)) < 40:
        return {**counts, "status": "insufficient_archive"}, None, {}
    base = league_references(training, category)
    train, val, test = (points(split, category, base) for split in (training, validation, held))
    val_days, test_days = (
        [row.fixture.source_date for row in split] for split in (validation, held)
    )
    threshold = max(1, round(mean(r.target for r in train)))
    candidates = {
        "poisson_ridge": fit(train, category, 0.20),
        "poisson_ridge_strong": fit(train, category, 0.85),
    }
    if TARGET_GROUP[category] != "goals":
        candidate = candidates["poisson_ridge"]
        mu = [candidate.predict(r.values, r.league, r.reference) for r in train]
        shape = max(
            0.0,
            sum((r.target - m) ** 2 - m for r, m in zip(train, mu, strict=True))
            / sum(m * m for m in mu),
        )
        candidates["negative_binomial_ridge"] = candidate.model_copy(update={"dispersion": shape})
    validation_metrics = {
        name: measure(val, val_days, model, threshold) for name, model in candidates.items()
    }
    selected = min(validation_metrics, key=lambda name: validation_metrics[name]["log_loss"])
    model = candidates[selected]
    metrics = {
        "reference": measure(test, test_days, None, threshold),
        **{name: measure(test, test_days, value, threshold) for name, value in candidates.items()},
    }
    prior = fit(
        train, category, model.penalty, excluded=frozenset({"workload", "schedule", "tournament"})
    )
    if model.dispersion:
        prior = prior.model_copy(update={"dispersion": model.dispersion})
    metrics["same_split_prior_factors"] = measure(test, test_days, prior, threshold)
    ablations = {}
    feature_families = sorted({family(key) for key in model.names})
    for group in feature_families:
        ablated = fit(train, category, model.penalty, excluded=frozenset({group}))
        if model.dispersion:
            ablated = ablated.model_copy(update={"dispersion": model.dispersion})
        result = measure(test, test_days, ablated, threshold)
        result["delta_vs_full"] = result["log_loss"] - metrics[selected]["log_loss"]
        ablations[group] = result
    relationships = {}
    for name, terms in RELATIONSHIPS.items():
        columns = frozenset(key for key in model.names if key.rsplit(".", 1)[-1] in terms)
        support = [
            sum(bool(columns & row.values.keys()) for row in split) for split in (train, val, test)
        ]
        row: dict[str, Any] = {
            "observed_train_validation_test": support,
            "columns": sorted(columns),
            "status": "unsupported",
        }
        if support[0] >= 80 and min(support[1:]) >= 40:
            restricted = fit(train, category, model.penalty, excluded_columns=columns)
            if model.dispersion:
                restricted = restricted.model_copy(update={"dispersion": model.dispersion})
            losses = measure(test, test_days, restricted, threshold)
            row.update(
                status="evaluated_exploratory",
                loss_without=losses["log_loss"],
                loss_delta=losses["log_loss"] - metrics[selected]["log_loss"],
            )
        relationships[name] = row
    leagues = sorted({item.league for item in test})
    by_league = {}
    for league in leagues:
        splits = [
            [
                (point, row.fixture.source_date)
                for point, row in zip(series, examples, strict=True)
                if point.league == league
            ]
            for series, examples in ((train, training), (val, validation), (test, held))
        ]
        league_threshold = max(1, round(base.get(league, base["*"])))
        reference_scores = measure(
            [p for p, _ in splits[-1]], [d for _, d in splits[-1]], None, league_threshold
        )
        scores = measure(
            [p for p, _ in splits[-1]], [d for _, d in splits[-1]], model, league_threshold
        )
        local_n = [len(group) for group in splits]
        status = "insufficient_league_support"
        if local_n[0] >= 80 and min(local_n[1:]) >= 40:
            paired = [
                [
                    (model.predict(p.values, p.league, p.reference), p.reference, p.target)
                    for p, _ in split
                ]
                for split in splits[1:]
            ]
            interval = scores.get("interval")
            adjusted = scores.get("adjusted_week_p")
            if (
                interval
                and interval[1] < 0
                and adjusted is not None
                and adjusted < 0.05
                and all(
                    threshold_support(p, league_threshold)
                    and gate(p, league_threshold, 40, dispersion=model.dispersion)
                    for p in paired
                )
            ):
                status = "eligible_for_shadow"
            else:
                status = "held_out_gate_failed"
        loco = None
        other = [row for row in training if row.fixture.competition != league]
        if local_n[-1] >= 15 and len(other) >= 80:
            external_refs = league_references(other, category)
            fixed = fit(points(other, category, external_refs), category, 0.85)
            abroad = [row for row in held if row.fixture.competition == league]
            loco = measure(
                points(abroad, category, external_refs),
                [r.fixture.source_date for r in abroad],
                fixed,
                league_threshold,
            )
        by_league[league] = {
            "train": local_n[0],
            "validation": local_n[1],
            "test": local_n[2],
            "reference": reference_scores,
            "candidate": scores,
            "leave_out": loco,
            "decision": status,
        }
    return (
        {
            **counts,
            "status": "archive_only",
            "selected_on_validation": selected,
            "test_window": [min(test_days).isoformat(), max(test_days).isoformat()],
            "validation_metrics": validation_metrics,
            "test_metrics": metrics,
            "by_league": by_league,
            "ablation": ablations,
            "relationships": relationships,
            "model_inputs": list(model.names),
            "training_variance_to_mean": pvariance(r.target for r in train)
            / max(0.01, mean(r.target for r in train)),
        },
        model,
        base,
    )


def result_challenger(rows: Sequence[Example], fitted: Mapping[str, Fitted]) -> dict[str, Any]:
    from agentcore.domains.football.daily.math import (
        GOAL_THRESHOLDS,
        categories,
        goal_threshold,
        score,
        targets,
    )
    from agentcore.domains.football.research.goal_audit import loss
    from agentcore.domains.football.research.models import grid

    if not {"home_goals", "away_goals"} <= fitted.keys():
        return {}
    train, _, held = partition(rows)
    overall: Counter[int] = Counter()
    league: dict[str, Counter[int]] = defaultdict(Counter)
    for row in train:
        if (actual := label(row.fixture)) is not None:
            marker = targets(*actual)["result"]
            overall[marker] += 1
            league[row.fixture.competition][marker] += 1
    frequencies: dict[str, list[tuple[list[float], int]]] = defaultdict(list)
    pairs: dict[str, list[tuple[list[float], list[float], int, date]]] = defaultdict(list)
    for row in held:
        goals = label(row.fixture)
        assert goals is not None
        alternative = [
            fitted[name].predict(row.feature.inputs(), row.fixture.competition, base)
            for name, base in zip(("home_goals", "away_goals"), row.base_goals, strict=True)
        ]
        a = categories(grid(*row.base_goals))
        b = categories(grid(min(4.5, alternative[0]), min(4.5, alternative[1])))
        observed = targets(*goals)
        for name, sample in (
            ("global_result_frequency", overall),
            ("league_result_frequency", league[row.fixture.competition] or overall),
        ):
            frequencies[name].append(
                (
                    [(sample[k] + 1) / (sum(sample.values()) + 3) for k in range(3)],
                    observed["result"],
                )
            )
        for minimum in GOAL_THRESHOLDS:
            key = f"at_least_{minimum}_goals"
            a[key], b[key] = (
                list(goal_threshold(a["total_goals"], minimum)),
                list(goal_threshold(b["total_goals"], minimum)),
            )
            observed[key] = int(sum(goals) >= minimum)
        for index, side in enumerate(("home", "away")):
            key = f"{side}_at_least_2_goals"
            a[key], b[key] = (
                list(goal_threshold(a[f"{side}_goals"], 2)),
                list(goal_threshold(b[f"{side}_goals"], 2)),
            )
            observed[key] = int(goals[index] >= 2)
        for name, truth in observed.items():
            for key in (name, f"{row.fixture.competition}:{name}"):
                pairs[key].append((a[name], b[name], truth, row.fixture.source_date))
    comparison = {
        name: {
            "reference": score([(a, y) for a, _, y, _ in values]).model_dump(mode="json"),
            "multi_factor": score([(b, y) for _, b, y, _ in values]).model_dump(mode="json"),
            "paired_interval": paired_week_interval(
                [(day, loss(b, y) - loss(a, y)) for a, b, y, day in values]
            ),
        }
        for name, values in pairs.items()
    }
    comparison["frequency_reference"] = {
        name: score(values).model_dump(mode="json") for name, values in frequencies.items()
    }
    return comparison


def analyze(
    rows: list[Example], signature: str, now: datetime
) -> tuple[ResearchModels, dict[str, Any]]:
    from agentcore.domains.football.daily.math import score

    counts = {}
    models = {}
    baselines = {}
    for category in TARGET_GROUP:
        metrics, model, base = compare(rows, category)
        counts[category] = metrics
        if model is not None:
            models[category] = model
            baselines[category] = base
    _, _, held = partition(rows)
    starts = [item for row in held for item in row.start_events]
    lineup = (
        {
            name: score(
                [
                    ([1 - probability, probability], y)
                    for p, q, y in starts
                    for probability in [p if name == "last_lineup" else q]
                ]
            ).model_dump(mode="json")
            for name in ("last_lineup", "smoothed_frequency")
        }
        if starts
        else {}
    )
    coverage = Counter(key for row in rows for key in row.feature.measures)
    by_league = Counter(row.fixture.competition for row in rows)
    research = ResearchModels(
        dataset=signature, trained_at=now, models=models, references=baselines
    )
    return research, {
        "feature_version": FEATURE_VERSION,
        "model_version": MODEL_VERSION,
        "mode": "archive_after_retrieval",
        "dataset": signature,
        "fixtures": len(rows),
        "competitions": dict(by_league),
        "coverage": dict(coverage),
        "training_fixture_ids": sorted(row.feature.fixture for row in rows),
        "historical_interaction_coverage": dict(
            sorted((k, n) for k, n in coverage.items() if "interaction_" in k)
        ),
        "starts": lineup,
        "counts": counts,
        "joint_goals": result_challenger(rows, models),
    }


def freshest(db: Session, cutoff: datetime) -> ResearchModels | None:
    row = db.scalar(
        select(ResearchRow)
        .where(
            ResearchRow.kind == "factor_challenger",
            ResearchRow.created_at <= cutoff,
            ResearchRow.data["metrics"]["feature_version"].astext == FEATURE_VERSION,
        )
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .limit(1)
    )
    return ResearchModels.model_validate(row.data["models"]) if row else None


def study(
    football: FootballService, fixtures: Mapping[str, list[Fixture]], cutoff: datetime
) -> Payload:
    started = monotonic()
    with football.repository.sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(913790443)"))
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
        signature = sha256(
            f"{FEATURE_VERSION}:{MODEL_VERSION}:side-goal-validation:{dataset_sha(fixtures)}:{scope}".encode()
        )
        for group in fixtures.values():
            for fixture in group:
                if fixture.result:
                    signature.update(f"{fixture.kickoff}:{fixture.result.half_time}".encode())
        digest = signature.hexdigest()
        key = f"factor-challenger:{digest}"
        if existing := db.get(ResearchRow, key):
            return existing.data
        rows = list(archive_examples(football, fixtures, cutoff))
        previous = db.scalar(
            select(ResearchRow)
            .where(
                ResearchRow.kind == "factor_challenger",
                ResearchRow.data["metrics"]["feature_version"].astext == FEATURE_VERSION,
            )
            .order_by(ResearchRow.created_at.desc())
            .limit(1)
        )
        if previous is not None:
            metadata = previous.data.get("metrics")
            if isinstance(metadata, dict) and isinstance(
                known := metadata.get("training_fixture_ids"), list
            ):
                keys = set(str(key) for key in known)
                added = [row for row in rows if row.feature.fixture not in keys]
                days = len({row.fixture.source_date for row in added})
                leagues = len({row.fixture.competition for row in added})
                removed = len(keys - {row.feature.fixture for row in rows})
                old_coverage = metadata.get("coverage")
                coverage = Counter(key for row in rows for key in row.feature.measures)
                enriched = sum(
                    count - int(prior) >= 30
                    for name, count in coverage.items()
                    if isinstance(old_coverage, dict)
                    and isinstance(prior := old_coverage.get(name, 0), int)
                )
                validated_outputs = metadata.get("joint_goals")
                ready = (
                    (len(added) >= 24 and days >= 3 and leagues >= 2)
                    or removed >= 12
                    or enriched >= 4
                    or not isinstance(validated_outputs, dict)
                    or "home_at_least_2_goals" not in validated_outputs
                )
                ResearchStore.put(
                    db,
                    f"factor-readiness:{digest}",
                    "factor_readiness",
                    {
                        "added": len(added),
                        "days": days,
                        "leagues": leagues,
                        "removed": removed,
                        "materially_enriched_columns": enriched,
                        "ready": ready,
                    },
                    datetime.now(UTC),
                )
                if not ready:
                    return previous.data
        trained, metrics = analyze(rows, digest, datetime.now(UTC))
        now = datetime.now(UTC)
        payload: Payload = {
            "models": trained.model_dump(mode="json"),
            "metrics": metrics,
            "elapsed_seconds": round(monotonic() - started, 3),
        }
        ResearchStore.put(db, key, "factor_challenger", payload, now)
        return payload
