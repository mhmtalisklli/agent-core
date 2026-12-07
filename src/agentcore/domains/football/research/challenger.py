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
    ablations = {}
    feature_families = sorted({family(key) for key in model.names})
    for group in feature_families:
        ablated = fit(train, category, model.penalty, excluded=frozenset({group}))
        if model.dispersion:
            ablated = ablated.model_copy(update={"dispersion": model.dispersion})
        result = measure(test, test_days, ablated, threshold)
        result["delta_vs_full"] = result["log_loss"] - metrics[selected]["log_loss"]
        ablations[group] = result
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
    _, _, held = partition(rows)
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
        for minimum in GOAL_THRESHOLDS:
            key = f"at_least_{minimum}_goals"
            a[key], b[key] = (
                list(goal_threshold(a["total_goals"], minimum)),
                list(goal_threshold(b["total_goals"], minimum)),
            )
            observed[key] = int(sum(goals) >= minimum)
        for name, truth in observed.items():
            for key in (name, f"{row.fixture.competition}:{name}"):
                pairs[key].append((a[name], b[name], truth, row.fixture.source_date))
    return {
        name: {
            "reference": score([(a, y) for a, _, y, _ in values]).model_dump(mode="json"),
            "multi_factor": score([(b, y) for _, b, y, _ in values]).model_dump(mode="json"),
            "paired_interval": paired_week_interval(
                [(day, loss(b, y) - loss(a, y)) for a, b, y, day in values]
            ),
        }
        for name, values in pairs.items()
    }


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
            f"{FEATURE_VERSION}:{MODEL_VERSION}:{dataset_sha(fixtures)}:{scope}".encode()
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
        trained, metrics = analyze(rows, digest, datetime.now(UTC))
        now = datetime.now(UTC)
        payload: Payload = {
            "models": trained.model_dump(mode="json"),
            "metrics": metrics,
            "elapsed_seconds": round(monotonic() - started, 3),
        }
        ResearchStore.put(db, key, "factor_challenger", payload, now)
        return payload
