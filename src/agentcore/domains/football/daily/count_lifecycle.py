"""Versioned count candidates, immutable shadow evidence and approved activation."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from math import exp, isfinite, log
from statistics import mean, pvariance
from typing import TYPE_CHECKING

from pydantic import Field, JsonValue
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import AgentContext, Contract, Payload, RunStatus
from agentcore.domains.football.daily.math import Scores, score
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.factor_engine import FactorVector
from agentcore.domains.football.research.factor_models import Fitted
from agentcore.domains.football.research.features import Feature, label
from agentcore.domains.football.research.service import Request
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import paired_week_interval
from agentcore.persistence.models import ApprovalRow, RunRow

if TYPE_CHECKING:
    from agentcore.domains.football.contracts import Fixture
    from agentcore.domains.football.daily.advanced import Example
    from agentcore.domains.football.daily.service import DailyMatch
    from agentcore.domains.football.research.events import FixtureComparison, GoalForecast
    from agentcore.domains.football.services import FootballService

MIN_SHADOW = 100
MIN_GOAL_LEAGUE = 60
ACTIVATION = "football_count_promotion"
TITLES = {
    "corners": "Toplam korner",
    "home_corners": "Ev sahibi kornerleri",
    "away_corners": "Deplasman kornerleri",
    "yellow_cards": "Sarı kartlar",
    "red_cards": "Kırmızı kartlar",
    "shots": "Şutlar",
    "shots_on_target": "İsabetli şutlar",
    "home_shots": "Ev sahibi şutları",
    "away_shots": "Deplasman şutları",
    "home_shots_on_target": "Ev sahibi isabetli şutları",
    "away_shots_on_target": "Deplasman isabetli şutları",
    "first_half_goals": "İlk yarı golleri",
    "second_half_goals": "İkinci yarı golleri",
}


class ArchivePair(Contract):
    reference: Scores
    multi_factor: Scores
    paired_interval: tuple[float, float] | None


class Candidate(Contract):
    category: str
    league: str
    dataset: str
    weights: tuple[float, float, float, float, float, float]
    baseline: float = Field(gt=0)
    threshold: int = Field(ge=1)
    train: int
    validation: int
    test: int
    dispersion: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    fitted: Fitted | None = None


class CountForecast(Contract):
    candidate: str
    category: str
    mean: float
    baseline: float
    active: bool = False
    dispersion: float = 0.0


class Promotion(Contract):
    candidate: str = Field(pattern=r"^count-candidate:[a-z_]+:[a-z_]+:[a-f0-9]{64}$")


def vector(f: Feature) -> tuple[float, float, float, float, float, float]:
    return (
        1.0,
        min(2, abs(f.home_elo - f.away_elo) / 400),
        (f.home_attack or 0) / 4,
        (f.away_attack or 0) / 4,
        (f.home_defense or 0) / 4,
        (f.away_defense or 0) / 4,
    )


def threshold_probability(mu: float, threshold: int) -> float:
    point = exp(-mu)
    total = point
    for k in range(1, threshold):
        point *= mu / k
        total += point
    return min(1.0, max(0.0, 1 - total))


def gate(
    values: list[tuple[float, float, int]],
    threshold: int,
    minimum: int,
    *,
    dispersion: float = 0.0,
) -> bool:
    from agentcore.domains.football.daily.advanced import nll, tail_probability

    if len(values) < minimum:
        return False
    predicted = mean(mu for mu, _, _ in values)
    actual = mean(y for _, _, y in values)
    if abs(predicted - actual) > max(0.15, actual * 0.10):
        return False
    logloss = mean(nll(y, mu, dispersion) for mu, _, y in values)
    baseline = mean(nll(y, base) for _, base, y in values)
    probabilities = [
        (tail_probability(mu, dispersion, threshold), int(y >= threshold)) for mu, _, y in values
    ]
    brier = mean((p - y) ** 2 for p, y in probabilities)
    reference = mean(
        (threshold_probability(base, threshold) - (y >= threshold)) ** 2 for _, base, y in values
    )
    return isfinite(logloss) and logloss <= baseline * 0.98 and brier <= reference


def threshold_support(values: list[tuple[float, float, int]], threshold: int) -> bool:
    positive = sum(actual >= threshold for _, _, actual in values)
    return min(positive, len(values) - positive) >= 10


def register_candidates(
    db: Session, rows: dict[str, list[Example]], signature: str, now: datetime
) -> None:
    from agentcore.domains.football.daily.advanced import estimate, fit, nll, partition

    marker = f"count-admission-v3:{signature}"
    if db.get(ResearchRow, marker) is not None:
        return
    occupied = {
        (model.category, model.league)
        for candidates in available(db, now).values()
        for _, model, _ in candidates
    }
    assessments: dict[str, JsonValue] = {}
    for category in TITLES:
        leagues: dict[str, list[Example]] = defaultdict(list)
        for example in rows.get(category, []):
            leagues[example.league].append(example)
        for league, examples in leagues.items():
            marker_name = f"{league}:{category}"
            if (category, league) in occupied:
                assessments[marker_name] = {
                    "population": len(examples),
                    "decision": "candidate_pinned",
                }
                continue
            train, validation, test = partition(examples)
            assessment: Payload = {
                "population": len(examples),
                "train": len(train),
                "validation": len(validation),
                "test": len(test),
                "decision": "insufficient_chronological_support",
            }
            assessments[marker_name] = assessment
            if len(train) < 80 or min(len(validation), len(test)) < 40:
                continue
            baseline = max(0.01, mean(row.target for row in train))
            threshold = max(1, round(baseline))
            dispersion = max(0.0, (pvariance(row.target for row in train) - baseline) / baseline**2)
            alternatives = [(fit(train, baseline, 0.2), 0.0)]
            if dispersion > 1e-8:
                alternatives.append(([log(baseline), 0.0, 0.0, 0.0, 0.0, 0.0], dispersion))
            weights, shape = min(
                alternatives,
                key=lambda candidate: mean(
                    nll(row.target, estimate(row.features, candidate[0]), candidate[1])
                    for row in validation
                ),
            )
            assessment["dispersion"] = shape
            measures = [
                [(estimate(row.features, list(weights)), baseline, row.target) for row in split]
                for split in (validation, test)
            ]
            uncertainty = paired_week_interval(
                [
                    (row.day, nll(y, mu, shape) - nll(y, base))
                    for row, (mu, base, y) in zip(test, measures[1], strict=True)
                ]
            )
            assessment["test_paired_week_interval"] = list(uncertainty) if uncertainty else None
            assessment["decision"] = "performance_gate_failed"
            if (
                uncertainty is None
                or uncertainty[1] >= 0
                or not all(
                    threshold_support(pairs, threshold)
                    and gate(pairs, threshold, 40, dispersion=shape)
                    for pairs in measures
                )
            ):
                continue
            a, b, c, d, e, f = weights
            candidate = Candidate(
                category=category,
                league=league,
                dataset=signature,
                weights=(a, b, c, d, e, f),
                baseline=baseline,
                threshold=threshold,
                train=len(train),
                validation=len(validation),
                test=len(test),
                dispersion=shape,
            )
            assessment["decision"] = "shadow_registered"
            ResearchStore.put(
                db,
                f"count-candidate:{category}:{league}:{signature}",
                "count_candidate",
                candidate.model_dump(mode="json"),
                now,
            )

    ResearchStore.put(
        db, marker, "count_admission", {"dataset": signature, "assessments": assessments}, now
    )


def available(db: Session, cutoff: datetime) -> dict[str, list[tuple[str, Candidate, bool]]]:
    active = {
        row.input.get("candidate")
        for row in db.scalars(
            select(RunRow).where(
                RunRow.workflow_id == ACTIVATION,
                RunRow.status == RunStatus.SUCCEEDED,
                RunRow.updated_at <= cutoff,
            )
        )
    }
    retired = {
        row.data.get("candidate")
        for row in db.scalars(
            select(ResearchRow).where(
                ResearchRow.kind == "count_retired", ResearchRow.created_at <= cutoff
            )
        )
    }
    result: dict[str, list[tuple[str, Candidate, bool]]] = defaultdict(list)
    for row in db.scalars(
        select(ResearchRow).where(
            ResearchRow.kind == "count_candidate", ResearchRow.created_at <= cutoff
        )
    ):
        if row.key in retired and row.key not in active:
            continue
        model = Candidate.model_validate(row.data)
        result[model.league].append((row.key, model, row.key in active))
    return result


def forecasts(
    feature: Feature,
    candidates: list[tuple[str, Candidate, bool]],
    expanded: FactorVector | None = None,
) -> list[CountForecast]:
    from agentcore.domains.football.daily.advanced import estimate

    result = []
    for key, model, active in candidates:
        if model.fitted:
            if (
                expanded is None
                or expanded.fixture != feature.fixture
                or expanded.cutoff != feature.cutoff
            ):
                continue
            mu = model.fitted.predict(expanded.inputs(), feature.competition, model.baseline)
        else:
            mu = estimate(vector(feature), list(model.weights))
        result.append(
            CountForecast(
                candidate=key,
                category=model.category,
                mean=mu,
                baseline=model.baseline,
                active=active,
                dispersion=model.dispersion,
            )
        )
    return result


def register_multifactor(db: Session, report: Payload, now: datetime) -> None:
    from agentcore.domains.football.research.challenger import ResearchModels

    bundle = ResearchModels.model_validate(report["models"])
    metrics = report["metrics"]
    if not isinstance(metrics, dict) or not isinstance(counts := metrics.get("counts"), dict):
        return
    provenance = metrics.get("event_provenance")
    goals = metrics.get("joint_goals")
    if bundle.registry and isinstance(provenance, dict) and isinstance(goals, dict):
        pairs = [
            ArchivePair.model_validate(goals[event])
            for event in ("result", "scoreline")
            if event in goals
        ]
        population = provenance.get("population")
        if (
            len(pairs) == 2
            and isinstance(population, dict)
            and (interval := pairs[0].paired_interval) is not None
            and interval[1] < 0
            and all(
                g.multi_factor.log_loss < g.reference.log_loss
                and g.multi_factor.brier <= g.reference.brier
                and g.multi_factor.ece <= 0.15
                for g in pairs
            )
        ):
            sizes = {
                name: group["n"] for name, group in population.items() if isinstance(group, dict)
            }
            candidate = Candidate.model_validate(
                {
                    "category": "joint_goals",
                    "league": "all",
                    "dataset": bundle.dataset,
                    "weights": (0, 0, 0, 0, 0, 0),
                    "baseline": 1,
                    "threshold": 1,
                    "train": sizes["train"],
                    "validation": sizes["validation"],
                    "test": sizes["held_out"],
                }
            )
            ResearchStore.put(
                db,
                f"count-candidate:joint_goals:all:{bundle.dataset}",
                "count_candidate",
                candidate.model_dump(mode="json"),
                now,
            )
    occupied = {
        (model.league, model.category)
        for group in available(db, now).values()
        for _, model, _ in group
    }
    for category in TITLES.keys() & bundle.models.keys() & counts.keys():
        result = counts[category]
        if not isinstance(result, dict) or not isinstance(leagues := result.get("by_league"), dict):
            continue
        for league, diagnostics in leagues.items():
            if (
                (league, category) in occupied
                or not isinstance(diagnostics, dict)
                or diagnostics.get("decision") != "eligible_for_shadow"
            ):
                continue
            model = bundle.models[category]
            refs = bundle.references[category]
            baseline = refs.get(league, refs["*"])
            candidate = Candidate.model_validate(
                {
                    "category": category,
                    "league": league,
                    "dataset": bundle.dataset,
                    "weights": (0.0,) * 6,
                    "baseline": baseline,
                    "threshold": max(1, round(baseline)),
                    "train": diagnostics["train"],
                    "validation": diagnostics["validation"],
                    "test": diagnostics["test"],
                    "fitted": model,
                    "dispersion": model.dispersion,
                }
            )
            ResearchStore.put(
                db,
                f"count-candidate:{category}:{league}:{bundle.dataset}",
                "count_candidate",
                candidate.model_dump(mode="json"),
                now,
            )


def evaluate_shadows(football: FootballService, db: Session, now: datetime) -> list[str]:
    from agentcore.domains.football.daily.advanced import labels, nll, tail_probability
    from agentcore.domains.football.daily.service import audited_matches, settlement_state

    candidates = available(db, now)
    models = {key: model for entries in candidates.values() for key, model, _ in entries}
    active = {key for entries in candidates.values() for key, _, enabled in entries if enabled}
    if not models:
        return []
    goal_models = {key: model for key, model in models.items() if model.category == "joint_goals"}
    records = [
        item
        for _, item in audited_matches(db, now)
        if item.count_forecasts or (goal_models and item.comparison and item.comparison.challenger)
    ]
    observed = {
        identity(row): row
        for fixtures in football.research.rows(Request(), now).values()
        for row in fixtures
    }
    settled = {
        row.fixture
        for row in records
        if settlement_state(row, observed.get(row.fixture), now) == "settled"
    }
    details = match_evidence_many(
        football, settled, now, fields=("stats",), observed_post_match=True
    )
    values: dict[str, dict[str, tuple[date, float, float, int]]] = defaultdict(dict)
    for snapshot in records:
        if snapshot.fixture not in settled or snapshot.kickoff is None:
            continue
        fixture = observed[snapshot.fixture]
        stats = details.get(snapshot.fixture, {}).get("stats", {})
        actual = (
            labels(stats.get("data"), fixture=fixture)
            if (stats.get("status") == "observed" and stats.get("phase") == "post_match")
            else {}
        )
        if fixture.result and (half := fixture.result.half_time) is not None:
            regulation = label(fixture)
            if regulation is not None and all(
                0 <= h <= g for h, g in zip(half, regulation, strict=True)
            ):
                actual["first_half_goals"] = sum(half)
                actual["second_half_goals"] = sum(regulation) - sum(half)
        for saved in snapshot.count_forecasts:
            if saved.candidate in models and saved.category in actual:
                values[saved.candidate].setdefault(
                    snapshot.fixture,
                    (snapshot.kickoff.date(), saved.mean, saved.baseline, actual[saved.category]),
                )
    ready = [
        key
        for key, model in goal_models.items()
        if evaluate_goal_shadow(db, now, key, model, records, settled, observed, key in active)
    ]
    for key, model in models.items():
        if model.category == "joint_goals":
            continue
        examples = list(values[key].values())
        seen = [(mu, base, actual) for _, mu, base, actual in examples]
        interval = (
            paired_week_interval(
                [
                    (day, nll(actual, mu, model.dispersion) - nll(actual, base))
                    for day, mu, base, actual in examples
                ]
            )
            if len(seen) >= MIN_SHADOW and threshold_support(seen, model.threshold)
            else None
        )
        passed = (
            interval is not None
            and interval[1] < 0
            and gate(seen, model.threshold, MIN_SHADOW, dispersion=model.dispersion)
        )
        probs = []
        for predicted, _, outcome in seen:
            probability = tail_probability(predicted, model.dispersion, model.threshold)
            probs.append(([1 - probability, probability], int(outcome >= model.threshold)))
        metrics: dict[str, JsonValue] = score(probs).model_dump(mode="json") if probs else {}
        if seen:
            metrics.update(
                count_log_loss=mean(nll(y, mu, model.dispersion) for mu, _, y in seen),
                baseline_count_log_loss=mean(nll(y, base) for _, base, y in seen),
                count_mae=mean(abs(mu - y) for mu, _, y in seen),
                mean_bias=mean(mu - y for mu, _, y in seen),
                paired_week_interval=list(interval) if interval else None,
            )
        ResearchStore.put(
            db,
            f"count-performance:{key[16:]}:{now.isoformat()}",
            "count_performance",
            {
                "candidate": key,
                "settled": len(seen),
                "passed": passed,
                "metrics": metrics,
                "needs_review": key in active and interval is not None and not passed,
            },
            now,
        )
        if passed and key not in active:
            ready.append(key)
        elif interval is not None and key not in active:
            ResearchStore.put(
                db,
                "count-retired:" + key.removeprefix("count-candidate:"),
                "count_retired",
                {"candidate": key, "reason": "shadow_gate_failed", "settled": len(seen)},
                now,
            )
    return ready


def evaluate_goal_shadow(
    db: Session,
    now: datetime,
    key: str,
    model: Candidate,
    records: list[DailyMatch],
    settled: set[str],
    actual: dict[str, Fixture],
    active: bool,
) -> bool:
    from agentcore.domains.football.research.events import actual_goal_event
    from agentcore.domains.football.research.goal_audit import loss

    selected: dict[str, tuple[DailyMatch, FixtureComparison, GoalForecast]] = {}
    for row in records:
        comparison = row.comparison
        if row.fixture in settled and comparison and comparison.challenger:
            candidate = comparison.challenger
            if candidate.identity.artifact == model.dataset and candidate.status in {
                "shadow",
                "approved",
            }:
                selected.setdefault(row.fixture, (row, comparison, candidate))
    events: dict[str, JsonValue] = {}
    competitions: dict[str, dict[str, JsonValue]] = defaultdict(dict)
    reference_results: dict[str, Scores] = {}
    candidate_results: dict[str, Scores] = {}
    champion = None
    interval = None
    if selected:
        _, _, champion = next(iter(selected.values()))
        for event, definition in champion.definitions.items():
            left, right, differences = [], [], []
            league_samples: dict[str, list[tuple[list[float], list[float], int]]] = defaultdict(
                list
            )
            for row, comparison, candidate in selected.values():
                observed = label(actual[row.fixture])
                if not observed or not row.kickoff or candidate.identity != champion.identity:
                    continue
                truth = actual_goal_event(definition, *observed)
                ref = comparison.reference.probabilities[event]
                alternative = candidate.probabilities[event]
                left.append((ref, truth))
                right.append((alternative, truth))
                differences.append(
                    (row.kickoff.date(), loss(alternative, truth) - loss(ref, truth))
                )
                league_samples[row.competition].append((ref, alternative, truth))
            if not right:
                continue
            if event == "result":
                interval = paired_week_interval(differences)
            reference_results[event] = score(left)
            candidate_results[event] = score(right)
            events[event] = {
                "definition": definition.model_dump(mode="json"),
                "score": candidate_results[event].model_dump(mode="json"),
            }
            for league, samples in league_samples.items():
                if len(samples) < MIN_GOAL_LEAGUE:
                    continue
                ref_score = score([(ref, truth) for ref, _, truth in samples])
                fitted_score = score([(fit, truth) for _, fit, truth in samples])
                if (
                    fitted_score.brier <= ref_score.brier
                    and fitted_score.log_loss < ref_score.log_loss
                    and max(fitted_score.ece, fitted_score.event_calibration or 0) <= 0.15
                ):
                    competitions[league][event] = fitted_score.model_dump(mode="json")
    result = candidate_results.get("result")
    passed = (
        len(selected) >= MIN_SHADOW
        and interval is not None
        and interval[1] < 0
        and result is not None
        and result.balanced_accuracy is not None
        and "scoreline" in candidate_results
        and any("result" in values for values in competitions.values())
        and all(
            candidate_results[event].brier <= reference_results[event].brier
            and candidate_results[event].log_loss < reference_results[event].log_loss
            and candidate_results[event].ece <= 0.15
            for event in ("result", "scoreline")
        )
    )
    ResearchStore.put(
        db,
        f"count-performance:{key[16:]}:{now.isoformat()}",
        "count_performance",
        {
            "candidate": key,
            "settled": len(selected),
            "passed": passed,
            "metrics": result.model_dump(mode="json") if result else {},
            "paired_week_interval": list(interval) if interval else None,
            "goal_evidence": {
                "identity": champion.identity.model_dump(mode="json"),
                "registry": champion.registry,
                "artifact": champion.artifact_record,
                "training_cutoff": champion.training_cutoff.isoformat(),
                "calibration": champion.calibration,
                "events": events,
                "competitions": dict[str, JsonValue](competitions.items()),
            }
            if champion
            else None,
            "needs_review": active and len(selected) >= MIN_SHADOW and not passed,
        },
        now,
    )
    return bool(passed and not active)


async def activate(
    football: FootballService, context: AgentContext, request: Promotion
) -> Promotion:
    context.require("football:promote-count")
    with football.repository.sessions() as db:
        run = db.get(RunRow, context.run_id)
        decision = db.scalar(select(ApprovalRow).where(ApprovalRow.run_id == context.run_id))
        if (
            run is None
            or run.owner_id is None
            or decision is None
            or (decision.approved is not True or decision.decided_by != str(run.owner_id))
        ):
            raise PermissionError("An authenticated owner must approve the category")
        candidate = db.get(ResearchRow, request.candidate)
        latest = db.scalar(
            select(ResearchRow)
            .where(
                ResearchRow.kind == "count_performance",
                ResearchRow.data["candidate"].astext == request.candidate,
            )
            .order_by(ResearchRow.created_at.desc())
            .limit(1)
        )
        if (
            candidate is None
            or candidate.kind != "count_candidate"
            or latest is None
            or latest.data.get("passed") is not True
        ):
            raise ValueError("Candidate no longer satisfies the shadow gate")
    return request
