"""Versioned count candidates, immutable shadow evidence and approved activation."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from math import exp, isfinite
from statistics import mean
from typing import TYPE_CHECKING

from pydantic import Field, JsonValue
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import AgentContext, Contract, RunStatus
from agentcore.domains.football.daily.math import score
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.features import Feature
from agentcore.domains.football.research.service import Request
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.persistence.models import ApprovalRow, RunRow

if TYPE_CHECKING:
    from agentcore.domains.football.daily.advanced import Example
    from agentcore.domains.football.services import FootballService

MIN_SHADOW = 100
ACTIVATION = "football_count_promotion"
TITLES = {
    "corners": "Toplam korner",
    "yellow_cards": "Sarı kartlar",
    "shots": "Şutlar",
    "shots_on_target": "İsabetli şutlar",
    "first_half_goals": "İlk yarı golleri",
}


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


class CountForecast(Contract):
    candidate: str
    category: str
    mean: float
    baseline: float
    active: bool = False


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


def gate(values: list[tuple[float, float, int]], threshold: int, minimum: int) -> bool:
    from agentcore.domains.football.daily.advanced import nll

    if len(values) < minimum:
        return False
    predicted = mean(mu for mu, _, _ in values)
    actual = mean(y for _, _, y in values)
    if abs(predicted - actual) > max(0.15, actual * 0.10):
        return False
    logloss = mean(nll(y, mu) for mu, _, y in values)
    baseline = mean(nll(y, base) for _, base, y in values)
    probabilities = [
        (threshold_probability(mu, threshold), int(y >= threshold)) for mu, _, y in values
    ]
    brier = mean((p - y) ** 2 for p, y in probabilities)
    reference = mean(
        (threshold_probability(base, threshold) - (y >= threshold)) ** 2 for _, base, y in values
    )
    return isfinite(logloss) and logloss <= baseline * 0.98 and brier <= reference


def register_candidates(
    db: Session, rows: dict[str, list[Example]], signature: str, now: datetime
) -> None:
    from agentcore.domains.football.daily.advanced import estimate, fit, partition

    marker = f"count-admission-v1:{signature}"
    if db.get(ResearchRow, marker) is not None:
        return
    occupied = {
        (model.category, model.league)
        for candidates in available(db, now).values()
        for _, model, _ in candidates
    }
    for category in TITLES:
        leagues: dict[str, list[Example]] = defaultdict(list)
        for example in rows[category]:
            leagues[example.league].append(example)
        for league, examples in leagues.items():
            if (category, league) in occupied:
                continue
            train, validation, test = partition(examples)
            if len(train) < 80 or min(len(validation), len(test)) < 40:
                continue
            baseline = max(0.01, mean(row.target for row in train))
            a, b, c, d, e, f = fit(train, baseline, 0.2)
            weights = (a, b, c, d, e, f)
            threshold = max(1, round(baseline))
            if not all(
                gate(
                    [
                        (estimate(row.features, list(weights)), baseline, row.target)
                        for row in split
                    ],
                    threshold,
                    40,
                )
                for split in (validation, test)
            ):
                continue
            candidate = Candidate(
                category=category,
                league=league,
                dataset=signature,
                weights=weights,
                baseline=baseline,
                threshold=threshold,
                train=len(train),
                validation=len(validation),
                test=len(test),
            )
            ResearchStore.put(
                db,
                f"count-candidate:{category}:{league}:{signature}",
                "count_candidate",
                candidate.model_dump(mode="json"),
                now,
            )

    ResearchStore.put(db, marker, "count_admission", {"dataset": signature}, now)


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
    feature: Feature, candidates: list[tuple[str, Candidate, bool]]
) -> list[CountForecast]:
    from agentcore.domains.football.daily.advanced import estimate

    return [
        CountForecast(
            candidate=key,
            category=model.category,
            mean=estimate(vector(feature), list(model.weights)),
            baseline=model.baseline,
            active=active,
        )
        for key, model, active in candidates
    ]


def evaluate_shadows(football: FootballService, db: Session, now: datetime) -> list[str]:
    from agentcore.domains.football.daily.advanced import labels, nll
    from agentcore.domains.football.daily.service import DailyMatch, DailyRun, settlement_state

    candidates = available(db, now)
    models = {key: model for entries in candidates.values() for key, model, _ in entries}
    active = {key for entries in candidates.values() for key, _, enabled in entries if enabled}
    if not models:
        return []
    audits: dict[str, set[str]] = defaultdict(set)
    for audit in db.scalars(select(ResearchRow).where(ResearchRow.kind == "daily_audit")):
        marker = audit.data.get("record_key")
        if isinstance(marker, str):
            passed = audit.data.get("passed")
            if isinstance(passed, list):
                audits[marker].update(item for item in passed if isinstance(item, str))
    records: list[DailyMatch] = []
    for row in db.scalars(
        select(ResearchRow)
        .where(ResearchRow.kind.in_(("daily_football", "daily_prospective_test")))
        .order_by(ResearchRow.created_at)
    ):
        if row.key in audits:
            records.extend(
                item
                for item in DailyRun.model_validate(row.data).rows
                if item.fixture in audits[row.key] and item.count_forecasts
            )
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
    details = match_evidence_many(football, settled, now)
    values: dict[str, dict[str, tuple[float, float, int]]] = defaultdict(dict)
    for snapshot in records:
        if snapshot.fixture not in settled:
            continue
        fixture = observed[snapshot.fixture]
        stats = details.get(snapshot.fixture, {}).get("stats", {})
        actual = labels(stats.get("data")) if stats.get("status") == "observed" else {}
        if fixture.result and fixture.result.half_time is not None:
            actual["first_half_goals"] = sum(fixture.result.half_time)
        for saved in snapshot.count_forecasts:
            if saved.candidate in models and saved.category in actual:
                values[saved.candidate].setdefault(
                    snapshot.fixture, (saved.mean, saved.baseline, actual[saved.category])
                )
    ready = []
    for key, model in models.items():
        seen = list(values[key].values())
        passed = gate(seen, model.threshold, MIN_SHADOW)
        probs = []
        for predicted, _, outcome in seen:
            probability = threshold_probability(predicted, model.threshold)
            probs.append(([1 - probability, probability], int(outcome >= model.threshold)))
        metrics: dict[str, JsonValue] = score(probs).model_dump(mode="json") if probs else {}
        if seen:
            metrics.update(
                count_log_loss=mean(nll(y, mu) for mu, _, y in seen),
                baseline_count_log_loss=mean(nll(y, base) for _, base, y in seen),
                count_mae=mean(abs(mu - y) for mu, _, y in seen),
                mean_bias=mean(mu - y for mu, _, y in seen),
            )
        ResearchStore.put(
            db,
            f"count-performance:{key[16:]}:{now.isoformat()}",
            "count_performance",
            {"candidate": key, "settled": len(seen), "passed": passed, "metrics": metrics},
            now,
        )
        if passed and key not in active:
            ready.append(key)
        elif not passed and len(seen) >= MIN_SHADOW and key not in active:
            ResearchStore.put(
                db,
                "count-retired:" + key.removeprefix("count-candidate:"),
                "count_retired",
                {"candidate": key, "reason": "shadow_gate_failed", "settled": len(seen)},
                now,
            )
    return ready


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
