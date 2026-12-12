"""Regularized competition calibration of immutable match-score grids."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from json import dumps
from math import exp
from typing import TYPE_CHECKING

import numpy as np
from pydantic import AwareDatetime
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Contract, Payload
from agentcore.domains.football.daily.evaluation import Settlement, current_evaluations
from agentcore.domains.football.daily.math import score, valid
from agentcore.domains.football.daily.service import ISTANBUL, DailyMatch, DailyRun, audited_matches
from agentcore.domains.football.research.events import SCORE_GRID_SIZE, Registry, project_goals
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

VERSION = "competition_result_shrinkage_v1"
CANDIDATE = "result_calibration_candidate"
SHADOW = "result_calibration_shadow"
SEAL = "result_calibration_seal"
SETTLEMENT = "result_calibration_evaluation"
DIAGNOSTIC = "result_calibration_diagnostic"
LOCK = 913790459
COUNT_FAMILIES = ("total_goals", "home_goals", "away_goals")
type Vector = tuple[float, float, float]


class Candidate(Contract):
    version: str = VERSION
    trained_at: AwareDatetime
    global_offset: Vector
    competition_offsets: dict[str, Vector]
    fixtures: tuple[str, ...]
    matchdays: int
    primary_metric: str = "paired_result_log_loss"
    minimum_prospective_fixtures: int = 100
    owner_promotion_required: bool = True


class Shadow(Contract):
    artifact: str
    version: str = VERSION
    fixture: str
    competition: str
    kickoff: AwareDatetime
    forecast: str
    base_cutoff: AwareDatetime
    issued_at: AwareDatetime
    training_cutoff: AwareDatetime
    probabilities: dict[str, list[float]]


@dataclass(frozen=True)
class Example:
    run: DailyRun
    match: DailyMatch
    actual: Settlement
    available_at: datetime

    @property
    def result(self) -> int:
        assert self.actual.outcome.score is not None
        return sign(*self.actual.outcome.score)


def sign(home: int, away: int) -> int:
    return 0 if home > away else 1 if home == away else 2


def raw_result(match: DailyMatch) -> list[float]:
    bundle = match.comparison
    if bundle is None or bundle.challenger is None:
        return []
    return bundle.challenger.probabilities.get("result", [])


def offset(rows: list[Example], prior: Vector, penalty: float) -> Vector:
    return fit_offsets(
        [raw_result(row.match) for row in rows], [row.result for row in rows], prior, penalty
    )


def fit_offsets(
    probabilities: list[list[float]], actual: list[int], prior: Vector, penalty: float
) -> Vector:
    base = np.log(np.maximum(1e-12, np.array(probabilities)))
    target = np.bincount(actual, minlength=3)
    center = np.array(prior, dtype=float)
    estimate = center.copy()
    for _ in range(25):
        logits = base + estimate
        weights = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = weights / weights.sum(axis=1, keepdims=True)
        grad = probs.sum(axis=0) - target + penalty * (estimate - center)
        fisher = np.diag(probs.sum(axis=0)) - probs.T @ probs + penalty * np.eye(3)
        step = np.linalg.solve(fisher, grad)
        estimate -= step
        if np.max(np.abs(step)) <= 1e-9:
            break
    return float(estimate[0]), float(estimate[1]), float(estimate[2])


def fit(rows: list[Example], cutoff: datetime) -> Candidate:
    if not rows or any(row.available_at > cutoff for row in rows):
        raise ValueError("Calibration requires observable result labels")
    pooled = offset(rows, (0, 0, 0), 18)
    leagues: dict[str, list[Example]] = defaultdict(list)
    for row in rows:
        leagues[row.match.competition].append(row)
    return Candidate(
        trained_at=cutoff,
        global_offset=pooled,
        competition_offsets={
            name: offset(subset, pooled, 24)
            for name, subset in leagues.items()
            if len(subset) >= 12
        },
        fixtures=tuple(sorted(row.match.fixture for row in rows)),
        matchdays=len(
            {row.actual.kickoff.astimezone(ISTANBUL).date() for row in rows if row.actual.kickoff}
        ),
    )


def tilt_grid(flat: list[float], shift: Vector) -> list[list[float]]:
    size = SCORE_GRID_SIZE
    if len(flat) != size**2 or not valid(flat):
        raise ValueError("The archived score grid is invalid")
    weights = tuple(exp(value - max(shift)) for value in shift)
    values = [
        [flat[home * size + away] * weights[sign(home, away)] for away in range(size)]
        for home in range(size)
    ]
    total = sum(sum(row) for row in values)
    return [[value / total for value in row] for row in values]


def project(model: Candidate, match: DailyMatch, registry: Registry) -> dict[str, list[float]]:
    bundle = match.comparison
    if bundle is None or bundle.challenger is None:
        return {}
    flat = bundle.challenger.probabilities.get("scoreline", [])
    if len(flat) != SCORE_GRID_SIZE**2 or not valid(flat):
        return {}
    shift = model.competition_offsets.get(match.competition, model.global_offset)
    return project_goals(tilt_grid(flat, shift), registry.goals())


def examples(
    db: Session, now: datetime, audited: list[tuple[DailyRun, DailyMatch]]
) -> list[Example]:
    labels = {
        (item.forecast, item.fixture): (item, row.created_at)
        for row in current_evaluations(db, as_of=now, start=now - timedelta(days=90), end=now)
        if (item := Settlement.model_validate(row.data)).outcome.score is not None
    }
    values: dict[str, Example] = {}
    for run, match in audited:
        result = raw_result(match)
        if (
            run.record_key is not None
            and len(result) == 3
            and valid(result)
            and (proof := labels.get((run.record_key, match.fixture)))
        ):
            values.setdefault(match.fixture, Example(run, match, *proof))
    return list(values.values())


def fingerprint(values: object) -> str:
    return sha256(dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def new_candidate(
    db: Session, rows: list[Example], now: datetime
) -> tuple[ResearchRow, Candidate] | None:
    usable = [row for row in rows if row.available_at <= now]
    days = {row.actual.kickoff.astimezone(ISTANBUL).date() for row in usable if row.actual.kickoff}
    if len(usable) < 20 or len(days) < 3:
        return None
    signature = fingerprint(
        sorted((x.match.fixture, x.run.record_key, raw_result(x.match), x.result) for x in usable)
    )
    key = f"{CANDIDATE}:{VERSION}:{signature}"
    if not (current := db.get(ResearchRow, key)):
        model = fit(usable, now)
        ResearchStore.put(db, key, CANDIDATE, model.model_dump(mode="json"), now)
        current = db.get(ResearchRow, key)
        assert current is not None
    return current, Candidate.model_validate(current.data)


def sealed_inputs(match: DailyMatch, shadow: Shadow) -> Payload:
    bundle = match.comparison
    if bundle is None or bundle.challenger is None:
        return {}
    return {
        "baseline_sha256": fingerprint(bundle.challenger.probabilities),
        "input_snapshot_sha256": fingerprint(match.model_dump(mode="json")),
        "candidate_sha256": fingerprint(shadow.probabilities),
        "artifact": shadow.artifact,
    }


def freeze(db: Session, key: str, shadow: Shadow, match: DailyMatch) -> None:
    verified = max(shadow.issued_at, datetime.now(UTC))
    if shadow.fixture == match.fixture and shadow.issued_at <= verified < shadow.kickoff:
        details = sealed_inputs(match, shadow)
        if details:
            ResearchStore.put(db, f"{SEAL}:{fingerprint(key)}", SEAL, details, verified)


def capture(
    db: Session,
    rows: list[tuple[DailyRun, DailyMatch]],
    artifact: ResearchRow,
    model: Candidate,
    now: datetime,
) -> int:
    kept = set(model.fixtures)
    count = 0
    for run, match in rows:
        if (
            not run.record_key
            or not match.kickoff
            or not run.created_at < now < match.kickoff
            or model.trained_at > now
            or match.fixture in kept
        ):
            continue
        key = f"{SHADOW}:{fingerprint([artifact.key, match.fixture])}"
        if previous := db.get(ResearchRow, key):
            if (
                not db.get(ResearchRow, f"{SEAL}:{fingerprint(key)}")
                and previous.data.get("forecast") == run.record_key
            ):
                freeze(db, key, Shadow.model_validate(previous.data), match)
            continue
        registry = run.event_registry or Registry.load()
        distributions = project(model, match, registry)
        if not distributions or not match.comparison or not match.comparison.challenger:
            continue
        issued = max(now, datetime.now(UTC))
        if not artifact.created_at <= issued < match.kickoff:
            continue
        shadow = Shadow(
            artifact=artifact.key,
            fixture=match.fixture,
            competition=match.competition,
            kickoff=match.kickoff,
            forecast=run.record_key,
            base_cutoff=run.start,
            issued_at=issued,
            training_cutoff=model.trained_at,
            probabilities=distributions,
        )
        ResearchStore.put(db, key, SHADOW, shadow.model_dump(mode="json"), issued)
        freeze(db, key, shadow, match)
        count += 1
    return count


def comparison(
    snapshot: dict[str, list[float]], actual: Settlement
) -> dict[str, tuple[list[float], int]]:
    if actual.outcome.score is None:
        return {}
    home, away = actual.outcome.score
    outcomes = {
        "result": sign(home, away),
        "total_goals": home + away,
        "home_goals": home,
        "away_goals": away,
        "both_score": int(home > 0 and away > 0),
    }
    return {name: (snapshot[name], value) for name, value in outcomes.items() if name in snapshot}


def record_shadow_settlements(db: Session, now: datetime) -> int:
    shadows = list(
        db.scalars(
            select(ResearchRow).where(
                ResearchRow.kind == SHADOW,
                ResearchRow.created_at <= now,
            )
        )
    )
    if not shadows:
        return 0
    actuals = {
        (item.forecast, item.fixture): item
        for row in current_evaluations(db, as_of=now)
        if (item := Settlement.model_validate(row.data)).outcome.score is not None
    }
    added = 0
    for row in shadows:
        shadow = Shadow.model_validate(row.data)
        result = actuals.get((shadow.forecast, shadow.fixture))
        if (
            result is None
            or result.kickoff != shadow.kickoff
            or not shadow.training_cutoff <= shadow.issued_at < shadow.kickoff <= now
            or shadow.issued_at != row.created_at
        ):
            continue
        identifier = fingerprint([row.key, result.fingerprint])
        key = f"{SETTLEMENT}:{identifier}"
        if db.get(ResearchRow, key):
            continue
        artifact = db.get(ResearchRow, shadow.artifact)
        source = db.get(ResearchRow, result.forecast)
        if not artifact or not source:
            continue
        candidate = Candidate.model_validate(artifact.data)
        if result.fixture in candidate.fixtures or artifact.created_at > shadow.issued_at:
            continue
        run = DailyRun.model_validate(source.data)
        match = next((m for m in run.rows if m.fixture == result.fixture), None)
        if match is None or not match.comparison or not match.comparison.challenger:
            continue
        seal = db.get(ResearchRow, f"{SEAL}:{fingerprint(row.key)}")
        if (
            not seal
            or not shadow.issued_at <= seal.created_at < shadow.kickoff
            or seal.data != sealed_inputs(match, shadow)
        ):
            continue
        distributions = {
            "calibrated": shadow.probabilities,
            "adaptive": match.comparison.challenger.probabilities,
            "reference": match.comparison.reference.probabilities,
        }
        if match.adaptive_shadow:
            distributions["rolling"] = match.adaptive_shadow.goals.probabilities
        ResearchStore.put(
            db,
            key,
            SETTLEMENT,
            {
                "shadow": row.key,
                "fixture": result.fixture,
                "artifact": shadow.artifact,
                "kickoff": shadow.kickoff.isoformat(),
                "outcome_revision": result.fingerprint,
                "observed": {
                    name: value
                    for name, (_, value) in comparison(
                        match.comparison.challenger.probabilities, result
                    ).items()
                },
                "scores": {
                    name: {
                        target: score([(prior, actual)], count=target in COUNT_FAMILIES).model_dump(
                            mode="json"
                        )
                        for target, (prior, actual) in comparison(probs, result).items()
                    }
                    for name, probs in distributions.items()
                },
            },
            now,
        )
        added += 1
    return added


def diagnostic(db: Session, rows: list[Example], now: datetime) -> Payload:
    days = sorted(
        {row.actual.kickoff.astimezone(ISTANBUL).date() for row in rows if row.actual.kickoff}
    )
    if len(days) < 3:
        return {"state": "insufficient_history"}
    # Fixed before fitting. This is a diagnostic on already observed historical outcomes.
    holdout = [
        row
        for row in rows
        if row.actual.kickoff and row.actual.kickoff.astimezone(ISTANBUL).date() == days[-1]
    ]
    cutoff = min(row.run.created_at for row in holdout)
    holdout_keys = {row.match.fixture for row in holdout}
    training = [
        row for row in rows if row.available_at < cutoff and row.match.fixture not in holdout_keys
    ]
    if len(training) < 12 or len(holdout) < 5:
        return {
            "state": "insufficient_chronological_history",
            "train": len(training),
            "test": len(holdout),
        }
    model = fit(training, cutoff)
    registry = Registry.load()
    observations: dict[str, dict[str, list[tuple[list[float], int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in holdout:
        bundle = row.match.comparison
        if not bundle or not bundle.challenger:
            continue
        forecasts = {
            "calibrated": project(model, row.match, registry),
            "adaptive": bundle.challenger.probabilities,
            "reference": bundle.reference.probabilities,
        }
        if row.match.adaptive_shadow:
            forecasts["rolling"] = row.match.adaptive_shadow.goals.probabilities
        pairs = {name: comparison(dist, row.actual) for name, dist in forecasts.items()}
        for target in set.intersection(*(set(values) for values in pairs.values())):
            for name, values in pairs.items():
                observations[name][target].append(values[target])
    payload: Payload = {
        "state": "historical_diagnostic",
        "train": len(training),
        "test": len(holdout),
        "first_test_forecast": cutoff.isoformat(),
        "holdout_day": days[-1].isoformat(),
        "version": VERSION,
        "shared_population": True,
        "scores": {
            name: {
                target: score(pairs, count=target in COUNT_FAMILIES).model_dump(mode="json")
                for target, pairs in values.items()
            }
            for name, values in observations.items()
        },
    }
    key = f"{DIAGNOSTIC}:{fingerprint([VERSION, payload])}"
    ResearchStore.put(db, key, DIAGNOSTIC, payload, now)
    return payload


def cycle(football: "FootballService", now: datetime) -> Payload:
    with football.repository.sessions.begin() as db:
        if not db.scalar(text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": LOCK}):
            return {"state": "busy"}
        audited = list(audited_matches(db, now))
        rows = examples(db, now, audited)
        selected = new_candidate(db, rows, now)
        if selected is None:
            return {"state": "insufficient_history", "fixtures": len(rows)}
        record, model = selected
        added = capture(db, audited, record, model, now)
        experiment = diagnostic(db, rows, now)
        return {
            "state": "shadow",
            "training": len(model.fixtures),
            "issued": added,
            "diagnostic": experiment,
            "artifact": record.key,
        }
