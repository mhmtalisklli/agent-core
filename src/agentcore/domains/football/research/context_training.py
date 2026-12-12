"""Chronological ablation and rolling contextual goal candidates from open records."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import groupby
from math import sqrt
from statistics import mean

from pydantic import JsonValue
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.calendar_pressure import (
    ARCHIVE_LAG,
    UEFA,
    Calendar,
    Pressure,
    archive_cutoff,
    calendar_digest,
    coverage,
    values,
)
from agentcore.domains.football.research.context_decision import Pair, measure
from agentcore.domains.football.research.context_model import (
    GOALS,
    HEADS,
    VERSION,
    Artifact,
    Rights,
    fingerprint,
    with_factors,
)
from agentcore.domains.football.research.data_rights import LICENSES, OPEN_RIGHTS, RIGHTS_VERSION
from agentcore.domains.football.research.durable_fixtures import durable_fixture, fixture_sources
from agentcore.domains.football.research.events import Registry
from agentcore.domains.football.research.factor_models import Fitted, Point, fit
from agentcore.domains.football.research.factor_registry import DiscoveredFactor
from agentcore.domains.football.research.features import Feature, FeatureState, label
from agentcore.domains.football.research.models import rates
from agentcore.domains.football.research.store import ResearchRow, ResearchStore

STUDY = "context_calendar_study"
ARTIFACT = "context_model_artifact"
MIN_TRAINING = 300
MIN_HOLDOUT = 100


@dataclass(frozen=True)
class Example:
    item: Fixture
    feature: Feature
    pressure: Pressure
    outcome: dict[str, int]
    cutoff: datetime


def goal_outcome(score: tuple[int, int], half: tuple[int, int] | None) -> dict[str, int]:
    home, away = score
    result = {
        "home_goals": home,
        "away_goals": away,
        "total_goals": home + away,
        "both_score": int(home > 0 and away > 0),
        "result": 0 if home > away else 1 if home == away else 2,
    }
    if half and all(0 <= a <= b for a, b in zip(half, score, strict=True)):
        result.update(first_half_goals=sum(half), second_half_goals=home + away - sum(half))
    return result


def open_groups(groups: Mapping[str, list[Fixture]]) -> dict[str, list[Fixture]]:
    return {
        key: [eligible for item in fixtures if (eligible := durable_fixture(item)) is not None]
        for key, fixtures in groups.items()
    }


def examples(
    groups: Mapping[str, list[Fixture]], calendar: Calendar, now: datetime
) -> Iterable[Example]:
    for league, items in groups.items():
        if league in UEFA:
            continue
        state = FeatureState()
        wait: list[Fixture] = []
        ordered = sorted(
            (item for item in items if label(item) is not None and item.source_date < now.date()),
            key=lambda item: (item.source_date, identity(item)),
        )
        for day, batch in groupby(ordered, key=lambda item: item.source_date):
            ready = [item for item in wait if item.source_date + ARCHIVE_LAG <= day]
            for item in ready:
                state.update(item)
            wait = [item for item in wait if item.source_date + ARCHIVE_LAG > day]
            cutoff = archive_cutoff(day)
            for item in batch:
                wait.append(item)
                feature = state.feature(item, cutoff, "archive")
                result = label(item)
                if result and item.result and min(feature.home_games, feature.away_games) >= 2:
                    yield Example(
                        item,
                        feature,
                        calendar.pressure(item, cutoff, archive=True),
                        goal_outcome(result, item.result.half_time),
                        cutoff,
                    )


def predictors(feature: Feature, pressure: Pressure | None) -> dict[str, float]:
    data = {
        "control.elo_difference": (feature.home_elo - feature.away_elo) / 400,
        "control.home_form": feature.home_points or 0.0,
        "control.away_form": feature.away_points or 0.0,
    }
    if pressure:
        data.update(values(pressure))
    return data


def goal_offsets(feature: Feature) -> dict[str, float]:
    return dict(zip(HEADS["goals"], rates(feature), strict=True))


def points(
    rows: list[Example], *, context: bool, factors: tuple[DiscoveredFactor, ...] = ()
) -> dict[str, list[Point]]:
    output: dict[str, list[Point]] = defaultdict(list)
    for row in rows:
        inputs = predictors(row.feature, row.pressure if context else None)
        offsets = goal_offsets(row.feature)
        for name, offset in offsets.items():
            applicable = tuple(
                factor for factor in factors if not factor.targets or name in factor.targets
            )
            output[name].append(
                Point(
                    row.item.competition,
                    with_factors(inputs, applicable, row.item.competition),
                    row.outcome[name],
                    offset,
                )
            )
    return output


def splits(rows: list[Example]) -> tuple[float, ...]:
    verified = [row for row in rows if "first_half_goals" in row.outcome and row.item.result]
    scored = [row.item.result.half_time for row in verified if row.item.result]
    return tuple(
        (sum(pair[i] for pair in scored if pair) + 9)
        / (sum(row.outcome[f"{side}_goals"] for row in verified) + 20)
        for i, side in enumerate(("home", "away"))
    )


def train(source: dict[str, list[Point]]) -> dict[str, Fitted]:
    return {
        target: fit(batch, target, 0.12, complete_features=True) for target, batch in source.items()
    }


def coefficient_ranges(
    rows: list[Example], source: dict[str, list[Point]], fitted: dict[str, Fitted]
) -> Payload:
    days = sorted({row.item.source_date for row in rows})
    cutoffs = [days[int(len(days) * n / 5)] for n in range(1, 5)]
    folds = [sum(row.item.source_date >= day for day in cutoffs) for row in rows]
    refits = [
        train(
            {
                name: [point for i, point in enumerate(batch) if folds[i] != fold]
                for name, batch in source.items()
            }
        )
        for fold in range(5)
    ]
    report: Payload = {}
    for name, full in fitted.items():
        estimates: list[JsonValue] = []
        for index, key in enumerate(full.names):
            if key.startswith("control."):
                continue
            slope = full.weights[index] / full.scales[index]
            alternate = []
            for alternative in refits:
                model = alternative[name]
                if key in model.names:
                    j = model.names.index(key)
                    alternate.append(model.weights[j] / model.scales[j])
            margin = (
                2.776 * sqrt(4 / 5 * sum((value - mean(alternate)) ** 2 for value in alternate))
                if len(alternate) == 5
                else None
            )
            estimates.append(
                {
                    "feature": key,
                    "coefficient": slope,
                    "missing_effect": full.missing[index],
                    "jackknife_95_interval": [slope - margin, slope + margin]
                    if margin is not None
                    else None,
                }
            )
        report[name] = estimates
    return report


def compare(
    rows: list[Example], control: Artifact, candidate: Artifact, registry: Registry
) -> Payload:
    pairs = []
    for row in rows:
        base = goal_offsets(row.feature)
        _, forecasts = candidate.predict(
            row.item.competition, predictors(row.feature, row.pressure), base
        ).project(registry)
        _, reference = control.predict(
            row.item.competition, predictors(row.feature, None), base
        ).project(registry)
        pairs.append(
            Pair(
                identity(row.item),
                row.item.source_date,
                row.item.competition,
                row.outcome,
                forecasts,
                reference,
            )
        )
    output: Payload = {}
    for target in GOALS:
        batch = [row for row in pairs if target in row.actual]
        if batch:
            result = measure(batch, target, 0.05 / len(GOALS))
            output[target] = result.model_dump(mode="json")
    return output


def previous_study(db: Session) -> ResearchRow | None:
    row = ResearchRow
    return db.scalar(
        select(row)
        .where(row.kind == STUDY, row.data["family"].astext.is_(None))
        .order_by(row.created_at.desc(), row.key.desc())
        .limit(1)
    )


def learn(
    db: Session,
    groups: Mapping[str, list[Fixture]],
    versions: list[tuple[datetime, Fixture]],
    now: datetime,
    registry: Registry,
    *,
    force: bool = False,
    eligible_groups: Mapping[str, list[Fixture]] | None = None,
) -> Payload:
    # Do not hold the lifecycle lock during training. A second worker skips an in-flight fit.
    if not db.scalar(text("SELECT pg_try_advisory_xact_lock(913790470)")):
        return {"state": "training_in_progress"}
    prior = previous_study(db)
    if (
        prior
        and prior.data.get("rights_version") == RIGHTS_VERSION
        and now - prior.created_at < timedelta(days=1)
        and not force
    ):
        return prior.data
    eligible = eligible_groups if eligible_groups is not None else open_groups(groups)
    finished = [
        item
        for items in eligible.values()
        for item in items
        if item.status == "finished" and item.source_date + ARCHIVE_LAG <= now.date()
    ]
    historical = [(seen, item) for seen, item in versions if durable_fixture(item) is not None]
    version_digests = [
        (seen.isoformat(), calendar_digest(item))
        for seen, item in historical
        if item.status in {"listed", "scheduled"} and item.result is None
    ]
    dataset = fingerprint(
        (
            VERSION,
            RIGHTS_VERSION,
            registry.fingerprint(),
            sorted(calendar_digest(item) for item in finished),
            sorted(version_digests),
        )
    )
    key = f"context-study:{dataset}"
    if existing := db.get(ResearchRow, key):
        return existing.data
    calendar = Calendar(finished, versions, durable_only=True)
    rows = sorted(examples(eligible, calendar, now), key=lambda row: row.cutoff)
    days = sorted({row.cutoff for row in rows})
    source_rights = sorted(set().union(*(fixture_sources(item) for item in finished)))
    evidence: Payload = {
        "dataset": dataset,
        "rights_version": RIGHTS_VERSION,
        "rights_sources": list(source_rights),
        "state": "insufficient_chronological_support",
        "coverage": dict(coverage(row.pressure for row in rows)),
        "competitions": dict(Counter(row.item.competition for row in rows)),
        "historical_matches": len(finished),
        "open_europe_matches": sum(item.competition in UEFA for item in finished),
        "teams": len(set().union(*(calendar.clubs(item) for item in finished))),
        "verified_ongoing_rights": OPEN_RIGHTS,
        "player_minutes_used": 0,
        "archive_precision": "source_calendar_date; no retrospective next fixture inference",
    }
    if len(days) >= 30:
        boundary = days[len(days) * 4 // 5]
        training = [row for row in rows if row.cutoff + ARCHIVE_LAG < boundary]
        test = [row for row in rows if row.cutoff >= boundary]
        training_half = sum("first_half_goals" in row.outcome for row in training)
        if len(training) >= MIN_TRAINING and len(test) >= MIN_HOLDOUT and training_half >= 100:
            contextual = points(training, context=True)
            trained = train(contextual)
            shared = dict(
                family="goals",
                dataset=dataset,
                trained_at=now,
                training_through=training[-1].cutoff,
                registry=registry.fingerprint(),
                shares=splits(training),
                rights=tuple(
                    Rights(source=source, license=LICENSES[source], ongoing_training_and_use=True)
                    for source in source_rights
                ),
            )
            holdout_model = Artifact.model_validate(shared | {"heads": trained})
            reference = Artifact.model_validate(
                shared | {"heads": train(points(training, context=False))}
            )
            all_points = points(rows, context=True)
            final = train(all_points)
            artifact = Artifact.model_validate(
                shared
                | {
                    "heads": final,
                    "training_through": rows[-1].cutoff,
                    "shares": splits(rows),
                }
            )
            if artifact.check(now, registry.fingerprint()) is None:
                ResearchStore.put(
                    db, artifact.key(), ARTIFACT, artifact.model_dump(mode="json"), now
                )
                evidence.update(
                    state="trained",
                    artifact=artifact.key(),
                    weights=artifact.weight_hash(),
                    train=len(training),
                    holdout=len(test),
                    prospective_fit=len(rows),
                    prospective_fit_through=rows[-1].cutoff.isoformat(),
                    half_train=training_half,
                    half_holdout=sum("first_half_goals" in row.outcome for row in test),
                    train_end=training[-1].cutoff.isoformat(),
                    holdout_start=boundary.isoformat(),
                    holdout_end=test[-1].cutoff.isoformat(),
                    holdout_context=dict(coverage(row.pressure for row in test)),
                    ablation=compare(test, reference, holdout_model, registry),
                    coefficients=coefficient_ranges(rows, all_points, final),
                )
    ResearchStore.put(db, key, STUDY, evidence, now)
    return evidence
