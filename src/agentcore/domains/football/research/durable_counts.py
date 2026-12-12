"""Refit coherent count families on durable PitchAPI regulation-time observations."""

from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timedelta
from statistics import mean
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.pitch_bulk import kickoff, match_evidence_many
from agentcore.domains.football.research.calendar_pressure import (
    ARCHIVE_LAG,
    Calendar,
    calendar_digest,
)
from agentcore.domains.football.research.context_decision import log_loss
from agentcore.domains.football.research.context_model import (
    FAMILIES,
    HEADS,
    TARGETS,
    Artifact,
    CountPrior,
    Family,
    Law,
    Rights,
    fingerprint,
)
from agentcore.domains.football.research.context_training import (
    ARTIFACT,
    STUDY,
    Example,
    examples,
    predictors,
    train,
)
from agentcore.domains.football.research.data_rights import LICENSES, PITCH_RIGHTS, RIGHTS_VERSION
from agentcore.domains.football.research.durable_fixtures import fixture_sources
from agentcore.domains.football.research.durable_variants import historical_pass
from agentcore.domains.football.research.events import Registry
from agentcore.domains.football.research.factor_models import Fitted, Point
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.unified_model import (
    CONVERSION_TARGETS,
    JointModel,
    TrainingRow,
    count_head,
    fit_conversion,
    fraction,
)

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

COUNTS = "durable_count_study"
COUNT_PROTOCOL = "durable-counts-v3"


def regulation_labels(item: Fixture, evidence: Payload, now: datetime) -> dict[str, int]:
    from agentcore.domains.football.daily.advanced import count_labels, regulation_statistics

    seen = kickoff(evidence.get("retrieved_at"))
    if (
        item.kickoff is None
        or seen is None
        or not item.kickoff < seen <= now
        or evidence.get("phase") != "post_match"
        or evidence.get("status") != "observed"
        or (evidence.get("competition"), evidence.get("season")) != (item.competition, item.season)
    ):
        return {}
    observed, _, _ = regulation_statistics(evidence.get("data"), item)
    return count_labels(observed)


def family_sample(family: Family, target: dict[str, int]) -> bool:
    if not set(TARGETS[family]) <= target.keys():
        return False
    if family == "shots":
        return all(target[f"{p}_shots_on_target"] <= target[f"{p}_shots"] for p in ("home", "away"))
    return True


def shares(family: Family, rows: list[tuple[Example, dict[str, int]]]) -> tuple[float, ...]:
    if family != "shots":
        return ()
    return tuple(
        (1 + sum(y[f"{side}_shots_on_target"] for _, y in rows))
        / (3 + sum(y[f"{side}_shots"] for _, y in rows))
        for side in ("home", "away")
    )


def expected_counts(law: Law) -> dict[str, float]:
    means = dict(zip(HEADS[law.family], law.rates, strict=True))
    if law.family in {"shots", "corners"}:
        means[law.family] = sum(law.rates)
    if law.family == "shots":
        home, away = (rate * share for rate, share in zip(law.rates, law.shares, strict=True))
        means.update(
            home_shots_on_target=home, away_shots_on_target=away, shots_on_target=home + away
        )
    return means


def training_row(row: Example, outcomes: dict[str, int]) -> TrainingRow:
    return TrainingRow(
        row.feature.fixture,
        row.item.source_date,
        row.item.competition,
        predictors(row.feature, row.pressure),
        outcomes,
        (1.0, 1.0),
    )


def unified_candidate(
    ordinary: Artifact,
    fit_data: list[tuple[Example, dict[str, int]]],
    check_data: list[tuple[Example, dict[str, int]]],
    registry: Registry,
    now: datetime,
) -> tuple[Artifact, Payload] | None:
    days = sorted({row.cutoff for row, _ in fit_data})
    boundary = days[len(days) * 3 // 4]
    trained = [
        training_row(row, targets)
        for row, targets in fit_data
        if row.cutoff + ARCHIVE_LAG < boundary
    ]
    calibration = [
        training_row(row, targets) for row, targets in fit_data if row.cutoff >= boundary
    ]
    if min(len(trained), len(calibration)) < 40:
        return None
    family = ordinary.family
    heads = {
        key: head
        for key in HEADS[family]
        if (head := count_head(trained, calibration, key)) is not None
    }
    if heads.keys() != set(HEADS[family]):
        return None
    children = ("home_shots_on_target", "away_shots_on_target") if family == "shots" else ()
    allocations = tuple(
        part
        for child in children
        if (part := fraction(trained, calibration, child, child.removesuffix("_on_target")))
    )
    if len(allocations) != len(children):
        return None
    conversion: tuple[float, ...] = ()
    if children:
        joint = JointModel(counts=heads, fractions=dict(zip(children, allocations, strict=True)))
        converted = fit_conversion(joint, calibration)
        if converted.conversion_shapes.keys() <= CONVERSION_TARGETS:
            conversion = tuple(converted.conversion_shapes.get(child, 0.0) for child in children)
    dataset = fingerprint((ordinary.dataset, "unified-chronological-count-model"))
    candidate = ordinary.model_copy(
        update={
            "dataset": dataset,
            "trained_at": now,
            "recipe": "shot-volume-conversion" if children else "unified-count",
            "heads": {key: head.fit for key, head in heads.items()},
            "count_priors": {
                key: CountPrior(pooled=head.pooled_reference, by_competition=head.references)
                for key, head in heads.items()
            },
            "allocations": allocations,
            "conversion": conversion,
        }
    )
    if candidate.check(now, registry.fingerprint()):
        return None
    comparisons: dict[str, list[float]] = {target: [] for target in TARGETS[family]}
    checks = check_data[:: max(1, len(check_data) // 200)]
    for row, outcomes in checks:
        values = predictors(row.feature, row.pressure)
        offsets = dict.fromkeys(heads, 1.0)
        try:
            a = candidate.predict(row.item.competition, values, offsets).project(registry)[1]
            b = ordinary.predict(row.item.competition, values, offsets).project(registry)[1]
        except (ValueError, ArithmeticError):
            return None
        for target in comparisons:
            comparisons[target].append(
                log_loss(a[target], outcomes[target]) - log_loss(b[target], outcomes[target])
            )
    metrics: Payload = {
        key: {"log_loss_delta": mean(values), "paired": len(values)}
        for key, values in comparisons.items()
    }
    report: Payload = {
        "family": family,
        "recipe": candidate.recipe,
        "state": "ready_for_shadow" if historical_pass(metrics) else "development_holdout",
        "dataset": dataset,
        "artifact": candidate.key(),
        "weights": candidate.weight_hash(),
        "rights_sources": [right.source for right in ordinary.rights],
        "fit": len(trained),
        "calibration": len(calibration),
        "holdout": len(checks),
        "metrics": metrics,
        "holdout_comparator": "durable_contextual_poisson",
        "dispersion": {key: head.fit.dispersion for key, head in heads.items()},
        "conversion_concentration": list(conversion),
    }
    return candidate, report


def learn_counts(
    football: "FootballService",
    db: Session,
    groups: Mapping[str, list[Fixture]],
    versions: list[tuple[datetime, Fixture]],
    now: datetime,
    registry: Registry,
) -> list[Payload]:
    prior = db.scalar(
        select(ResearchRow)
        .where(
            ResearchRow.kind == COUNTS,
            ResearchRow.data["protocol"].astext == COUNT_PROTOCOL,
            ResearchRow.created_at > now - timedelta(days=1),
        )
        .order_by(ResearchRow.created_at.desc())
        .limit(1)
    )
    if prior and isinstance(saved := prior.data.get("studies"), list):
        return [item for item in saved if isinstance(item, dict)]
    all_fixtures = [item for batch in groups.values() for item in batch]
    calendar = Calendar(all_fixtures, versions, durable_only=True)
    data = sorted(examples(groups, calendar, now), key=lambda item: item.cutoff)
    stats = match_evidence_many(
        football,
        {row.feature.fixture for row in data if row.item.kickoff is not None},
        now,
        fields=("stats",),
        observed_post_match=True,
    )
    eligible = [
        (row, labels)
        for row in data
        if (
            labels := regulation_labels(
                row.item, stats.get(row.feature.fixture, {}).get("stats", {}), now
            )
        )
    ]
    if not eligible:
        return []
    signature = fingerprint(
        (
            RIGHTS_VERSION,
            COUNT_PROTOCOL,
            registry.fingerprint(),
            [
                (calendar_digest(row.item), labels, predictors(row.feature, row.pressure))
                for row, labels in eligible
            ],
        )
    )
    key = f"context-counts:{signature}"
    existing = db.get(ResearchRow, key)
    if existing and isinstance(old := existing.data.get("studies"), list):
        return [item for item in old if isinstance(item, dict)]
    studies: list[Payload] = []
    rights_ids = sorted(
        {PITCH_RIGHTS} | set().union(*(fixture_sources(item) for item in all_fixtures))
    )
    rights = tuple(
        Rights(source=source, license=LICENSES[source], ongoing_training_and_use=True)
        for source in rights_ids
    )
    for family in FAMILIES:
        if family == "goals":
            continue
        rows = [(row, y) for row, y in eligible if family_sample(family, y)]
        days = sorted({row.cutoff for row, _ in rows})
        study: Payload = {
            "family": family,
            "state": "insufficient_regulation_support",
            "eligible_rows": len(rows),
            "eligible_days": len(days),
            "competitions": dict(Counter(row.item.competition for row, _ in rows)),
            "rights_sources": list(rights_ids),
        }
        studies.append(study)
        if len(rows) < 400 or len(days) < 30:
            continue
        if family == "red_cards" and sum(y[family] > 0 for _, y in rows) < 40:
            continue
        boundary = days[len(days) * 4 // 5]
        earlier = [(row, y) for row, y in rows if row.cutoff + ARCHIVE_LAG < boundary]
        tested = [(row, y) for row, y in rows if row.cutoff >= boundary]
        if len(earlier) < 300 or len(tested) < 80:
            continue

        def fit(sample: list[tuple[Example, dict[str, int]]], family: Family) -> dict[str, Fitted]:
            return train(
                {
                    name: [
                        Point(
                            row.item.competition,
                            predictors(row.feature, row.pressure),
                            target[name],
                            1.0,
                        )
                        for row, target in sample
                    ]
                    for name in HEADS[family]
                }
            )

        dataset = fingerprint((signature, family))
        common = {
            "family": family,
            "dataset": dataset,
            "trained_at": now,
            "registry": registry.fingerprint(),
            "rights": rights,
        }
        holdout_model = Artifact.model_validate(
            common
            | {
                "training_through": earlier[-1][0].cutoff,
                "heads": fit(earlier, family),
                "shares": shares(family, earlier),
            }
        )
        artifact = Artifact.model_validate(
            common
            | {
                "training_through": rows[-1][0].cutoff,
                "heads": fit(rows, family),
                "shares": shares(family, rows),
            }
        )
        if artifact.check(now, registry.fingerprint()):
            continue
        if alternative := unified_candidate(holdout_model, earlier, tested, registry, now):
            unified, receipt = alternative
            ResearchStore.put(db, unified.key(), ARTIFACT, unified.model_dump(mode="json"), now)
            ResearchStore.put(db, f"context-study:{unified.dataset}", STUDY, receipt, now)
            studies.append(receipt)
        residuals: dict[str, list[float]] = {name: [] for name in TARGETS[family]}
        for row, outcomes in tested:
            offsets = dict.fromkeys(HEADS[family], 1.0)
            law = holdout_model.predict(
                row.item.competition, predictors(row.feature, row.pressure), offsets
            )
            estimates = expected_counts(law)
            for name in residuals:
                residuals[name].append(estimates[name] - outcomes[name])
        study.update(
            state="trained",
            artifact=artifact.key(),
            weights=artifact.weight_hash(),
            train=len(earlier),
            holdout=len(tested),
            historical={
                name: {"mae": mean(map(abs, errors)), "bias": mean(errors)}
                for name, errors in residuals.items()
            },
        )
        ResearchStore.put(db, artifact.key(), ARTIFACT, artifact.model_dump(mode="json"), now)
        ResearchStore.put(
            db,
            f"context-study:{dataset}",
            STUDY,
            study
            | {
                "dataset": dataset,
                "rights_version": RIGHTS_VERSION,
            },
            now,
        )
    ResearchStore.put(db, key, COUNTS, {"studies": list(studies), "protocol": COUNT_PROTOCOL}, now)
    return studies
