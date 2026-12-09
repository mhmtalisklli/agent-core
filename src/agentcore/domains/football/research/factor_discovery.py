"""Discover declarative features from residuals and test them on development folds."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from hashlib import sha256
from math import sqrt
from statistics import mean
from time import monotonic
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import JsonValue
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.daily.math import score
from agentcore.domains.football.research.adaptive_models import measurement_matrix, predict_many
from agentcore.domains.football.research.factor_engine import Example, archive_examples
from agentcore.domains.football.research.factor_models import ADAPTIVE_MODEL_VERSION, Array
from agentcore.domains.football.research.factor_registry import (
    DiscoveredFactor,
    factor_columns,
    factor_entries,
)
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
from agentcore.domains.football.research.validation import (
    adjusted_week_sign_p,
    paired_week_interval,
)

if TYPE_CHECKING:
    from agentcore.domains.football.contracts import Fixture
    from agentcore.domains.football.services import FootballService

DISCOVERY_VERSION = 1


def validated_factors(db: Session, cutoff: datetime) -> tuple[DiscoveredFactor, ...]:
    results = db.scalars(
        select(ResearchRow)
        .where(ResearchRow.kind == "factor_discovery", ResearchRow.created_at <= cutoff)
        .order_by(ResearchRow.created_at, ResearchRow.key)
    )
    known: dict[str, DiscoveredFactor] = {}
    for row in results:
        registered = row.data.get("registered")
        for value in registered if isinstance(registered, list) else ():
            factor = DiscoveredFactor.model_validate(value)
            known[factor.identifier] = factor
    return tuple(known[key] for key in sorted(known))


def specialist_priorities(db: Session, cutoff: datetime) -> frozenset[tuple[str, str]]:
    decisions = db.scalars(
        select(ResearchRow.data["analysis"]["findings"])
        .where(
            ResearchRow.kind == "daily_ai_research",
            ResearchRow.key.startswith("football-research-job:discovery:"),
            ResearchRow.created_at <= cutoff,
        )
        .order_by(ResearchRow.created_at.desc())
        .limit(40)
    )
    result = set()
    for findings in decisions:
        for finding in findings if isinstance(findings, list) else ():
            if not isinstance(finding, dict) or not isinstance(
                target := finding.get("target"), str
            ):
                continue
            for field in ("test", "alternative_test"):
                key = finding.get(field)
                if isinstance(key, str) and key.startswith("discovery_"):
                    result.add((target, key.removeprefix("discovery_")))
    return frozenset(result)


def previous_proposals(
    db: Session, cutoff: datetime, preferred: frozenset[tuple[str, str]]
) -> dict[str, tuple[DiscoveredFactor, ...]]:
    prior = db.scalar(
        select(ResearchRow)
        .where(ResearchRow.kind == "factor_discovery", ResearchRow.created_at <= cutoff)
        .order_by(ResearchRow.created_at.desc(), ResearchRow.key.desc())
        .limit(1)
    )
    if not prior:
        return {}
    ranked: dict[str, list[tuple[int, float, str, DiscoveredFactor]]] = defaultdict(list)
    for group in ("evaluated", "screened"):
        candidates = prior.data.get(group)
        if not isinstance(candidates, dict):
            continue
        for key, row in candidates.items():
            target, _, identifier = key.partition(":")
            if not isinstance(row, dict) or not isinstance(spec := row.get("calculation"), dict):
                continue
            loss = row.get("training_loss_delta", row.get("training_delta"))
            if row.get("decision") == "supported" or not isinstance(loss, int | float):
                continue
            rank = 0 if (target, identifier) in preferred else 1 if group == "evaluated" else 2
            ranked[target].append(
                (rank, float(loss), identifier, DiscoveredFactor.model_validate(spec))
            )
    return {
        target: tuple(part[-1] for part in sorted(items, key=lambda part: part[:3])[:2])
        for target, items in ranked.items()
    }


def candidates(
    rows: Sequence[Example],
    residual: Array,
    number: int,
) -> list[DiscoveredFactor]:
    samples = [row.feature.inputs() for row in rows]
    names = sorted({key for row in samples for key in row if not key.startswith("discovered.")})
    ranked = []
    for key in names:
        raw = np.asarray([row.get(key, np.nan) for row in samples], dtype=np.float64)
        known = np.isfinite(raw)
        if known.sum() < 80:
            continue
        data = raw[known]
        spread = float(data.std())
        if spread <= 1e-8:
            continue
        centered = (data - data.mean()) / spread
        signal = abs(float(centered @ residual[known])) / sqrt(len(data))
        ranked.append((signal, key, float(np.median(data))))
    ranked.sort(reverse=True)
    anchors = ranked[:number]
    possible = {}
    for index, (_, left, center) in enumerate(anchors):
        variants = [
            DiscoveredFactor(operation="nonlinear", left=left, right=left, threshold=center)
        ]
        if left.startswith("home."):
            counterpart = left.replace("home.", "away.", 1)
            if counterpart in names:
                variants.append(
                    DiscoveredFactor(operation="relative", left=left, right=counterpart)
                )
        if left.startswith("away."):
            counterpart = left.replace("away.", "home.", 1)
            if counterpart in names:
                variants.append(
                    DiscoveredFactor(operation="relative", left=counterpart, right=left)
                )
        for _, right, threshold in anchors[index + 1 :]:
            pair = sorted((left, right))
            variants.extend(
                (
                    DiscoveredFactor(operation="interaction", left=pair[0], right=pair[1]),
                    DiscoveredFactor(
                        operation="conditional", left=left, right=right, threshold=threshold
                    ),
                )
            )
        possible.update({candidate.identifier: candidate for candidate in variants})
    return list(possible.values())


def values(spec: DiscoveredFactor, rows: Sequence[Example]) -> Array:
    result = []
    for row in rows:
        left, right = row.feature.measures.get(spec.left), row.feature.measures.get(spec.right)
        result.append(spec.value(left.value, right.value) if left and right else np.nan)
    raw = np.asarray(result, dtype=np.float64)
    return np.where(np.isfinite(raw), raw, np.nan)


def intervention(raw: Array, center: float, spread: float, coefficient: float) -> Array:
    return np.asarray(
        np.where(
            np.isfinite(raw), np.exp(coefficient * np.clip((raw - center) / spread, -5, 5)), 1
        ),
        dtype=np.float64,
    )


def learn(raw: Array, actual: Array, baseline: Array) -> tuple[float, float, float] | None:
    known = np.isfinite(raw)
    if known.sum() < 80:
        return None
    center, scale = float(raw[known].mean()), float(raw[known].std())
    if scale <= 1e-8:
        return None
    x = np.clip((raw[known] - center) / scale, -5, 5)
    offset, labels = baseline[known], actual[known]
    coefficient = 0.0
    for _ in range(12):
        current = offset * np.exp(np.clip(coefficient * x, -5, 5))
        weight = 0.1 * len(x)
        step = float((x @ (current - labels) + weight * coefficient) / ((x**2) @ current + weight))
        coefficient = float(np.clip(coefficient - step, -1, 1))
        if abs(step) < 1e-7:
            break
    return center, scale, coefficient


def examine(
    candidate: DiscoveredFactor,
    rows: Sequence[Example],
    category: str,
    baseline: Array,
    learned: tuple[float, float, float],
    threshold: int,
    dispersion: float,
) -> tuple[dict[str, Any], list[tuple[date, float]]]:
    from agentcore.domains.football.daily.advanced import nll, tail_probability

    raw = values(candidate, rows)
    valid = np.isfinite(raw)
    correction = intervention(raw, *learned)
    actual = np.array([row.targets[category] for row in rows])
    delta = np.asarray(
        [
            nll(int(observed), float(mu * change), dispersion)
            - nll(int(observed), float(mu), dispersion)
            for observed, mu, change in zip(actual, baseline, correction, strict=True)
        ],
        dtype=np.float64,
    )
    leagues: dict[str, list[float]] = defaultdict(list)
    seasons: dict[str, list[float]] = defaultdict(list)
    for i, row in enumerate(rows):
        if valid[i]:
            leagues[row.fixture.competition].append(float(delta[i]))
            seasons[row.fixture.season].append(float(delta[i]))
    pairs = [(row.fixture.source_date, float(d)) for row, d in zip(rows, delta, strict=True)]
    result: dict[str, Any] = {
        "n": len(rows),
        "observed": int(valid.sum()),
        "all_loss_delta": float(delta.mean()),
        "complete_case_delta": float(delta[valid].mean()) if valid.any() else None,
        "by_competition": {
            name: {"n": len(data), "loss_delta": mean(data)} for name, data in leagues.items()
        },
        "by_season": {
            name: {"n": len(data), "loss_delta": mean(data)} for name, data in seasons.items()
        },
    }
    for name, means in (("reference", baseline), ("candidate", baseline * correction)):
        probabilities = [tail_probability(float(mu), dispersion, threshold) for mu in means]
        flags = [
            ([1 - value, value], int(observed >= threshold))
            for value, observed in zip(probabilities, actual, strict=True)
        ]
        result[name] = score(flags).model_dump(mode="json")
    return result, pairs


def search(
    rows: list[Example],
    model_payload: Payload,
    preferred: frozenset[tuple[str, str]] = frozenset(),
    replay: Mapping[str, tuple[DiscoveredFactor, ...]] | None = None,
    *,
    priority_targets: frozenset[str] = frozenset(),
) -> tuple[dict[str, Any], tuple[DiscoveredFactor, ...]]:
    from agentcore.domains.football.research.adaptive_study import (
        TARGETS,
        split,
        with_definitions,
    )
    from agentcore.domains.football.research.challenger import ResearchModels, points

    active = ResearchModels.model_validate(model_payload["models"])
    train, selection, calibration, _ = split(rows)
    samples = [
        with_definitions(pop, active.discovered_factors) for pop in (train, selection, calibration)
    ]
    screened: dict[str, Payload] = {}
    evaluations: dict[str, Any] = {}
    admitted: dict[str, DiscoveredFactor] = {}
    groups = factor_columns(True)
    sources = {name: (source, field) for name, source, field, *_ in factor_entries()}
    known = {factor.identifier for factor in active.discovered_factors}
    for target in sorted(TARGETS, key=lambda name: (name not in priority_targets, name)):
        prior = active.models.get(target)
        folds = [[row for row in pop if target in row.targets] for pop in samples]
        tr, val, cal = folds
        if prior is None or len(tr) < 80 or min(len(val), len(cal)) < 60:
            continue
        anchor = prior.model_copy(update={"calibration_offset": 0.0})
        prepared = [points(fold, target, active.references[target]) for fold in folds]
        mu = [predict_many(anchor, group, measurement_matrix(anchor, group)) for group in prepared]
        observed = np.asarray([row.targets[target] for row in tr], dtype=np.float64)
        previously_tested = {item.identifier: item for item in (replay or {}).get(target, ())}
        generated = candidates(tr, observed - mu[0], min(12, max(4, len(val) // 60)))
        proposed = {item.identifier: item for item in generated} | previously_tested
        shortlist = [candidate for key, candidate in proposed.items() if key not in known]
        scores = []
        started = monotonic()
        for hypothesis in shortlist:
            data = values(hypothesis, tr)
            learned = learn(data, observed, mu[0])
            if learned is None:
                screened[f"{target}:{hypothesis.identifier}"] = {
                    "target": target,
                    "definition": hypothesis.definition,
                    "calculation": hypothesis.model_dump(mode="json"),
                    "status": "insufficient_training_support",
                }
                continue
            relative = intervention(data, *learned)
            gain = float(np.mean(mu[0] * (relative - 1) - observed * np.log(relative)))
            scores.append((gain, hypothesis.identifier, hypothesis, learned))
        ranked = sorted(
            scores,
            key=lambda row: (
                (target, row[1]) not in preferred,
                row[1] not in previously_tested,
                row[0],
                row[1],
            ),
        )
        # Limit the runtime of a single search pulse. This does not cap the active registry.
        staged = min(len(ranked), max(3, len(val) // 100))
        for index, (gain, key, hypothesis, learned) in enumerate(ranked):
            if index >= staged:
                screened[f"{target}:{key}"] = {
                    "target": target,
                    "definition": hypothesis.definition,
                    "calculation": hypothesis.model_dump(mode="json"),
                    "status": "screened_only",
                    "training_delta": gain,
                }
                continue
            threshold = max(1, round(float(np.median(observed))))
            comparison, deltas = examine(
                hypothesis, val, target, mu[1], learned, threshold, anchor.dispersion
            )
            check, _ = examine(
                hypothesis, cal, target, mu[2], learned, threshold, anchor.dispersion
            )
            interval = paired_week_interval(deltas)
            corrected = adjusted_week_sign_p(deltas, len(shortlist) * len(TARGETS))
            leagues = tuple(
                sorted(
                    code
                    for code, effect in comparison["by_competition"].items()
                    if effect["n"] >= 30
                    and effect["loss_delta"] <= 0
                    and check["by_competition"].get(code, {}).get("n", 0) >= 15
                    and check["by_competition"][code]["loss_delta"] <= 0
                )
            )
            seasons = {
                name
                for fold in (comparison, check)
                for name, effect in fold["by_season"].items()
                if effect["n"] >= 30 and effect["loss_delta"] <= 0
            }
            passes = (
                comparison["observed"] >= 80
                and check["observed"] >= 60
                and len(leagues) >= 2
                and len(seasons) >= 2
                and interval is not None
                and interval[1] < 0
                and corrected is not None
                and corrected < 0.05
                and check["all_loss_delta"] < 0
                and check["candidate"]["brier"] <= check["reference"]["brier"]
            )
            operands = sorted({hypothesis.left, hypothesis.right})
            dependencies = [
                {"factor": name, "source": sources[name][0], "field": sources[name][1]}
                for name, keys in sorted(groups.items())
                if any(key.rsplit(".", 1)[-1] in keys for key in operands)
            ]
            decision = (
                "supported"
                if passes
                else "insufficient_validation_support"
                if comparison["observed"] < 80 or check["observed"] < 60
                else "rejected"
                if comparison["all_loss_delta"] >= 0 or check["all_loss_delta"] >= 0
                else "uncertain"
            )
            if passes:
                accepted = hypothesis.model_copy(
                    update={"competitions": leagues, "targets": (target,)}
                )
                old = admitted.get(accepted.identifier)
                if old and old.threshold == accepted.threshold:
                    accepted = accepted.model_copy(
                        update={
                            "targets": tuple(sorted(set(old.targets + accepted.targets))),
                            "competitions": tuple(sorted(set(old.competitions) & set(leagues))),
                        }
                    )
                if accepted.competitions:
                    admitted[accepted.identifier] = accepted
            evaluations[f"{target}:{key}"] = {
                "id": key,
                "version": hypothesis.version,
                "definition": hypothesis.definition,
                "origin": "training_residual_screen",
                "calculation": hypothesis.model_dump(mode="json"),
                "dependencies": operands,
                "required_sources": dependencies,
                "applicable_competitions": list(leagues),
                "stable_seasons": sorted(seasons),
                "availability_rule": "all operands available by cutoff; historical reconstruction",
                "target": target,
                "training_rows": len(tr),
                "training_loss_delta": gain,
                "coefficient": learned[2],
                "training_center": learned[0],
                "training_scale": learned[1],
                "validation": comparison,
                "calibration": check,
                "week_interval": interval,
                "adjusted_p": corrected,
                "decision": decision,
                "suggested_by_specialist": (target, key) in preferred,
                "reexamined": key in previously_tested,
                "elapsed_seconds": round(monotonic() - started, 4),
            }
    return {"evaluated": evaluations, "screened": screened}, tuple(admitted.values())


def discover(
    football: FootballService,
    fixtures: Mapping[str, list[Fixture]],
    cutoff: datetime,
    *,
    archive: Sequence[Example] | None = None,
) -> Payload:
    from agentcore.domains.football.daily.error_research import EXPERIMENT
    from agentcore.domains.football.research.adaptive_study import artifact, metrics_of

    with football.repository.sessions.begin() as db:
        db.execute(text("SELECT pg_advisory_xact_lock(913790446)"))
        model = artifact(db, cutoff, ADAPTIVE_MODEL_VERSION)
        if not model:
            return {}
        metrics = metrics_of(model.data)
        errors = list(
            db.scalars(
                select(ResearchRow)
                .where(
                    ResearchRow.kind == EXPERIMENT,
                    ResearchRow.created_at <= cutoff,
                    ResearchRow.data["status"].astext == "measured",
                )
                .order_by(ResearchRow.created_at.desc(), ResearchRow.key)
                .limit(24)
            )
        )
        scope = (model.key, tuple(row.key for row in errors))
        digest = sha256(
            f"{DISCOVERY_VERSION}:{metrics.get('protocol_revision')}:{scope}".encode()
        ).hexdigest()
        key = f"factor-discovery:{digest}"
        if prior := db.get(ResearchRow, key):
            return prior.data
        population = (
            list(archive)
            if archive is not None
            else list(archive_examples(football, fixtures, cutoff, adaptive=True))
        )
        priorities = {
            row.data.get("category") for row in errors if isinstance(row.data.get("category"), str)
        }
        preferred = specialist_priorities(db, cutoff)
        experiments, registered = search(
            population,
            model.data,
            preferred,
            previous_proposals(db, cutoff, preferred),
            priority_targets=frozenset(str(item) for item in priorities),
        )
        payload: Payload = {
            "artifact": model.key,
            "run": key,
            "version": DISCOVERY_VERSION,
            "archive_fixtures": len(population),
            "error_experiments": list[JsonValue](row.key for row in errors),
            "registered": [factor.model_dump(mode="json") for factor in registered],
            "evaluated": experiments["evaluated"],
            "screened": experiments["screened"],
        }
        ResearchStore.put(db, key, "factor_discovery", payload, datetime.now(UTC))
        return payload
