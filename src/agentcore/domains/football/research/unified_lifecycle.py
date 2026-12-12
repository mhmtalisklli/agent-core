"""Scheduled local trial training, prospective shadowing and independent settlement."""

from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from pydantic import TypeAdapter
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.adaptive_shadow import candidate_at
from agentcore.domains.football.daily.math import targets
from agentcore.domains.football.daily.service import observed, pregame_state
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.adaptive_study import current_adaptive
from agentcore.domains.football.research.factor_engine import Example, live_vectors
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.models import rates
from agentcore.domains.football.research.store import ResearchRow
from agentcore.domains.football.research.unified_evidence import (
    EvidenceWindow,
    MatchData,
    available_inputs,
    pitch_counts,
    statpal_archive,
    statpal_availability,
    statpal_counts,
)
from agentcore.domains.football.research.unified_model import (
    CONVERSION_TARGETS,
    VERSION,
    JointModel,
    TrainingRow,
)
from agentcore.domains.football.research.unified_study import (
    ARTIFACT,
    ScoreCard,
    joint_study,
    plain_forecast,
    probabilities,
)
from agentcore.domains.football.statpal_access import Trial, client_for
from agentcore.domains.football.statpal_catalog import dictionary
from agentcore.domains.football.statpal_store import StatPalObservationRow, preserve, retained
from agentcore.providers.efficiency import digest, single_flight

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

PROSPECT = "unified_shadow_forecast"
SETTLEMENT = "unified_shadow_evaluation"
CONVERSION_SETTLEMENT = "shot_conversion_evaluation"
PAYLOAD_ADAPTER = TypeAdapter(Payload)


def as_list(value: object) -> list[float]:
    return (
        [float(number) for number in value if type(number) in (int, float)]
        if isinstance(value, list)
        else []
    )


def current_artifact(
    football: "FootballService", trial: Trial, cutoff: datetime
) -> StatPalObservationRow | None:
    store = StatPalObservationRow
    with football.repository.sessions() as db:
        return db.scalar(
            select(store)
            .where(
                store.scope == ARTIFACT,
                store.payload["joint"]["version"].astext == VERSION,
                store.retrieved_at <= cutoff,
                store.retain_until == trial.end_at(),
                retained(cutoff),
            )
            .order_by(store.retrieved_at.desc(), store.key)
            .limit(1)
        )


def trained_columns(model: JointModel, row: TrainingRow) -> set[str]:
    return {
        name
        for head in model.counts.values()
        for index, name in enumerate(head.fit.names)
        if name in row.inputs and (head.fit.weights[index] or head.fit.missing[index])
    }


def capture(
    football: "FootballService",
    groups: Mapping[str, list[Fixture]],
    trial: Trial,
    cutoff: datetime,
    artifact: StatPalObservationRow,
    *,
    fixture_ids: Collection[str] | None = None,
    revision: bool = False,
) -> Payload:
    sessions = football.repository.sessions
    plain = JointModel.model_validate(artifact.payload["joint"])
    rich = JointModel.model_validate(artifact.payload["joint_statpal"])
    safe = set(dictionary(artifact.payload["report"]).get("eligible_shared_fields", []))
    all_fixtures = {identity(item): item for rows in groups.values() for item in rows}
    upcoming = {
        key: item
        for key, item in all_fixtures.items()
        if (fixture_ids is None or key in fixture_ids)
        and item.kickoff
        and cutoff < item.kickoff <= cutoff + timedelta(hours=24)
        and item.status in ("scheduled", "listed")
        and item.result is None
        and observed(item) <= cutoff
        and (
            not item.competition.startswith("uefa_")
            or (item.stage or "").startswith(("LEAGUE_STAGE", "League,"))
        )
    }
    if not upcoming:
        return {"forecasts": 0, "cause": "no_eligible_upcoming_fixtures"}
    finished = {key: item for key, item in all_fixtures.items() if label(item) is not None}
    native = match_evidence_many(
        football, set(finished), cutoff, fields=("stats",), observed_post_match=True
    )
    licensed, linked = statpal_archive(sessions, trial, cutoff)
    availability = statpal_availability(sessions, trial, cutoff, linked)
    shared = {}
    union: dict[str, tuple[MatchData, ...]] = {}
    for key, fixture in finished.items():
        pitch = pitch_counts(fixture, native.get(key, {}).get("stats", {}))
        provider = (
            statpal_counts(fixture, licensed[key], trial.end_at()) if key in licensed else None
        )
        if pitch:
            shared[key] = (pitch,)
        union[key] = tuple(item for item in (pitch, provider) if item is not None)
    shared_window, merged_window = EvidenceWindow(finished, shared), EvidenceWindow(finished, union)
    full = live_vectors(football, groups, list(upcoming.values()), cutoff, adaptive=True)
    competition_states = {
        league: pregame_state(groups[league], cutoff)
        for league in {m.competition for m in upcoming.values()}
    }
    with sessions() as db:
        previous = current_adaptive(db, cutoff)
        rolling = candidate_at(db, cutoff, previous)
    forecasts = []
    for key, item in upcoming.items():
        features = competition_states[item.competition].feature(item, cutoff, "prospective")
        if min(features.home_games, features.away_games) < 2:
            continue
        common = {
            field: value.value
            for field, value in full[key].measures.items()
            if value.available_at <= cutoff
        }
        plain_values, _ = shared_window.resolve(item, cutoff, cutoff, safe)
        merged_values, source_fields = merged_window.resolve(item, cutoff, cutoff, safe)
        quarantined: set[str] = set()
        eligible = available_inputs(
            availability.get(key, ()),
            cutoff,
            cutoff,
            "pre_match",
            trial_research=True,
            conflicts=quarantined,
        )
        source_fields.update(eligible)
        baseline = TrainingRow(
            key, item.source_date, item.competition, common | plain_values, {}, rates(features)
        )
        modified = TrainingRow(
            key,
            item.source_date,
            item.competition,
            common | merged_values | {name: fact.value for name, fact in eligible.items()},
            {},
            rates(features),
        )
        before, bad_base = probabilities(plain, baseline, 4096)
        after, bad_rich = probabilities(rich, modified, 4096)
        if bad_base or bad_rich:
            raise ValueError("Joint shadow forecast violates numerical coherence")
        label_only, _ = probabilities(rich, baseline, 4096)
        distributions = {
            "joint": before,
            "joint_statpal": after,
            "refit_without_new_inputs": label_only,
        }
        if plain.conversion_samples:
            for method in ("beta_binomial", "thinning"):
                variant, violations = probabilities(plain, baseline, 4096, conversion=method)
                if violations:
                    raise ValueError("Shot conversion violates numerical coherence")
                distributions[f"conversion_{method}"] = {
                    target: p for target, p in variant.items() if target in CONVERSION_TARGETS
                }
        reference_targets = dict.fromkeys(before.keys() | after.keys(), 0)
        existing = TrainingRow(
            key, item.source_date, item.competition, common, reference_targets, rates(features)
        )
        distributions["reference"] = plain_forecast(existing, plain, None)
        if previous:
            distributions["adaptive_v4"] = plain_forecast(existing, plain, previous)
        if rolling:
            distributions["rolling"] = plain_forecast(existing, plain, rolling)
        effective = digest(
            [
                artifact.key,
                key,
                item.kickoff.isoformat() if item.kickoff else None,
                sorted(baseline.inputs.items()),
                sorted(modified.inputs.items()),
                sorted(source_fields),
            ]
        )
        active_columns = trained_columns(rich, modified)
        preview = {
            "forecast": VERSION,
            "fixture": key,
            "competition": item.competition,
            "artifact": artifact.key,
            "kickoff": item.kickoff.isoformat() if item.kickoff else None,
            "cutoff": cutoff.isoformat(),
            "effective_licensed_fields": sorted(source_fields),
            "numeric_licensed_fields": sorted(source_fields & active_columns),
            "observed_context_only": sorted(set(eligible) - active_columns),
            "quarantined_fields": sorted(quarantined),
            "feature_delta_targets": sorted(
                name for name in after if after[name] != label_only.get(name)
            ),
            "training_delta_targets": sorted(
                name for name in after if before.get(name) != label_only.get(name)
            ),
            "probabilities": distributions,
            "effective_evidence": effective,
        }
        payload = PAYLOAD_ADAPTER.validate_python(preview)
        # An explicitly requested re-evaluation retains its own decision timestamp.
        key = digest([effective, cutoff.isoformat()]) if revision else effective
        forecasts.append((key, item, payload))
    now = datetime.now(UTC)
    stored = []
    with sessions.begin() as db:
        for key, item, payload in forecasts:
            if item.kickoff and cutoff <= now < item.kickoff and trial.admission(now) == "ready":
                if db.get(StatPalObservationRow, key):
                    continue
                preserve(
                    db, key, artifact.key, PROSPECT, item.competition, now, trial.end_at(), payload
                )
                stored.append(payload)
    return {
        "eligible": len(forecasts),
        "forecasts": len(stored),
        "with_statpal_features": sum(bool(p["numeric_licensed_fields"]) for p in stored),
        "feature_effect": sum(bool(p["feature_delta_targets"]) for p in stored),
        "training_effect": sum(bool(p["training_delta_targets"]) for p in stored),
        "with_trial_context": sum(bool(p["effective_licensed_fields"]) for p in stored),
    }


def settle_conversion(
    db: Session, row: StatPalObservationRow, actual: Mapping[str, int], now: datetime
) -> None:
    forecasts = dictionary(row.payload.get("probabilities"))
    arms = {
        name: dictionary(forecasts.get(name))
        for name in ("joint", "conversion_beta_binomial", "conversion_thinning")
    }
    if not all(arms.values()) or not row.retain_until or row.retain_until <= now:
        return
    measurements: dict[str, dict[str, Payload]] = {}
    for target in CONVERSION_TARGETS & actual.keys():
        vectors = {name: as_list(values.get(target)) for name, values in arms.items()}
        if not all(vectors.values()):
            continue
        measurements[target] = {}
        for arm, vector in vectors.items():
            metric = ScoreCard()
            metric.add(target, actual[target], vector)
            measurements[target][arm] = metric.result(target)
    if not measurements:
        return
    fixture = str(row.payload["fixture"])
    cohort = digest([CONVERSION_SETTLEMENT, fixture, row.retain_until.isoformat()])
    if (old := db.get(StatPalObservationRow, cohort)) and old.work != row.key:
        return
    result = PAYLOAD_ADAPTER.validate_python(
        {
            "fixture": fixture,
            "forecast": row.key,
            "artifact": row.payload["artifact"],
            "observed": {target: actual[target] for target in measurements},
            "measurements": measurements,
        }
    )
    preserve(
        db, cohort, row.key, CONVERSION_SETTLEMENT, row.competition, now, row.retain_until, result
    )
    revision = digest([cohort, result["observed"]])
    preserve(
        db,
        revision,
        cohort,
        "shot_conversion_revision",
        row.competition,
        now,
        row.retain_until,
        result,
    )


def settle(
    football: "FootballService", groups: Mapping[str, list[Fixture]], trial: Trial, now: datetime
) -> Payload:
    store = StatPalObservationRow
    fixtures = {
        identity(item): item for rows in groups.values() for item in rows if label(item) is not None
    }
    sessions = football.repository.sessions
    with sessions() as db:
        entries = list(
            db.scalars(
                select(store)
                .where(
                    store.scope == PROSPECT,
                    store.retain_until == trial.end_at(),
                    retained(now),
                    store.payload["fixture"].astext.in_(fixtures),
                )
                .order_by(store.retrieved_at, store.key)
            )
        )
    matches = {str(row.payload["fixture"]) for row in entries}
    native = match_evidence_many(
        football, matches, now, fields=("stats",), observed_post_match=True
    )
    closed = set()
    added = 0
    with sessions.begin() as db:
        for row in entries:
            key = str(row.payload["fixture"])
            item = fixtures[key]
            if item.kickoff is None or not (
                row.retrieved_at < item.kickoff < observed(item) <= now
            ):
                continue
            if datetime.fromisoformat(str(row.payload["kickoff"])) != item.kickoff:
                continue
            score = label(item)
            assert score is not None
            actual = targets(*score)
            if (
                item.result
                and (half := item.result.half_time)
                and all(a <= b for a, b in zip(half, score, strict=True))
            ):
                actual.update(
                    first_half_goals=sum(half),
                    second_half_goals=sum(score) - sum(half),
                    first_half_home_goals=half[0],
                    first_half_away_goals=half[1],
                    second_half_home_goals=score[0] - half[0],
                    second_half_away_goals=score[1] - half[1],
                )
            if stats := pitch_counts(item, native.get(key, {}).get("stats", {})):
                actual.update(stats.labels())
            settle_conversion(db, row, actual, now)
            cohort = digest([row.payload["forecast"], "outcome", key, trial.end_at().isoformat()])
            if cohort in closed:
                continue
            original = db.get(store, cohort)
            if original:
                # Keep the original forecast even if the result is corrected later.
                if original.payload.get("forecast") != row.key:
                    continue
            closed.add(cohort)
            revision = digest([cohort, sorted(actual.items())])
            if db.get(store, revision):
                continue
            output = dictionary(row.payload["probabilities"])
            reference = dictionary(output.get("joint"))
            contender = dictionary(output.get("joint_statpal"))
            measurements: dict[str, dict[str, Payload]] = {}
            for target, value in actual.items():
                if not (as_list(reference.get(target)) and as_list(contender.get(target))):
                    continue
                scores = {}
                for arm, dist in output.items():
                    if predicted := as_list(dictionary(dist).get(target)):
                        metric = ScoreCard()
                        metric.add(target, value, predicted)
                        scores[arm] = metric.result(target)
                measurements[target] = scores
            result = PAYLOAD_ADAPTER.validate_python(
                {
                    "fixture": key,
                    "forecast": row.key,
                    "observed": actual,
                    "measurements": measurements,
                }
            )
            preserve(db, cohort, row.key, SETTLEMENT, item.competition, now, trial.end_at(), result)
            preserve(
                db,
                revision,
                cohort,
                "unified_outcome_revision",
                item.competition,
                now,
                trial.end_at(),
                result,
            )
            added += 1
    return {"settled_or_updated": added, "fixtures_with_outcome": len(closed)}


def cycle(
    football: "FootballService",
    groups: Mapping[str, list[Fixture]],
    cutoff: datetime,
    *,
    archive: Sequence[Example] | None = None,
) -> Payload:
    sessions = football.repository.sessions
    try:
        trial = client_for(sessions).trial
    except ProviderFault:
        return {"state": "trial_unavailable"}
    if (
        not trial
        or not trial.training
        or not trial.training_existing_archive
        or trial.admission(cutoff) != "ready"
    ):
        return {"state": "trial_unavailable"}
    with single_flight(sessions, digest("unified-research-cycle")) as held:
        if not held:
            return {"state": "cycle_already_running"}
        previous = current_artifact(football, trial, cutoff)
        new_evidence = previous is None
        if previous:
            trained_cutoff = datetime.fromisoformat(str(previous.payload["frozen_at"]))
            with sessions() as db:
                new_evidence = bool(
                    db.scalar(
                        select(ResearchRow.key)
                        .where(
                            ResearchRow.created_at > trained_cutoff,
                            or_(
                                ResearchRow.kind.in_(("daily_outcome", "daily_outcome_correction")),
                                (ResearchRow.kind == "pitch_detail")
                                & (ResearchRow.data["field"].astext == "stats")
                                & (ResearchRow.data["phase"].astext == "post_match"),
                            ),
                        )
                        .limit(1)
                    )
                    or db.scalar(
                        select(StatPalObservationRow.key)
                        .where(
                            StatPalObservationRow.scope.in_(
                                ("stats", "availability", "unified_outcome_revision")
                            ),
                            StatPalObservationRow.retrieved_at > trained_cutoff,
                            StatPalObservationRow.retain_until == trial.end_at(),
                        )
                        .limit(1)
                    )
                )
        fit_state = "same_input_window"
        if new_evidence:
            fit_state = str(joint_study(football, groups, trial, cutoff, archive=archive)["state"])
        now = datetime.now(UTC)
        candidate = current_artifact(football, trial, now)
        live = capture(football, groups, trial, now, candidate) if candidate else {}
        return {
            "state": fit_state,
            "research": live,
            "outcomes": settle(football, groups, trial, now),
        }
