"""Scheduled local trial training, prospective shadowing and independent settlement."""

from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING

from pydantic import JsonValue, TypeAdapter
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
from agentcore.domains.football.research.calibration_study import (
    PROTOCOL as DEEP_PROTOCOL,
)
from agentcore.domains.football.research.calibration_study import (
    THRESHOLDS,
    PairedScores,
    Scored,
    simulate_case,
    summary,
)
from agentcore.domains.football.research.coherent_calibration import (
    GROUPS,
    Case,
    Tilt,
    anchor_goal_means,
)
from agentcore.domains.football.research.coherent_calibration import (
    probabilities as weighted_probabilities,
)
from agentcore.domains.football.research.factor_engine import Example, live_vectors
from agentcore.domains.football.research.features import label
from agentcore.domains.football.research.models import rates
from agentcore.domains.football.research.result_calibration import SHADOW as RESULT_SHADOW
from agentcore.domains.football.research.result_calibration import Shadow as ResultShadow
from agentcore.domains.football.research.shot_refinement import TARGETS as SHOT_TARGETS
from agentcore.domains.football.research.shot_refinement import ShotFit, shot_arms
from agentcore.domains.football.research.store import ResearchRow, ResearchStore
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
    coherence,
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
DEEP_SETTLEMENT = "joint_calibration_evaluation"
DEEP_REVISION = "joint_calibration_revision"
DEEP_SCORECARD = "joint_calibration_scorecard"
DEEP_PROTOCOLS = frozenset(
    ("task-022-1-joint-calibration-v2", "task-022-1-joint-calibration-v3", DEEP_PROTOCOL)
)
TRAINING_SCAN = "unified_research_scan"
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
    artifact_report = dictionary(artifact.payload["report"])
    protocol = str(artifact_report.get("deep_protocol"))
    deep_fit = TypeAdapter(list[Tilt]).validate_python(artifact.payload.get("deep_calibration", []))
    deep_exploration = TypeAdapter(list[Tilt]).validate_python(
        artifact.payload.get("deep_exploration", [])
    )
    shot_fit = (
        ShotFit.model_validate(artifact.payload["deep_shot_refinement"])
        if artifact.payload.get("deep_shot_refinement")
        else None
    )
    goal_prior = (
        Tilt.model_validate(artifact.payload["deep_goal_prior"])
        if artifact.payload.get("deep_goal_prior")
        else None
    )
    deep_model = (
        JointModel.model_validate(artifact.payload["deep_baseline"])
        if protocol in DEEP_PROTOCOLS and (deep_fit or deep_exploration or shot_fit or goal_prior)
        else None
    )
    deep_targets = {
        target for fit in (*deep_fit, *deep_exploration) for target in GROUPS[fit.group].targets
    }
    if shot_fit:
        deep_targets.update(SHOT_TARGETS)
    if goal_prior:
        deep_targets.update(GROUPS["goals"].targets)
    safe = set(artifact_report.get("eligible_shared_fields", []))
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
        calibrated = first_result_shadows(db, upcoming, cutoff) if deep_model else {}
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
        if result_shadow := calibrated.get(key):
            distributions["task022_calibration"] = result_shadow.probabilities
        deep_seal: Payload | None = None
        if deep_model:
            case = simulate_case(deep_model, baseline, 4096)
            if any(coherence(case.draws).values()):
                raise ValueError("Calibration cannot use an incoherent joint simulation")
            distributions["joint_early_calibration"], sample_size = weighted_probabilities(case)
            if deep_fit:
                distributions["deep_selected"], sample_size = weighted_probabilities(case, deep_fit)
            if deep_exploration:
                distributions["deep_exploratory"], size = weighted_probabilities(
                    case, deep_exploration
                )
                sample_size = min(size, sample_size)
            if shot_fit:
                refined, _ = shot_arms(case, shot_fit)
                distributions.update(refined)
            if goal_prior:
                prior_distribution = (
                    result_shadow.probabilities
                    if result_shadow
                    else weighted_probabilities(case, (goal_prior,))[0]
                )
                anchored = anchor_goal_means(case, prior_distribution.get("result", []))
                if anchored:
                    distributions["deep_goals_anchored"] = anchored
            signature = digest(
                [artifact.key, cutoff.isoformat(), sorted(deep_targets), distributions]
            )
            deep_seal = {
                "protocol": protocol,
                "targets": list[JsonValue](sorted(deep_targets)),
                "signature": signature,
                "effective_draws": sample_size,
                "selection_groups": list[JsonValue]([fit.group for fit in deep_fit]),
                "exploration_groups": list[JsonValue]([fit.group for fit in deep_exploration]),
            }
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
        preview: dict[str, object] = {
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
        if deep_seal:
            preview["deep_seal"] = deep_seal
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
        "deep_shadow_forecasts": sum("deep_seal" in p for p in stored),
    }


def first_result_shadows(
    db: Session, upcoming: Mapping[str, Fixture], cutoff: datetime
) -> dict[str, ResultShadow]:
    values: dict[str, ResultShadow] = {}
    for row in db.scalars(
        select(ResearchRow)
        .where(
            ResearchRow.kind == RESULT_SHADOW,
            ResearchRow.created_at <= cutoff,
            ResearchRow.data["fixture"].astext.in_(list(upcoming)),
        )
        .order_by(ResearchRow.created_at, ResearchRow.key)
    ):
        shadow = ResultShadow.model_validate(row.data)
        if shadow.issued_at <= cutoff < shadow.kickoff == upcoming[shadow.fixture].kickoff:
            values.setdefault(shadow.fixture, shadow)
    return values


def settle_deep(
    db: Session, row: StatPalObservationRow, day: date, actual: Mapping[str, int], now: datetime
) -> bool:
    seal = dictionary(row.payload.get("deep_seal"))
    distributions = dictionary(row.payload.get("probabilities"))
    wanted = seal.get("targets")
    protocol = seal.get("protocol")
    if (
        not isinstance(protocol, str)
        or protocol not in DEEP_PROTOCOLS
        or not isinstance(wanted, list)
        or not row.retain_until
        or row.retain_until <= now
        or seal.get("signature")
        != digest([row.payload["artifact"], row.payload["cutoff"], wanted, distributions])
    ):
        return False
    challenger = (
        dictionary(distributions.get("deep_exploratory"))
        | dictionary(distributions.get("deep_selected"))
        | dictionary(distributions.get("deep_shots_two_stage"))
        | dictionary(distributions.get("deep_goals_anchored"))
    )
    source = dictionary(distributions.get("joint_early_calibration"))
    measurements: dict[str, dict[str, list[Payload]]] = {}
    for target, y in actual.items():
        if target not in wanted or not (
            as_list(challenger.get(target)) and as_list(source.get(target))
        ):
            continue
        anchors = (None,) if target == "result" else THRESHOLDS.get(target, (1,))
        measurements[target] = {
            arm: [summary([Scored(day, y, p)], target, minimum, 1) for minimum in anchors]
            for arm, distribution in distributions.items()
            if (p := as_list(dictionary(distribution).get(target)))
        }
    if not measurements:
        return False
    fixture = str(row.payload["fixture"])
    cohort = digest([protocol, fixture, row.retain_until.isoformat()])
    if (first := db.get(StatPalObservationRow, cohort)) and first.work != row.key:
        return False
    result = PAYLOAD_ADAPTER.validate_python(
        {
            "fixture": fixture,
            "forecast": row.key,
            "artifact": row.payload["artifact"],
            "protocol": protocol,
            "date": day.isoformat(),
            "observed": {target: actual[target] for target in measurements},
            "measurements": measurements,
        }
    )
    revision = digest([cohort, result["observed"]])
    if db.get(StatPalObservationRow, revision):
        return False
    preserve(db, cohort, row.key, DEEP_SETTLEMENT, row.competition, now, row.retain_until, result)
    preserve(db, revision, cohort, DEEP_REVISION, row.competition, now, row.retain_until, result)
    return True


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


def save_deep_scorecard(db: Session, trial: Trial, now: datetime, protocol: str) -> int:
    table = StatPalObservationRow
    editions = db.scalars(
        select(table)
        .where(
            table.scope == DEEP_REVISION,
            table.retain_until == trial.end_at(),
            retained(now),
            table.payload["protocol"].astext == protocol,
        )
        .order_by(table.retrieved_at.desc(), table.key.desc())
    )
    latest: dict[str, StatPalObservationRow] = {}
    for row in editions:
        latest.setdefault(row.work, row)
    if not latest:
        return 0
    report_key = digest([DEEP_SCORECARD, protocol, sorted(row.key for row in latest.values())])
    if db.get(table, report_key):
        return len(latest)
    originals = {
        row.key: row
        for row in db.scalars(
            select(table).where(
                table.scope == PROSPECT,
                retained(now),
                table.key.in_([str(row.payload["forecast"]) for row in latest.values()]),
            )
        )
    }
    scored = PairedScores()
    for row in latest.values():
        original = originals.get(str(row.payload["forecast"]))
        if not original:
            continue
        observed = {
            target: value
            for target, value in dictionary(row.payload.get("observed")).items()
            if isinstance(value, int)
        }
        fixture = str(row.payload["fixture"])
        day = date.fromisoformat(str(row.payload["date"]))
        case = Case(TrainingRow(fixture, day, row.competition or "", {}, observed, (0, 0)), {})
        probabilities = dictionary(original.payload.get("probabilities"))
        arms = {
            name: {target: as_list(p) for target, p in dictionary(arm).items()}
            for name, arm in probabilities.items()
        }
        effective = dictionary(original.payload.get("deep_seal")).get("effective_draws")
        scored.add(case, arms, float(effective) if isinstance(effective, (int, float)) else 0)
    report = scored.report()
    paired = report.get("paired_log_loss")
    supported: dict[str, set[str]] = {}
    for entry in paired if isinstance(paired, list) else []:
        item = dictionary(entry)
        count, days, bounds = item.get("n"), item.get("days"), item.get("interval")
        owner_reference = item.get("reference")
        if (
            item.get("candidate") == "deep_selected"
            and owner_reference in ("joint", "joint_statpal")
            and isinstance(count, int)
            and count >= 60
            and isinstance(days, int)
            and days >= 10
            and isinstance(bounds, list)
            and len(bounds) == 2
            and isinstance(bounds[1], (float, int))
            and bounds[1] < 0
        ):
            supported.setdefault(str(item["target"]), set()).add(str(owner_reference))
    report["eligible_for_independent_review"] = list[JsonValue](
        sorted(key for key, refs in supported.items() if {"joint", "joint_statpal"} <= refs)
    )
    report["protocol"] = protocol
    report["assessment"] = "prospective_pre_match_policy"
    preserve(db, report_key, report_key, DEEP_SCORECARD, None, now, trial.end_at(), report)
    return scored.matches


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
    deep_added = 0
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
            deep_added += settle_deep(db, row, item.source_date, actual, now)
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
        prospective_n = (
            max(
                save_deep_scorecard(db, trial, now, protocol) for protocol in sorted(DEEP_PROTOCOLS)
            )
            if deep_added
            else 0
        )
    receipt: Payload = {
        "settled_or_updated": added,
        "fixtures_with_outcome": len(closed),
    }
    if deep_added:
        receipt.update(deep_settled_or_updated=deep_added, deep_scorecard_fixtures=prospective_n)
    return receipt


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
        if (
            previous
            and dictionary(previous.payload.get("report")).get("deep_protocol") == DEEP_PROTOCOL
        ):
            trained_cutoff = datetime.fromisoformat(str(previous.payload["frozen_at"]))
            with sessions() as db:
                checked = db.scalar(
                    select(ResearchRow)
                    .where(ResearchRow.kind == TRAINING_SCAN)
                    .order_by(ResearchRow.created_at.desc())
                    .limit(1)
                )
                scan = checked.data if checked else None
                if scan and scan.get("artifact") == previous.key:
                    through = datetime.fromisoformat(str(scan["checked_through"]))
                    trained_cutoff = max(trained_cutoff, min(through, cutoff))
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
        elif previous:
            new_evidence = True
        fit_state = "same_input_window"
        if new_evidence:
            study = joint_study(football, groups, trial, cutoff, archive=archive)
            fit_state = str(study["state"])
            if fit_state in {"same_training_evidence", "trained"} and "artifact" in study:
                with sessions.begin() as db:
                    key = f"{TRAINING_SCAN}:{digest([study['artifact'], cutoff.isoformat()])}"
                    ResearchStore.put(
                        db,
                        key,
                        TRAINING_SCAN,
                        {
                            "artifact": study["artifact"],
                            "checked_through": cutoff.isoformat(),
                        },
                        datetime.now(UTC),
                    )
        now = datetime.now(UTC)
        candidate = current_artifact(football, trial, now)
        live = capture(football, groups, trial, now, candidate) if candidate else {}
        return {
            "state": fit_state,
            "research": live,
            "outcomes": settle(football, groups, trial, now),
        }
