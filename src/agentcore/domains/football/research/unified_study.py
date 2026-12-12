"""Train and evaluate coherent counterfactuals on a common fixture population."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from math import log
from typing import TYPE_CHECKING

import numpy as np
from pydantic import JsonValue

from agentcore.contracts import Payload
from agentcore.domains.football.contracts import Fixture
from agentcore.domains.football.daily.adaptive_shadow import candidate_at
from agentcore.domains.football.daily.math import categories, targets
from agentcore.domains.football.pitch_bulk import match_evidence_many
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.adaptive_study import current_adaptive
from agentcore.domains.football.research.calibration_study import (
    PROTOCOL as DEEP_PROTOCOL,
)
from agentcore.domains.football.research.calibration_study import (
    PairedScores,
    before_calibration,
    choose,
    permuted_rest,
    simulate_case,
    stages,
)
from agentcore.domains.football.research.challenger import ResearchModels
from agentcore.domains.football.research.coherent_calibration import (
    CONTEXT_FIELDS,
    GROUPS,
    Case,
    Tilt,
    anchor_goal_means,
)
from agentcore.domains.football.research.coherent_calibration import (
    probabilities as weighted_probabilities,
)
from agentcore.domains.football.research.factor_engine import Example, archive_examples
from agentcore.domains.football.research.forecast_values import count_distribution
from agentcore.domains.football.research.models import grid
from agentcore.domains.football.research.shot_refinement import ShotFit, fit_shots, shot_arms
from agentcore.domains.football.research.unified_evidence import (
    EvidenceWindow,
    available_inputs,
    compatible,
    counts_for_fit,
    equivalent_fields,
    pitch_counts,
    statpal_archive,
    statpal_availability,
    statpal_counts,
)
from agentcore.domains.football.research.unified_model import (
    CONVERSION_PROTOCOL,
    CONVERSION_TARGETS,
    SPLITS,
    SUMS,
    VERSION,
    Conversion,
    JointModel,
    TrainingRow,
    calibrate,
    coherence,
    fit_conversion,
    simulate,
    train_model,
)
from agentcore.domains.football.statpal_access import Trial
from agentcore.domains.football.statpal_store import StatPalObservationRow, preserve
from agentcore.providers.efficiency import digest, single_flight

if TYPE_CHECKING:
    from agentcore.domains.football.services import FootballService

ARTIFACT = "unified_model"
SAMPLE_SIZE = 1024
ANCHORS = {
    "home_goals": 1,
    "away_goals": 1,
    "total_goals": 3,
    "corners": 10,
    "shots": 25,
    "shots_on_target": 8,
    "first_half_goals": 1,
    "second_half_goals": 2,
    "yellow_cards": 5,
    "red_cards": 1,
    "both_score": 1,
    "fouls": 24,
}


def chronology(days: Sequence[date]) -> tuple[date, date, date]:
    ordered = sorted(set(days))
    if len(ordered) < 20:
        raise ValueError("Insufficient independent date blocks for joint model evaluation")
    n = len(ordered)
    return ordered[n // 2], ordered[n * 7 // 10], ordered[n * 8 // 10]


def make_row(
    example: Example, inputs: Mapping[str, float], counts: Mapping[str, int]
) -> TrainingRow:
    observed = example.targets | dict(counts)
    if "home_goals" in observed and "away_goals" in observed:
        observed.update(targets(observed["home_goals"], observed["away_goals"]))
    return TrainingRow(
        example.feature.fixture,
        example.fixture.source_date,
        example.fixture.competition,
        inputs,
        observed,
        example.base_goals,
    )


def plain_forecast(
    row: TrainingRow, reference: JointModel, bundle: ResearchModels | None
) -> dict[str, list[float]]:
    rates = (
        bundle.goal_rates(row.inputs, row.competition, row.base_goals) if bundle else row.base_goals
    )
    result = categories(grid(*(rates or row.base_goals), bundle.rho if bundle else 0))
    base_counts = {target: head.reference(row, target) for target, head in reference.counts.items()}
    for child, parent in SPLITS.items():
        if parent in base_counts and (fraction := reference.fractions.get(child)):
            base_counts[child] = base_counts[parent] * fraction.probability(row.competition)
            if child.startswith("first_half_"):
                base_counts[child.replace("first_half_", "second_half_", 1)] = (
                    base_counts[parent] - base_counts[child]
                )
    for target, (left, right) in SUMS.items():
        if left in base_counts and right in base_counts:
            base_counts[target] = base_counts[left] + base_counts[right]
    for target in row.targets:
        if target in result:
            continue
        if bundle:
            model = bundle.models.get(target)
            normal = bundle.references.get(target, {})
            baseline = normal.get(row.competition, normal.get("*"))
            if model and baseline:
                result[target] = count_distribution(
                    model.predict(row.inputs, row.competition, baseline), model.dispersion
                )
        elif target in base_counts:
            result[target] = count_distribution(base_counts[target], 0)
    return result


@dataclass
class ScoreCard:
    n: int = 0
    log_loss: float = 0.0
    brier: float = 0.0
    crps: float = 0.0
    absolute: float = 0.0
    signed: float = 0.0
    calibration: dict[int, list[float]] = field(default_factory=lambda: defaultdict(list))

    def add(self, target: str, actual: int, values: list[float]) -> None:
        prediction = np.asarray(values)
        probability = prediction[actual] if actual < len(values) else 0.0
        self.n += 1
        self.log_loss -= log(max(1e-6, probability))
        if target == "result":
            flag = np.eye(3)[actual]
            self.brier += float(np.sum((prediction - flag) ** 2))
            modal = int(np.argmax(prediction))
            event = float(prediction[modal])
            self.calibration[min(9, int(event * 10))].append(event - float(modal == actual))
            return
        expected = float(np.dot(np.arange(len(values)), prediction))
        error = expected - actual
        self.absolute += abs(error)
        self.signed += error
        self.crps += float(
            np.sum((np.cumsum(prediction) - (np.arange(len(values)) >= actual)) ** 2)
        )
        anchor = ANCHORS.get(target, 1)
        event = float(sum(values[anchor:]))
        residual = event - float(actual >= anchor)
        self.brier += residual**2
        self.calibration[min(9, int(event * 10))].append(residual)

    def result(self, target: str) -> Payload:
        return {
            "samples": self.n,
            "log_loss": self.log_loss / self.n,
            "brier": self.brier / self.n,
            "mae": self.absolute / self.n if target != "result" else None,
            "bias": self.signed / self.n if target != "result" else None,
            "crps": self.crps / self.n if target != "result" else None,
            "ece": sum(abs(sum(batch)) for batch in self.calibration.values()) / self.n,
        }


def probabilities(
    model: JointModel,
    row: TrainingRow,
    count: int = SAMPLE_SIZE,
    *,
    conversion: Conversion | None = None,
) -> tuple[dict[str, list[float]], int]:
    seed = int(digest([row.fixture, VERSION])[:16], 16)
    forecast = simulate(model, row, count, seed, conversion=conversion)
    output: dict[str, list[float]] = {}
    for category, draws in forecast.items():
        histogram = np.bincount(draws, minlength={"result": 3, "both_score": 2}.get(category, 1))
        output[category] = (histogram / count).tolist()
    return output, sum(coherence(forecast).values())


def compare(
    originals: Sequence[Example],
    rows: Sequence[TrainingRow],
    enriched_rows: Sequence[TrainingRow],
    first: JointModel,
    enriched: JointModel,
    current: ResearchModels | None,
    rolling: ResearchModels | None,
    *,
    deep: tuple[JointModel, list[Tilt], dict[str, Tilt], ShotFit | None] | None = None,
) -> Payload:
    scores: dict[tuple[str, str, str], ScoreCard] = defaultdict(ScoreCard)
    bad: Counter[str] = Counter()
    covered: Counter[str] = Counter()
    paired = PairedScores()
    placebo = permuted_rest(rows) if deep else {}
    unchanged_conversion = []
    for example, row, enriched_row in zip(originals, rows, enriched_rows, strict=True):
        original_features = make_row(example, example.feature.inputs(), {})
        public, a = probabilities(first, row)
        licensed, b = probabilities(enriched, enriched_row)
        bad.update(public=a, statpal=b)
        forecasts = {
            "reference": plain_forecast(original_features, first, None),
            "joint": public,
            "joint_statpal": licensed,
            "joint_statpal_without_extra_inputs": probabilities(enriched, row)[0],
        }
        if first.conversion_samples:
            for method in ("beta_binomial", "thinning"):
                values, violations = probabilities(first, row, conversion=method)
                bad.update({f"conversion_{method}": violations})
                forecasts[f"conversion_{method}"] = {
                    target: p for target, p in values.items() if target in CONVERSION_TARGETS
                }
        if current:
            forecasts["adaptive_v4_saved"] = plain_forecast(original_features, first, current)
        if rolling:
            forecasts["rolling_saved"] = plain_forecast(original_features, first, rolling)
        actual = dict(row.targets)
        home, away = actual["home_goals"], actual["away_goals"]
        actual.update(targets(home, away))
        if deep:
            model, selected, fits, shot_fit = deep
            case = simulate_case(model, row)
            base_distribution, effective = weighted_probabilities(case)
            measured = forecasts | {"joint_early_calibration": base_distribution}
            if selected:
                measured["deep_selected"], effective = weighted_probabilities(case, selected)
            if shot_fit:
                refined, fixed = shot_arms(case, shot_fit)
                if refined:
                    measured.update(refined)
                    unchanged_conversion.append(fixed)
            for variant in ("location", "tail"):
                combined = [
                    fits[f"{group}:{variant}"] for group in GROUPS if f"{group}:{variant}" in fits
                ]
                if combined:
                    measured[f"deep_{variant}"] = weighted_probabilities(case, combined)[0]
            for variant in ("draw", "no_halves", "context"):
                if specific := fits.get(f"goals:{variant}"):
                    projected, _ = weighted_probabilities(case, (specific,))
                    measured[f"deep_goals_{variant}"] = {
                        name: projected[name]
                        for name in GROUPS["goals"].targets
                        if name in projected
                    }
                    if variant == "context" and row.fixture in placebo:
                        counterfactual, _ = weighted_probabilities(
                            Case(placebo[row.fixture], case.draws), (specific,)
                        )
                        measured["deep_goals_context_placebo"] = {
                            name: counterfactual[name]
                            for name in GROUPS["goals"].targets
                            if name in counterfactual
                        }
                    if variant == "no_halves" and "result" in projected:
                        anchored = anchor_goal_means(case, projected["result"])
                        if anchored:
                            measured["deep_goals_anchored"] = anchored
            paired.add(case, measured, effective)
        for key, value in actual.items():
            if key not in public or key not in licensed:
                continue
            covered[key] += 1
            for arm, predictions in forecasts.items():
                if key in predictions:
                    scores[arm, key, "all"].add(key, value, predictions[key])
                    scores[arm, key, row.competition].add(key, value, predictions[key])
    output: Payload = {
        "test_matches": len(rows),
        "categories": dict(covered),
        "coherence_violations": dict(bad),
        "coherent_draws_per_arm": SAMPLE_SIZE * len(rows),
        "assessment": "historical_replay",
        "saved_arms_may_overlap_historical_training": True,
        "metrics": [
            {"arm": arm, "target": category, "competition": league, **metric.result(category)}
            for (arm, category, league), metric in sorted(scores.items())
        ],
    }
    if deep:
        output["deep_comparison"] = paired.report()
        output["rest_placebo_supported_fixtures"] = len(placebo)
        output["conversion_strata_unchanged_mass"] = (
            sum(unchanged_conversion) / len(unchanged_conversion) if unchanged_conversion else None
        )
    return output


def joint_study(
    football: "FootballService",
    groups: Mapping[str, list[Fixture]],
    trial: Trial,
    cutoff: datetime,
    *,
    archive: Sequence[Example] | None = None,
) -> Payload:
    if (
        not trial.training
        or not trial.training_existing_archive
        or trial.admission(cutoff) != "ready"
    ):
        return {"state": "trial_research_not_authorized"}
    sessions = football.repository.sessions
    with single_flight(sessions, digest("unified-football-study")) as held:
        if not held:
            return {"state": "in_progress"}
        examples = (
            list(archive_examples(football, groups, cutoff, adaptive=True))
            if archive is None
            else list(archive)
        )
        examples = [
            row
            for row in examples
            if label_exists(row) and football.statpal_seasons.contains(row.fixture.season)
        ]
        if len(examples) < 200:
            return {"state": "insufficient_verified_examples", "matches": len(examples)}
        fixtures = {
            identity(item): item
            for group in groups.values()
            for item in group
            if item.result is not None
        }
        docs = match_evidence_many(
            football, set(fixtures), cutoff, fields=("stats",), observed_post_match=True
        )
        native = {
            key: match
            for key, item in fixtures.items()
            if (match := pitch_counts(item, docs.get(key, {}).get("stats", {}))) is not None
        }
        supported_days = [
            row.fixture.source_date
            for row in examples
            if row.feature.fixture in native and native[row.feature.fixture].stats
        ]
        if len(set(supported_days)) < 20:
            return {
                "state": "insufficient_verified_count_dates",
                "count_fixtures": len(supported_days),
            }
        fit_end, select_end, calibration_end = chronology(supported_days)
        archive_labels, linked = statpal_archive(sessions, trial, cutoff)
        trial_labels = {
            key: match
            for key, row in archive_labels.items()
            if key in fixtures
            and (match := statpal_counts(fixtures[key], row, trial.end_at())) is not None
        }
        agreement = equivalent_fields(
            native,
            trial_labels,
            {row.feature.fixture for row in examples if row.fixture.source_date < fit_end},
        )
        safe = compatible(agreement)
        history = EvidenceWindow(fixtures, {key: (bundle,) for key, bundle in native.items()})
        licensed_history = EvidenceWindow(
            fixtures,
            {
                key: tuple(part for part in (native.get(key), trial_labels.get(key)) if part)
                for key in native.keys() | trial_labels.keys()
            },
        )
        availability = statpal_availability(sessions, trial, cutoff, linked)
        reference, enriched = [], []
        gains: Counter[str] = Counter()
        licensed_feature_rows: Counter[str] = Counter()
        illegal_goal_bound: Counter[str] = Counter()
        for example in examples:
            key = example.feature.fixture
            clock = example.feature.cutoff
            lagged, _ = history.resolve(example.fixture, clock, cutoff, safe, archive=True)
            verified = {
                name: cell.value
                for name, cell in example.feature.measures.items()
                if cell.available_at <= clock
            }
            inputs = verified | lagged
            selected_before_test = example.fixture.source_date < calibration_end
            enriched_lag, leased = licensed_history.resolve(
                example.fixture,
                clock,
                cutoff,
                safe,
                archive=True,
                replay_statpal=selected_before_test,
            )
            direct = available_inputs(
                availability.get(key, ()), clock, cutoff, "pre_match", trial_research=True
            )
            enriched_inputs = (
                inputs
                | {name: enriched_lag[name] for name in leased}
                | {name: cell.value for name, cell in direct.items()}
            )
            added, names = counts_for_fit(native.get(key), trial_labels.get(key), safe)
            reference_counts = native[key].labels() if key in native else {}
            reference.append(make_row(example, inputs, reference_counts))
            fit_counts = added if selected_before_test else {}
            enriched.append(make_row(example, enriched_inputs, reference_counts | fit_counts))
            if example.fixture.source_date < fit_end:
                gains.update(names - example.targets.keys())
                licensed_feature_rows.update(leased | direct.keys())
            for side in ("home", "away"):
                if (on_goal := example.targets.get(f"{side}_shots_on_target")) is not None:
                    illegal_goal_bound["verified_sides"] += 1
                    illegal_goal_bound["goals_above_shots_on_target"] += (
                        example.targets[f"{side}_goals"] > on_goal
                    )

        def partition(
            items: Sequence[TrainingRow],
        ) -> tuple[list[TrainingRow], list[TrainingRow], list[TrainingRow], list[TrainingRow]]:
            return (
                [row for row in items if row.day < fit_end],
                [row for row in items if fit_end <= row.day < select_end],
                [row for row in items if select_end <= row.day < calibration_end],
                [row for row in items if row.day >= calibration_end],
            )

        ordinary_arms, trial_arms = partition(reference), partition(enriched)
        data_hash = digest(
            [
                VERSION,
                sorted(safe),
                [
                    sorted(
                        (
                            r.fixture,
                            r.day.isoformat(),
                            r.competition,
                            sorted(r.inputs.items()),
                            sorted(r.targets.items()),
                            r.base_goals,
                        )
                        for r in group
                    )
                    for group in (*ordinary_arms[:3], *trial_arms[:3])
                ],
            ]
        )
        key = digest(
            [VERSION, CONVERSION_PROTOCOL, DEEP_PROTOCOL, data_hash, trial.end_at().isoformat()]
        )
        with sessions() as db:
            saved = db.get(StatPalObservationRow, key)
            if saved:
                return {
                    "state": "same_training_evidence",
                    "artifact": key,
                    "report": saved.payload["report"],
                }
            current = current_adaptive(db, cutoff)
            rolling = candidate_at(db, cutoff, current)
        initial_model = train_model(ordinary_arms[0], ordinary_arms[1])
        ordinary_model = calibrate(initial_model, ordinary_arms[2])
        ordinary_model = fit_conversion(ordinary_model, ordinary_arms[2])
        trial_model = calibrate(train_model(trial_arms[0], trial_arms[1]), trial_arms[2])
        model_fit, model_selection = before_calibration(ordinary_arms[0])
        early, weight_fit, gate = stages(ordinary_arms[1] + ordinary_arms[2])
        deep = None
        deep_state: Payload = {"state": "insufficient_chronological_calibration", "groups": {}}
        if model_fit and model_selection and early and weight_fit and gate:
            recalibration_base = calibrate(train_model(model_fit, model_selection), early)
            selected, selection, fitted = choose(recalibration_base, weight_fit, gate)
            shot_fit = fit_shots([simulate_case(recalibration_base, row) for row in weight_fit])
            deep = recalibration_base, selected, fitted, shot_fit
            deep_state = {
                "state": "measured" if fitted else "insufficient_supported_targets",
                "groups": selection,
                "foundation_fit_samples": len(model_fit),
                "foundation_selection_samples": len(model_selection),
                "foundation_selection_start": min(row.day for row in model_selection).isoformat(),
                "fit_samples": len(weight_fit),
                "baseline_calibration_samples": len(early),
                "selection_samples": len(gate),
                "fit_start": min(row.day for row in weight_fit).isoformat(),
                "selection_start": min(row.day for row in gate).isoformat(),
                "shadow_groups": [item.group for item in selected],
                "exploration_groups": [
                    fit.group for fit in fitted.values() if fit.variant == "tail"
                ],
                "coefficient_sets": {
                    name: tilt.model_dump(mode="json") for name, tilt in fitted.items()
                },
                "heldout_is_an_exposed_historical_diagnostic": True,
                "context_calibration_fields": list(CONTEXT_FIELDS),
                "confirmed_usual_starter_absence": "unavailable_from_verified_feature_contract",
                "conditional_shot_refinement": shot_fit.model_dump(mode="json")
                if shot_fit
                else None,
            }
        heldout = [row for row in examples if row.fixture.source_date >= calibration_end]
        evaluation = compare(
            heldout,
            ordinary_arms[3],
            trial_arms[3],
            ordinary_model,
            trial_model,
            current,
            rolling,
            deep=deep,
        )
        provenance: Payload = {
            "partitions": [len(group) for group in ordinary_arms],
            "first_selection": fit_end.isoformat(),
            "first_calibration": select_end.isoformat(),
            "first_test": calibration_end.isoformat(),
            "training_extra_statpal_labels": dict(gains),
            "training_statpal_input_rows_by_field": dict(licensed_feature_rows),
            "reconstructed_prior_events_in_fit_selection_and_calibration": True,
            "licensed_matched_details": len(trial_labels),
            "fit_source_agreement": {k: list(v) for k, v in agreement.items()},
            "eligible_shared_fields": list[JsonValue](sorted(safe)),
            "observed_goals_exceed_sot": dict(illegal_goal_bound),
            "promotion": "research_only",
            "conversion_protocol": CONVERSION_PROTOCOL,
            "conversion_hypotheses": {
                "beta_binomial": "premium:task-022-result:statistics",
                "thinning": "premium:task-022-result:architecture",
            },
            "conversion_shapes": {
                key: value for key, value in ordinary_model.conversion_shapes.items()
            },
            "conversion_calibration_samples": {
                key: value for key, value in ordinary_model.conversion_samples.items()
            },
            "conversion_thinning_factor": 0.90,
            "conversion_prospective_minimum": {"beta_binomial": 60, "thinning": 100},
            "family_selection": {k: head.family for k, head in trial_model.counts.items()},
            "deep_protocol": DEEP_PROTOCOL,
            "deep_study": deep_state,
        }
        report = evaluation | provenance
        finished = datetime.now(UTC)
        payload: Payload = {
            "training_evidence": data_hash,
            "frozen_at": cutoff.isoformat(),
            "joint": ordinary_model.model_dump(mode="json"),
            "joint_statpal": trial_model.model_dump(mode="json"),
            "report": report,
        }
        if deep and (deep[2] or deep[3]):
            payload["deep_baseline"] = deep[0].model_dump(mode="json")
            payload["deep_calibration"] = [tilt.model_dump(mode="json") for tilt in deep[1]]
            payload["deep_exploration"] = [
                tilt.model_dump(mode="json") for tilt in deep[2].values() if tilt.variant == "tail"
            ]
            if deep[3]:
                payload["deep_shot_refinement"] = deep[3].model_dump(mode="json")
            if goal_prior := deep[2].get("goals:no_halves"):
                payload["deep_goal_prior"] = goal_prior.model_dump(mode="json")
        if trial.admission(finished) == "ready":
            with sessions.begin() as db:
                preserve(db, key, key, ARTIFACT, None, finished, trial.end_at(), payload)
        return {"state": "trained", "artifact": key, "report": report}


def label_exists(row: Example) -> bool:
    return "home_goals" in row.targets and "away_goals" in row.targets
