"""Chronological selection and paired measures for a research-only joint calibrator."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from math import log
from statistics import mean
from typing import Any

import numpy as np
from pydantic import TypeAdapter

from agentcore.contracts import Payload
from agentcore.domains.football.research.coherent_calibration import (
    CONTEXT_FIELDS,
    GROUPS,
    MIN_DAYS,
    MIN_FIT,
    Case,
    Tilt,
    Variant,
    fit,
    probabilities,
    rest_difference,
)
from agentcore.domains.football.research.unified_model import (
    VERSION as UNIFIED_VERSION,
)
from agentcore.domains.football.research.unified_model import (
    JointModel,
    TrainingRow,
    coherence,
    simulate,
)
from agentcore.providers.efficiency import digest

PROTOCOL = "task-022-1-joint-calibration-v4"
THRESHOLDS = {
    "total_goals": (2, 3, 4),
    "first_half_goals": (1, 2),
    "second_half_goals": (1, 2),
    "corners": (10, 12, 14),
    "yellow_cards": (4, 5, 7),
    "red_cards": (1,),
    "shots": (20, 25, 30),
    "shots_on_target": (8, 10, 12),
    "fouls": (20, 24, 30),
}
PRIMARY = {
    "goals": ("result", "both_score", "total_goals", "first_half_goals", "second_half_goals"),
    "corners": ("corners",),
    "yellow_cards": ("yellow_cards",),
    "red_cards": ("red_cards",),
    "shots": ("shots", "shots_on_target"),
    "fouls": ("fouls",),
}
GOAL_VARIANTS: tuple[Variant, ...] = ("draw", "no_halves", "tail", "context")
COUNT_VARIANTS: tuple[Variant, ...] = ("location", "tail")


def stages(
    rows: Sequence[TrainingRow],
) -> tuple[list[TrainingRow], list[TrainingRow], list[TrainingRow]]:
    days = sorted({row.day for row in rows})
    if len(days) < 3 * MIN_DAYS:
        return [], [], []
    fit_start, gate_start = days[len(days) // 3], days[len(days) * 2 // 3]
    return (
        [row for row in rows if row.day < fit_start],
        [row for row in rows if fit_start <= row.day < gate_start],
        [row for row in rows if row.day >= gate_start],
    )


def before_calibration(rows: Sequence[TrainingRow]) -> tuple[list[TrainingRow], list[TrainingRow]]:
    count_days = sorted(
        {row.day for row in rows if "corners" in row.targets or "shots_on_target" in row.targets}
    )
    if len(count_days) < 20:
        return [], []
    validation_start = count_days[len(count_days) * 3 // 4]
    return (
        [row for row in rows if row.day < validation_start],
        [row for row in rows if row.day >= validation_start],
    )


def simulate_case(model: JointModel, row: TrainingRow, samples: int = 1024) -> Case:
    seed = int(digest([row.fixture, UNIFIED_VERSION])[:16], 16)
    return Case(row, simulate(model, row, samples, seed))


def permuted_rest(rows: Sequence[TrainingRow]) -> dict[str, TrainingRow]:
    blocks: dict[tuple[date, str], list[TrainingRow]] = defaultdict(list)
    for row in rows:
        if rest_difference(row) is not None:
            blocks[row.day, row.competition].append(row)
    swapped = {}
    for group in blocks.values():
        if len(group) < 2:
            continue
        ordered = sorted(group, key=lambda row: row.fixture)
        for row, partner in zip(ordered, ordered[1:] + ordered[:1], strict=True):
            values = dict(row.inputs) | {key: partner.inputs[key] for key in CONTEXT_FIELDS}
            swapped[row.fixture] = replace(row, inputs=values)
    return swapped


def paired_interval(rows: Sequence[tuple[date, float]]) -> Payload:
    if not rows:
        return {"n": 0, "days": 0, "mean": None, "interval": None}
    blocks: dict[date, list[float]] = defaultdict(list)
    for day, delta in rows:
        blocks[day].append(delta)
    signal = mean(delta for _, delta in rows)
    family: Payload = {"n": len(rows), "days": len(blocks), "mean": signal, "interval": None}
    if len(blocks) >= MIN_DAYS:
        batches = [blocks[day] for day in sorted(blocks)]
        sums, sizes = np.asarray([sum(row) for row in batches]), np.asarray(list(map(len, batches)))
        index = np.random.default_rng(221).integers(0, len(batches), (1200, len(batches)))
        means = sums[index].sum(axis=1) / sizes[index].sum(axis=1)
        family["interval"] = [float(x) for x in np.quantile(means, [0.025, 0.975])]
    return family


def brier(values: list[float], actual: int, minimum: int | None) -> float:
    if minimum is None:
        return sum((p - (i == actual)) ** 2 for i, p in enumerate(values))
    return (sum(values[minimum:]) - (actual >= minimum)) ** 2


def group_loss(
    name: str, truth: Mapping[str, int], forecast: Mapping[str, list[float]]
) -> float | None:
    targets = PRIMARY[name]
    if any(target not in truth or target not in forecast for target in targets):
        return None
    measurements = []
    for target in targets:
        actual, probabilities = truth[target], forecast[target]
        thresholds = THRESHOLDS.get(target, (1,))
        score = (
            brier(probabilities, actual, None)
            if target == "result"
            else mean(brier(probabilities, actual, x) for x in thresholds)
        )
        if name != "goals":
            score += 0.25 * log_loss(probabilities, actual)
        measurements.append(score)
    return mean(measurements)


def passes(gain: Payload) -> bool:
    bounds = gain["interval"]
    return bool(
        isinstance(gain["n"], int)
        and gain["n"] >= MIN_FIT
        and isinstance(gain["mean"], float)
        and gain["mean"] < -0.002
        and isinstance(bounds, list)
        and isinstance(bounds[1], (float, int))
        and bounds[1] < 0
    )


def choose(
    model: JointModel,
    fit_rows: Sequence[TrainingRow],
    gate_rows: Sequence[TrainingRow],
) -> tuple[list[Tilt], Payload, dict[str, Tilt]]:
    training = [simulate_case(model, row) for row in fit_rows]
    validation = [simulate_case(model, row) for row in gate_rows]
    unchanged = [probabilities(case)[0] for case in validation]
    preferred, fitted = [], {}
    report: dict[str, Any] = {}
    for name in GROUPS:
        available: dict[Variant, Tilt] = {}
        measurements: dict[str, Payload] = {}
        eligible: list[tuple[float, Tilt]] = []
        for method in GOAL_VARIANTS if name == "goals" else COUNT_VARIANTS:
            candidate = fit(training, name, method)
            if not candidate:
                measurements[method] = {"state": "insufficient_training_or_context"}
                continue
            available[method] = candidate
            fitted[f"{name}:{method}"] = candidate
            daily, against_draw = [], []
            simple = available.get("draw") if method != "draw" else None
            for case, base in zip(validation, unchanged, strict=True):
                truth = case.row.targets
                reference = group_loss(name, truth, base)
                trial = group_loss(name, truth, probabilities(case, (candidate,))[0])
                if reference is None or trial is None:
                    continue
                daily.append((case.row.day, trial - reference))
                if simple:
                    draw = group_loss(name, truth, probabilities(case, (simple,))[0])
                    if draw is not None:
                        against_draw.append((case.row.day, trial - draw))
            confidence = paired_interval(daily)
            comparison = paired_interval(against_draw) if simple else None
            accepted = passes(confidence) and (comparison is None or passes(comparison))
            measurements[method] = {
                "state": "shadow_eligible" if accepted else "insufficient_paired_gain",
                "unmodified": confidence,
                "draw_only": comparison,
                "samples": candidate.training_fixtures,
                "context_samples": candidate.context_fixtures,
            }
            if accepted and isinstance(confidence["mean"], float):
                eligible.append((confidence["mean"], candidate))
        chosen = min(eligible, key=lambda option: option[0])[1] if eligible else None
        if chosen:
            preferred.append(chosen)
        report[name] = {"fitted": measurements, "shadow": chosen.variant if chosen else None}
    return preferred, TypeAdapter(Payload).validate_python(report), fitted


def log_loss(values: list[float], actual: int) -> float:
    return -log(max(1e-6, values[actual] if actual < len(values) else 0))


@dataclass(frozen=True)
class Scored:
    day: date
    actual: int
    values: list[float]


def summary(scores: Sequence[Scored], target: str, minimum: int | None, matches: int) -> Payload:
    supported = Counter[int]()
    correct = Counter[int]()
    calibration: dict[int, list[float]] = defaultdict(list)
    brier_values, distribution_loss, signed, event_loss, tail_crps = [], [], [], [], []
    exceedances = zero_tail = interval_hits = 0
    interval_widths = []
    for row in scores:
        p = row.values
        if minimum is None:
            guess, actual = max(range(len(p)), key=p.__getitem__), row.actual
            confidence, observed = p[guess], float(guess == actual)
            tied = p.count(confidence) > 1
        else:
            confidence = sum(p[minimum:])
            guess, actual = int(confidence >= 0.5), int(row.actual >= minimum)
            observed = float(actual)
            tied = confidence == 0.5
            signed.append(sum(i * value for i, value in enumerate(p)) - row.actual)
            exceedances += actual
            zero_tail += actual == 1 and confidence == 0
            event_loss.append(-log(max(1e-6, confidence if actual else 1 - confidence)))
            stop = max(len(p), row.actual + 1)
            cdf = np.cumsum(np.pad(np.asarray(p), (0, stop - len(p))))
            lower, upper = np.searchsorted(cdf, (0.1, 0.9))
            interval_hits += lower <= row.actual <= upper
            interval_widths.append(int(upper - lower))
            indices = np.arange(minimum - 1, stop)
            tail_crps.append(float(np.sum((cdf[indices] - (indices >= row.actual)) ** 2)))
        if not tied:
            supported[actual] += 1
            correct[actual] += guess == actual
        calibration[min(4, int(confidence * 5))].append(confidence - observed)
        brier_values.append(brier(p, row.actual, minimum))
        distribution_loss.append(log_loss(p, row.actual))
    n = len(scores)
    decisions = sum(supported.values())
    return {
        "target": target,
        "n": n,
        "threshold": minimum,
        "coverage": n / matches,
        "accuracy": sum(correct.values()) / decisions if decisions else None,
        "decisions": decisions,
        "probability_ties": n - decisions,
        "balanced_accuracy": mean(correct[k] / v for k, v in supported.items())
        if len(supported) > 1
        else None,
        "brier": mean(brier_values),
        "log_loss": mean(distribution_loss),
        "calibration": sum(abs(sum(errors)) for errors in calibration.values()) / n,
        "mae": mean(map(abs, signed)) if signed else None,
        "bias": mean(signed) if signed else None,
        "threshold_log_loss": mean(event_loss) if event_loss else None,
        "tail_crps": mean(tail_crps) if tail_crps else None,
        "zero_tail_support_rate": zero_tail / exceedances if exceedances else None,
        "coverage_80": interval_hits / n if interval_widths else None,
        "interval_width_80": mean(interval_widths) if interval_widths else None,
        "unseen_observations": sum(
            row.actual >= len(row.values) or row.values[row.actual] == 0 for row in scores
        ),
    }


class PairedScores:
    """Compare every arm using the same verified observations per target and arm pair."""

    def __init__(self) -> None:
        self.matches = 0
        self.rows: dict[str, list[tuple[date, int, Mapping[str, list[float]]]]] = defaultdict(list)
        self.violations = 0
        self.effective: list[float] = []

    def add(
        self, case: Case, arms: Mapping[str, Mapping[str, list[float]]], effective: float
    ) -> None:
        self.matches += 1
        self.violations += sum(coherence(case.draws).values())
        self.effective.append(effective)
        for name, y in case.row.targets.items():
            if values := {arm: preds[name] for arm, preds in arms.items() if preds.get(name)}:
                self.rows[name].append((case.row.day, y, values))

    def report(self) -> Payload:
        metrics: list[Payload] = []
        uncertainty: list[Payload] = []
        for target, rows in sorted(self.rows.items()):
            comparators = sorted({arm for _, _, detail in rows for arm in detail})
            anchors: Sequence[int | None] = (
                (None,) if target == "result" else THRESHOLDS.get(target, (1,))
            )
            common = [row for row in rows if row[2].keys() >= set(comparators)]
            for arm in comparators:
                population = common or [row for row in rows if arm in row[2]]
                scores = [Scored(day, y, values[arm]) for day, y, values in population]
                metrics.extend(
                    summary(scores, target, x, self.matches)
                    | {"arm": arm, "common_population": bool(common)}
                    for x in anchors
                )
            for comparator in comparators:
                if comparator.startswith("deep_"):
                    continue
                for variant in (arm for arm in comparators if arm.startswith("deep_")):
                    selected = [row for row in rows if {comparator, variant} <= row[2].keys()]
                    deltas = [
                        (day, log_loss(p[variant], y) - log_loss(p[comparator], y))
                        for day, y, p in selected
                    ]
                    uncertainty.append(
                        paired_interval(deltas)
                        | {
                            "target": target,
                            "candidate": variant,
                            "reference": comparator,
                            "metric": "distribution_log_loss",
                        }
                    )
        return TypeAdapter(Payload).validate_python(
            {
                "matches": self.matches,
                "metrics": metrics,
                "paired_log_loss": uncertainty,
                "coherence_violations": self.violations,
                "mean_effective_draws": mean(self.effective) if self.effective else None,
            }
        )
