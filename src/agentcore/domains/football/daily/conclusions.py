"""Select one calibrated football finding from compatible forecast families."""

from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import TYPE_CHECKING, Literal

from pydantic import Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from agentcore.contracts import Contract
from agentcore.domains.football.daily.count_lifecycle import MIN_SHADOW, TITLES, Candidate
from agentcore.domains.football.daily.math import GOAL_THRESHOLDS, Scores, goal_threshold, valid
from agentcore.domains.football.research.store import ResearchRow

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch

type SelectionPolicy = Literal[
    "calibrated-category-selection-v1", "calibrated-category-selection-v2"
]
POLICY: SelectionPolicy = "calibrated-category-selection-v2"
MIN_HELD_OUT = 60
MAX_CALIBRATION_ERROR = 0.15
MIN_ADJUSTED_MARGIN = 0.08
GOAL_EVENTS = {
    "total_goals": (
        "at_least_3_goals",
        3,
        ("Daha düşük gol temposu öne çıkıyor.", "Gollü bir maç olasılığı öne çıkıyor."),
    ),
    "home_goals": (
        "home_at_least_2_goals",
        2,
        ("Ev sahibinin gol üretimi sınırlı görünüyor.", "Ev sahibinin gol üretimi öne çıkıyor."),
    ),
    "away_goals": (
        "away_at_least_2_goals",
        2,
        ("Deplasmanın gol üretimi sınırlı görünüyor.", "Deplasmanın gol üretimi öne çıkıyor."),
    ),
}
RESULT_TEXT = (
    "Ev sahibi daha güçlü görünüyor.",
    "Beraberlik daha olası görünüyor.",
    "Deplasman ekibi daha güçlü görünüyor.",
)
BOTH_SCORE_TEXT = (
    "En az bir takımın gol bulamaması daha olası.",
    "İki takımın da gol bulması daha olası.",
)
RESULT_CODES = ("MS1", "MSX", "MS2")
BOTH_SCORE_CODES = ("KG Yok", "KG Var")


def threshold_codes(prefix: str, minimum: int) -> tuple[str, str]:
    threshold = f"{minimum - 1},5"
    return f"{prefix} {threshold} Alt", f"{prefix} {threshold} Üst"


class Assessment(Contract):
    family: str
    status: Literal[
        "eligible", "uncalibrated", "uncertain", "research_only", "unsupported", "withheld"
    ]
    basis: str | None = None
    settled: int = 0
    calibration_error: float | None = None
    adjusted_margin: float | None = None
    balanced_skill: float | None = None
    quality: float | None = None
    text: str | None = None
    event: str | None = None
    probability: float | None = Field(default=None, ge=0, le=1)


class Conclusion(Contract):
    policy: SelectionPolicy = "calibrated-category-selection-v1"
    selected: str | None = None
    text: str | None = None
    event: str | None = None
    probability: float | None = Field(default=None, ge=0, le=1)
    reason: str
    assessments: tuple[Assessment, ...]


def recorded_event(match: DailyMatch) -> tuple[str, float] | None:
    decision = match.conclusion
    if not decision or not decision.selected:
        return None
    if decision.event and decision.probability is not None:
        return decision.event, decision.probability
    # Read the original selection and its exact saved distribution for early reports.
    family = decision.selected
    distribution = match.probabilities.get(family, [])
    codes: tuple[str, ...]
    if family == "result":
        codes = RESULT_CODES
    elif family == "both_score":
        codes = BOTH_SCORE_CODES
    elif family in GOAL_EVENTS:
        prefix = {"total_goals": "MS", "home_goals": "Ev sahibi", "away_goals": "Deplasman"}[family]
        minimum = GOAL_EVENTS[family][1]
        codes = threshold_codes(prefix, minimum)
        distribution = list(goal_threshold(distribution, minimum))
    else:
        return None
    if len(codes) != len(distribution) or not valid(distribution):
        return None
    selected = max(range(len(distribution)), key=distribution.__getitem__)
    return codes[selected], distribution[selected]


class Validation:
    def __init__(self, db: Session, cutoff: datetime) -> None:
        entry = db.scalar(
            select(ResearchRow)
            .where(
                ResearchRow.kind == "factor_challenger",
                ResearchRow.created_at <= cutoff,
                ResearchRow.data["metrics"]["joint_goals"]["result"]["reference"].is_not(None),
            )
            .order_by(ResearchRow.created_at.desc(), ResearchRow.key)
            .limit(1)
        )
        bundle = entry.data.get("metrics") if entry else None
        metrics = bundle.get("joint_goals") if isinstance(bundle, dict) else None
        self.archive = metrics if isinstance(metrics, dict) else {}
        self.archive_key = entry.key if entry else None
        self.shadow: dict[str, tuple[Candidate, Scores, str]] = {}
        reports = db.scalars(
            select(ResearchRow)
            .where(
                ResearchRow.kind == "count_performance",
                ResearchRow.created_at <= cutoff,
            )
            .order_by(ResearchRow.created_at.desc(), ResearchRow.key)
        )
        seen = set()
        for report in reports:
            candidate = report.data.get("candidate")
            if not isinstance(candidate, str) or candidate in seen:
                continue
            seen.add(candidate)
            metrics = report.data.get("metrics")
            if report.data.get("passed") is True and isinstance(metrics, dict):
                model = db.get(ResearchRow, candidate)
                if model and model.created_at <= cutoff and model.kind == "count_candidate":
                    try:
                        measured = Scores.model_validate(
                            {k: v for k, v in metrics.items() if k in Scores.model_fields}
                        )
                    except ValidationError:
                        continue
                    self.shadow[candidate] = (
                        Candidate.model_validate(model.data),
                        measured,
                        report.key,
                    )

    def archive_score(self, competition: str, event: str) -> tuple[Scores | None, str | None, bool]:
        for key, pooled in ((f"{competition}:{event}", False), (event, True)):
            entry = self.archive.get(key)
            raw = entry.get("reference") if isinstance(entry, dict) else None
            if isinstance(raw, dict):
                measured = Scores.model_validate(raw)
                if measured.count >= MIN_HELD_OUT:
                    return measured, self.archive_key, pooled
        return None, None, False


def compare(
    family: str,
    probabilities: list[float],
    descriptions: SequenceText,
    measured: Scores | None,
    basis: str | None,
    pooled: bool,
    reliability: float,
    codes: SequenceText | None = None,
) -> Assessment:
    if not measured or not valid(probabilities) or len(probabilities) != len(descriptions):
        return Assessment(family=family, status="uncalibrated")
    calibration = max(measured.ece, measured.event_calibration or 0)
    levels = len(probabilities)
    balanced = measured.balanced_accuracy
    chance = 1 / levels
    if (
        balanced is None
        or balanced <= chance
        or measured.brier >= 1 - chance
        or calibration > MAX_CALIBRATION_ERROR
        or not isfinite(calibration)
    ):
        return Assessment(
            family=family,
            status="uncalibrated",
            basis=basis,
            settled=measured.count,
            calibration_error=calibration,
        )
    leader, runner, *_ = sorted(range(levels), key=probabilities.__getitem__, reverse=True)
    # Compare held-out discrimination and conservative separation.
    margin = (
        probabilities[leader] - probabilities[runner] - 2 * calibration - (0.025 if pooled else 0)
    )
    skill = (balanced - chance) / (1 - chance)
    quality = margin * skill * (measured.count / (measured.count + MIN_HELD_OUT)) * reliability
    eligible = margin >= MIN_ADJUSTED_MARGIN
    return Assessment(
        family=family,
        status="eligible" if eligible else "uncertain",
        basis=basis,
        settled=measured.count,
        calibration_error=calibration,
        adjusted_margin=margin,
        balanced_skill=skill,
        quality=quality if eligible else None,
        text=descriptions[leader] if eligible else None,
        event=codes[leader] if eligible and codes else None,
        probability=probabilities[leader] if eligible and codes else None,
    )


type SequenceText = tuple[str, ...]


def select_conclusion(
    match: DailyMatch, validation: Validation, policy: SelectionPolicy = POLICY
) -> Conclusion:
    from agentcore.domains.football.daily.advanced import tail_probability

    families = ("result", *GOAL_EVENTS, "both_score", *TITLES, "player_performance")
    if not match.probabilities:
        return Conclusion(
            policy=policy,
            reason=match.abstention or "forecast_unavailable",
            assessments=tuple(Assessment(family=family, status="withheld") for family in families),
        )
    reliability = min(1.0, min(match.snapshot.home_games, match.snapshot.away_games) / 8)
    groups = [
        ("result", "result", match.probabilities["result"], RESULT_TEXT, RESULT_CODES),
        (
            "both_score",
            "both_score",
            match.probabilities["both_score"],
            BOTH_SCORE_TEXT,
            BOTH_SCORE_CODES,
        ),
    ]
    for family, (event, minimum, descriptions) in GOAL_EVENTS.items():
        prefix = {"total_goals": "MS", "home_goals": "Ev sahibi", "away_goals": "Deplasman"}[family]
        thresholds = GOAL_THRESHOLDS if family == "total_goals" and policy == POLICY else (minimum,)
        for threshold in thresholds:
            groups.append(
                (
                    family,
                    event if threshold == minimum else f"at_least_{threshold}_goals",
                    list(goal_threshold(match.probabilities[family], threshold)),
                    descriptions,
                    threshold_codes(prefix, threshold),
                )
            )
    decisions = [
        compare(
            family,
            probabilities,
            descriptions,
            *validation.archive_score(match.competition, event),
            reliability,
            codes if policy == POLICY else None,
        )
        for family, event, probabilities, descriptions, codes in groups
    ]
    for category in (*TITLES, "player_performance"):
        active = [
            saved for saved in match.count_forecasts if saved.active and saved.category == category
        ]
        experimental = match.factor_review.categories.get(category) if match.factor_review else None
        if not active:
            decisions.append(
                Assessment(
                    family=category,
                    status="research_only"
                    if experimental and experimental.research_mean is not None
                    else "unsupported",
                )
            )
            continue
        for saved in active:
            record = validation.shadow.get(saved.candidate)
            if not record or record[1].count < MIN_SHADOW:
                decisions.append(Assessment(family=category, status="uncalibrated"))
                continue
            model, measured, basis = record
            p = tail_probability(saved.mean, saved.dispersion, model.threshold)
            name = TITLES[category]
            decisions.append(
                compare(
                    category,
                    [1 - p, p],
                    (f"{name} düşük seyredebilir.", f"{name} yüksek seyredebilir."),
                    measured,
                    basis,
                    False,
                    reliability,
                    threshold_codes(name, model.threshold) if policy == POLICY else None,
                )
            )
    best = max(
        (row for row in decisions if row.status == "eligible"),
        key=lambda row: (row.quality or 0, row.settled, row.family),
        default=None,
    )
    return Conclusion(
        policy=policy,
        selected=best.family if best else None,
        text=best.text if best else None,
        event=best.event if best else None,
        probability=best.probability if best else None,
        reason="validated_comparison" if best else "no_category_meets_reliability",
        assessments=tuple(decisions),
    )
