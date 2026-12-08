"""Read the recorded research lanes without applying the event selection policy."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

from agentcore.domains.football.daily.math import valid

if TYPE_CHECKING:
    from agentcore.domains.football.daily.service import DailyMatch

type ResearchStatus = Literal["reference", "research", "shadow", "approved"]


@dataclass(frozen=True)
class GoalOutput:
    probabilities: dict[str, list[float]]
    status: ResearchStatus


def goal_output(match: "DailyMatch") -> GoalOutput | None:
    comparison = match.comparison
    adaptive = comparison.challenger if comparison else None
    reference = comparison.reference if comparison else None
    research = match.factor_review
    lanes = (
        GoalOutput(adaptive.probabilities, adaptive.status) if adaptive else None,
        GoalOutput(research.joint_goals, "research") if research else None,
        GoalOutput(reference.probabilities if reference else match.probabilities, "reference"),
    )
    return next(
        (
            lane
            for lane in lanes
            if lane and len(values := lane.probabilities.get("result", [])) == 3 and valid(values)
        ),
        None,
    )


def expected_counts(match: "DailyMatch") -> dict[str, float]:
    result: dict[str, float] = {}
    if match.factor_review:
        result.update(
            (name, mean)
            for name, details in match.factor_review.categories.items()
            if (mean := details.research_mean) is not None and isfinite(mean) and mean >= 0
        )
    for saved in match.count_forecasts:
        if isfinite(saved.mean) and saved.mean >= 0:
            result.setdefault(saved.category, saved.mean)
    return result
