"""Build the compact fixture table from one immutable forecast and verified observations."""

from collections.abc import Mapping
from math import isclose, isfinite
from typing import Literal

from agentcore.contracts import Contract
from agentcore.domains.football.daily.evaluation import Outcome
from agentcore.domains.football.daily.math import targets, valid
from agentcore.domains.football.daily.service import DailyMatch
from agentcore.domains.football.dashboard.forecasts import goal_mean
from agentcore.domains.football.research.events import threshold_name

type Mark = Literal["yes", "no", "equal"]
type Category = Literal["both_score", "over_2_5", "over_3_5", "corners", "yellow_cards"]


class CategoryRow(Contract):
    key: Category
    probability: float | None = None
    expected: float | None = None
    actual: int | None = None
    mark: Mark | None = None
    direction_correct: bool | None = None


class FixtureBoard(Contract):
    result_probabilities: tuple[float, float, float] | None = None
    expected_goals: float | None = None
    inconsistent_goals: bool = False
    score: tuple[int, int] | None = None
    half_time: tuple[int, int] | None = None
    actual_result: int | None = None
    result_correct: bool | None = None
    result_tie: bool = False
    categories: tuple[CategoryRow, ...]
    positive_realized: int
    positive_eligible: int
    count_exceeded: int
    count_eligible: int


def prediction_values(match: DailyMatch | None) -> tuple[dict[str, list[float]], dict[str, float]]:
    if match is None or match.abstention:
        return {}, {}
    comparison = match.comparison
    head = (comparison.challenger or comparison.reference) if comparison else None
    distributions = head.probabilities if head else match.probabilities
    counts = {
        name: value.research_mean
        for name, value in (match.factor_review.categories.items() if match.factor_review else ())
        if value.research_mean is not None
    }
    for name in ("corners", "yellow_cards"):
        if name in counts:
            continue
        recorded = [forecast for forecast in match.count_forecasts if forecast.category == name]
        active = [forecast for forecast in recorded if forecast.active]
        eligible = active or recorded
        if len(eligible) == 1:
            counts[name] = eligible[0].mean
    return distributions, counts


def class_vector(values: list[float], size: int) -> list[float] | None:
    return values if len(values) == size and valid(values) else None


def event_probabilities(values: Mapping[str, list[float]]) -> dict[Category, float | None]:
    btts = class_vector(values.get("both_score", []), 2)
    result: dict[Category, float | None] = {"both_score": btts[1] if btts else None}
    total = values.get("total_goals", [])
    thresholds: tuple[tuple[Category, int], ...] = (("over_2_5", 3), ("over_3_5", 4))
    for key, minimum in thresholds:
        frozen = class_vector(values.get(threshold_name("total_goals", minimum), []), 2)
        result[key] = frozen[1] if frozen else sum(total[minimum:]) if valid(total) else None
    return result


def mark_count(expected: float, actual: int) -> Mark:
    if isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-10):
        return "equal"
    return "yes" if actual > expected else "no"


def board(
    probabilities: Mapping[str, list[float]],
    counts: Mapping[str, float],
    outcome: Outcome | None,
) -> FixtureBoard:
    actual = outcome if outcome and outcome.state == "settled" else None
    score = actual.score if actual else None
    total = sum(score) if score is not None else None
    goals = goal_mean(probabilities.get("total_goals"))
    home, away = (goal_mean(probabilities.get(f"{side}_goals")) for side in ("home", "away"))
    inconsistent_goals = (
        goals is not None
        and home is not None
        and away is not None
        and not isclose(goals, home + away, rel_tol=1e-6, abs_tol=1e-6)
    )
    result = class_vector(probabilities.get("result", []), 3)
    actual_result = targets(*score)["result"] if score is not None else None
    leaders = [i for i, p in enumerate(result) if p == max(result)] if result else []
    chances = event_probabilities(probabilities)
    rows: list[CategoryRow] = []
    events: tuple[tuple[Category, int | None, bool | None], ...] = (
        (
            "both_score",
            int(min(score) >= 1) if score is not None else None,
            min(score) >= 1 if score is not None else None,
        ),
        ("over_2_5", total, total >= 3 if total is not None else None),
        ("over_3_5", total, total >= 4 if total is not None else None),
    )
    for category, value, realized in events:
        p = chances[category]
        compared = p is not None and realized is not None
        rows.append(
            CategoryRow(
                key=category,
                probability=p,
                actual=value,
                mark=("yes" if realized else "no") if compared else None,
                direction_correct=((p > 0.5) == realized)
                if p is not None and p != 0.5 and realized is not None
                else None,
            )
        )
    for category in ("corners", "yellow_cards"):
        expected = counts.get(category)
        if expected is not None and (not isfinite(expected) or expected < 0):
            expected = None
        value = actual.counts.get(category) if actual and category not in actual.conflicts else None
        rows.append(
            CategoryRow(
                key=category,
                expected=expected,
                actual=value,
                mark=mark_count(expected, value)
                if expected is not None and value is not None
                else None,
            )
        )
    return FixtureBoard(
        result_probabilities=(result[0], result[1], result[2]) if result else None,
        expected_goals=goals,
        inconsistent_goals=inconsistent_goals,
        score=score,
        half_time=actual.first_half if actual else None,
        actual_result=actual_result,
        result_correct=actual_result == leaders[0]
        if actual_result is not None and len(leaders) == 1
        else None,
        result_tie=len(leaders) > 1,
        categories=tuple(rows),
        positive_realized=sum(row.mark == "yes" for row in rows[:3]),
        positive_eligible=sum(row.mark is not None for row in rows[:3]),
        count_exceeded=sum(row.mark == "yes" for row in rows[3:]),
        count_eligible=sum(row.mark is not None for row in rows[3:]),
    )
