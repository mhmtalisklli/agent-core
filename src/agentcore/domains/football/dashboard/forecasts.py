"""Present saved probabilities and evaluate them against verified results."""

from agentcore.contracts import Contract
from agentcore.domains.football.daily.math import expected_goals, targets, valid
from agentcore.domains.football.daily.service import DailyMatch
from agentcore.domains.football.research.events import actual_goal_event
from agentcore.domains.football.research.goal_audit import loss


class Verdict(Contract):
    predicted: int
    correct: bool
    actual_probability: float
    loss: float


class EventEvaluation(Contract):
    event: str
    actual: int
    predicted: int
    correct: bool
    loss: float
    reference_loss: float | None
    reference: Verdict | None
    adaptive: Verdict | None


def evaluate(values: list[float], actual: int) -> Verdict | None:
    if not valid(values):
        return None
    predicted = max(range(len(values)), key=values.__getitem__)
    return Verdict(
        predicted=predicted,
        correct=predicted == actual,
        actual_probability=values[actual] if actual < len(values) else 0.0,
        loss=loss(values, actual),
    )


def evaluate_result(values: list[float] | None, score: tuple[int, int]) -> Verdict | None:
    return evaluate(values, targets(*score)["result"]) if values and len(values) == 3 else None


def evaluate_events(match: DailyMatch, score: tuple[int, int]) -> list[EventEvaluation]:
    comparison = match.comparison
    reference = comparison.reference if comparison else None
    adaptive = comparison.challenger if comparison else None
    reference_values = reference.probabilities if reference else match.probabilities
    adaptive_values = adaptive.probabilities if adaptive else {}
    outcomes = targets(*score)
    evaluations = []
    for event in dict.fromkeys((*reference_values, *adaptive_values)):
        definition = (adaptive.definitions.get(event) if adaptive else None) or (
            reference.definitions.get(event) if reference else None
        )
        actual = outcomes.get(event)
        if definition and (definition.family in outcomes or definition.family == "scoreline"):
            actual = actual_goal_event(definition, *score)
        if actual is None:
            continue
        original = evaluate(reference_values.get(event, []), actual)
        challenger = evaluate(adaptive_values.get(event, []), actual)
        primary = challenger or original
        if primary is not None:
            evaluations.append(
                EventEvaluation(
                    event=event,
                    actual=actual,
                    predicted=primary.predicted,
                    correct=primary.correct,
                    loss=primary.loss,
                    reference_loss=original.loss if original else None,
                    reference=original,
                    adaptive=challenger,
                )
            )
    return evaluations


def goal_mean(values: list[float] | None) -> float | None:
    return expected_goals(values) if values and valid(values) else None
