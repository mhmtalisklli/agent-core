import pytest

from agentcore.domains.football.daily.evaluation import Outcome
from agentcore.domains.football.dashboard.fixture_board import board

PROBABILITIES = {
    "result": [0.4, 0.18, 0.42],
    "total_goals": [0.04, 0.06, 0.20, 0.24, 0.23, 0.23],
    "both_score": [0.36, 0.64],
}
COUNTS = {"corners": 8.82, "yellow_cards": 4}


def test_frozen_probabilities_and_verified_outcome_differ_from_directional_accuracy():
    actual = Outcome(
        state="settled",
        score=(1, 2),
        first_half=(1, 0),
        counts={"corners": 11, "yellow_cards": 4},
    )
    view = board(PROBABILITIES, COUNTS, actual)
    assert view.result_probabilities == (0.4, 0.18, 0.42)
    assert view.actual_result == 2 and view.result_correct
    assert view.expected_goals == pytest.approx(3.25)
    assert [row.key for row in view.categories] == [
        "both_score",
        "over_2_5",
        "over_3_5",
        "corners",
        "yellow_cards",
    ]
    both, over25, over35, corners, cards = view.categories
    assert both.probability == 0.64 and both.mark == "yes" and both.direction_correct
    assert over25.probability == pytest.approx(0.70) and over25.actual == 3 and over25.mark == "yes"
    assert over35.probability == pytest.approx(0.46) and over35.mark == "no"
    assert over35.direction_correct is True
    assert corners.expected == 8.82 and corners.mark == "yes"
    assert cards.mark == "equal" and cards.actual == 4
    assert (view.positive_realized, view.positive_eligible) == (2, 3)
    assert (view.count_exceeded, view.count_eligible) == (1, 2)


def test_partial_stats_wrong_result_explicit_threshold_and_model_inconsistency():
    actual = Outcome(
        state="settled",
        score=(1, 0),
        counts={"yellow_cards": 0, "corners": 8},
        conflicts=("corners",),
    )
    view = board(
        PROBABILITIES
        | {
            "at_least_3_goals": [0.28, 0.72],
            "home_goals": [0.0, 1.0],
            "away_goals": [0.0, 1.0],
        },
        COUNTS,
        actual,
    )
    assert view.actual_result == 0 and view.result_correct is False
    assert view.inconsistent_goals
    assert view.categories[1].probability == 0.72
    assert view.categories[1].mark == "no" and view.categories[1].direction_correct is False
    assert view.categories[3].actual is None and view.categories[3].mark is None
    assert view.categories[4].actual == 0 and view.categories[4].mark == "no"


@pytest.mark.parametrize("actual", [None, Outcome(score=(3, 2), state="pending")])
def test_unfinished_or_unverified_outcomes_never_get_an_indicator(actual):
    view = board(PROBABILITIES, COUNTS, actual)
    assert view.score is None and view.result_correct is None and view.actual_result is None
    assert all(row.mark is None and row.actual is None for row in view.categories)
    assert view.positive_eligible == view.count_eligible == 0


def test_missing_model_does_not_turn_a_verified_result_into_a_failed_forecast():
    view = board({}, {}, Outcome(score=(0, 0), state="settled", counts={"corners": 0}))
    assert view.score == (0, 0) and view.result_probabilities is None
    assert view.result_correct is None
    assert view.categories[3].actual == 0 and view.categories[3].mark is None
    assert view.positive_eligible == view.count_eligible == 0
