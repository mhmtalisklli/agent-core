from datetime import UTC, date, datetime, timedelta
from math import exp, log

import pytest

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.daily.advanced import count_labels, regulation_statistics
from agentcore.domains.football.daily.evaluation import Outcome, Settlement, evaluate_value
from agentcore.domains.football.daily.evaluation_metrics import (
    Sample,
    independent,
    metrics,
    paired,
    summary_lines,
)
from agentcore.domains.football.daily.learning_feedback import signals
from agentcore.domains.football.research.events import REFERENCE, Definition
from agentcore.domains.football.research.forecast_values import ForecastValue

TIME = datetime(2026, 11, 8, 16, tzinfo=UTC)


def period(name: str, **measurements: tuple[int, int]) -> dict:
    return {
        "period": name,
        "groups": [
            {
                "items": [
                    {"key": field, "home": home, "away": away}
                    for field, (home, away) in measurements.items()
                ],
            }
        ],
    }


def test_regulation_statistics_never_include_extra_time_or_infer_zeros():
    match = Fixture(
        competition="uefa_cl",
        season="2026-27",
        home=Team(id="home", name="Home"),
        away=Team(id="away", name="Away"),
        source_date=date(2026, 11, 8),
        kickoff=TIME,
        status="finished",
        stage="ROUND_OF_16",
        result=MatchResult(home=2, away=1, regulation=(1, 1), extra_time=(1, 0)),
        source=SourceObservation(
            provider="football_data",
            source_id="fixture",
            url="https://example.test",
            retrieved_at=TIME + timedelta(hours=3),
        ),
    )
    first = period("FirstHalf", corners=(2, 4), red_cards=(0, 0))
    second = period("SecondHalf", corners=(4, 1), red_cards=(0, 0))
    total = period("All", corners=(9, 6), red_cards=(0, 1), total_shots=(18, 14))
    data = {"periods": [first, second, total]}
    counts, conflicts, reason = regulation_statistics(data, match)
    assert count_labels(counts) == {
        "corners": 11,
        "home_corners": 6,
        "away_corners": 5,
        "red_cards": 0,
    }
    assert not conflicts and reason == "regulation_statistics_unavailable"
    league = match.model_copy(
        update={
            "stage": "LEAGUE_STAGE",
            "result": MatchResult(home=1, away=1, regulation=(1, 1)),
        }
    )
    assert count_labels(regulation_statistics({"periods": [total]}, league)[0])["shots"] == 32
    verified, conflicts, _ = regulation_statistics(data, league)
    assert conflicts == {"corners", "red_cards"}
    assert count_labels(verified) == {"shots": 32, "home_shots": 18, "away_shots": 14}


def test_count_threshold_and_three_class_losses_use_original_probabilities():
    actual = Outcome(score=(2, 1), first_half=(1, 1), counts={"corners": 2}, state="settled")
    count = ForecastValue(
        "corners",
        Definition(family="corners", operation="count"),
        "count",
        "v1",
        "data",
        mean=4,
    )
    value = evaluate_value(count, actual)
    assert value.observed == 2 and value.expected == 4
    assert value.error == 2 and value.absolute_error == 2 and value.squared_error == 4
    assert value.actual_probability == pytest.approx(8 * exp(-4))
    assert value.log_loss == pytest.approx(4 - log(8))
    assert value.interval == (1, 8) and value.interval_width == 7 and value.interval_covered
    threshold = ForecastValue(
        "corners_at_least_3",
        Definition(family="corners", operation="threshold", minimum=3),
        "count",
        "v1",
        "data",
        [0.25, 0.75],
    )
    threshold_value = evaluate_value(threshold, actual)
    assert threshold_value.observed == 0 and threshold_value.correct is False
    assert threshold_value.event_probability == 0.75 and threshold_value.brier == 0.75**2
    result = ForecastValue(
        "result",
        Definition(family="result", operation="class"),
        "adaptive",
        "v1",
        "data",
        [0.25, 0.30, 0.45],
    )
    result_value = evaluate_value(result, actual)
    assert result_value.observed == 0 and result_value.predicted == 2 and not result_value.correct
    assert result_value.actual_probability == 0.25
    assert result_value.brier == pytest.approx((1 - 0.25) ** 2 + 0.30**2 + 0.45**2)
    half = ForecastValue(
        "first_half:at_least_2_goals",
        Definition(family="total_goals", operation="threshold", minimum=2),
        "joint",
        "v1",
        "data",
        [0.4, 0.6],
    )
    assert evaluate_value(half, actual).observed == 1
    pending = evaluate_value(count, actual.model_copy(update={"counts": {}}))
    assert pending.state == "pending" and pending.observed is None and pending.log_loss is None
    conflicting = evaluate_value(count, actual.model_copy(update={"conflicts": ("corners",)}))
    assert conflicting.state == "pending" and conflicting.reason == "statistics_disagree"


def sample(fixture: str, day: int, lane: str = "adaptive", *, count: bool = False) -> Sample:
    actual = Outcome(score=(2, 1), counts={"corners": 2}, state="settled")
    when = TIME + timedelta(days=day)
    settlement = Settlement(
        fixture=fixture,
        competition="eng_pl",
        forecast=f"report-{day}",
        forecast_at=when,
        cutoff=when,
        kickoff=TIME + timedelta(days=day, hours=2),
        outcome=actual,
        evaluations=[],
    )
    artifact = REFERENCE.artifact if lane == "reference" else "exact-artifact"
    forecast = (
        ForecastValue(
            "corners",
            Definition(family="corners", operation="count"),
            lane,
            "v1",
            artifact,
            mean=12,
        )
        if count
        else ForecastValue(
            "result",
            Definition(family="result", operation="class"),
            lane,
            "v1",
            artifact,
            [0.6, 0.25, 0.15],
        )
    )
    return Sample(settlement, evaluate_value(forecast, actual))


def test_fixture_metrics_deduplicate_and_pair_the_same_snapshots_and_events():
    first, later = sample("fixture", 1), sample("fixture", 2)
    unmatched = sample("other", 2)
    wrong_reference = sample("other", 1, "reference")
    reference = sample("fixture", 2, "reference")
    entries = [later, unmatched, wrong_reference, first, reference]
    assert independent([later, first, unmatched]) == [first, unmatched]
    assert metrics(independent(entries))["count"] == 4
    assert metrics(entries)["count"] == 5
    comparison = paired(entries)
    assert len(comparison) == 1 and comparison[0]["fixtures"] == 1
    assert comparison[0]["adaptive"]["count"] == comparison[0]["reference"]["count"] == 1


def test_feedback_needs_independent_matches_across_multiple_dates():
    entries = [sample(f"fixture-{i}", i % 4, count=True) for i in range(24)]
    assert signals(entries[:19], metrics(entries[:19])) == []
    assert signals([entries[0]] * 24, metrics([entries[0]] * 24)) == []
    performance = metrics(entries)
    assert performance["mae"] == performance["rmse"] == performance["bias"] == 10
    assert performance["interval_coverage"] == 0 and performance["interval_nominal"] == 0.9
    assert signals(entries, performance) == ["count_bias", "interval_undercoverage"]


def test_summary_uses_first_separately_evaluated_snapshot_of_each_category():
    result = sample("fixture", 1)
    counts = sample("fixture", 2, count=True)
    lines = summary_lines(
        [
            item.snapshot.model_copy(update={"evaluations": [item.evaluation]})
            for item in (result, counts)
        ],
        [],
    )
    assert "Maç sonucu 1/1 değerlendirildi." in lines
    assert any("Korner 10,00 (1 maç)" in line for line in lines)


def test_expectation_exceedance_is_separate_from_frozen_threshold_accuracy():
    from agentcore.domains.football.daily.evaluation_metrics import expectation_direction

    actual = Outcome(score=(2, 1), counts={"yellow_cards": 4}, state="settled")
    count = evaluate_value(
        ForecastValue(
            "yellow_cards",
            Definition(family="yellow_cards", operation="count"),
            "count",
            "v1",
            "data",
            mean=3.3,
        ),
        actual,
    )
    threshold = evaluate_value(
        ForecastValue(
            "yellow_cards_at_least_5",
            Definition(family="yellow_cards", operation="threshold", minimum=5),
            "count",
            "v1",
            "data",
            [0.3, 0.7],
        ),
        actual,
    )
    assert expectation_direction(count) == "above"
    assert count.absolute_error == pytest.approx(0.7)
    assert threshold.correct is False
    assert expectation_direction(threshold) is None
