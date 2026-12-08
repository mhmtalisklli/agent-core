from datetime import UTC, datetime

import pytest

from agentcore.domains.football.daily.advanced import tail_probability
from agentcore.domains.football.dashboard.forecast_history import ForecastArtifact
from agentcore.domains.football.dashboard.research_results import count_distribution
from agentcore.domains.football.research.challenger import ResearchModels
from agentcore.domains.football.research.events import Registry, goal_forecast
from agentcore.domains.football.research.store import ResearchRow


@pytest.mark.parametrize("mean,shape", [(9.47, 0.0), (9.47, 0.004), (0.18, 0.19), (27.0, 0.22)])
def test_count_distribution_agrees_with_the_original_saved_threshold_law(mean, shape):
    probabilities = count_distribution(mean, shape)
    assert sum(probabilities) == pytest.approx(1)
    for minimum in (1, 2, 7, 10, 20):
        assert sum(probabilities[minimum:]) == pytest.approx(tail_probability(mean, shape, minimum))
    assert count_distribution(0, shape) == [1.0]
    assert not count_distribution(mean, float("nan"))


def test_historical_goal_scores_are_bound_to_the_saved_model_and_event():
    when = datetime(2026, 12, 8, 12, tzinfo=UTC)
    registry = Registry(thresholds={"total_goals": (2, 3)})
    model = ResearchModels(
        dataset="recorded",
        trained_at=when,
        data_cutoff=when,
        models={},
        references={},
        registry=registry,
        version="archived-adaptive",
    )
    forecast = goal_forecast(
        model.identity(),
        when,
        (1.2, 1.1),
        registry,
        status="research",
        artifact_record="factor-challenger:recorded",
    )
    result = forecast.definitions["result"]
    row = ResearchRow(
        key="factor-challenger:recorded",
        kind="factor_challenger",
        created_at=when,
        data={
            "models": model.model_dump(mode="json"),
            "metrics": {
                "event_provenance": {
                    "multi_factor": model.identity().model_dump(mode="json"),
                    "registry": registry.fingerprint(),
                    "definitions": {"result": result.model_dump(mode="json")},
                    "calibration": {"multi_factor": forecast.calibration},
                    "population": {"held_out": {"n": 90}},
                },
                "joint_goals": {"result": {"multi_factor": {"count": 90, "log_loss": 1.06}}},
                "counts": {"corners": {"test": 0, "selection": 95, "calibration": 27}},
            },
        },
    )
    archive = ForecastArtifact(row)
    evidence = archive.archive_goals("eng_pl", "result", result, forecast)
    assert evidence.samples == 90 and evidence.log_loss == 1.06 and evidence.scope == "pooled"
    unrelated = forecast.model_copy(update={"artifact_record": "factor-challenger:newer"})
    assert (
        archive.archive_goals("eng_pl", "result", result, unrelated).reason == "no_bound_artifact"
    )
    count = archive.archive_counts("corners", "uefa_cl", None)
    assert count.samples == 0 and count.log_loss is None and count.reason == "empty_holdout"
    assert count.selection_samples == 95 and count.calibration_samples == 27
