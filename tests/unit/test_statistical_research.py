from datetime import UTC, date, datetime, timedelta

import pytest

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.research.evaluation import evaluate, metrics, partition
from agentcore.domains.football.research.features import FeatureState, replay
from agentcore.domains.football.research.goal_audit import ASSESSMENTS, evaluate_goals
from agentcore.domains.football.research.models import Baselines, grid, outcome
from agentcore.domains.football.research.service import Prediction, audit_prediction


def fixture(day, home=2, away=1):
    return Fixture(
        competition="eng_pl",
        season="2025-26",
        home=Team(id="a", name="A"),
        away=Team(id="b", name="B"),
        source_date=day,
        stage=str(day),
        status="finished",
        result=MatchResult(home=home, away=away),
        source=SourceObservation(
            provider="mock",
            source_id=str(day),
            url="https://example.test",
            retrieved_at=datetime(2026, 12, 7, tzinfo=UTC),
        ),
    )


def test_same_day_results_do_not_enter_features_and_archives_are_labelled():
    start = date(2025, 9, 1)
    same_day = fixture(start, 0, 2).model_copy(update={"away": Team(id="c", name="C")})
    examples = replay([fixture(start), same_day, fixture(start + timedelta(days=1))])
    assert all(row.feature.home_games == 0 for row in examples[:2])
    assert examples[2].feature.home_games == 2
    assert examples[2].feature.available_at > examples[2].feature.cutoff
    assert examples[2].feature.mode == "archive"
    assert len(replay([fixture(start), fixture(start, 0, 2), same_day])) == 1


def test_poisson_dixon_coles_and_elo_properties():
    independent, dependent = grid(1.9, 0.8), grid(1.9, 0.8, -0.12)
    assert sum(map(sum, independent)) == pytest.approx(1)
    assert sum(outcome(dependent)) == pytest.approx(1)
    assert dependent[0][0] > independent[0][0]
    with pytest.raises(ValueError):
        grid(4, 4, 0.2)
    state = FeatureState()
    state.update(fixture(date(2025, 9, 1)))
    assert state.elo["a"] > 1500 > state.elo["b"]


def test_chronological_calibration_ensemble_and_metrics_are_reproducible():
    start = date(2024, 1, 1)
    games = [fixture(start + timedelta(days=i), i % 3, (i + 1) % 3) for i in range(120)]
    train, val, test = partition(replay(games))
    assert train[-1].feature.cutoff < val[0].feature.cutoff < test[0].feature.cutoff
    learned = Baselines(train)
    predictions = learned.predict(val[0].feature)
    assert all(sum(p) == pytest.approx(1) for p in predictions.values())
    result = evaluate("eng_pl", games)
    assert len(result.models) == 7
    assert result == evaluate("eng_pl", list(reversed(games)))
    expected = metrics([(test[0], (1 / 3, 1 / 3, 1 / 3))])
    assert expected.brier == pytest.approx(2 / 3)
    assert expected.log_loss == pytest.approx(1.0986122886681098)
    assert expected.balanced_accuracy is None


def test_goal_study_holds_out_the_current_season_for_every_supported_category():
    groups = [
        [fixture(date(year, 8, 1) + timedelta(days=i), i % 4, (i + 1) % 3) for i in range(110)]
        for year in (2024, 2025, 2026)
    ]
    assert evaluate_goals(groups[0], "2026-27")["status"] == "insufficient_chronological_labels"
    report = evaluate_goals(sum(groups, []), "2026-27")
    assert report["status"] == "archive_only"
    assert report["train"] == 108 and report["validation"] == report["test"] == 110
    assert set(report["categories"]) == set(ASSESSMENTS)
    assert report["categories"]["home_goals"]["poisson_venue_6"]["count_mae"] > 0
    updated = [
        *[row for group in groups[:2] for row in group],
        *[row.model_copy(update={"result": MatchResult(home=4, away=5)}) for row in groups[-1]],
    ]
    after = evaluate_goals(updated, "2026-27")
    assert after["rho_train"] == report["rho_train"]
    assert after["validation_rate_scales"] == report["validation_rate_scales"]


def test_audit_rejects_future_evidence_and_late_forecast():
    now = datetime(2026, 12, 7, tzinfo=UTC)
    upcoming = fixture(date(2026, 12, 9)).model_copy(update={"status": "listed", "result": None})
    snapshot = FeatureState().feature(upcoming, now, "prospective")
    row = Prediction(
        fixture=snapshot.fixture,
        competition="eng_pl",
        season="2026-27",
        created_at=now,
        cutoff=now,
        kickoff=None,
        source_date=upcoming.source_date,
        snapshot=snapshot,
        abstention="unverified_utc_kickoff",
    )
    assert audit_prediction(row) == []
    invalid = row.model_copy(
        update={
            "snapshot": snapshot.model_copy(update={"available_at": now + timedelta(days=1)}),
            "created_at": now + timedelta(days=3),
        }
    )
    assert set(audit_prediction(invalid)) == {"information_leakage", "late_prediction"}


def test_reconciliation_respects_source_aliases_and_score_conflicts():
    from agentcore.domains.football.reconciliation import reconcile

    first = fixture(date(2025, 9, 1))
    second = first.model_copy(
        update={
            "home": Team(id="alternate-a", name="Alternative A"),
            "source": first.source.model_copy(update={"provider": "football_data"}),
        }
    )
    assert reconcile(first, second, {}).state == "unmapped"
    trusted = {("football_data", "alternate-a"): "a"}
    assert reconcile(first, second, trusted).state == "match"
    wrong = second.model_copy(update={"result": MatchResult(home=7, away=0)})
    assert reconcile(first, wrong, trusted).state == "conflict"


def test_revision_metrics_use_one_latest_pair_per_fixture_and_category():
    from datetime import UTC, datetime, timedelta

    from agentcore.domains.football.daily.evaluation import Evaluation, Outcome, Settlement
    from agentcore.domains.football.daily.evaluation_metrics import revision_metrics

    start = datetime(2026, 12, 9, 5, tzinfo=UTC)
    result = Evaluation(
        event="result",
        family="result",
        operation="class",
        lane="adaptive",
        version="synthetic",
        artifact="synthetic",
        state="settled",
        observed=0,
        log_loss=0.6,
    )
    record = Settlement(
        fixture="one",
        competition="eng_pl",
        forecast="morning",
        forecast_at=start,
        cutoff=start,
        kickoff=start + timedelta(hours=12),
        outcome=Outcome(state="settled"),
        evaluations=[result],
    )
    earlier = record.model_copy(update={"forecast": "first-revision"})
    latest = record.model_copy(
        update={
            "forecast": "last-revision",
            "forecast_at": start + timedelta(hours=4),
            "evaluations": [result.model_copy(update={"log_loss": 0.4})],
        }
    )
    paired = revision_metrics(
        [record, latest, earlier], {"first-revision": "morning", "last-revision": "morning"}
    )["result"]
    assert paired["fixtures"] == paired["morning"]["count"] == paired["latest"]["count"] == 1
    assert (paired["morning"]["log_loss"], paired["latest"]["log_loss"]) == (0.6, 0.4)
