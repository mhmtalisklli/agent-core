from datetime import UTC, date, datetime, timedelta

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.research.factor_engine import past_fixtures
from agentcore.domains.football.research.factor_models import Point, fit
from agentcore.domains.football.research.native_features import numeric, player_lines
from agentcore.domains.football.research.validation import adjusted_week_sign_p


def test_only_finished_observed_pre_match_sources_enter_rolling_history():
    now = datetime(2026, 12, 7, 18, tzinfo=UTC)
    played = Fixture(
        competition="eng_pl",
        season="2026-27",
        home=Team(id="a", name="A"),
        away=Team(id="b", name="B"),
        source_date=now.date(),
        status="finished",
        kickoff=now - timedelta(hours=4),
        result=MatchResult(home=2, away=1),
        source=SourceObservation(
            provider="archive",
            source_id="reviewed",
            url="https://example.test",
            retrieved_at=now - timedelta(hours=1),
        ),
    )
    late = played.model_copy(
        update={
            "source": played.source.model_copy(update={"retrieved_at": now + timedelta(seconds=1)})
        }
    )
    ongoing = played.model_copy(update={"kickoff": now})
    assert past_fixtures([late, ongoing, played], now) == [played]


def test_player_native_nested_values_and_missing_values_are_distinct():
    raw = [
        {
            "player": {"id": "p_abcdef"},
            "team_id": "t_abcdef",
            "stats": [
                {
                    "stats": {
                        "Minutes played": {"stat": {"type": "integer", "value": 88}},
                        "Expected goals (xG)": {"stat": {"type": "double", "value": 0.0}},
                    }
                }
            ],
        }
    ]
    (line,) = player_lines(raw, "t_abcdef", {"p_abcdef": "34"})
    assert (line.minutes, line.xg, line.xa, line.role) == (88, 0, None, "34")
    assert player_lines(raw + raw, "t_abcdef", {}) == ()
    assert numeric("3 (27%)") == 3
    assert numeric(True) is None


def test_regularized_count_fit_uses_present_features_and_partial_pooling():
    train = [
        Point("a" if i < 100 else "b", {"home.xg": float(i % 2)}, 2 + 3 * (i % 2) + (i >= 100), 2.5)
        for i in range(200)
    ]
    model = fit(train, "home_goals", 0.08)
    assert model.names == ("home.xg",)
    assert model.predict({"home.xg": 1}, "a", 2.5) > model.predict({"home.xg": 0}, "a", 2.5)
    assert model.predict({}, "b", 2.5) > model.predict({}, "a", 2.5)
    assert len(fit(train, "home_goals", 0.08, excluded=frozenset({"chance"})).names) == 0


def test_readiness_needs_several_independent_weeks_and_corrects_the_comparison_family():
    first = date(2025, 1, 1)
    assert adjusted_week_sign_p([(first, -1)] * 80, 120) is None
    weeks = [(first + timedelta(weeks=i), -1.0) for i in range(8)]
    assert adjusted_week_sign_p(weeks, 1) < 0.05
    assert adjusted_week_sign_p(weeks, 120) > 0.05
