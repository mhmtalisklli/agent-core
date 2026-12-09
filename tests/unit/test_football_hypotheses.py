from datetime import date, timedelta

import pytest

from agentcore.domains.football.daily.scenarios import shot_map_xg
from agentcore.domains.football.research.hypotheses import minute_states
from agentcore.domains.football.research.shot_tempo import (
    CENTERED,
    MEAN_SHIFT,
    UNCENTERED,
    compare_tempo,
)
from agentcore.domains.football.research.validation import paired_week_interval


def test_score_state_requires_regulation_agreement_and_excludes_goal_minute():
    goal = {"team_id": "home", "minute": 62, "is_own_goal": False}
    shots = [
        {"id": "before", "minute": 61, "team_id": "home"},
        {"id": "goal", "minute": 62, "team_id": "home"},
        {"id": "reply", "minute": 63, "team_id": "away"},
    ]
    states = minute_states([goal], shots, ("home", "away"), (1, 0))
    assert states == {"level": (2, 1), "leading": (23, 0), "trailing": (23, 1)}
    assert not minute_states([goal], shots, ("home", "away"), (2, 0))
    assert not minute_states([goal], shots + shots[:1], ("home", "away"), (1, 0))


def test_paired_interval_needs_independent_calendar_blocks():
    today = date(2026, 12, 7)
    assert paired_week_interval([(today, -0.1)] * 100) is None
    result = paired_week_interval([(today + timedelta(weeks=i), -0.1) for i in range(9)])
    assert result is not None and result[1] < 0


def test_shot_tempo_holds_the_mean_fixed_in_both_dispersion_comparisons():
    training = [7, 16, 24, 38, 45] * 10
    measured, centered, uncentered = compare_tempo(24.0, training, [18, 23, 35], 25)
    assert centered > 0 and uncentered > 0
    assert measured[CENTERED][0] == pytest.approx([6, 1, -11])
    assert measured[UNCENTERED][0] == pytest.approx(measured[MEAN_SHIFT][0])
    assert measured[UNCENTERED][1] != pytest.approx(measured[MEAN_SHIFT][1])
    assert all(0 < p < 1 for p in measured[CENTERED][2])
    assert compare_tempo(24.0, training, [70, 100, 120], 25)[1:] == (centered, uncentered)


def test_xg_uses_native_regulation_halves_and_excludes_extra_time():
    home = {"id": "home-1", "team_id": "home", "expected_goals": 0.2}
    away = {"id": "away-1", "team_id": "away", "expected_goals": 0.3}
    periods = [
        {"period": "FirstHalf", "shots": [home]},
        {"period": "SecondHalf", "shots": [away]},
        {"period": "ExtraTime", "shots": [{**home, "id": "home-2", "expected_goals": 0.9}]},
    ]
    assert shot_map_xg({"periods": periods}, "home") == (0.2, 0.3)
    assert shot_map_xg({"periods": periods[:1]}, "home") is None
