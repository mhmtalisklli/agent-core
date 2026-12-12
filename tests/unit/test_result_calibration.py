import pytest

from agentcore.domains.football.research.events import Registry, project_goals
from agentcore.domains.football.research.models import grid
from agentcore.domains.football.research.result_calibration import tilt_grid


def test_result_tilt_preserves_goal_consistency_and_identity_control():
    registry = Registry.load()
    source = grid(1.45, 1.2)
    flat = [mass for row in source for mass in row]
    unchanged = tilt_grid(flat, (0, 0, 0))
    original = project_goals(source, registry.goals())
    identity = project_goals(unchanged, registry.goals())
    assert identity["result"] == pytest.approx(original["result"])
    changed = project_goals(tilt_grid(flat, (-0.3, 0.0, 0.3)), registry.goals())
    assert changed["result"][2] > original["result"][2]
    assert changed["result"][0] < original["result"][0]
    assert all(sum(p) == pytest.approx(1.0) for p in changed.values())
    expected = {
        key: sum(i * mass for i, mass in enumerate(changed[key]))
        for key in ("home_goals", "away_goals", "total_goals")
    }
    assert expected["total_goals"] == pytest.approx(expected["home_goals"] + expected["away_goals"])
