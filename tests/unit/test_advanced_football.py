from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import pytest

from agentcore.domains.football.daily.advanced import Example, evaluate, labels, nll, partition
from agentcore.domains.football.daily.service import settlement_state
from agentcore.domains.football.pitch_identity import normalized_club


def test_count_labels_ignore_duplicates_agreeing_but_reject_conflict():
    def item(key, home, away):
        return {"key": key, "home": home, "away": away}

    data = {
        "periods": [
            {"period": "FirstHalf", "groups": [{"items": [item("corners", "5", "5")]}]},
            {
                "period": "All",
                "groups": [
                    {
                        "items": [
                            item("corners", "0", "2"),
                            item("corners", "0", "2"),
                            item("yellow_cards", "0", "0"),
                            item("total_shots", "3", "1"),
                            item("total_shots", "1", "3"),
                            item("ShotsOnTarget", "1", "1"),
                        ]
                    }
                ],
            },
        ]
    }
    assert labels(data, competition="eng_pl") == {
        "corners": 2,
        "home_corners": 0,
        "away_corners": 2,
        "yellow_cards": 0,
        "shots_on_target": 2,
        "home_shots_on_target": 1,
        "away_shots_on_target": 1,
    }
    assert labels(data, competition="uefa_el") == {}


def test_count_models_use_independent_chronological_windows():
    rows = [
        Example(date(2025, 1, 1) + timedelta(days=i), "eng_pl", (1.0, (i % 4) / 3), 2 + i % 7)
        for i in range(140)
    ]
    train, val, test = partition(rows)
    assert max(x.day for x in train) < min(x.day for x in val)
    assert max(x.day for x in val) < min(x.day for x in test)
    assert evaluate(rows[:20])["available"] is False
    result = evaluate(rows)
    assert result["test"] == len(test)
    assert result["production"] == "research_only"
    assert set(result["models"]) == {
        "regularized_poisson",
        "poisson_mean",
        "negative_binomial_mean",
        "empirical_smoothed",
    }
    assert nll(0, 2) == 2
    assert nll(2, 2, 1e-10) == pytest.approx(nll(2, 2))


def test_settlement_excludes_rescheduled_and_void_matches():
    kickoff = datetime(2026, 12, 7, 18, tzinfo=UTC)
    research = SimpleNamespace(kickoff=kickoff)
    now = kickoff + timedelta(days=1)
    for status in ("abandoned", "cancelled", "postponed"):
        assert settlement_state(research, SimpleNamespace(status=status), now) == status
    changed = SimpleNamespace(status="finished", kickoff=kickoff + timedelta(days=1))
    assert settlement_state(research, changed, now) == "rescheduled"
    assert settlement_state(research, None, now) == "unmatched"


def test_reviewed_aliases():
    assert normalized_club("Como 1907") == normalized_club("Como")
    assert normalized_club("Jagiellonia Białystok") == normalized_club("Jagiellonia Bialystok")
    assert normalized_club("Como") != normalized_club("Roma")
