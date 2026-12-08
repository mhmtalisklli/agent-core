from types import SimpleNamespace

import pytest

from agentcore.domains.football.daily.conclusions import (
    Conclusion,
    recorded_event,
    select_conclusion,
)
from agentcore.domains.football.daily.math import Scores
from agentcore.domains.football.daily.reasoning import Case, Fact, validate


def test_conclusion_prefers_validated_skill_over_raw_probability():
    def archive_score(league, event):
        if event not in {"result", "both_score"}:
            return None, None, False
        balanced = 0.37 if event == "result" else 0.76
        measured = Scores(
            count=160,
            accuracy=0.65,
            brier=0.40,
            log_loss=0.67,
            ece=0.025,
            accuracy_interval=(0.55, 0.72),
            balanced_accuracy=balanced,
        )
        return measured, f"calibration:{league}:{event}", False

    match = SimpleNamespace(
        competition="eng_pl",
        snapshot=SimpleNamespace(home_games=20, away_games=18),
        probabilities={
            "result": [0.8, 0.13, 0.07],
            "both_score": [0.34, 0.66],
            "total_goals": [0.2, 0.2, 0.2, 0.4],
            "home_goals": [0.2, 0.3, 0.5],
            "away_goals": [0.2, 0.4, 0.4],
        },
        factor_review=SimpleNamespace(categories={"corners": SimpleNamespace(research_mean=11.1)}),
        count_forecasts=[SimpleNamespace(active=False, category="corners")],
    )
    decision = select_conclusion(match, SimpleNamespace(archive_score=archive_score, shadow={}))
    assert decision.selected == "both_score"
    assert (decision.event, decision.probability) == ("KG Var", 0.66)
    assert {row.family: row.status for row in decision.assessments}["corners"] == "research_only"
    withdrawn = select_conclusion(
        match, SimpleNamespace(archive_score=lambda *_: (None, None, False), shadow={})
    )
    assert withdrawn.selected is None and withdrawn.reason == "no_category_meets_reliability"


def test_research_requires_real_citations_and_rejects_unfounded_numeric_effects():
    cases = [Case(1, "local fixture", (Fact({"scores_for_against": [[2, 0], [1, 1]]}),))]
    finding = {
        "item": 1,
        "evidence": [1],
        "target": "total_goals",
        "test": "opponent_strength",
        "interpretation": "Eğer baskı sürerse, ev sahibi daha çok pozisyon bulabilir.",
        "alternative": "Eğer rakip alanı daraltırsa, maçın temposu düşebilir.",
    }
    assert validate({"findings": [finding]}, cases).findings[0].target == "total_goals"
    for changed in (
        {"evidence": [2]},
        {"target": "unsupported"},
        {"interpretation": "Ev sahibinin gol şansı %30 artacaktır."},
        {"interpretation": "Deplasman önceki maçların ilk yarısında genellikle gol attı."},
        {"alternative": finding["interpretation"]},
    ):
        with pytest.raises(ValueError):
            validate({"findings": [finding | changed]}, cases)


def test_match_event_codes_use_the_correct_saved_probability_and_goal_boundary():
    measured = Scores(
        count=200,
        accuracy=0.75,
        brier=0.40,
        log_loss=0.66,
        ece=0.04,
        accuracy_interval=(0.65, 0.82),
        balanced_accuracy=0.72,
    )
    match = SimpleNamespace(
        competition="esp_ll",
        snapshot=SimpleNamespace(home_games=20, away_games=18),
        probabilities={
            "result": [0.14, 0.16, 0.70],
            "both_score": [0.54, 0.46],
            "total_goals": [0.1, 0.15, 0.20, 0.30, 0.25],
            "home_goals": [0.30, 0.40, 0.30],
            "away_goals": [0.2, 0.2, 0.60],
        },
        factor_review=None,
        count_forecasts=[],
        conclusion=Conclusion(selected="result", reason="legacy", assessments=()),
    )
    assert recorded_event(match) == ("MS2", 0.7)

    def only(event):
        return SimpleNamespace(
            archive_score=lambda _league, name: (
                (measured, "held-out", False) if name == event else (None, None, False)
            ),
            shadow={},
        )

    decision = select_conclusion(match, only("at_least_4_goals"))
    assert (decision.event, decision.probability) == ("MS 3,5 Alt", 0.75)
    match.probabilities["total_goals"] = [0.05, 0.10, 0.30, 0.30, 0.25]
    over = select_conclusion(match, only("at_least_2_goals"))
    assert over.event == "MS 1,5 Üst" and over.probability == pytest.approx(0.85)
