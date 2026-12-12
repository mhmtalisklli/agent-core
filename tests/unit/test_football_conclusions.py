from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from agentcore.domains.football.daily.conclusions import (
    Conclusion,
    Validation,
    recorded_event,
    select_conclusion,
)
from agentcore.domains.football.daily.math import Scores
from agentcore.domains.football.daily.reasoning import (
    Case,
    Fact,
    diagnostic,
    linked_findings,
    plan_diagnostic,
    validate,
)
from agentcore.domains.football.daily.research_queue import evidence_key
from agentcore.domains.football.research.events import REFERENCE, Registry, goal_forecast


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
        context_models={},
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
    decision = select_conclusion(
        match,
        SimpleNamespace(archive_score=archive_score, shadow={}),
        "calibrated-category-selection-v2",
    )
    assert decision.selected == "both_score"
    assert (decision.event, decision.probability) == ("KG Var", 0.66)
    assert {row.family: row.status for row in decision.assessments}["corners"] == "research_only"
    withdrawn = select_conclusion(
        match,
        SimpleNamespace(archive_score=lambda *_: (None, None, False), shadow={}),
        "calibrated-category-selection-v2",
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


def test_diagnostic_binds_the_requested_category_and_deterministic_evidence():
    case = Case(
        8,
        "corners",
        (
            Fact(
                {
                    "categories": ["corners"],
                    "tests": {"opponent_strength": {}, "prior_effort": {}},
                }
            ),
        ),
    )
    claim = {"test": "opponent_strength", "alternative_test": "prior_effort"}
    result = diagnostic(claim, case).findings[0]
    assert (result.item, result.target, result.evidence) == (8, "corners", [1])
    assert (result.test, result.alternative_test) == ("opponent_strength", "prior_effort")
    with pytest.raises(ValueError):
        diagnostic(claim | {"effect": "Transfers increase corners"}, case)
    with pytest.raises(ValueError):
        diagnostic(claim | {"test": "minutes"}, case)


def test_count_diagnostic_keeps_the_dispersion_comparator_and_rejects_new_fields():
    fact = {
        "categories": ["shots"],
        "tests": dict.fromkeys(
            ("pooled_poisson", "shrunk_competition_poisson", "shrunk_competition_nb"),
            {"measured": True},
        ),
    }
    case = Case(1, "shots", (Fact(fact),))
    plan = plan_diagnostic({"test": "shrunk_competition_nb"}, case).findings[0]
    assert plan.alternative_test == "shrunk_competition_poisson"
    with pytest.raises(ValueError):
        plan_diagnostic({"test": "shrunk_competition_nb", "effect": "increase"}, case)


def test_research_completion_requires_two_measured_results_and_distinct_evidence_versions():
    job = {"scope": "shots", "fact": {"categories": ["shots"]}, "evidence_experiment": "older"}
    assert evidence_key(job) != evidence_key(job | {"evidence_experiment": "corrected"})
    compared = {"status": "rejected", "n": 30, "log_loss": 2.2}
    receipt = {"comparison_record": "corrected", "test": compared}
    assert linked_findings({"1": receipt}, paired=True) == 0
    assert linked_findings({"1": receipt}, paired=False) == 1
    assert (
        linked_findings(
            {"1": receipt | {"alternative_test": {"status": "screened_only"}}}, paired=True
        )
        == 0
    )
    assert linked_findings({"1": receipt | {"alternative_test": compared}}, paired=True) == 1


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
        context_models={},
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

    decision = select_conclusion(
        match, only("at_least_4_goals"), "calibrated-category-selection-v2"
    )
    assert (decision.event, decision.probability) == ("MS 3,5 Alt", 0.75)
    match.probabilities["total_goals"] = [0.05, 0.10, 0.30, 0.30, 0.25]
    over = select_conclusion(match, only("at_least_2_goals"), "calibrated-category-selection-v2")
    assert over.event == "MS 1,5 Üst" and over.probability == pytest.approx(0.85)


def test_calibration_rejects_a_different_model_or_event_definition():
    registry = Registry.load()
    now = datetime.now(UTC)
    forecast = goal_forecast(REFERENCE, now, (1.7, 0.9), registry)
    event = "at_least_3_goals"
    measured = Scores(
        count=200,
        accuracy=0.65,
        brier=0.42,
        log_loss=0.6,
        ece=0.04,
        accuracy_interval=(0.55, 0.74),
        balanced_accuracy=0.62,
    )
    proof = {
        "reference": REFERENCE.model_dump(mode="json"),
        "registry": registry.fingerprint(),
        "definitions": {event: forecast.definitions[event].model_dump(mode="json")},
        "calibration": {"reference": forecast.calibration},
    }
    validation = Validation(
        SimpleNamespace(
            scalar=lambda _: SimpleNamespace(
                key="held-out",
                data={
                    "metrics": {
                        "event_provenance": proof,
                        "joint_goals": {event: {"reference": measured.model_dump(mode="json")}},
                    }
                },
            ),
            scalars=lambda _: [],
        ),
        now,
    )
    assert validation.exact_score("eng_pl", event, forecast) == (measured, "held-out", True)
    other = forecast.model_copy(update={"identity": REFERENCE.model_copy(update={"version": "2"})})
    wrong_event = forecast.model_copy(
        update={
            "definitions": {event: forecast.definitions[event].model_copy(update={"minimum": 4})}
        }
    )
    assert validation.exact_score("eng_pl", event, other) == (None, None, False)
    assert validation.exact_score("eng_pl", event, wrong_event) == (None, None, False)

    approved = goal_forecast(
        other.identity, now, (1.7, 0.9), registry, status="approved", artifact_record="fit"
    )
    identifier = f"count-candidate:joint_goals:all:{approved.identity.artifact}"
    validation.shadow[identifier] = (None, measured, "shadow-pass")
    validation.goal_shadow[identifier] = {
        "identity": approved.identity.model_dump(mode="json"),
        "registry": registry.fingerprint(),
        "training_cutoff": now.isoformat(),
        "calibration": approved.calibration,
        "artifact": "fit",
        "events": {event: {"definition": approved.definitions[event].model_dump(mode="json")}},
        "competitions": {"eng_pl": {event: measured.model_dump(mode="json")}},
    }
    assert validation.exact_score("eng_pl", event, approved) == (measured, "shadow-pass", False)
    assert validation.exact_score("uefa_cl", event, approved) == (None, None, False)
