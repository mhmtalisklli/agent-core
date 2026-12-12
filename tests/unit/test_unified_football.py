from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.research.calibration_study import permuted_rest, stages
from agentcore.domains.football.research.coherent_calibration import (
    CONTEXT_FIELDS,
    Case,
    Tilt,
    anchor_goal_means,
    fit,
    probabilities,
)
from agentcore.domains.football.research.factor_models import Fitted
from agentcore.domains.football.research.shot_refinement import Paths, ShotFit, shot_arms
from agentcore.domains.football.research.unified_evidence import (
    EvidenceWindow,
    MatchData,
    Observation,
    available_inputs,
)
from agentcore.domains.football.research.unified_model import (
    PRIMITIVES,
    SPLITS,
    CountHead,
    Fraction,
    JointModel,
    TrainingRow,
    coherence,
    simulate,
)

KICKOFF = datetime(2026, 2, 14, 20, tzinfo=UTC)


def head(target: str) -> CountHead:
    return CountHead(
        fit=Fitted(
            category=target,
            names=(),
            centers=(),
            scales=(),
            weights=(),
            missing=(),
            intercept=0,
            league_offsets={},
            penalty=0.3,
        ),
        pooled_reference=5,
        references={},
        training_samples=100,
        validation_samples=50,
        family="poisson",
    )


def test_joint_samples_respect_totals_subsets_and_independent_seed_streams():
    model = JointModel(
        counts={target: head(target) for target in PRIMITIVES},
        fractions={
            target: Fraction(pooled=0.4, competition={}, observations=80, strength=10)
            for target in SPLITS
        },
    )
    row = TrainingRow("example", KICKOFF.date(), "eng_pl", {}, {}, (1.45, 1.01))
    before = simulate(model, row, 2048, 75)
    assert len(coherence(before)) == 10
    assert not any(coherence(before).values())
    assert np.array_equal(
        before["result"], np.sign(before["away_goals"] - before["home_goals"]) + 1
    )
    assert np.array_equal(before["both_score"], (before["home_goals"] * before["away_goals"]) > 0)
    altered = model.model_copy(
        update={
            "counts": model.counts
            | {
                "home_corners": model.counts["home_corners"].model_copy(
                    update={"pooled_reference": 9}
                )
            }
        }
    )
    after = simulate(altered, row, 2048, 75)
    assert set(before) == set(after)
    assert {key for key in before if not np.array_equal(before[key], after[key])} == {
        "home_corners",
        "corners",
    }


def test_invalid_joint_schema_disallows_aggregate_heads_and_orphan_children():
    with pytest.raises(ValueError, match="primitive"):
        JointModel(counts={"total_goals": head("total_goals")}, fractions={})
    with pytest.raises(ValueError, match="parent"):
        JointModel(
            counts={},
            fractions={
                "home_shots_on_target": Fraction(
                    pooled=0.4, competition={}, observations=80, strength=10
                )
            },
        )


def test_joint_calibration_moves_the_count_mean_and_keeps_dependent_counts_coherent():
    model = JointModel(
        counts={target: head(target) for target in PRIMITIVES},
        fractions={
            target: Fraction(pooled=0.4, competition={}, observations=80, strength=10)
            for target in SPLITS
        },
    )
    rows = [
        TrainingRow(
            str(i),
            KICKOFF.date() + timedelta(days=i // 4),
            "eng_pl",
            {},
            {"red_cards": i % 3 == 0},
            (1.5, 1.2),
        )
        for i in range(52)
    ]
    examples = [Case(row, simulate(model, row, 1024, i)) for i, row in enumerate(rows)]
    learned = fit(examples, "red_cards", "location")
    assert learned is not None and learned.coefficients[0] < 0
    shot = Tilt(
        group="shots",
        variant="tail",
        coefficients=(-0.5, 0.3, 0.5, -0.2),
        training_fixtures=52,
        training_days=13,
    )
    before, _ = probabilities(examples[0])
    after, effective = probabilities(examples[0], [learned, shot])
    assert after["red_cards"][0] > before["red_cards"][0]
    assert effective >= 0.35 * 1024
    assert all(sum(p) == pytest.approx(1.0) for p in after.values())

    def expected(target: str) -> float:
        return sum(i * p for i, p in enumerate(after[target]))

    assert expected("shots") == pytest.approx(expected("home_shots") + expected("away_shots"))
    assert expected("shots_on_target") <= expected("shots")
    assert expected("total_goals") == pytest.approx(
        expected("first_half_goals") + expected("second_half_goals")
    )


def test_chronology_and_context_placebo_preserve_match_dates_and_other_fields():
    start = KICKOFF.date()
    rows = [
        TrainingRow(
            f"{i}-{n}",
            start + timedelta(days=i),
            "eng_pl",
            {CONTEXT_FIELDS[0]: float(n + 2), CONTEXT_FIELDS[1]: 4.0, "other": 9.0},
            {},
            (1.4, 1.2),
        )
        for i in range(18)
        for n in range(2)
    ]
    early, weights, gate = stages(rows)
    assert len(early) == len(weights) == len(gate) == 12
    assert max(x.day for x in early) < min(x.day for x in weights)
    assert max(x.day for x in weights) < min(x.day for x in gate)
    control = permuted_rest(gate)
    assert control[gate[0].fixture].day == gate[0].day
    assert control[gate[0].fixture].inputs["other"] == 9.0
    assert control[gate[0].fixture].inputs[CONTEXT_FIELDS[0]] == gate[1].inputs[CONTEXT_FIELDS[0]]


def test_shot_conversion_refinement_preserves_full_parent_strata():
    count = np.asarray([8, 8, 12, 12, 15, 15], dtype=np.int64)
    away = np.asarray([8, 8, 7, 9, 12, 12], dtype=np.int64)
    home_hit = np.asarray([3, 5, 8, 7, 7, 9], dtype=np.int64)
    away_hit = np.asarray([5, 6, 4, 4, 7, 6], dtype=np.int64)
    row = TrainingRow("paired", KICKOFF.date(), "eng_pl", {}, {}, (1.5, 1.2))
    case = Case(
        row,
        {
            "shots": count + away,
            "home_shots": count,
            "away_shots": away,
            "shots_on_target": home_hit + away_hit,
            "home_shots_on_target": home_hit,
            "away_shots_on_target": away_hit,
        },
    )
    fit = ShotFit(
        intensity=0.5,
        conditional=(0.25, 0.25),
        with_intensity=(0.25, 0.25),
        training_fixtures=60,
        training_days=10,
    )
    paths = Paths.of(case)
    assert paths is not None
    baseline = np.bincount(paths.team_volume, weights=paths.weights(0, (0, 0)))
    conditional = np.bincount(paths.team_volume, weights=paths.weights(0, fit.conditional))
    np.testing.assert_allclose(conditional, baseline)
    assert paths.weights(0, fit.conditional)[paths.on_target >= 10].sum() > 5 / 6
    recipes, unchanged = shot_arms(case, fit)
    assert len(recipes) == 3 and 0 < unchanged < 1
    np.testing.assert_allclose(
        recipes["deep_shots_two_stage"]["shots"], recipes["deep_shots_intensity"]["shots"]
    )


def test_goal_anchor_moves_result_mass_without_moving_half_goal_means():
    model = JointModel(
        counts={target: head(target) for target in ("home_goals", "away_goals")},
        fractions={
            target: Fraction(pooled=0.4, competition={}, observations=80, strength=10)
            for target in ("first_half_home_goals", "first_half_away_goals")
        },
    )
    row = TrainingRow("anchor", KICKOFF.date(), "eng_pl", {}, {}, (1.6, 1.1))
    case = Case(row, simulate(model, row, 2048, 29))
    original, _ = probabilities(case)
    prior = original["result"]
    changed = anchor_goal_means(case, (prior[0] + 0.04, prior[1], prior[2] - 0.04))
    assert changed["result"][0] > prior[0]
    for name in ("first_half_goals", "second_half_goals", "total_goals"):
        before = sum(i * value for i, value in enumerate(original[name]))
        after = sum(i * value for i, value in enumerate(changed[name]))
        assert after == pytest.approx(before, abs=2e-4)


def test_timestamp_scope_conflict_and_verified_zero_are_distinct():
    early = KICKOFF - timedelta(minutes=10)
    good = Observation(
        fixture="example",
        field="missing_starters",
        value=0,
        definition="club report count",
        source="statpal",
        phase="pre_match",
        available_at=early,
        retrieved_at=early,
        expires_at=KICKOFF + timedelta(hours=4),
    )
    late = good.model_copy(update={"field": "late", "retrieved_at": KICKOFF + timedelta(seconds=1)})
    expired = good.model_copy(update={"field": "expired", "expires_at": early})
    conflict = good.model_copy(update={"field": "conflict"})
    contradictory = conflict.model_copy(update={"value": 2})
    rejected = set()
    cells = [good, late, expired, conflict, contradictory]
    assert available_inputs(cells, KICKOFF, KICKOFF, "pre_match") == {}
    assert available_inputs(
        cells, KICKOFF, KICKOFF, "pre_match", trial_research=True, conflicts=rejected
    ) == {"missing_starters": good}
    assert rejected == {"conflict"}


def match(kickoff: datetime, opponent: str) -> Fixture:
    return Fixture(
        competition="eng_pl",
        season="2025-26",
        home=Team(id="club", name="Club"),
        away=Team(id=opponent, name=opponent),
        source_date=kickoff.date(),
        kickoff=kickoff,
        status="finished",
        result=MatchResult(home=1, away=0),
        source=SourceObservation(
            provider="synthetic", source_id=opponent, retrieved_at=kickoff, url=""
        ),
    )


def test_lagged_statpal_replay_is_distinct_from_prospective_evidence():
    examples = {f"match-{n}": match(KICKOFF - timedelta(days=n), str(n)) for n in range(1, 4)}
    observed = KICKOFF + timedelta(hours=1)
    expiry = observed + timedelta(days=1)
    stats = MatchData({"shots_in_box": (6, 4), "corners": (5, 3)}, "statpal", observed, expiry)
    window = EvidenceWindow(examples, dict.fromkeys(examples, (stats,)))
    fixture = match(KICKOFF, "new")
    assert window.resolve(fixture, KICKOFF, observed, {"corners"}) == ({}, set())
    assert window.resolve(fixture, KICKOFF, observed, {"corners"}, archive=True) == ({}, set())
    numeric, leased = window.resolve(
        fixture, KICKOFF, observed, {"corners"}, archive=True, replay_statpal=True
    )
    assert numeric == {"home.observed_corners": 5, "home.observed_statpal_shots_in_box": 6}
    assert leased == set(numeric)
    assert window.resolve(fixture, expiry, expiry, {"corners"}) == ({}, set())


def test_shot_conversion_controls_leave_parent_and_goals_unchanged():
    model = JointModel(
        counts={key: head(key) for key in ("home_goals", "away_goals", "home_shots", "away_shots")},
        fractions={
            f"{side}_shots_on_target": Fraction(
                pooled=0.38, competition={}, observations=90, strength=10
            )
            for side in ("home", "away")
        },
        conversion_shapes={"home_shots_on_target": 8, "away_shots_on_target": 8},
    )
    row = TrainingRow("example", KICKOFF.date(), "eng_pl", {}, {}, (1.45, 1.01))
    fixed = simulate(model, row, 2048, 7)
    for method in ("beta_binomial", "thinning"):
        varied = simulate(model, row, 2048, 7, conversion=method)
        for target in ("shots", "home_shots", "away_shots", "total_goals", "result"):
            assert np.array_equal(fixed[target], varied[target])
        assert not any(coherence(varied).values())
        assert not np.array_equal(varied["shots_on_target"], fixed["shots_on_target"])
    thinner = simulate(model, row, 2048, 7, conversion="thinning")
    assert np.all(thinner["shots_on_target"] <= fixed["shots_on_target"])
