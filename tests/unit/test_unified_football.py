from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.research.factor_models import Fitted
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
