import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from agentcore.domains.football.daily.presentation import digest
from agentcore.domains.football.research.adaptive_evaluation import accountability
from agentcore.domains.football.research.adaptive_models import predict_many
from agentcore.domains.football.research.adaptive_study import split
from agentcore.domains.football.research.events import REFERENCE, Registry, goal_forecast
from agentcore.domains.football.research.factor_discovery import intervention, learn
from agentcore.domains.football.research.factor_engine import FactorVector, Measure
from agentcore.domains.football.research.factor_models import Point, Stump, fit
from agentcore.domains.football.research.factor_registry import DiscoveredFactor, add_discovered


def test_full_factor_fit_preserves_correlated_columns_and_missingness():
    rows = [
        Point(
            "eng_pl",
            {
                "home.possession": float(i % 9),
                "home.ref_yellows": float(i % 9),
                **({"home.rest_calendar_days": 0.0} if i % 2 else {}),
            },
            1 + (i % 2),
            1.3,
        )
        for i in range(64)
    ]
    fitted = fit(rows, "home_goals", 0.3, complete_features=True)
    assert set(fitted.names) == {"home.possession", "home.ref_yellows", "home.rest_calendar_days"}
    index = fitted.names.index("home.rest_calendar_days")
    assert fitted.missing[index] != 0.0
    assert fitted.predict(rows[0].values, "eng_pl", 1.3) != fitted.predict(
        rows[0].values | {"home.rest_calendar_days": 0.0}, "eng_pl", 1.3
    )
    model = fitted.model_copy(
        update={
            "league_slopes": {"eng_pl": (0.1, 0.2, -0.1)},
            "calibration_offset": 0.04,
            "stumps": (
                Stump(column="home.possession", threshold=2, lower=0.02, upper=-0.01, absent=0),
            ),
            "boost_share": 0.5,
        }
    )
    np.testing.assert_allclose(
        predict_many(model, rows),
        [model.predict(row.values, row.league, row.reference) for row in rows],
    )
    matrix = accountability(
        model,
        rows,
        rows,
        [date(2026, 1, 1) + timedelta(days=i) for i in range(64)],
        comparisons=55,
        relationships={"calendar": {"rest_calendar_days"}},
    )
    assert len(matrix["factors"]) == 55
    assert (
        matrix["factors"]["rest_and_congestion"]["columns"]["home.rest_calendar_days"][
            "missing_observations"
        ]
        == 32
    )
    assert matrix["relationships"]["calendar"]["columns"] == ["home.rest_calendar_days"]
    json.dumps(matrix)


def test_locked_baseline_holdout_is_compared_once():
    first = date(2026, 1, 1)
    records = [
        SimpleNamespace(
            fixture=SimpleNamespace(source_date=first + timedelta(days=i)),
            feature=SimpleNamespace(fixture=f"match-{i}"),
        )
        for i in range(65)
    ]
    legacy = {
        "event_provenance": {
            "population": {
                "validation": {"first": "2026-01-30"},
                "held_out": {"first": "2026-02-18", "last": "2026-02-28"},
            }
        },
        "training_fixture_ids": [f"match-{i}" for i in range(59)],
    }
    train, selection, calibration, common, _, new = split(records, legacy, None)
    assert train[-1].fixture.source_date < selection[0].fixture.source_date
    assert selection[-1].fixture.source_date < calibration[0].fixture.source_date
    assert calibration[-1].fixture.source_date < common[0].fixture.source_date
    assert new[0].fixture.source_date > common[-1].fixture.source_date
    result = split(records, legacy, {"exposed_fixture_ids": ["match-60"]})
    assert result[3] == result[4] == []
    assert "match-60" not in {row.feature.fixture for row in result[5]}


def test_primary_digest_uses_the_recorded_experiment_with_its_label():
    now = datetime(2026, 12, 8, 16, tzinfo=UTC)
    selected = goal_forecast(
        REFERENCE,
        now - timedelta(days=1),
        (0.8, 2.4),
        Registry.load(),
        status="research",
    )
    match = SimpleNamespace(
        kickoff=now,
        opposition=("Home", "Away"),
        fixture="synthetic",
        comparison=SimpleNamespace(challenger=selected, reference=None),
        factor_review=SimpleNamespace(
            joint_goals={},
            categories={
                "corners": SimpleNamespace(research_mean=9.4),
                "yellow_cards": SimpleNamespace(research_mean=3.5),
                "red_cards": SimpleNamespace(research_mean=0.0),
            },
        ),
        count_forecasts=[],
        probabilities={"result": [0.99, 0.005, 0.005]},
        conclusion=SimpleNamespace(selected="result", event="MS1", probability=0.99),
    )
    run = SimpleNamespace(day=now.date(), rows=[match], audit={}, evidence_version=8)
    probability = f"{100 * selected.probabilities['result'][2]:.1f}".replace(".", ",")
    message = digest(run)
    assert f"Dep. %{probability}" in message and "Deneysel" in message
    assert "Korner 9,40 · Sarı kart 3,50 · Kırmızı kart 0,00" in message
    assert "MS1" not in message and "%99" not in message


def test_discovered_interaction_preserves_source_scope_and_earliest_safe_cutoff():
    when = datetime(2026, 12, 8, 13, tzinfo=UTC)
    definition = DiscoveredFactor(
        operation="interaction",
        left="home.crosses",
        right="away.clearances",
        competitions=("eng_pl",),
        targets=("corners",),
    )
    feature = FactorVector(
        fixture="match",
        mode="prospective",
        cutoff=when,
        scenarios=((), ()),
        measures={
            "home.crosses": Measure(value=2, support=5, available_at=when, fixtures=("a",)),
            "away.clearances": Measure(
                value=4, support=3, available_at=when + timedelta(minutes=1), fixtures=("b",)
            ),
        },
    )
    assert definition.column not in add_discovered(feature, (definition,), "eng_pl").measures
    next_cutoff = feature.model_copy(update={"cutoff": when + timedelta(minutes=2)})
    assert definition.column not in add_discovered(next_cutoff, (definition,), "esp_ll").measures
    derived = add_discovered(next_cutoff, (definition,), "eng_pl").measures[definition.column]
    assert (derived.value, derived.support, derived.fixtures) == (8, 3, ("a", "b"))
    assert derived.available_at == when + timedelta(minutes=1)
    with pytest.raises(ValueError):
        DiscoveredFactor(operation="interaction", left="arbitrary code", right="away.clearances")


def test_discovery_learns_effect_and_keeps_missing_rows_at_reference():
    value = np.tile(np.array([-1.0, 1.0]), 100)
    actual = np.where(value > 0, 4, 1)
    prior = np.full(len(value), 2.5)
    effect = learn(value, actual, prior)
    assert effect is not None
    low, unknown, high = intervention(np.array([-1.0, np.nan, 1.0]), *effect)
    assert low < unknown == 1 < high
    assert learn(np.full(100, np.nan), actual[:100], prior[:100]) is None
