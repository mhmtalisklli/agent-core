from datetime import UTC, date, datetime, timedelta

import pytest

from agentcore.domains.football.daily.evidence import Finding, synthesize
from agentcore.domains.football.daily.math import categories, score, simulate, targets, valid
from agentcore.domains.football.daily.presentation import digest, message_pages, render
from agentcore.domains.football.daily.service import DailyMatch, DailyRun, audit, window
from agentcore.domains.football.research.features import Feature
from agentcore.domains.football.research.models import grid, rates


def test_istanbul_window_is_half_open_and_fixed():
    start, end = window(date(2026, 12, 7))
    assert start == datetime(2026, 12, 7, 5, tzinfo=UTC)
    assert end == datetime(2026, 12, 8, 5, tzinfo=UTC)
    assert window(date(2026, 12, 8))[0] == end


def test_joint_goal_categories_and_scoring():
    p = categories(grid(1.5, 1.2))
    assert all(map(valid, p.values()))
    assert len(p["total_goals"]) == 25
    assert targets(2, 1) == {
        "result": 0,
        "home_goals": 2,
        "away_goals": 1,
        "total_goals": 3,
        "both_score": 1,
    }
    measured = score([([0.8, 0.2], 0), ([0.2, 0.8], 0)])
    assert measured.accuracy == 0.5
    assert measured.brier == pytest.approx(0.68)
    assert measured.ece == pytest.approx(0.3)


def test_synthesis_preserves_conflicts_and_drops_future_claims():
    cutoff = datetime.now(UTC)
    first = Finding(
        factor="formation",
        specialist="tactical",
        source="first",
        status="verified",
        value="4-4-2",
        observed_at=cutoff,
    )
    conflict = first.model_copy(update={"source": "second", "value": "3-5-2"})
    future = first.model_copy(update={"observed_at": cutoff + timedelta(seconds=1)})
    survived, flags = synthesize([first, first, conflict, future], cutoff)
    assert survived == [first, conflict]
    assert flags == ["conflict:formation", "unsupported:formation"]


def test_audit_recomputes_and_rejects_late_or_manipulated_outputs():
    start, end = window(date(2026, 12, 7))
    f = Feature(
        fixture="a",
        competition="eng_pl",
        season="2026-27",
        cutoff=start,
        available_at=start,
        mode="prospective",
        references=(),
        state_sha256="a",
        home_games=3,
        away_games=3,
        home_attack=1.5,
        away_attack=1.2,
        home_defense=1.1,
        away_defense=1.1,
        home_points=2,
        away_points=1,
        home_elo=1500,
        away_elo=1500,
        league_home=1.5,
        league_away=1.2,
        missing=(),
    )
    item = DailyMatch(
        fixture="a",
        opposition=("A", "B"),
        competition="eng_pl",
        kickoff=start + timedelta(hours=3),
        source="source",
        observed_at=start,
        snapshot=f,
        factors=[],
        synthesis=[],
        probabilities=categories(grid(*rates(f))),
        abstention=None,
    )
    run = DailyRun(
        day=date(2026, 12, 7),
        start=start,
        end=end,
        created_at=start,
        rows=[item],
        counts={"eng_pl": 1},
        mode="prospective_test",
    )
    (message,) = message_pages(render(run, {"eng_pl": "Premier League"}, audited=True, results={}))
    assert "A – B · Premier League · 07.12 11:00" in message
    assert "Poisson" in message and "Gerçek skorlar henüz doğrulanmadı" in message
    assert "Beraberlik" in message and "Beklenen gol" in message
    assert all(hidden not in message for hidden in ("12 gol", "24 gol", "eng_pl", item.model))
    concise = digest(run)
    assert "A – B" in concise
    assert "Veri güvenilir bir sonuç için yeterli değil." in concise
    assert "İlk 11" not in concise and "Gol beklentisi" not in concise
    assert "Poisson" not in concise
    assert "07.12.2026 | 11:00 | A – B |" in concise
    assert "%" not in concise and "En az 3 gol" not in concise
    assert concise.count("\n") < message.count("\n")
    assert audit(item, start, end, start) == []
    assert "late_or_unverified_kickoff" in audit(item, start, end, end)
    altered = item.model_copy(update={"probabilities": {**item.probabilities, "result": [1, 0, 0]}})
    assert "invalid_distribution" in audit(altered, start, end, start)


def test_synthetic_simulation_is_bounded_and_seeded():
    first = simulate(10, 100)
    assert first == simulate(10, 100)
    assert first != simulate(11, 100)
    assert first.max_drawdown >= 0 and 0 <= first.negative_frequency <= 1
    with pytest.raises(ValueError):
        simulate(samples=20000)


def test_historical_market_comparison_excludes_date_precision_and_future():
    from agentcore.domains.football.daily.math import MarketObservation, historical_comparison

    kickoff = datetime(2025, 1, 2, tzinfo=UTC)
    item = MarketObservation(
        source="synthetic",
        reference="test",
        license="synthetic",
        historical_fixture="match",
        category="result",
        selection="home",
        decimal_price=2,
        timestamp_precision="minute",
        observed_at=kickoff - timedelta(hours=1),
        kickoff=kickoff,
    )
    invalid = item.model_copy(update={"timestamp_precision": "date"})
    assert historical_comparison([item, invalid], kickoff) == {
        ("match", "result", "home", "synthetic"): (0.5,),
    }
    assert historical_comparison([item], kickoff - timedelta(seconds=1)) == {}


def test_cloud_history_requires_separate_openfootball_provenance():
    from agentcore.domains.football.contracts import Fixture, SourceObservation, Team
    from agentcore.domains.football.daily.public_review import public_source

    now = datetime.now(UTC)
    observation = SourceObservation(
        provider="openfootball",
        source_id="public",
        url="https://raw.githubusercontent.com/openfootball/football.json/master/public.json",
        retrieved_at=now,
    )
    fixture = Fixture(
        competition="eng_pl",
        season="2026-27",
        home=Team(id="home", name="Home"),
        away=Team(id="away", name="Away"),
        source_date=now.date(),
        source=observation,
        status="listed",
    )
    assert public_source(fixture)
    assert not public_source(fixture.model_copy(update={"corroboration": observation}))
    assert not public_source(
        fixture.model_copy(
            update={"source": observation.model_copy(update={"provider": "pitchapi"})}
        )
    )
    assert not public_source(
        fixture.model_copy(
            update={
                "field_sources": {"result": observation.model_copy(update={"provider": "pitchapi"})}
            }
        )
    )


def test_public_review_explains_counts_with_club_names():
    from agentcore.domains.football.daily.public_review import render_saved_review

    data = {
        "evidence": [
            {
                "match": 1,
                "clubs": ["Ev Takımı", "Misafir Takım"],
                "home": {"matches": 4, "wins": 1, "goals": 6},
                "away": {"matches": 5, "wins": 2, "goals": 8},
            }
        ],
        "focus": [{"match": 1, "focus": "form"}],
    }
    (line,) = render_saved_review(data)
    assert "Ev Takımı, incelenen 4 maçta 1 galibiyet aldı." in line
    assert "Misafir Takım, 5 maçta 2 galibiyet aldı." in line
    assert "/" not in line


def test_scenario_history_excludes_results_retrieved_after_cutoff():
    from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
    from agentcore.domains.football.daily.scenarios import previous_matches, team_history
    from agentcore.domains.football.repositories import identity

    cutoff = datetime(2026, 12, 7, 12, tzinfo=UTC)
    past = Fixture(
        competition="eng_pl",
        season="2026-27",
        home=Team(id="home", name="Home"),
        away=Team(id="away", name="Away"),
        source_date=cutoff.date() - timedelta(days=2),
        kickoff=cutoff - timedelta(days=2),
        status="finished",
        result=MatchResult(home=2, away=0, half_time=(1, 0)),
        source=SourceObservation(
            provider="openfootball",
            source_id="test",
            url="https://example.test/",
            retrieved_at=cutoff - timedelta(days=1),
        ),
    )
    late = past.model_copy(
        update={
            "source": past.source.model_copy(update={"retrieved_at": cutoff + timedelta(seconds=1)})
        }
    )
    prior = previous_matches([past, late], "home", cutoff)
    assert prior == [past]
    evidence = {
        identity(past): {
            "lineups": {
                "status": "observed",
                "data": {"confirmed": {"home": {"formation": "4-2-3-1"}}},
            }
        }
    }
    history = team_history("home", "Home", prior, evidence)
    assert history.shape is None
    assert history.followed_shapes == ("4-2-3-1",)
    assert history.half_goals == (1,)
