from datetime import UTC, datetime, timedelta

import pytest

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation
from agentcore.domains.football.providers import team
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.calendar_pressure import Calendar, values
from agentcore.domains.football.research.context_model import Law
from agentcore.domains.football.research.events import Registry

START = datetime(2026, 5, 10, 17, tzinfo=UTC)


def fixture(
    days=0,
    *,
    competition="eng_pl",
    home="Arsenal",
    away="Chelsea",
    status="finished",
    observed=None,
    kickoff=True,
):
    when = START + timedelta(days=days)
    result = MatchResult(home=2, away=1, half_time=(1, 1)) if status == "finished" else None
    return Fixture(
        competition=competition,
        season="2025-26",
        home=team(home),
        away=team(away),
        source_date=when.date(),
        kickoff=when if kickoff else None,
        status=status,
        result=result,
        stage="LEAGUE_STAGE" if competition.startswith("uefa_") else None,
        source=SourceObservation(
            provider="openfootball",
            source_id=str(days),
            url="https://raw.githubusercontent.com/openfootball/football.json/test",
            retrieved_at=observed or when + timedelta(hours=3),
        ),
    )


def test_same_club_across_competitions_and_different_recovery_times():
    target = fixture(status="scheduled", observed=START - timedelta(days=7))
    euro = fixture(-3, competition="uefa_cl", home="Arsenal (ENG)", away="FC Barcelona (ESP)")
    other = fixture(-7, home="Chelsea", away="Liverpool")
    busy = fixture(-6, home="Arsenal", away="Tottenham")
    upcoming = fixture(
        3,
        competition="uefa_el",
        away="Arsenal (ENG)",
        home="FC Porto (POR)",
        status="scheduled",
        observed=START - timedelta(days=2),
    )
    calendar = Calendar([target, euro, other, busy], [(upcoming.source.retrieved_at, upcoming)])
    summary = calendar.pressure(target, START - timedelta(hours=6))
    assert (summary.home.rest_hours, summary.away.rest_hours) == (72, 168)
    assert summary.home.matches_7 == 2
    assert summary.home.previous_europe.fixture == identity(euro)
    assert summary.home.upcoming_europe_hours == 72
    assert summary.home.post_europe and summary.home.pre_europe and summary.home.between_europe
    assert summary.away.rotation == "unverified"
    assert summary.away.player_minutes == "not_used"
    assert values(summary)["home.rest_under_4_days"] == 1
    assert values(summary)["away.rest_under_4_days"] == 0
    assert not any("rotation" in key for key in values(summary))


def test_as_of_schedule_versions_postponement_reinstatement_and_late_feed():
    candidate = fixture(status="scheduled")
    listed = fixture(
        2,
        competition="uefa_cl",
        home="Arsenal (ENG)",
        status="scheduled",
        observed=START - timedelta(days=5),
    )
    postponed = listed.model_copy(
        update={
            "status": "postponed",
            "source": listed.source.model_copy(update={"retrieved_at": START - timedelta(days=3)}),
        }
    )
    moved = listed.model_copy(
        update={
            "source_date": listed.source_date + timedelta(days=1),
            "kickoff": listed.kickoff + timedelta(days=1),
            "source": listed.source.model_copy(update={"retrieved_at": START - timedelta(days=1)}),
        }
    )
    calendar = Calendar(
        [candidate], [(item.source.retrieved_at, item) for item in (listed, postponed, moved)]
    )
    assert not calendar.pressure(candidate, START - timedelta(days=6)).home.pre_europe
    assert calendar.pressure(candidate, START - timedelta(days=4)).home.upcoming_europe_hours == 48
    assert not calendar.pressure(candidate, START - timedelta(days=2)).home.pre_europe
    assert calendar.pressure(candidate, START - timedelta(hours=4)).home.upcoming_europe_hours == 72
    assert not calendar.pressure(candidate, START - timedelta(days=2)).away.pre_europe


def test_historical_cutoff_and_date_only_recovery():
    target = fixture(status="scheduled", kickoff=False)
    past = fixture(-3, away="Newcastle", kickoff=False, observed=START + timedelta(days=70))
    yesterday = fixture(-1, away="Liverpool", kickoff=False, observed=START + timedelta(days=70))
    tomorrow = fixture(1, competition="uefa_cl", home="Arsenal (ENG)", status="finished")
    calendar = Calendar([target, past, yesterday, tomorrow])
    assert calendar.pressure(target, START, archive=True).home.rest_days == 3
    assert calendar.pressure(target, START, archive=True).home.rest_hours is None
    assert not calendar.pressure(target, START, archive=True).home.pre_europe
    real = calendar.pressure(target, START)
    assert not real.home.previous and not values(real)
    assert real.home.player_minutes == "not_used"


def test_ambiguous_country_is_never_linked():
    target = fixture(status="scheduled")
    imported = fixture(-3, competition="uefa_cl", home="Arsenal (POR)")
    calendar = Calendar([target, imported])
    assert not calendar.pressure(target, START).home.previous_europe


def test_joint_family_projections_are_physically_consistent():
    registry = Registry.load()
    _, goals = Law(family="goals", rates=(1.8, 0.95), shares=(0.45, 0.52)).project(registry)
    _, corners = Law(family="corners", rates=(5.0, 4.0)).project(registry)
    _, shots = Law(family="shots", rates=(13.0, 10.0), shares=(0.37, 0.28)).project(registry)

    def average(category):
        return sum(k * p for k, p in enumerate(category))

    for distributions, total, first, second in (
        (goals, "total_goals", "home_goals", "away_goals"),
        (goals, "total_goals", "first_half_goals", "second_half_goals"),
        (corners, "corners", "home_corners", "away_corners"),
        (shots, "shots", "home_shots", "away_shots"),
        (shots, "shots_on_target", "home_shots_on_target", "away_shots_on_target"),
    ):
        assert average(distributions[total]) == pytest.approx(
            average(distributions[first]) + average(distributions[second])
        )
    for threshold in range(1, 60):
        assert sum(shots["shots_on_target"][threshold:]) <= sum(shots["shots"][threshold:]) + 1e-12
    with pytest.raises(ValueError):
        Law(family="shots", rates=(9.0, 8.0), shares=(1.2, 0.3))
