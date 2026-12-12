from datetime import UTC, datetime, timedelta

import pytest

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.calendar_pressure import Calendar, pitch_calendar_fixture
from agentcore.domains.football.research.context_model import Law
from agentcore.domains.football.research.data_rights import OPEN_RIGHTS, PITCH_RIGHTS, field_rights
from agentcore.domains.football.research.durable_fixtures import durable_fixture, verified_listing
from agentcore.domains.football.research.events import Registry
from agentcore.domains.football.research.player_evidence import PlayerHistory

START = datetime(2026, 12, 12, 19, tzinfo=UTC)
OPEN = SourceObservation(
    provider="openfootball",
    source_id="synthetic",
    retrieved_at=START - timedelta(days=5),
    url="https://raw.githubusercontent.com/openfootball/football.json/master/example.json",
)
OTHER = SourceObservation(
    provider="football_data",
    source_id="synthetic",
    retrieved_at=START - timedelta(days=1),
    url="https://api.football-data.org/v4/competitions/BL1/matches",
)


def fixture(**changes):
    return Fixture(
        competition="deu_bl",
        season="2026-27",
        home=Team(id="h", name="Bayern München"),
        away=Team(id="a", name="Hamburger SV"),
        source_date=START.date(),
        kickoff=START,
        status="scheduled",
        source=OPEN,
    ).model_copy(update=changes)


def listing(start=START, status="not_started"):
    return {
        "id": "m_aBcd12",
        "time_utc": start.isoformat(),
        "status": status,
        "home_team": {"id": "t_Home12", "name": "Bayern München"},
        "away_team": {"id": "t_Away12", "name": "Hamburger SV"},
    }


def test_mixed_field_sources_require_exact_scope_and_evidence():
    item = fixture(corroboration=OTHER)
    assert field_rights(item, "kickoff") is None
    verified = verified_listing(
        item, listing(), {"t_Home12": "h", "t_Away12": "a"}, START - timedelta(hours=1)
    )
    assert verified is not None
    assert field_rights(verified, "kickoff").id == PITCH_RIGHTS
    assert verified.kickoff == START
    assert verified_listing(item, listing(), {"t_Home12": "a"}, START - timedelta(hours=1)) is None
    assert (
        verified_listing(
            item,
            listing(START + timedelta(hours=1)),
            {
                "t_Home12": "h",
                "t_Away12": "a",
            },
            START,
        )
        is None
    )
    assert field_rights(fixture(), "kickoff").id == OPEN_RIGHTS
    assert durable_fixture(item) is None


def test_calendar_keeps_schedule_as_first_known_then_applies_rescheduling():
    primary = fixture()
    start = START + timedelta(days=2)
    first = START - timedelta(days=3)
    revised = START - timedelta(hours=8)
    before = pitch_calendar_fixture(listing(start), "uefa_cl", "2026-27", first)
    after = pitch_calendar_fixture(
        listing(start + timedelta(days=3)), "uefa_cl", "2026-27", revised
    )
    assert before and after
    calendar = Calendar([primary], [(first, before), (revised, after)], durable_only=True)
    snapshot = calendar.pressure(primary, START - timedelta(days=1))
    assert snapshot.home.upcoming_europe.kickoff == start
    assert snapshot.home.upcoming_europe.observed_at == first
    assert calendar.pressure(primary, START - timedelta(hours=2)).home.upcoming_europe is None
    assert calendar.pressure(primary, first - timedelta(seconds=1)).home.upcoming_europe is None


def test_only_observed_lineups_count_toward_rotation_and_minutes_remain_historical():
    previous = fixture(
        season="2025-26",
        kickoff=START - timedelta(days=4),
        status="finished",
        result=MatchResult(home=1, away=0),
    )
    target = fixture()
    cutoff = START - timedelta(hours=1)
    first = tuple(f"p_AAAA{i:02d}" for i in range(11))
    second = (*first[1:], "p_AAAA99")

    def lines(item, players, received, confirmed, phase):
        group = "confirmed" if confirmed else "predicted"
        return {
            "match": "m_abcdef",
            "status": "observed",
            "competition": item.competition,
            "season": item.season,
            "retrieved_at": received.isoformat(),
            "phase": phase,
            "data": {
                "match_id": "m_abcdef",
                group: {
                    "home": {
                        "confirmed": confirmed,
                        "starters": [{"player_id": value} for value in players],
                    }
                },
            },
        }

    before, current = identity(previous), identity(target)
    items = {before: previous, current: target}
    clubs = dict.fromkeys(items, ("t_Home12", "t_Away12"))
    old = lines(previous, first, START - timedelta(days=3), True, "post_match")
    minutes = {
        "status": "observed",
        "competition": previous.competition,
        "season": previous.season,
        "phase": "post_match",
        "retrieved_at": (START - timedelta(days=3)).isoformat(),
        "data": [
            {
                "team_id": "t_Home12",
                "player": {"id": first[0]},
                "stats": [
                    {
                        "stats": {
                            "Minutes": {
                                "key": "minutes_played",
                                "stat": {"type": "integer", "value": 82},
                            }
                        }
                    }
                ],
            }
        ],
    }
    history = {
        before: {"lineups": old, "players": minutes},
        current: {"lineups": lines(target, second, cutoff, False, "pre_match")},
    }
    result = PlayerHistory(items, clubs, history, cutoff).for_match(target, "home")
    assert result.previous_minutes.played == {first[0]: 82}
    assert result.lineup is None and result.changes_from_previous is None
    history[current]["lineups"] = lines(target, second, cutoff, True, "pre_match")
    result = PlayerHistory(items, clubs, history, cutoff).for_match(target, "home")
    assert result.changes_from_previous == 1
    assert result.squad_scope == "confirmed_matchday_sheet_only"
    assert (
        PlayerHistory(items, clubs, history, cutoff - timedelta(seconds=1))
        .for_match(target, "home")
        .lineup
        is None
    )


def test_calibrated_families_keep_probabilities_and_counts_coherent():
    registry = Registry.load()
    goal = Law(family="goals", rates=(2, 1), shares=(0.4, 0.5), shift=(0.2, 0.8, 0.1, 0.1, 0.1))
    _, p = goal.project(registry)

    def expected(key):
        return sum(i * mass for i, mass in enumerate(p[key]))

    assert expected("first_half_goals") + expected("second_half_goals") == pytest.approx(
        expected("total_goals"), abs=1e-10
    )
    assert sum(p["result"]) == pytest.approx(1)
    shots = Law(
        family="shots",
        rates=(15, 12),
        shares=(0.4, 0.3),
        dispersion=(0.12, 0.17),
        concentration=(24.0, 16.0),
    )
    _, p = shots.project(registry)
    assert expected("shots_on_target") == pytest.approx(15 * 0.4 + 12 * 0.3, abs=0.01)
    assert expected("home_shots_on_target") + expected("away_shots_on_target") == pytest.approx(
        expected("shots_on_target"), abs=1e-10
    )
