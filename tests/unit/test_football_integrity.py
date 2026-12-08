from collections import Counter
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from agentcore.domains.football.canonical import reconcile_fields
from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.daily.outcomes import proposed_result
from agentcore.domains.football.daily.presentation import digest, message_pages
from agentcore.domains.football.daily.service import settlement_state
from agentcore.domains.football.repositories import identity
from agentcore.domains.football.research.factor_engine import agenda
from agentcore.domains.football.research.tournament import competition_context, points_scenario

AT = datetime(2026, 12, 8, 16, tzinfo=UTC)


def source(provider, when=AT - timedelta(days=1)):
    return SourceObservation(
        provider=provider,
        source_id="test",
        url="https://example.test",
        retrieved_at=when,
        published_at=when,
    )


def fixture(**changes):
    return Fixture(
        **{
            "competition": "eng_pl",
            "season": "2026-27",
            "home": Team(id="a", name="Home"),
            "away": Team(id="b", name="Away"),
            "source_date": AT.date(),
            "kickoff": AT,
            "status": "scheduled",
            "source": source("openfootball"),
            "corroboration": source("football_data"),
            **changes,
        }
    )


def test_partial_refresh_preserves_kickoff_and_score_detail():
    original = fixture(status="finished", result=MatchResult(home=2, away=1, half_time=(1, 0)))
    partial = fixture(
        source_date=(AT - timedelta(days=1)).date(),
        kickoff=None,
        status="listed",
        corroboration=None,
    )
    saved, conflicts = reconcile_fields(original, partial)
    assert (saved.source_date, saved.kickoff, saved.result, saved.status) == (
        original.source_date,
        original.kickoff,
        original.result,
        original.status,
    )
    assert saved.field_sources["kickoff"].provider == "football_data"
    assert conflicts == {"source_date": "date_without_verified_time"}


def test_authoritative_postponement_and_later_reinstatement():
    old = fixture()
    postponed = fixture(status="postponed", kickoff=None, corroboration=source("football_data", AT))
    saved, issues = reconcile_fields(old, postponed)
    assert saved.kickoff is None and saved.status == "postponed" and not issues
    asserted, flags = reconcile_fields(saved, fixture(corroboration=None))
    assert asserted.kickoff is None and flags["status"] == "unverified_reinstatement"
    next_at = AT + timedelta(days=3)
    changed = fixture(
        kickoff=next_at,
        source_date=next_at.date(),
        corroboration=source("football_data", AT + timedelta(hours=2)),
    )
    resolved, issues = reconcile_fields(saved, changed)
    assert resolved.kickoff == next_at and resolved.status == "scheduled" and not issues


def test_score_correction_needs_authority_and_publication():
    finished = fixture(status="finished", result=MatchResult(home=2, away=1, half_time=(1, 1)))
    disputed = fixture(status="finished", result=MatchResult(home=3, away=1), corroboration=None)
    saved, flags = reconcile_fields(finished, disputed)
    assert saved.result == finished.result and flags["result"] == "conflicting_score"
    verified = disputed.model_copy(
        update={"corroboration": source("football_data", AT + timedelta(hours=4))}
    )
    saved, flags = reconcile_fields(finished, verified)
    assert saved.result == verified.result and not flags


def test_pitch_outcome_requires_identity_time_and_completed_matching_score():
    item = fixture()
    stamp = AT + timedelta(hours=3)
    row = {
        "status": "finished",
        "time_utc": AT.isoformat(),
        "id": "m_abc123",
        "score_home": 2,
        "score_away": 1,
        "home_team": {"id": "native_a"},
        "away_team": {"id": "native_b"},
    }
    detail = {
        "status": "observed",
        "phase": "post_match",
        "competition": item.competition,
        "season": item.season,
        "match": row["id"],
        "retrieved_at": stamp.isoformat(),
        "data": row,
    }
    decision = {
        "status": "matched",
        "canonical": identity(item),
        "teams": {"native_a": "a", "native_b": "b"},
    }
    saved, reason = proposed_result(item, row, {"detail": detail}, decision, stamp)
    assert reason is None and saved is not None and saved.result.regulation == (2, 1)
    assert (
        proposed_result(item, {**row, "score_home": 3}, {"detail": detail}, decision, stamp)[1]
        == "score_disagreement"
    )
    assert (
        proposed_result(
            item, row, {"detail": detail}, {**decision, "teams": {"native_a": "b"}}, stamp
        )[1]
        == "team_disagreement"
    )


def test_settlement_requires_verified_kickoff_and_post_kickoff_score_provenance():
    row = SimpleNamespace(kickoff=AT)
    later = AT + timedelta(hours=3)
    final = fixture(
        status="finished",
        result=MatchResult(home=2, away=1),
        source=source("openfootball", later),
        field_sources={"result": source("pitchapi")},
    )
    assert settlement_state(row, final, later) == "pending"
    verified = final.model_copy(update={"field_sources": {"result": source("pitchapi", later)}})
    assert settlement_state(row, verified, later) == "settled"
    assert settlement_state(row, verified.model_copy(update={"kickoff": None}), later) == "pending"


def test_expected_future_fixtures_must_have_been_known_at_cutoff():
    target = fixture()
    later = fixture(
        competition="uefa_cl",
        stage="LEAGUE_STAGE",
        kickoff=AT + timedelta(days=2),
        away=Team(id="opponent", name="Opponent"),
        corroboration=None,
    )
    cutoff = AT - timedelta(hours=1)
    features = agenda(target, "a", [later], cutoff, {"a": 1500, "opponent": 1610})
    assert features["next_rest_hours"].value == 48
    assert features["next_elo_gap"].value == 110
    assert features["cross_competition_next"].value == 1
    unobserved = later.model_copy(update={"source": source("football_data", AT)})
    assert not agenda(target, "a", [unobserved], cutoff, {"a": 1500, "opponent": 1610})


def test_points_bounds_preserve_ties_and_aggregate_is_oriented_to_second_leg():
    points, remaining = Counter({"a": 10, "b": 10, "c": 8}), Counter({"a": 0, "b": 0, "c": 0})
    scenario = points_scenario("a", points, remaining, "eng_pl", True)
    assert (scenario.best_rank_bound, scenario.worst_rank_bound, scenario.title) == (
        1,
        2,
        "possible",
    )
    target = fixture(competition="uefa_cl", stage="LAST_16")
    prior = fixture(
        competition="uefa_cl",
        stage="LAST_16",
        home=target.away,
        away=target.home,
        kickoff=AT - timedelta(days=7),
        status="finished",
        result=MatchResult(home=2, away=1, regulation=(2, 1)),
    )
    context = competition_context(target, [prior, target], AT - timedelta(hours=3))
    assert context.aggregate_before == (1, 2)
    assert context.goal_margin_to_advance == (2, 0)


def test_digest_pages_include_every_fixture_without_probabilities():
    matches = [
        SimpleNamespace(
            fixture=str(i),
            kickoff=AT + timedelta(minutes=i),
            opposition=(f"Home {i}", f"Away {i}"),
            comparison=None,
            factor_review=None,
            probabilities={},
            abstention=None,
            count_forecasts=[SimpleNamespace(category="corners", mean=9.5)],
        )
        for i in range(72)
    ]
    run = SimpleNamespace(
        rows=matches, day=AT.date(), evidence_version=7, audit={"4": ["source invalid"]}
    )
    output = digest(run)
    pages = message_pages(output.splitlines())
    assert len(pages) > 1 and all(len(page) <= 3800 for page in pages)
    assert sum(len(page.splitlines()) for page in pages) == 72
    assert len(set(output.splitlines())) == 72
    assert "Home 71" in pages[-1]
    assert output.count("Araştırma ortalamaları Korner 9,50") == 71
    assert "Home 4 – Away 4 | Maç önü kaydı denetimden geçmedi." in output
    assert "Gol beklentisi" not in output
