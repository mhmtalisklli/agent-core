from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from agentcore.domains.football.contracts import Fixture, SourceObservation
from agentcore.domains.football.pitch_bulk import (
    PitchBulkClient,
    finished_detail,
    normalize_detail,
    reconcile_listing,
    unique_links,
    work_items,
)
from agentcore.domains.football.providers import ProviderFault, team
from agentcore.domains.football.research.repair import reconcile_result


def fixture():
    return Fixture(
        competition="tur_sl",
        season="2026-27",
        home=team("BB Erzurumspor"),
        away=team("Aytemiz Alanyaspor"),
        source_date=date(2027, 1, 17),
        status="listed",
        source=SourceObservation(
            provider="openfootball",
            url="https://example.test",
            source_id="synthetic",
            retrieved_at=datetime.now(UTC),
        ),
    )


def source_fixture(key, time):
    return {
        "id": key,
        "time_utc": time,
        "date": "2027-01-17",
        "status": "not_started",
        "home_team": {"id": "t_aaaaaa", "name": "Erzurumspor FK"},
        "away_team": {"id": "t_bbbbbb", "name": "Alanyaspor"},
    }


def test_pitch_duplicate_times_do_not_become_canonical():
    first = source_fixture("m_aaaaaa", "2027-01-17T00:00:00Z")
    second = source_fixture("m_bbbbbb", "2027-01-17T18:00:00Z")
    split = reconcile_listing([first, second], [fixture()])
    assert [item["status"] for item in split.values()] == ["duplicate_schedule_conflict"] * 2
    assert all("canonical" not in item for item in split.values())
    assert reconcile_listing([second], [fixture()])["m_bbbbbb"]["status"] == "matched"
    timed = fixture().model_copy(update={"kickoff": datetime(2027, 1, 17, 18, tzinfo=UTC)})
    assert (
        reconcile_listing([first, second], [timed])["m_bbbbbb"]["evidence"]
        == "independent_exact_kickoff"
    )
    tied = {**second, "id": "m_cccccc"}
    assert not any(
        decision["status"] == "matched"
        for decision in reconcile_listing([second, tied], [timed]).values()
    )


def test_old_detail_checkpoint_and_fallback_identity_are_conservative():
    kickoff = datetime(2026, 12, 7, 20, tzinfo=UTC)
    after = kickoff + timedelta(hours=2)
    assert finished_detail(kickoff.isoformat(), after)
    assert not finished_detail(kickoff.isoformat(), kickoff - timedelta(hours=1))
    assert not finished_detail(f"{kickoff.isoformat()}:{after.isoformat()}", after)
    first = {"mapping": {"m_aaaaaa": {"canonical": "a" * 64, "status": "matched"}}}
    conflict = {"mapping": {"m_aaaaaa": {"canonical": "b" * 64, "status": "matched"}}}
    unconfirmed = {"mapping": {"m_bbbbbb": {"canonical": "a" * 64, "status": "ambiguous"}}}
    assert unique_links([first, unconfirmed]) == {"m_aaaaaa": "a" * 64}
    assert not unique_links([first, conflict])


def test_archive_repair_requires_agreeing_score_and_actual_detail():
    at = datetime(2027, 1, 17, 18, tzinfo=UTC)
    now = at + timedelta(days=1)
    listing = {
        **source_fixture("m_abcdef", at.isoformat()),
        "status": "finished",
        "score_home": 2,
        "score_away": 1,
        "round_name": "Round 12",
    }
    detail = {
        "phase": "post_match",
        "status": "observed",
        "match": "m_abcdef",
        "data": listing,
        "retrieved_at": (at + timedelta(hours=3)).isoformat(),
    }
    recovered = reconcile_result(fixture(), listing, detail, now)
    assert recovered is not None and recovered.result is not None
    assert recovered.kickoff == at and recovered.result.home == 2
    assert recovered.corroboration.provider == "pitchapi"
    assert recovered.corroboration.retrieved_at == now
    assert reconcile_result(fixture(), {**listing, "score_home": 5}, detail, now) is None
    assert reconcile_result(fixture(), listing, {**detail, "phase": "pre_match"}, now) is None
    assert reconcile_result(fixture(), listing, {**detail, "retrieved_at": None}, now) is None
    future = now + timedelta(seconds=1)
    assert (
        reconcile_result(fixture(), listing, {**detail, "retrieved_at": future.isoformat()}, now)
        is None
    )


def test_scope_round_robin_and_predicted_lineups():
    supply = {
        ("a", "2026-27"): {
            "fixtures": [
                {"id": "m_aaaaaa", "status": "finished"},
                {"id": "m_bbbbbb", "status": "finished"},
            ]
        },
        ("b", "2025-26"): {"fixtures": [{"id": "m_cccccc", "status": "finished"}]},
    }
    assert [row[2] for row in work_items(supply)] == ["m_aaaaaa", "m_cccccc", "m_bbbbbb"]
    data = normalize_detail("lineups", {"home": {"confirmed": False}, "away": {"confirmed": True}})
    assert set(data["confirmed"]) == {"away"}
    assert set(data["predicted"]) == {"home"}


@pytest.mark.anyio
async def test_attempt_ledger_and_stop_after_rate_limit():
    calls = []

    def charge(provider, *, routine_reserve):
        calls.append((provider, routine_reserve))

    def endpoint(request):
        return httpx.Response(
            429 if request.url.path.endswith("/bad") else 200,
            json={"data": {}},
            headers={"x-quota-limit": "15000", "x-quota-remaining": "14000"},
        )

    async with httpx.AsyncClient(
        base_url="https://example.test/v1/", transport=httpx.MockTransport(endpoint)
    ) as client:
        adapter = PitchBulkClient(SimpleNamespace(reserve=charge), client)
        await adapter.read("/good", {})
        with pytest.raises(ProviderFault, match="http_429"):
            await adapter.read("/bad", {})
        with pytest.raises(ProviderFault, match="http_429"):
            await adapter.read("/stopped", {})
    assert len(calls) == 2
    assert all(item == ("pitchapi", 100) for item in calls)
