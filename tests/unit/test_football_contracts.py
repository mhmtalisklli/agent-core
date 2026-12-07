import asyncio
from datetime import UTC, datetime

import httpx
import pytest

from agentcore.domains.football.contracts import Competition
from agentcore.domains.football.providers import HTTPFootballProvider, ProviderFault


class Budget:
    calls = 0

    def reserve(self, provider):
        self.calls += 1


def test_openfootball_retains_unknown_kickoff_and_result():
    budget = Budget()

    def response(request):
        assert request.url.host == "raw.githubusercontent.com"
        assert "X-Auth-Token" not in request.headers
        return httpx.Response(
            200,
            json={
                "matches": [
                    {"date": "2026-12-31", "team1": "Example A", "team2": "Example B"},
                ]
            },
        )

    provider = HTTPFootballProvider("openfootball", budget, transport=httpx.MockTransport(response))
    (fixture,) = asyncio.run(
        provider.fixtures(
            Competition(id="eng", name="Test", enabled=True, sources={"openfootball": "en.1"}),
            "2026-27",
        )
    )
    assert fixture.result is fixture.kickoff is fixture.statistics is None
    assert fixture.source.retrieved_at.tzinfo is not None
    assert budget.calls == 1


def test_429_is_not_retried():
    budget = Budget()
    provider = HTTPFootballProvider(
        "openfootball", budget, transport=httpx.MockTransport(lambda _: httpx.Response(429))
    )
    with pytest.raises(ProviderFault, match="rate_limited"):
        asyncio.run(
            provider.fixtures(
                Competition(id="eng", name="Test", enabled=True, sources={"openfootball": "en.1"}),
                "2026-27",
            )
        )
    assert budget.calls == 1


def test_credential_provider_requires_local_free_account_approval():
    budget = Budget()
    provider = HTTPFootballProvider("api_football", budget)
    with pytest.raises(ProviderFault, match="free_account_not_approved"):
        asyncio.run(
            provider.fixtures(
                Competition(id="eng", name="Test", enabled=True, sources={"api_football": "39"}),
                "2026-27",
            )
        )
    assert budget.calls == 0


def test_football_data_reschedule_is_explicit():
    fixture = HTTPFootballProvider("football_data", Budget()).normalize(
        {
            "id": 17,
            "utcDate": "2026-12-31T18:00:00Z",
            "status": "POSTPONED",
            "homeTeam": {"name": "Club A"},
            "awayTeam": {"name": "Club B"},
            "score": {},
        },
        Competition(id="eng", name="Test"),
        "2026-27",
        "https://api.football-data.org",
        datetime.now(UTC),
    )
    assert fixture.status == "postponed" and fixture.source.source_id == "17"
