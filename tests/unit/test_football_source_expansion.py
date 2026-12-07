from datetime import UTC, datetime, timedelta
from io import StringIO

import httpx
import pytest

from agentcore.domains.football.additional import KeylessFootballProvider, openliga_fixture
from agentcore.domains.football.contracts import Competition
from agentcore.domains.football.data_research import measure
from agentcore.domains.football.enrichment import ALIASES
from agentcore.domains.football.providers import HTTPFootballProvider, ProviderFault, team
from agentcore.domains.football.supplemental import archive_events, wyscout_statistics
from agentcore.master.commands import CAPABILITIES, CommandName

pytestmark = pytest.mark.anyio


class Requests:
    def __init__(self):
        self.count = 0

    def reserve(self, provider):
        self.count += 1


def openliga_row():
    return {
        "matchID": 123,
        "leagueId": 6000,
        "leagueSeason": 2026,
        "leagueShortcut": "uel2026",
        "group": {"groupOrderID": 3},
        "matchDateTimeUTC": "2026-10-20T18:00:00Z",
        "matchDateTime": "2026-10-20T20:00:00",
        "team1": {"teamName": "One"},
        "team2": {"teamName": "Two"},
        "matchIsFinished": True,
        "matchResults": [
            {"resultTypeKind": "After90Minutes", "pointsTeam1": 0, "pointsTeam2": 0},
            {"resultTypeKind": "AfterOvertime", "pointsTeam1": 2, "pointsTeam2": 1},
        ],
    }


async def test_keyless_openliga_and_regulation_only():
    def endpoint(request):
        assert request.url.path == "/getmatchdata/uel2026/2026"
        assert "authorization" not in request.headers
        return httpx.Response(200, json=[openliga_row()])

    budget = Requests()
    adapter = KeylessFootballProvider("openligadb", budget, transport=httpx.MockTransport(endpoint))
    competition = Competition(id="uefa_el", name="Europa League", enabled=True)
    rows = await adapter.fixtures(competition, "2026-27")
    assert budget.count == 1
    assert rows[0].result.regulation == (0, 0)
    assert rows[0].stage == "League, 3"
    row = openliga_row()
    row["group"]["groupOrderID"] = 9
    with pytest.raises(ProviderFault, match="unreviewed_uefa_stage"):
        openliga_fixture(row, "uefa_el", "2026-27", "https://example.test", datetime.now(UTC))


async def test_charts_ignores_unrequested_market_data_and_uses_reviewed_alias():
    def endpoint(request):
        if request.url.path.endswith("/fixtures/"):
            return httpx.Response(
                200,
                json={
                    "league": "turkey1",
                    "count": 1,
                    "matches": [
                        {
                            "league": "turkey1",
                            "slug": "synthetic",
                            "home_team": "Besiktas",
                            "away_team": "Goztepe",
                            "match_date": "2026-12-18",
                            "time": "17:00",
                            "status": "scheduled",
                            "model_predictions": {"home": 0.9},
                        }
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "league": "turkey1",
                "season": "2026-2027",
                "count": 1,
                "matches": [
                    {
                        "id": 1,
                        "homeTeam": "Besiktas",
                        "awayTeam": "Goztepe",
                        "score": "1:0",
                        "date": "2026-11-18",
                        "kickoff_utc": "2026-11-18T17:00:00Z",
                        "stage": "league",
                    }
                ],
            },
        )

    budget = Requests()
    adapter = KeylessFootballProvider(
        "football_charts", budget, transport=httpx.MockTransport(endpoint)
    )
    rows = await adapter.fixtures(
        Competition(id="tur_sl", name="Süper Lig", enabled=True), "2026-27"
    )
    assert budget.count == 2
    assert rows[1].result is None and rows[1].kickoff.hour == 17
    assert "model_predictions" not in rows[1].model_dump()
    assert ALIASES["football_charts", rows[0].home.id] == team("Beşiktaş").id


async def test_api_ninjas_storage_gate_precedes_credential_and_quota():
    budget = Requests()
    adapter = HTTPFootballProvider("api_ninjas", budget, approved=True)
    with pytest.raises(ProviderFault, match="storage_prohibited"):
        await adapter._get("/v1/soccermatches", {})
    assert budget.count == 0


async def test_matrix_separates_missing_from_retained_zero_and_freshness():
    now = datetime.now(UTC)
    row = openliga_fixture(
        openliga_row(), "uefa_el", "2026-27", "https://example.test", now - timedelta(days=4)
    )
    metric = measure("uefa_el", "2026-27", "openligadb", [row], now)
    assert metric.results == 1
    assert metric.missing_completed == 0
    assert metric.fields["xg"] is None
    assert metric.quality == "stale"
    assert measure("uefa_el", "2026-27", "openligadb", [], now).quality == "unavailable"


async def test_wyscout_keeps_source_definitions_and_excludes_extra_time_and_duplicates():
    shot = {
        "id": 1,
        "matchId": 1,
        "teamId": 3,
        "matchPeriod": "1H",
        "eventName": "Shot",
        "subEventName": "Shot",
        "tags": [{"id": 1801}],
    }
    rows = wyscout_statistics(
        [shot, shot, {**shot, "id": 2, "matchPeriod": "E1"}], "eng_pl", "2017-18"
    )
    assert rows[0].by_team == {
        "3": {
            "events": 1,
            "shots": 1,
            "shots_on_target_tagged": 1,
            "yellow_cards_tagged": 0,
            "red_cards_tagged": 0,
        }
    }
    assert rows[0].source.published_at is None
    assert list(archive_events(StringIO(' [ {"id": 1}, {"id": 2}]\n'))) == [{"id": 1}, {"id": 2}]
    with pytest.raises(ProviderFault):
        list(archive_events(StringIO('[{"id": 1}]rest')))


async def test_extra_data_commands_require_runs_capability():
    for name in ("footballmissing", "footballresearchsources", "footballdatastatus"):
        assert CAPABILITIES[CommandName(name)].value == "runs"


async def test_api_football_free_account_and_capability_validation(monkeypatch):
    from pydantic import SecretStr

    monkeypatch.setattr(
        "agentcore.domains.football.providers.read_private_key", lambda path: SecretStr("fixture")
    )

    def endpoint(request):
        assert request.headers["x-apisports-key"] == "fixture"
        if request.url.path == "/status":
            payload = {"response": {"subscription": {"plan": "Free", "active": True}}}
        else:
            assert request.url.params["id"] == "3"
            payload = {
                "response": [
                    {
                        "league": {"id": 3},
                        "seasons": [
                            {"year": 2026, "coverage": {"injuries": False, "players": True}}
                        ],
                    }
                ]
            }
        return httpx.Response(200, json=payload, headers={"x-ratelimit-requests-remaining": "97"})

    competition = Competition(
        id="uefa_el", name="Europa League", enabled=True, sources={"api_football": "3"}
    )
    budget = Requests()
    adapter = HTTPFootballProvider(
        "api_football", budget, approved=True, transport=httpx.MockTransport(endpoint)
    )
    report = await adapter.league_coverage(competition, "2026-27")
    assert report["coverage"] == {"injuries": False, "players": True}
    assert report["quota"] == {"x-ratelimit-requests-remaining": 97}
    assert budget.count == 2
    adapter.transport = httpx.MockTransport(
        lambda _: httpx.Response(
            200,
            json={"response": {"subscription": {"plan": "Paid"}}},
        )
    )
    with pytest.raises(ProviderFault, match="free_account_unverified"):
        await adapter.league_coverage(competition, "2026-27")
    assert budget.count == 3
