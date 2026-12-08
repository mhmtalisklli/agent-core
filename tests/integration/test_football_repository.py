from datetime import UTC, date, datetime, timedelta
from uuid import uuid4

import pytest

from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
from agentcore.domains.football.providers import ProviderFault
from agentcore.domains.football.repositories import FootballRepository

pytestmark = pytest.mark.postgres


def test_observation_idempotency_correction_and_point_in_time(service):
    repo = FootballRepository(service.sessions)
    competition = f"test-{uuid4().hex}"
    now = datetime.now(UTC)
    fixture = Fixture(
        competition=competition,
        season="2026-27",
        home=Team(id="a", name="Example A"),
        away=Team(id="b", name="Example B"),
        source_date=date(2026, 11, 1),
        status="finished",
        result=MatchResult(home=1, away=0),
        source=SourceObservation(
            provider="football_data",
            source_id="a:b",
            url="https://example.test",
            retrieved_at=now,
            published_at=now,
        ),
    )
    assert repo.ingest([fixture]) == (1, 0, 0)
    assert repo.ingest([fixture]) == (0, 0, 1)
    correction = fixture.model_copy(
        update={
            "result": MatchResult(home=2, away=0),
            "source_date": date(2026, 11, 2),
            "source": fixture.source.model_copy(
                update={
                    "retrieved_at": now + timedelta(seconds=1),
                    "published_at": now + timedelta(seconds=1),
                }
            ),
        }
    )
    assert repo.ingest([correction]) == (0, 1, 0)
    assert len(repo.fixtures(competition, "2026-27")) == 1
    assert repo.fixtures(competition, "2026-27", now)[0].result.home == 1
    assert repo.fixtures(competition, "2026-27")[0].result.home == 2
    assert repo.corrections(competition, "2026-27") == 1
    with pytest.raises(ProviderFault, match="duplicate"):
        repo.ingest([fixture, fixture])


def test_budget_is_persisted_across_instances(service):
    provider = f"test-{uuid4().hex}"
    FootballRepository(service.sessions, 1).reserve(provider)
    with pytest.raises(ProviderFault, match="budget"):
        FootballRepository(service.sessions, 1).reserve(provider)


@pytest.mark.anyio
async def test_registered_football_tool_returns_valid_report(service):
    from pathlib import Path

    from agentcore.agents.registry import SchemaRegistry
    from agentcore.contracts import AgentContext
    from agentcore.domains.football.providers import MockFootballProvider
    from agentcore.domains.football.services import FootballService

    football = FootballService(
        FootballRepository(service.sessions),
        Path("config/football/catalog.toml"),
        MockFootballProvider([]),
    )
    schemas = SchemaRegistry()
    agents = football.register(schemas)
    context = AgentContext(
        run_id=uuid4(),
        correlation_id=uuid4(),
        permissions=frozenset({"football:fixtures", "football:fixtures:write", "football:audit"}),
    )
    received = await agents["football_fixture", "1.0.0"](context, {})
    validated = schemas.validate("football.report@1", received)
    assert validated["observed"] == 0 and validated["inserted"] == 0
    digest = await agents["football_digest", "1.0.0"](context, {})
    assert schemas.validate("football.report@1", digest)["title"] == "Haftalık futbol bilgi özeti"
    with pytest.raises(PermissionError):
        await agents["football_fixture", "1.0.0"](
            context.model_copy(update={"permissions": frozenset({"football:fixtures"})}), {}
        )
