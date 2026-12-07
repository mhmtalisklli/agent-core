from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import update
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import sessionmaker

from agentcore.domains.football.research.store import ResearchRow, ResearchStore

pytestmark = pytest.mark.postgres


def test_research_is_append_only_across_instances(service):
    key = f"test:{uuid4()}"
    now = datetime.now(UTC)
    with service.sessions.begin() as db:
        ResearchStore.put(db, key, "test", {"revision": 1}, now)
        ResearchStore.put(db, key, "test", {"revision": 2}, now)
    with sessionmaker(service.sessions.kw["bind"])() as db:
        assert db.get(ResearchRow, key).data == {"revision": 1}


def test_research_runtime_role_cannot_mutate_evidence(settings):
    import os

    from sqlalchemy import create_engine

    url = os.environ.get("AGENTCORE_TEST_RUNTIME_DATABASE_URL")
    if not url:
        pytest.skip("Runtime PostgreSQL role unavailable")
    # The role is granted by the managed initialization / permission integration suite.
    engine = create_engine(url.replace("postgresql://", "postgresql+psycopg://", 1))
    try:
        with pytest.raises(ProgrammingError), engine.begin() as connection:
            connection.execute(update(ResearchRow).values(data={}).where(ResearchRow.key == "none"))
    finally:
        engine.dispose()


@pytest.mark.anyio
async def test_prospective_probabilities_with_persisted_evidence(service):
    from datetime import timedelta

    from sqlalchemy import select

    from agentcore.contracts import AgentContext
    from agentcore.domains.football.contracts import Fixture, MatchResult, SourceObservation, Team
    from agentcore.domains.football.repositories import FootballRepository, identity
    from agentcore.domains.football.research.service import Prediction, Request, Research

    repository = FootballRepository(service.sessions)
    competition = f"test_{uuid4().hex[:20]}"
    research = Research(repository, (competition,))
    now = datetime.now(UTC)
    context = AgentContext(
        run_id=uuid4(),
        correlation_id=uuid4(),
        permissions=frozenset({"football:research", "football:prediction"}),
    )

    def game(home, away, day, result=None):
        kickoff = now + timedelta(days=day)
        return Fixture(
            competition=competition,
            season="2026-27",
            home=Team(id=home, name=home),
            away=Team(id=away, name=away),
            source_date=kickoff.date(),
            kickoff=kickoff,
            result=result,
            status="finished" if result else "scheduled",
            source=SourceObservation(
                provider="openfootball",
                source_id=f"{home}:{away}",
                url="https://example.test",
                retrieved_at=now - timedelta(minutes=5),
            ),
        )

    dominant = MatchResult(home=5, away=0)
    upcoming = game("a", "b", 2)
    repository.ingest(
        [
            game("a", "c", -5, dominant),
            game("a", "d", -4, dominant),
            game("e", "b", -6, dominant),
            game("f", "b", -3, dominant),
            upcoming,
        ]
    )
    first = await research.forecast(context, Request())
    assert first.coverage[competition] == 1
    second = await research.forecast(context, Request())
    assert second.coverage[competition] == 0
    with service.sessions() as db:
        written = db.scalars(
            select(ResearchRow).where(
                ResearchRow.kind == "prediction",
                ResearchRow.data["fixture"].astext == identity(upcoming),
            )
        ).all()
        forecast = Prediction.model_validate(written[0].data)
        assert len(written) == 1 and forecast.probability is not None
        assert sum(forecast.probability) == pytest.approx(1)
        assert forecast.created_at < upcoming.kickoff
    assert (await research.features(context, Request())).coverage[competition] == 4
    measured = await research.backtest(context, Request())
    assert measured.results[0].reason == "insufficient_chronological_support"
    assert (await research.ensemble(context, Request())).lines
    assert (
        "sentetik ileri tarihli özellik reddedildi"
        in (await research.audit(context, Request())).lines
    )
