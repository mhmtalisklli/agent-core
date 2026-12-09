from typing import Annotated, Any

from fastapi import FastAPI, Path, Query
from sqlalchemy import Select, String, literal, select

from agentcore.dashboard.api import ROOT
from agentcore.dashboard.contracts import Page, PageQuery
from agentcore.dashboard.read import ReadStore, Sample
from agentcore.domains.football.dashboard.coverage import Coverage
from agentcore.domains.football.dashboard.fixtures import FixtureQuery, Fixtures
from agentcore.domains.football.dashboard.learning import snapshot as learning_snapshot
from agentcore.domains.football.dashboard.performance import Performance, PerformanceQuery
from agentcore.domains.football.dashboard.research import DiscoveryQuery, FactorQuery, ResearchView
from agentcore.domains.football.dashboard.research_results import Measurements
from agentcore.domains.football.repositories import FootballRepository
from agentcore.domains.football.research.store import ResearchRow
from agentcore.domains.football.services import FootballService
from agentcore.settings import Settings


class FootballDashboard:
    def __init__(self, store: ReadStore, settings: Settings) -> None:
        domain = FootballService(
            FootballRepository(
                store.sessions, settings.football_daily_requests, settings.pitchapi_daily_requests
            ),
            settings.football_catalog,
        )
        self.store = store
        self.learning: Sample[dict[str, Any]] = Sample(20)
        self.fixtures = Fixtures(store, domain)
        self.research = ResearchView(store)
        self.performance = Performance(store, self.fixtures)
        self.coverage = Coverage(store, self.fixtures)
        self.quick: Sample[dict[str, Any]] = Sample(25)

    @staticmethod
    def activity() -> Select[Any]:
        row = ResearchRow
        missing = literal(None, String)
        return select(
            literal("research:") + row.key,
            row.created_at,
            literal("research"),
            row.kind,
            row.data["status"].astext,
            missing,
            missing,
            row.data["run"].astext,
            missing,
            missing,
            row.data["fact"]["categories"][0].astext,
        ).where(
            row.kind.in_(
                (
                    "daily_football",
                    "daily_prospective_test",
                    "daily_outcome",
                    "daily_performance",
                    "factor_discovery",
                    "factor_challenger",
                    "football_ai_backlog",
                    "pitch_run_receipt",
                    "outcome_conflict",
                    "fixture_recovery",
                    "daily_ai_research",
                )
            )
        )

    def summary(self) -> dict[str, Any]:
        def collect() -> dict[str, Any]:
            factors = self.research.factors(FactorQuery(size=1))
            discovery = self.research.discoveries(DiscoveryQuery(size=1))
            models = self.research.models(PageQuery(size=100))
            return {
                "fixtures": self.fixtures.canonical_total(),
                "organizations": len(self.fixtures.scope),
                "registry": factors["registry"],
                "targets": factors["targets"],
                "matrix": factors["key"],
                "models": [
                    item
                    for item in models.items
                    if item["state"] in {"reference", "primary_research", "approved"}
                ],
                "recent_discoveries": discovery["studies"][:5],
                "pending_discoveries": discovery["queue"],
            }

        return self.quick.get(collect)

    def install(self, app: FastAPI) -> None:
        root = f"{ROOT}/football"

        @app.get(f"{root}/fixtures")
        def fixtures(opts: Annotated[FixtureQuery, Query()]) -> dict[str, Any]:
            return self.fixtures.list(opts)

        @app.get(f"{root}/fixtures/{{key}}")
        def fixture(key: str) -> dict[str, Any]:
            return self.fixtures.detail(key)

        @app.get(f"{root}/fixtures/{{key}}/research/{{record}}")
        def fixture_research(
            key: str, record: Annotated[str, Path(min_length=1, max_length=160)]
        ) -> Measurements:
            return self.fixtures.research(key, record)

        @app.get(f"{root}/learning")
        def learning() -> dict[str, Any]:
            return self.learning.get(lambda: learning_snapshot(self.store))

        @app.get(f"{root}/performance")
        def performance(opts: Annotated[PerformanceQuery, Query()]) -> dict[str, Any]:
            return self.performance.report(opts)

        @app.get(f"{root}/factors")
        def factors(opts: Annotated[FactorQuery, Query()]) -> dict[str, Any]:
            return self.research.factors(opts)

        @app.get(f"{root}/factors/{{key}}")
        def factor(key: str, opts: Annotated[FactorQuery, Query()]) -> dict[str, Any]:
            return self.research.factor(key, opts)

        @app.get(f"{root}/discoveries")
        def discoveries(opts: Annotated[DiscoveryQuery, Query()]) -> dict[str, Any]:
            return self.research.discoveries(opts)

        @app.get(f"{root}/discoveries/{{study}}/{{candidate}}")
        def discovery(study: str, candidate: str) -> dict[str, Any]:
            return self.research.discovery(study, candidate)

        @app.get(f"{root}/models")
        def models(opts: Annotated[PageQuery, Query()]) -> Page[dict[str, Any]]:
            return self.research.models(opts)

        @app.get(f"{root}/models/{{key}}")
        def model(key: str) -> dict[str, Any]:
            return self.research.model(key)

        @app.get(f"{root}/categories")
        def categories() -> list[dict[str, Any]]:
            return self.research.categories()

        @app.get(f"{root}/coverage")
        def coverage(
            competition: Annotated[str | None, Query(max_length=64)] = None,
            season: Annotated[str | None, Query(max_length=7)] = None,
        ) -> dict[str, Any]:
            return self.coverage.snapshot(competition, season)
