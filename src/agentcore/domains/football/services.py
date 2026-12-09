import asyncio
import tomllib
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

from agentcore.agents.registry import Agent, SchemaRegistry, typed_agent
from agentcore.agents.tools import Tool, ToolRegistry
from agentcore.contracts import AgentContext, Payload
from agentcore.domains.football.contracts import (
    Competition,
    DataQualityIssue,
    Fixture,
    FootballInput,
    IngestionReport,
    TeamForm,
)
from agentcore.domains.football.daily.advanced import advanced
from agentcore.domains.football.daily.count_lifecycle import Promotion, activate
from agentcore.domains.football.daily.service import DailyInput, DailyReport, DailyResearch
from agentcore.domains.football.daily.specialists import NEWS_SOURCE_BLOCKER
from agentcore.domains.football.data_research import DataReport, DataResearch
from agentcore.domains.football.pitch_bulk import match_evidence, scheduled_bulk
from agentcore.domains.football.providers import (
    FootballProvider,
    HTTPFootballProvider,
    ProviderFault,
    team,
)
from agentcore.domains.football.repositories import FootballRepository
from agentcore.domains.football.research.service import Research
from agentcore.domains.football.statpal_lifecycle import scheduled as scheduled_statpal
from agentcore.domains.football.statpal_scope import DEFAULT_FIRST_SEASON, SeasonScope


class FootballService:
    def __init__(
        self, repository: FootballRepository, path: Path, provider: FootballProvider | None = None
    ) -> None:
        with path.open("rb") as file:
            configuration = tomllib.load(file)
        self.repository = repository
        self.competitions = [
            Competition.model_validate(item) for item in configuration["competitions"]
        ]
        self.enabled = {item.id: item for item in self.competitions if item.enabled}
        if not 1 <= len(self.enabled) <= 10 or len(self.competitions) != len(
            {item.id for item in self.competitions}
        ):
            raise ValueError("Configure one to ten unique reviewed competitions")
        self.current: str = configuration["current_season"]
        self.statpal_seasons = SeasonScope.from_config(
            configuration.get("statpal_first_season", DEFAULT_FIRST_SEASON), self.current
        )
        self.history: str = configuration["history_season"]
        self.archive_seasons: frozenset[str] = frozenset(
            configuration.get("archive_seasons", [self.history])
        )
        self.data_research = DataResearch(self)
        self.research = Research(repository, tuple(item.id for item in self.competitions))
        self.research.current_season = self.current
        self.daily_research = DailyResearch(self, self.research)
        self.provider = provider or HTTPFootballProvider(
            configuration["provider"],
            repository,
            approved=(
                configuration.get("free_account_approved", False) is True
                and configuration["provider"] != "api_football"
            ),
        )

    async def sync(self, context: AgentContext, data: FootballInput) -> IngestionReport:
        season = data.season or self.current
        if season not in {self.current, *self.archive_seasons}:
            raise ValueError("Season is not provisioned")
        selected = list(self.enabled.values())
        if data.competition:
            if data.competition not in self.enabled:
                raise ValueError("Competition is not provisioned")
            selected = [self.enabled[data.competition]]
        gate = asyncio.Semaphore(2)

        async def fetch(competition: Competition) -> tuple[list[Fixture], str | None]:
            async with gate:
                if season != self.current and season != self.history:
                    saved = self.repository.fixtures(competition.id, season)
                    if saved:
                        return saved, None
                try:
                    return await self.provider.fixtures(competition, season), None
                except ProviderFault as error:
                    return [], str(error)

        fetched = await asyncio.gather(*(fetch(item) for item in selected))
        all_fixtures: list[Fixture] = []
        counts = [0, 0, 0]
        issues = []
        for competition, (fixtures, failure) in zip(selected, fetched, strict=True):
            if not failure:
                try:
                    change = self.repository.ingest(fixtures)
                except ProviderFault as error:
                    failure = str(error)
                else:
                    counts = [left + right for left, right in zip(counts, change, strict=True)]
                    all_fixtures.extend(fixtures)
            if failure:
                issues.append(
                    DataQualityIssue(
                        code=failure,
                        severity="warning",
                        evidence=competition.id,
                        remediation="Review the approved source and season coverage.",
                    )
                )
        report = self.summary(all_fixtures, season, "Futbol veri eşitleme")
        if any(counts[:2]) and season == self.current:
            from agentcore.domains.football.daily.outcomes import record_settlements

            record_settlements(self, datetime.now(UTC))
        status = ("kısmi kapsam" if all_fixtures else "kaynak engeli") if issues else report.status
        return report.model_copy(
            update={
                "inserted": counts[0],
                "changed": counts[1],
                "unchanged": counts[2],
                "issues": issues,
                "status": status,
            }
        )

    def summary(self, fixtures: list[Fixture], season: str, title: str) -> IngestionReport:
        return IngestionReport(
            title=title,
            status="doğrulandı" if fixtures else "veri yok",
            competition=fixtures[0].competition
            if fixtures and len({r.competition for r in fixtures}) == 1
            else "multi",
            season=season,
            observed=len(fixtures),
            results=sum(row.result is not None for row in fixtures),
            teams=len({item.id for row in fixtures for item in (row.home, row.away)}),
            dated_kickoffs=sum(row.kickoff is not None for row in fixtures),
            statistics=sum(row.statistics is not None for row in fixtures),
            source=fixtures[0].source.provider if fixtures else None,
            coverage={key: sum(row.competition == key for row in fixtures) for key in self.enabled},
            retrieved_at=max((row.source.retrieved_at for row in fixtures), default=None),
        )

    def records(self, season: str | None = None, competition: str | None = None) -> list[Fixture]:
        keys = (competition,) if competition in self.enabled else tuple(self.enabled)
        return [
            row for key in keys for row in self.repository.fixtures(key, season or self.current)
        ]

    def enriched_match(self, canonical: str, as_of: datetime) -> dict[str, Payload]:
        return match_evidence(self, canonical, as_of)

    def form(self, fixtures: list[Fixture], name: str | None = None) -> list[TeamForm]:
        teams = {item.id: item for row in fixtures for item in (row.home, row.away)}
        if name:
            key = team(name).id
            exact = {identifier: item for identifier, item in teams.items() if identifier == key}
            choices = {
                identifier: item
                for identifier, item in teams.items()
                if identifier.startswith(f"{key}-")
            }
            teams = exact or (choices if len(choices) == 1 else {})
        rows = []
        for identifier, club in teams.items():
            recent = sorted(
                (
                    row
                    for row in fixtures
                    if row.result and identifier in {row.home.id, row.away.id}
                ),
                key=lambda item: item.source_date,
                reverse=True,
            )
            if name:
                recent = recent[:5]
            wins = draws = home = home_points = away_points = 0
            for row in recent:
                result = row.result
                assert result is not None
                is_home = row.home.id == identifier
                goals, opponent = (
                    (result.home, result.away) if is_home else (result.away, result.home)
                )
                wins += goals > opponent
                draws += goals == opponent
                points = 3 if goals > opponent else 1 if goals == opponent else 0
                home += is_home
                home_points += points if is_home else 0
                away_points += points if not is_home else 0
            rows.append(
                TeamForm(
                    team=club,
                    played=len(recent),
                    wins=wins,
                    draws=draws,
                    losses=len(recent) - wins - draws,
                    home_games=home,
                    away_games=len(recent) - home,
                    home_points=home_points,
                    away_points=away_points,
                    points=home_points + away_points,
                )
            )
        return sorted(rows, key=lambda row: (-row.points, row.team.id))

    def lines(self, kind: str, argument: str = "") -> list[str]:
        if kind == "leagues":
            return [
                f"{item.id} · {item.name} · "
                + (
                    f"{len(current)} güncel sezon kaydı"
                    if current
                    else f"{len(historical)} tarihsel kayıt"
                    if historical
                    else "kapsam doğrulanmadı"
                )
                for item in self.competitions
                for current in [self.records(self.current, item.id)]
                for historical in [self.records(self.history, item.id)]
            ]
        selection, _, argument_team = (
            argument.partition(":") if ":" in argument else ("", "", argument)
        )
        season = self.current
        if kind != "team":
            season = argument_team if ":" in argument else self.current
            selection = selection if ":" in argument else argument
        if selection and selection not in self.enabled:
            return ["Geçerli bir lig kodu kullanın. /leagues"]
        if season not in {self.current, *self.archive_seasons}:
            return ["Bu sezon sorguya açık değil."]
        fixtures = self.records(season, selection or None)
        if kind == "results" and selection and not fixtures and season == self.current:
            season = self.history
            fixtures = self.records(season, selection)
        if kind == "footballsources":
            return [
                f"Kaynak: {self.provider.id} · bugün ayrılan istek: "
                f"{self.repository.usage().get(self.provider.id, 0)}"
                f" / {self.repository.daily_limit}",
                "OpenFootball: CC0, topluluk verisi. Resmî lig kaynağı statüsü yok.",
                "Doğrulanmış haber akışı ve oyuncu durumu yok.",
            ]
        if kind in {"team", "standings"}:
            if kind == "team" and not argument_team:
                return ["Takım adını yazın. Örnek: /team eng_pl:Arsenal"]
            leagues = (selection,) if selection else tuple(self.enabled)
            return [
                f"{league} · {row.team.name} · {row.played} maç"
                f" · {row.wins}G {row.draws}B {row.losses}M · {row.points} puan"
                f" · ev {row.home_games}/{row.home_points}p"
                f" · deplasman {row.away_games}/{row.away_points}p"
                for league in leagues
                if kind == "team" or not league.startswith("uefa_")
                for row in self.form(
                    [item for item in fixtures if item.competition == league], argument_team or None
                )[: (20 if selection else 3)]
            ][:30] or ["Doğrulanmış takım bilgisi yok."]
        today = datetime.now(UTC).date()
        items = sorted(fixtures, key=lambda row: row.source_date, reverse=kind == "results")
        return [
            f"{row.competition} {row.season} · {row.source_date}"
            f" · {row.home.name} – {row.away.name}"
            + (
                f" · {row.result.home}-{row.result.away}"
                if row.result
                else f" · {row.kickoff.isoformat() if row.kickoff else 'saat doğrulanmadı'}"
            )
            for row in items
            if (
                row.result is not None
                if kind == "results"
                else row.source_date >= today and row.status in {"listed", "scheduled"}
            )
        ][:10] or ["Doğrulanmış kayıt yok."]

    def audit(self, fixtures: list[Fixture], season: str) -> list[DataQualityIssue]:
        issues = []

        def flag(code: str, evidence: str, action: str) -> None:
            issues.append(
                DataQualityIssue(
                    code=code, severity="warning", evidence=evidence, remediation=action
                )
            )

        if not fixtures:
            flag("no_coverage", season, "Configure and verify a permitted source.")
            return issues
        missing = sum(row.kickoff is None for row in fixtures)
        if missing:
            flag("kickoff_unknown", str(missing), "Use approved timestamped records when needed.")
        expired = sum(
            row.result is None and row.source_date < datetime.now(UTC).date() - timedelta(days=2)
            for row in fixtures
        )
        if expired:
            flag(
                "result_stale_or_postponed", str(expired), "Verify status with a permitted source."
            )
        actual = {row.competition for row in fixtures}
        for key in self.enabled.keys() - actual:
            flag("competition_unavailable", key, "Check the configured source and season.")
        corrections = sum(self.repository.corrections(key, season) for key in actual)
        if corrections:
            flag("observation_revisions", str(corrections), "Review historical source revisions.")
        missing_stats = sum(row.result is not None and row.statistics is None for row in fixtures)
        if missing_stats:
            flag("match_statistics_unavailable", str(missing_stats), "Keep unobserved values null.")
        if any(
            row.result and row.kickoff and row.source.retrieved_at < row.kickoff for row in fixtures
        ):
            flag(
                "possible_time_leakage",
                season,
                "Quarantine observations until timestamps are reviewed.",
            )
        return issues

    async def team_report(self, context: AgentContext, data: FootballInput) -> IngestionReport:
        report = self.summary(self.records(data.season), data.season or self.current, "Takım formu")
        return report.model_copy(
            update={
                "lines": [
                    *self.lines("team" if data.team else "standings", data.team or ""),
                    "Oyuncu uygunluğu, sakatlık ve kadro doğrulanmadı.",
                ]
            }
        )

    async def news(self, context: AgentContext, data: FootballInput) -> IngestionReport:
        return IngestionReport(
            title="Futbol haberleri",
            status="kaynak engeli",
            competition="multi",
            season=self.current,
            lines=[NEWS_SOURCE_BLOCKER],
        )

    async def quality(self, context: AgentContext, data: FootballInput) -> IngestionReport:
        season = data.season or self.current
        records = self.records(season)
        report = self.summary(records, season, "Futbol veri kalitesi")
        return report.model_copy(
            update={
                "issues": self.audit(records, season),
                "lines": [
                    "Kaynak: OpenFootball · topluluk verisi · CC0",
                    "Gözlem zamanı yalnız yerel kayıt erişimini kanıtlar.",
                ],
            }
        )

    async def digest(self, context: AgentContext, data: FootballInput) -> IngestionReport:
        report = await self.quality(context, data)
        return report.model_copy(
            update={
                "title": "Haftalık futbol bilgi özeti",
                "lines": [
                    *report.lines,
                    "Yaklaşan maçlar:",
                    *self.lines("fixtures"),
                    "Son sonuçlar:",
                    *self.lines("results"),
                    "Hesaplanan durum:",
                    *self.lines("standings")[:5],
                    *self.lines("footballsources"),
                ],
            }
        )

    def register(self, schemas: SchemaRegistry) -> dict[tuple[str, str], Agent]:
        schemas.register("football.input@1", FootballInput)
        schemas.register("football.report@1", IngestionReport)
        tools = ToolRegistry()
        agents = {
            (name, "1.0.0"): typed_agent(
                FootballInput,
                tools.register(
                    Tool(
                        name,
                        permission,
                        "read_only" if effect == "read_only" else "state_changing",
                        FootballInput,
                        IngestionReport,
                        fn,
                        timeout=10,
                    )
                ).call,
            )
            for name, permission, effect, fn in (
                ("football_fixture", "football:fixtures", "state_changing", self.sync),
                ("football_match_data", "football:results", "state_changing", self.sync),
                ("football_team_intelligence", "football:team", "read_only", self.team_report),
                ("football_news_intelligence", "football:news", "read_only", self.news),
                ("football_data_audit", "football:audit", "read_only", self.quality),
                ("football_digest", "football:audit", "read_only", self.digest),
            )
        }
        schemas.register("football.data-report@1", DataReport)
        agents[("football_data_research", "1.0.0")] = typed_agent(
            FootballInput, self.data_research.run
        )
        agents[("football_pitch_acquisition", "1.0.0")] = typed_agent(
            FootballInput, partial(scheduled_bulk, self)
        )
        agents[("football_statpal_acquisition", "1.0.0")] = typed_agent(
            FootballInput, partial(scheduled_statpal, self)
        )
        schemas.register("football.daily-input@1", DailyInput)
        schemas.register("football.daily-report@1", DailyReport)
        agents.update(
            {
                (name, "1.0.0"): typed_agent(DailyInput, method)
                for name, method in (
                    ("football_daily_research", self.daily_research.daily),
                    ("football_daily_preparation", self.daily_research.prepare),
                    ("football_daily_verification", self.daily_research.verify),
                    ("football_performance", self.daily_research.performance),
                    ("football_challenger", self.daily_research.experiment),
                    ("football_advanced_counts", partial(advanced, self)),
                )
            }
        )
        schemas.register("football.count-promotion@1", Promotion)
        agents[("football_count_activate", "1.0.0")] = typed_agent(
            Promotion, partial(activate, self)
        )
        return {**agents, **self.research.register(schemas)}
